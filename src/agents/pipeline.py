"""Stateful 3-agent Google ADK SequentialAgent pipeline."""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from google.adk.agents import SequentialAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from src.agents.appeal_drafter import (
    AppealDrafterBaseAgent,
    build_appeal_drafter_adk_agent,
)
from src.agents.extractor import (
    ExtractorBaseAgent,
    build_extractor_adk_agent,
    extract_medical_bill,
)
from src.agents.policy_auditor import (
    PolicyAuditorBaseAgent,
    build_policy_auditor_adk_agent,
    verify_audit_report_citations,
)
from src.config import Settings
from src.privacy import redact_pii_text
from src.rag.embeddings import EmbeddingProvider
from src.rag.pgvector_store import PolicyStore
from src.schemas.appeal import AppealLetter, PipelineResult
from src.schemas.audit import AuditReport
from src.schemas.bill import ExtractedMedicalBill

logger = logging.getLogger("appeal_engine.pipeline")


class AppealPipeline:
    """Stateful multi-agent orchestrator using Google ADK SequentialAgent + Runner."""

    def __init__(
        self,
        settings: Settings,
        store: PolicyStore,
        embedder: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.store = store
        self.embedder = embedder
        self.session_service = InMemorySessionService()
        self._results_by_session: dict[str, PipelineResult] = {}

    def _build_sequential_agent(self, policy_id: str, use_llm: bool) -> SequentialAgent:
        if use_llm:
            return SequentialAgent(
                name="medical_bill_appeal_pipeline",
                description="Stateful 3-agent Gemini ADK pipeline: Extractor -> Policy Auditor -> Appeal Drafter.",
                sub_agents=[
                    build_extractor_adk_agent(model=self.settings.gemini_model),
                    build_policy_auditor_adk_agent(
                        model=self.settings.gemini_model,
                        store=self.store,
                        embedder=self.embedder,
                        policy_id=policy_id,
                        top_k=self.settings.top_k_chunks,
                    ),
                    build_appeal_drafter_adk_agent(model=self.settings.gemini_model),
                ],
            )

        return SequentialAgent(
            name="medical_bill_appeal_pipeline",
            description="Stateful 3-agent deterministic ADK pipeline: Extractor -> Policy Auditor -> Appeal Drafter.",
            sub_agents=[
                ExtractorBaseAgent(name="extractor_agent"),
                PolicyAuditorBaseAgent(
                    name="policy_auditor_agent",
                    store=self.store,
                    embedder=self.embedder,
                    top_k=self.settings.top_k_chunks,
                ),
                AppealDrafterBaseAgent(name="appeal_drafter_agent", store=self.store),
            ],
        )

    async def run(
        self,
        bill_bytes: bytes,
        bill_filename: str,
        policy_id: str,
        session_id: Optional[str] = None,
    ) -> PipelineResult:
        """Execute the 3-agent pipeline and persist stateful session output."""
        if not self.store.list_policy_pages(policy_id):
            raise ValueError(f"Policy {policy_id!r} has not been indexed yet.")

        sid = session_id or f"sess-{uuid.uuid4().hex[:12]}"
        user_id = "anonymous-member"
        use_llm = bool(self.settings.use_llm_agents and self.settings.google_api_key)
        mode = "adk_gemini" if use_llm else "adk_deterministic"

        # Pre-extract PII-safe bill text for LLM mode, or pass raw bytes to ExtractorBaseAgent
        initial_state: dict[str, object] = {
            "policy_id": policy_id,
            "bill_filename": bill_filename,
        }
        if use_llm:
            pre_bill = extract_medical_bill(bill_bytes=bill_bytes, filename=bill_filename)
            initial_state["raw_bill_text"] = redact_pii_text(pre_bill.model_dump_json(indent=2))
        else:
            initial_state["bill_bytes"] = bill_bytes

        await self.session_service.create_session(
            app_name=self.settings.app_name,
            user_id=user_id,
            session_id=sid,
            state=initial_state,
        )

        pipeline_agent = self._build_sequential_agent(policy_id=policy_id, use_llm=use_llm)
        runner = Runner(
            app_name=self.settings.app_name,
            agent=pipeline_agent,
            session_service=self.session_service,
        )

        trigger = types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        f"Audit uploaded medical bill ({bill_filename}) against indexed policy "
                        f"{policy_id} and generate a citation-backed appeal letter."
                    )
                )
            ],
        )

        async for _event in runner.run_async(
            user_id=user_id,
            session_id=sid,
            new_message=trigger,
        ):
            pass

        session = await self.session_service.get_session(
            app_name=self.settings.app_name,
            user_id=user_id,
            session_id=sid,
        )
        if session is None:
            raise RuntimeError(f"ADK session {sid} disappeared after pipeline execution.")

        extracted_bill = ExtractedMedicalBill.model_validate(session.state["extracted_bill"])
        raw_audit = AuditReport.model_validate(session.state["audit_report"])
        verified_audit = verify_audit_report_citations(raw_audit, store=self.store)
        appeal_letter = AppealLetter.model_validate(session.state["appeal_letter"])

        result = PipelineResult(
            session_id=sid,
            policy_id=policy_id,
            execution_mode=mode,
            extracted_bill=extracted_bill,
            audit_report=verified_audit,
            appeal_letter=appeal_letter,
            citations_verified=verified_audit.all_citations_verified and appeal_letter.all_citations_verified,
            warnings=[],
        )
        self._results_by_session[sid] = result
        logger.info(
            "Pipeline finished session_id=%s mode=%s findings=%d disputed=%.2f",
            sid,
            mode,
            len(verified_audit.findings),
            verified_audit.total_disputed_amount,
        )
        return result

    def get_session_result(self, session_id: str) -> Optional[PipelineResult]:
        """Return stored pipeline output for an existing session ID."""
        return self._results_by_session.get(session_id)
