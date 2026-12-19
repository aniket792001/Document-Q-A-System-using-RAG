# Automated Medical Bill & Insurance Claim Appeal Engine

A stateful, 3-agent backend system (**Google ADK + FastAPI + Pydantic v2 + PostgreSQL/`pgvector`**) that audits itemized medical bills against uploaded insurance policy PDFs and drafts formal, citation-verified appeal letters.

## Architecture (3-Agent Pipeline)

1. **Extractor Agent (`src/agents/extractor.py`)**: Parses uploaded itemized medical bills (JSON or PDF) into PII-redacted `ExtractedMedicalBill` Pydantic v2 models (`line_items`, CPT/HCPCS codes, ICD-10 codes, billed/allowed/paid amounts, denial reasons).
2. **Policy Auditor Agent (`src/agents/policy_auditor.py`)**: Cross-checks extracted bill items against standard billing integrity rules (`src/rag/billing_rules.py`) and policy clauses retrieved via PostgreSQL + `pgvector` cosine RAG (`src/rag/pgvector_store.py`). Every finding must pass verbatim citation verification (`page_number` + exact `quoted_clause`).
3. **Appeal Drafter Agent (`src/agents/appeal_drafter.py`)**: Generates a formal, ready-to-send `AppealLetter` referencing only verified policy citations and computed disputed amounts.
4. **Stateful Pipeline Orchestrator (`src/agents/pipeline.py`)**: Connects the 3 agents using Google ADK `SequentialAgent`, `Runner`, and `InMemorySessionService`.

## Project Layout

```text
src/
  config.py              # Pydantic Settings
  privacy.py             # Strict PII scrubbing & logging filter
  schemas/               # Pydantic v2 models (bill.py, audit.py, appeal.py)
  rag/                   # Page-aware PDF parser, embeddings, pgvector store, billing rules
  agents/                # Extractor, Policy Auditor, Appeal Drafter, ADK SequentialAgent pipeline
  api/                   # FastAPI app & HTTP routes
tests/
  sample_data/           # Synthetic policy PDF, bill PDF, bill JSON & generator script
  test_privacy.py
  test_rag_and_citations.py
  test_agents_pipeline.py
  test_api.py
```

## Quickstart

### 1. Start PostgreSQL + `pgvector`
```bash
docker compose up -d
cp .env.example .env
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the FastAPI Server
```bash
uvicorn src.api.main:app --reload
```

### 4. MVP Endpoints
- `GET /health` — Health and vector store backend status.
- `POST /api/v1/policies/upload` — Upload an insurance policy PDF to chunk, embed, and index in `pgvector`.
- `POST /api/v1/audit-and-appeal` — Upload 1 bill (`bill_file` JSON/PDF) + 1 policy (`policy_file` PDF or indexed `policy_id`) to run the 3-agent pipeline and receive the `AuditReport` + `AppealLetter`.
- `GET /api/v1/sessions/{session_id}` — Retrieve a stored stateful pipeline run.

### 5. Run Tests
```bash
pytest -v
```
