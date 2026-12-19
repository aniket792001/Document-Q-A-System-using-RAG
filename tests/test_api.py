"""FastAPI integration tests for MVP endpoints."""

from __future__ import annotations


def test_health_endpoint(api_client) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["app_name"] == "medical-bill-appeal-engine"


def test_mvp_upload_policy_and_run_audit_and_appeal(
    api_client,
    sample_policy_bytes: bytes,
    sample_bill_json_bytes: bytes,
    sample_bill_pdf_bytes: bytes,
) -> None:
    # 1. Upload policy PDF separately
    up_resp = api_client.post(
        "/api/v1/policies/upload",
        data={"policy_id": "POL-API-001"},
        files={"policy_file": ("sample_policy.pdf", sample_policy_bytes, "application/pdf")},
    )
    assert up_resp.status_code == 201
    up_data = up_resp.json()
    assert up_data["policy_id"] == "POL-API-001"
    assert up_data["page_count"] == 5
    assert up_data["chunk_count"] >= 5

    # 2. Run 3-agent pipeline with JSON bill + indexed policy_id
    run_resp = api_client.post(
        "/api/v1/audit-and-appeal",
        data={"policy_id": "POL-API-001", "session_id": "sess-api-json"},
        files={"bill_file": ("sample_bill.json", sample_bill_json_bytes, "application/json")},
    )
    assert run_resp.status_code == 200
    result = run_resp.json()
    assert result["session_id"] == "sess-api-json"
    assert result["citations_verified"] is True
    assert len(result["audit_report"]["findings"]) == 4
    assert result["audit_report"]["total_disputed_amount"] > 0
    assert "Formal First-Level Claim Appeal" in result["appeal_letter"]["subject_line"]

    # 3. Retrieve session via GET /api/v1/sessions/{session_id}
    sess_resp = api_client.get("/api/v1/sessions/sess-api-json")
    assert sess_resp.status_code == 200
    assert sess_resp.json()["session_id"] == "sess-api-json"

    # 4. One-shot MVP upload: 1 PDF bill + 1 PDF policy in a single request
    oneshot_resp = api_client.post(
        "/api/v1/audit-and-appeal",
        files={
            "bill_file": ("sample_bill.pdf", sample_bill_pdf_bytes, "application/pdf"),
            "policy_file": ("sample_policy.pdf", sample_policy_bytes, "application/pdf"),
        },
    )
    assert oneshot_resp.status_code == 200
    oneshot = oneshot_resp.json()
    assert oneshot["citations_verified"] is True
    assert oneshot["extracted_bill"]["source_format"] == "pdf"
    assert len(oneshot["audit_report"]["findings"]) == 4
    assert "Alex Morgan" not in oneshot_resp.text
    assert "MRN-8841209" not in oneshot_resp.text
