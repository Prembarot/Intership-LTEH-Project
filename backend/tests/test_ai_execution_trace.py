"""Regression tests for the temporary AI Execution Trace & Prompt Monitoring system."""

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from debug import ai_execution_trace  # noqa: E402
from schemas.jd_schema import JDGenerateRequest, JobDescription  # noqa: E402
from schemas.resume_schema import (  # noqa: E402
    ExtractedResume,
    ExtractionQualityInfo,
    PDFInspectionResult,
)
from services.jd_generation import jd_generator, skill_recommender  # noqa: E402
from services.resume_processing import (  # noqa: E402
    candidate_scoring_service,
    evaluation_report_service,
    jd_matching_service,
    resume_extraction_service,
    upload_service,
)
from services.resume_processing.queue_service import resume_queue_service  # noqa: E402

client = TestClient(main.app)


def _sample_jd_dict() -> dict:
    return {
        "job_title": "Python Backend Developer",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "relevant_experience": "3-5 years",
        "total_experience": "5-7 years",
        "job_overview": "Build backend services in Python, FastAPI, SQL, and REST API.",
        "job_summary": "Develop Python APIs.",
        "responsibilities": [
            "Design REST API endpoints with Python and FastAPI.",
            "Optimize SQL database queries.",
        ],
        "core_skills": [
            "Python: Backend engineering.",
            "FastAPI: API development.",
            "SQL: Relational databases.",
        ],
        "technical_skills": ["Python", "FastAPI", "SQL"],
        "mandatory_skills": ["Python", "FastAPI"],
        "preferred_skills": ["SQL"],
        "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-7 years",
        "experience_details": "3-5 years backend development.",
        "qualifications": ["Bachelor's degree in Computer Science or related field."],
    }


def _sample_resume_dict() -> dict:
    return {
        "candidate_name": "Ananya Sharma",
        "email": "ananya.sharma@example.com",
        "phone": "+91 98765 43210",
        "location": "Vadodara",
        "total_experience": 5.0,
        "relevant_experience_years": 4.0,
        "explicitly_stated_experience": "5 years",
        "technical_skills": ["Python", "FastAPI", "SQL", "PostgreSQL"],
        "technical_skills_breakdown": {
            "programming_languages": ["Python"],
            "frameworks": ["FastAPI"],
            "libraries": [],
            "tools": ["SQL", "PostgreSQL"],
            "technologies": [],
        },
        "skill_evidence": [
            {
                "original_skill_name": "Python",
                "evidence_type": "Work Experience",
                "section": "Work Experience",
                "evidence": "Built production APIs in Python and FastAPI.",
                "validated_in_text": True,
            }
        ],
        "work_experience": [
            {
                "job_title": "Software Engineer",
                "company_name": "TechCorp",
                "duration": "2021-2026",
                "duration_years": 5.0,
                "responsibilities": [
                    "Design REST API endpoints with Python and FastAPI.",
                    "Optimize SQL queries.",
                ],
                "technologies_used": ["Python", "FastAPI", "SQL"],
            }
        ],
        "education": [
            {
                "degree": "B.Tech",
                "specialization": "Computer Science",
                "institution": "NIT Surat",
                "year": "2020",
            }
        ],
        "projects": [],
        "certifications": [],
        "internships": [],
        "achievements": [],
        "extraction_mode": "text_pdf",
    }


def _make_blank_pdf_bytes() -> bytes:
    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=595, height=842)
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _reset_trace_state(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AI_EXECUTION_TRACE_ENABLED", "false")
    ai_execution_trace.set_trace_enabled(None)
    ai_execution_trace.clear_traces()
    jd_generator.reset_gemini_guardrails()
    jd_matching_service.reset_semantic_embedding_cache()
    resume_extraction_service.reset_resume_extraction_cache()
    yield
    ai_execution_trace.set_trace_enabled(None)
    ai_execution_trace.clear_traces()


def test_disabled_mode_produces_zero_traces_and_zero_files() -> None:
    """When disabled (default), no traces or JSONL files are created anywhere."""
    assert ai_execution_trace.is_trace_enabled() is False

    approved_jd = JobDescription.model_validate(_sample_jd_dict())
    extracted = ExtractedResume.model_validate(_sample_resume_dict())

    with patch.object(
        jd_generator,
        "call_gemini_structured",
        return_value=_sample_jd_dict(),
    ):
        jd_obj = jd_generator.generate_job_description(
            JDGenerateRequest(
                job_title="Python Backend Developer",
                skills=["Python", "FastAPI", "SQL"],
                relevant_experience={"min_years": 3, "max_years": 5},
                total_experience={"min_years": 5, "max_years": 7},
                job_type="Full-Time",
            )
        )
    assert jd_obj.job_title == "Python Backend Developer"

    analysis = jd_matching_service.match_resume_to_jd(approved_jd, extracted)
    assert analysis.component_scores.final_match_score > 0.0

    resp = client.get("/debug/ai-traces")
    assert resp.status_code == 200
    assert resp.json()["enabled"] is False
    assert resp.json()["traces"] == []
    assert ai_execution_trace.get_traces() == []
    trace_dir = BACKEND_DIR / "debug" / "traces"
    jsonl_files = list(trace_dir.glob("ai_trace_*.jsonl")) if trace_dir.exists() else []
    assert jsonl_files == []


def test_end_to_end_ai_trace_capture_tokens_redaction_and_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enabled tracing records full Input -> AI -> Output flows, tokens, cache hits, and redactions."""
    monkeypatch.setenv("AI_EXECUTION_TRACE_ENABLED", "true")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSySecretDemoKey1234567890ABCDEF")
    monkeypatch.setenv(
        "AI_TRACE_PRICING_JSON",
        json.dumps({"gemini-3.5-flash-lite": {"input_per_1m": 0.10, "output_per_1m": 0.40}}),
    )
    assert ai_execution_trace.set_trace_enabled(True) is True

    # 1) Skill Recommendation + JD Generation through execute_gemini_call with mocked client
    fake_rec_response = SimpleNamespace(
        text=json.dumps({"recommended_skills": ["Python", "FastAPI", "SQL", "REST API"]}),
        response_id="resp_rec_01",
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=35,
            total_token_count=155,
        ),
    )
    fake_jd_response = SimpleNamespace(
        text=json.dumps(_sample_jd_dict()),
        response_id="resp_jd_01",
        usage_metadata=SimpleNamespace(
            prompt_token_count=410,
            candidates_token_count=260,
            total_token_count=670,
        ),
    )

    class _FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **_kwargs):
            self.calls += 1
            return fake_rec_response if self.calls == 1 else fake_jd_response

    fake_client = SimpleNamespace(models=_FakeModels())
    with patch.object(jd_generator, "create_gemini_client", return_value=fake_client):
        rec_res = client.post("/recommend-skills", json={"job_title": "Python Backend Developer"})
        assert rec_res.status_code == 200

        gen_res = client.post(
            "/generate-jd",
            json={
                "job_title": "Python Backend Developer",
                "skills": ["Python", "FastAPI", "SQL"],
                "relevant_experience": {"min_years": 3, "max_years": 5},
                "total_experience": {"min_years": 5, "max_years": 7},
                "job_type": "Full-Time",
            },
        )
        assert gen_res.status_code == 200

    # 2) Approve JD (Python-only stage)
    approve_payload = {
        **_sample_jd_dict(),
        "approved_by": "hr_lead@company.com",
    }
    app_res = client.post("/approve-jd", json=approve_payload)
    assert app_res.status_code == 200

    # 3) Resume Extraction (Live call + Cache hit) with PII & secret string scrubbing check
    pdf_file = tmp_path / "candidate_cv.pdf"
    pdf_file.write_bytes(_make_blank_pdf_bytes())
    fake_inspection = PDFInspectionResult(
        pdf_type="text_based",
        document_format="pdf",
        page_count=1,
        char_count=650,
        extracted_text=(
            "Ananya Sharma | ananya.sharma@example.com | +91 98765 43210\n"
            "Token leak test AIzaSyLeakAttemptAbCdEfGhIjKlMnOpQrSt\n"
            "Skills: Python, FastAPI, SQL\nExperience: 5 years building REST APIs."
        ),
        extraction_status="good",
    )
    fake_ext_response = SimpleNamespace(
        text=json.dumps(_sample_resume_dict()),
        response_id="resp_ext_01",
        usage_metadata=SimpleNamespace(
            prompt_token_count=310,
            candidates_token_count=190,
            total_token_count=500,
        ),
    )
    fake_ext_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **_kwargs: fake_ext_response)
    )
    with (
        patch.object(resume_extraction_service, "inspect_document", return_value=fake_inspection),
        patch.object(jd_generator, "create_gemini_client", return_value=fake_ext_client),
    ):
        _, ext_first = resume_extraction_service.extract_resume_information(pdf_file)
        _, ext_cached = resume_extraction_service.extract_resume_information(pdf_file)

    assert ext_first.email == "ananya.sharma@example.com"
    assert ext_cached.technical_skills == ext_first.technical_skills

    # 4) JD Parsing (Python), Skill Matching + Conditional Semantic Skip + Scoring (Python),
    #    Deterministic Evaluation Report (SKIPPED), and Batch Ranking (Python)
    parsed_jd_resp = upload_service.parse_and_normalize_jd(_sample_jd_dict(), source_type="sample_jd")
    analysis_traced = jd_matching_service.match_resume_to_jd(parsed_jd_resp.jd, ext_first)
    report = evaluation_report_service.generate_evaluation_report(
        candidate_id="cand_1",
        job_id="job_1",
        filename="candidate_cv.pdf",
        approved_jd=parsed_jd_resp.jd,
        extracted_resume=ext_first,
        matching_analysis=analysis_traced,
        include_ai_narrative=False,
    )
    assert report.ai_narrative_generated is False

    # Confirm matching scores are IDENTICAL when tracing is turned off!
    ai_execution_trace.set_trace_enabled(False)
    analysis_untraced = jd_matching_service.match_resume_to_jd(parsed_jd_resp.jd, ext_first)
    assert analysis_traced.component_scores.final_match_score == analysis_untraced.component_scores.final_match_score
    ai_execution_trace.set_trace_enabled(True)

    # Verify HTTP trace endpoints and flow rendering
    traces_res = client.get("/debug/ai-traces?limit=100")
    assert traces_res.status_code == 200
    body = traces_res.json()
    assert body["enabled"] is True
    stages = [t["stage"] for t in body["traces"]]
    assert "Module 1: Skill Recommendation" in stages
    assert "Module 1: JD Generation" in stages
    assert "Module 1: JD Approval" in stages
    assert "Module 2: Resume Extraction" in stages
    assert "Module 2: JD Parsing & Normalization" in stages
    assert "Module 2: JD-Resume Skill Matching" in stages
    assert "Module 2: Semantic Similarity" in stages
    assert "Module 2: Candidate Scoring" in stages
    assert "Module 2: Evaluation Report" in stages

    # Verify cache & skipped distinctions
    sources_by_stage = [(t["stage"], t["ai_api_used"], t["result_source"]) for t in body["traces"]]
    assert ("Module 2: Resume Extraction", "YES", "LIVE_API") in sources_by_stage
    assert ("Module 2: Resume Extraction", "NO", "CACHE") in sources_by_stage
    assert ("Module 2: Semantic Similarity", "NO", "SKIPPED") in sources_by_stage
    assert ("Module 2: Evaluation Report", "NO", "SKIPPED") in sources_by_stage
    assert ("Module 2: Candidate Scoring", "NO", "PYTHON_LOCAL") in sources_by_stage

    # Verify security/PII redaction in persisted trace JSONL & token endpoint
    trace_files = list((BACKEND_DIR / "debug" / "traces").glob("ai_trace_*.jsonl"))
    assert len(trace_files) >= 1
    persisted_raw = trace_files[0].read_text(encoding="utf-8")
    assert "AIzaSySecretDemoKey1234567890ABCDEF" not in persisted_raw
    assert "AIzaSyLeakAttemptAbCdEfGhIjKlMnOpQrSt" not in persisted_raw
    assert "ananya.sharma@example.com" not in persisted_raw
    assert "[REDACTED_API_KEY]" in persisted_raw

    tok_res = client.get("/debug/ai-traces/tokens")
    assert tok_res.status_code == 200
    tok_json = tok_res.json()["traced_summary"]
    assert tok_json["prompt_tokens"] == 120 + 410 + 310
    assert tok_json["output_tokens"] == 35 + 260 + 190
    assert tok_json["total_tokens"] == 155 + 670 + 500
    assert tok_json["cached_traces"] >= 1
    assert tok_json["python_or_skipped_traces"] >= 4

    text_res = client.get("/debug/ai-traces?format_view=text")
    assert text_res.status_code == 200
    flows_text = "\n".join(text_res.json()["flows"])
    assert "STAGE: Module 1: JD Generation" in flows_text
    assert "AI PROMPT:" in flows_text
    assert "NEXT STAGE:" in flows_text

    # Verify clear_traces cleans trace logs WITHOUT removing session queue batches
    batch = resume_queue_service.register_batch(
        batch_id="batch_trace_test_01",
        approved_jd=parsed_jd_resp.jd,
        jobs=[],
    )
    ranked, _, _ = candidate_scoring_service.rank_batch_candidates(batch, {})
    assert ranked == []
    assert any(t["stage"] == "Module 2: Candidate Ranking" for t in ai_execution_trace.get_traces(limit=50))

    del_res = client.delete("/debug/ai-traces")
    assert del_res.status_code == 200
    assert ai_execution_trace.get_traces() == []
    assert resume_queue_service.get_batch(batch.batch_id) is not None
    resume_queue_service.reset()


def test_application_continues_cleanly_if_debug_module_is_deleted() -> None:
    """Simulating deletion of backend/debug/ breaks zero endpoints, scoring, or imports."""
    approved_jd = JobDescription.model_validate(_sample_jd_dict())
    extracted = ExtractedResume.model_validate(_sample_resume_dict())
    baseline_score = jd_matching_service.match_resume_to_jd(approved_jd, extracted).component_scores.final_match_score

    with patch.dict(
        sys.modules,
        {"debug": None, "debug.ai_execution_trace": None},
    ):
        with patch.object(jd_generator, "call_gemini_structured", return_value=_sample_jd_dict()):
            gen = jd_generator.generate_job_description(
                JDGenerateRequest(
                    job_title="Python Backend Developer",
                    skills=["Python", "FastAPI", "SQL"],
                    relevant_experience={"min_years": 3, "max_years": 5},
                    total_experience={"min_years": 5, "max_years": 7},
                    job_type="Full-Time",
                )
            )
            assert gen.job_title == "Python Backend Developer"

        after_delete_score = jd_matching_service.match_resume_to_jd(
            approved_jd, extracted
        ).component_scores.final_match_score
        assert after_delete_score == baseline_score


def _make_unique_pdf_bytes(seed: int) -> bytes:
    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=595 + seed, height=842)
    writer.add_metadata({"/Title": f"Resume {seed}"})
    writer.write(buf)
    return buf.getvalue()


def _make_unique_docx_bytes(seed: int) -> bytes:
    import docx

    buf = io.BytesIO()
    doc = docx.Document()
    doc.add_paragraph(f"Candidate {seed}")
    doc.add_paragraph("Skills: Python, FastAPI, SQL, Machine Learning")
    doc.save(buf)
    return buf.getvalue()


def test_20_resume_mixed_pdf_docx_batch_queue_retries_and_shortlisting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """20 mixed PDF + DOCX resumes trace per-candidate queue, retries, errors, scoring, and shortlisting."""
    import time

    ai_execution_trace.set_trace_enabled(True)
    monkeypatch.setenv("RESUME_QUEUE_CONCURRENCY", "4")
    monkeypatch.setenv("RESUME_QUEUE_MAX_RETRIES", "1")
    resume_queue_service.reset()

    approved_jd_payload = {
        **_sample_jd_dict(),
        "status": "approved",
    }

    files_multipart = []
    for i in range(1, 13):
        files_multipart.append(
            ("files", (f"cand_{i:02d}.pdf", _make_unique_pdf_bytes(i), "application/pdf"))
        )
    for i in range(13, 21):
        files_multipart.append(
            (
                "files",
                (
                    f"cand_{i:02d}.docx",
                    _make_unique_docx_bytes(i),
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                ),
            )
        )

    attempt_tracker: dict[str, int] = {}

    def _fake_inspect(doc_path):
        name = Path(doc_path).name
        if "cand_20" in name:
            from services.resume_processing.queue_service import NonRetryableResumeError

            raise NonRetryableResumeError("Corrupted DOCX archive structure.")
        attempt_tracker[name] = attempt_tracker.get(name, 0) + 1
        if "cand_05" in name and attempt_tracker[name] == 1:
            raise jd_generator.JDGeneratorError(
                "Transient upstream timeout", status_code=504, is_retryable=True
            )
        fmt = "docx" if name.endswith(".docx") else "pdf"
        return PDFInspectionResult(
            pdf_type="text_based",
            document_format=fmt,
            page_count=1,
            char_count=420,
            extracted_text=f"{name} cand@example.com Python FastAPI SQL 5 years experience AIzaSySecretKeyLeak1234567890",
            extraction_status="good",
        )

    fake_ext_resp = SimpleNamespace(
        text=json.dumps(_sample_resume_dict()),
        response_id="resp_batch_ext",
        usage_metadata=SimpleNamespace(
            prompt_token_count=200,
            candidates_token_count=100,
            total_token_count=300,
        ),
    )
    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **_kwargs: fake_ext_resp)
    )

    with (
        patch.object(resume_extraction_service, "inspect_document", side_effect=_fake_inspect),
        patch.object(jd_generator, "create_gemini_client", return_value=fake_client),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.82, "mock_embed")),
        TestClient(main.app) as tc,
    ):
        up_res = tc.post(
            "/api/v1/resumes/upload",
            data={
                "approved_jd_json": json.dumps(approved_jd_payload),
                "scoring_weights_json": json.dumps(
                    {
                        "categories": [
                            {"category_name": "Technical Skills", "weight": 40.0},
                            {"category_name": "Experience", "weight": 20.0},
                            {"category_name": "Education", "weight": 10.0},
                            {"category_name": "Semantic Alignment", "weight": 15.0},
                            {"category_name": "Projects & Responsibilities", "weight": 15.0},
                        ]
                    }
                ),
            },
            files=files_multipart,
        )
        assert up_res.status_code == 202
        batch_id = up_res.json()["batch_id"]
        assert up_res.json()["total_uploaded"] == 20

        status_body = {}
        for _ in range(120):
            status_body = tc.get(f"/api/v1/resumes/batches/{batch_id}/status").json()
            if status_body.get("is_complete"):
                break
            time.sleep(0.05)

        assert status_body["is_complete"] is True
        assert status_body["completed"] == 19
        assert status_body["extraction_failed"] == 1

        # Record HR shortlist decision on top ranked candidate
        cand_res = tc.get(f"/api/v1/resumes/batches/{batch_id}/candidates").json()
        top_cand_id = cand_res["ranked_candidates"][0]["candidate_id"]
        dec_res = tc.post(
            f"/api/v1/resumes/candidates/{top_cand_id}/decision",
            params={"batch_id": batch_id},
            json={"decision": "Shortlist", "override_reason": "Strong backend match"},
        )
        assert dec_res.status_code == 200

        # Verify traces contain Module 2, 3, 4, 5 events with batch/job/candidate IDs & operations table
        all_traces = tc.get(f"/debug/ai-traces?batch_id={batch_id}&limit=500").json()["traces"]
        stages_seen = {t["stage"] for t in all_traces}
        assert "Module 2: Batch Resume Upload & Validation" in stages_seen
        assert "Module 2: Resume Extraction" in stages_seen
        assert "Module 2: JD-Resume Skill Matching" in stages_seen
        assert "Module 2: Candidate Scoring" in stages_seen
        assert "Module 2: Evaluation Report" in stages_seen
        assert "Module 2: Candidate Ranking" in stages_seen
        assert "Module 4: HR Shortlisting Decision" in stages_seen
        assert "Module 5: Queue & Background Worker" in stages_seen

        queue_events = [t for t in all_traces if t["stage"] == "Module 5: Queue & Background Worker"]
        assert len(queue_events) == 20
        retried = [q for q in queue_events if "cand_05" in q.get("filename", "")]
        failed_q = [q for q in queue_events if "cand_20" in q.get("filename", "")]
        assert retried and (retried[0]["final_result"]["retry_count"] == 1)
        assert failed_q and failed_q[0]["final_result"]["queue_status"] == "extraction_failed"

        tok_body = tc.get(f"/debug/ai-traces/tokens?batch_id={batch_id}").json()
        assert len(tok_body["operations_table"]) >= 5
    resume_queue_service.reset()


def test_streamlit_developer_monitor_ui_toggle_and_deletion_safety() -> None:
    """Developer Monitor renders cleanly when toggled ON and stays absent when backend/debug/ is removed."""
    from streamlit.testing.v1 import AppTest
    from debug import streamlit_monitor

    root_dir = BACKEND_DIR.parent
    sample_trace_entry = {
        "trace_id": "tr_ui_001",
        "flow_id": "job_ui_01",
        "batch_id": "batch_ui_01",
        "job_id": "job_ui_01",
        "candidate_id": "cand_ui_01",
        "filename": "sample_cv.pdf",
        "timestamp": "2026-12-16T04:00:00+00:00",
        "stage": "Module 2: Resume Extraction",
        "operation_name": "extract_resume_information",
        "ai_api_used": "YES",
        "result_source": "LIVE_API",
        "pii_redacted": True,
        "input_info": {"filename": "sample_cv.pdf"},
        "prompt_info": {"rendered_prompt": "Extract candidate skills for Python Developer"},
        "execution_info": {
            "provider": "Google Gemini API",
            "model_name": "gemini-3.5-flash-lite",
            "duration_ms": 142.5,
            "retry_attempts": 0,
            "token_usage": {
                "tokens_reported": True,
                "prompt_tokens": 250,
                "output_tokens": 110,
                "total_tokens": 360,
            },
        },
        "output_info": {"raw_response": "{\"technical_skills\": [\"Python\"]}"},
        "post_processing": [{"step": "Pydantic validation", "is_empty": False}],
        "python_processing": {
            "source_file": "backend/services/resume_processing/resume_extraction_service.py",
            "function_name": "extract_resume_information",
        },
        "final_result": {"technical_skills": ["Python"], "next_stage": "Module 3: Matching"},
    }
    sample_tokens_body = {
        "enabled": True,
        "pii_redacted": True,
        "traced_summary": {
            "tokens_reported": True,
            "prompt_tokens": 250,
            "output_tokens": 110,
            "total_tokens": 360,
            "live_api_traces": 1,
            "cached_traces": 0,
            "python_or_skipped_traces": 0,
        },
        "operations_table": [
            {
                "stage": "Module 2: Resume Extraction",
                "operation": "extract_resume_information",
                "execution_type": "Gemini API",
                "gemini_api_used": "Yes",
                "executions": 1,
                "live_api_calls": 1,
                "cache_hits": 0,
                "python_or_skipped": 0,
                "retries": 0,
                "tokens_reported": True,
                "prompt_tokens": 250,
                "output_tokens": 110,
                "total_tokens": 360,
                "avg_duration_ms": 142.5,
            }
        ],
    }

    def _fake_trace_api(method: str, _url: str, path: str, **_kwargs):
        if "/tokens" in path:
            return True, sample_tokens_body
        if "/toggle" in path:
            return True, {"enabled": True, "pii_redacted": True}
        return True, {"enabled": True, "pii_redacted": True, "traces": [sample_trace_entry]}

    app_path = root_dir / "streamlit_app.py"
    with patch.object(streamlit_monitor, "_trace_api", side_effect=_fake_trace_api):
        at = AppTest.from_file(str(app_path), default_timeout=15)
        at.run()
        assert not at.exception
        # Toggle Developer Mode ON via UI widget
        toggle = next(t for t in at.toggle if "Developer Mode" in t.label)
        toggle.set_value(True).run()
        assert not at.exception
        subheadings = "\n".join(getattr(m, "value", "") for m in at.markdown)
        assert "AI Execution Monitor" in subheadings

    # Simulate deleting backend/debug/streamlit_monitor.py completely
    with patch.dict(sys.modules, {"debug.streamlit_monitor": None}):
        at_clean = AppTest.from_file(str(app_path), default_timeout=15)
        at_clean.run()
        assert not at_clean.exception
