"""Comprehensive Module 2 pytest suite covering phases 1-9 with 20+ sample PDFs."""

import asyncio
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pypdf import PdfWriter

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from schemas.jd_schema import JobDescription  # noqa: E402
from schemas.matching_schema import ScoringWeights  # noqa: E402
from schemas.resume_schema import ExtractedResume  # noqa: E402
from services.resume_processing import (  # noqa: E402
    candidate_scoring_service,
    evaluation_report_service,
    jd_matching_service,
    resume_extraction_service,
    upload_service,
)
from services.resume_processing.queue_service import (  # noqa: E402
    NonRetryableResumeError,
    resume_queue_service,
)

SAMPLE_APPROVED_JD = {
    "job_title": "Python Backend Developer",
    "seniority_level": "Mid-Level",
    "job_type": "Full-Time",
    "relevant_experience": "3-5 years",
    "total_experience": "5-7 years",
    "job_overview": "Build backend services using Python, FastAPI, SQL, and REST API.",
    "job_summary": "Develop Python backend APIs with FastAPI and SQL.",
    "responsibilities": [
        "Design and maintain REST API endpoints using Python and FastAPI.",
        "Optimize PostgreSQL and SQL queries for backend performance.",
        "Write automated unit tests and perform code reviews.",
    ],
    "core_skills": [
        "Python: Backend engineering.",
        "FastAPI: Async API development.",
        "SQL: Database design and queries.",
        "REST API: API design.",
    ],
    "technical_skills": ["Python", "FastAPI", "SQL", "REST API"],
    "mandatory_skills": ["Python", "FastAPI", "SQL", "REST API"],
    "preferred_skills": ["Docker"],
    "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-7 years",
    "experience_details": "Requires 3-5 years Python API experience.",
    "qualifications": [
        "Bachelor's degree in Computer Science, Software Engineering, or a related discipline."
    ],
}


def make_text_pdf_bytes(text_lines: list[str]) -> bytes:
    """Create a valid minimal single-page selectable-text PDF 1.4 in memory."""
    escaped_ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(text_lines):
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        if idx == 0:
            escaped_ops.append(f"({safe}) Tj")
        else:
            escaped_ops.append(f"T* ({safe}) Tj")
    escaped_ops.append("ET")
    stream_bytes = "\n".join(escaped_ops).encode("latin-1", errors="replace")

    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        ),
    ]

    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(buf.tell())
        buf.write(obj)

    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buf.getvalue()


def make_scanned_image_pdf_bytes(label: str = "Scanned Resume Image") -> bytes:
    """Create a real image-only PDF with zero selectable text."""
    img = Image.new("RGB", (600, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), label, fill=(0, 0, 0))
    out = io.BytesIO()
    img.save(out, format="PDF")
    return out.getvalue()


def make_encrypted_pdf_bytes(text_lines: list[str]) -> bytes:
    """Create a password-protected PDF."""
    writer = PdfWriter()
    writer.append(io.BytesIO(make_text_pdf_bytes(text_lines)))
    writer.encrypt("secret123")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def make_zero_page_pdf_bytes() -> bytes:
    """Create a syntactically valid 0-page empty PDF."""
    writer = PdfWriter()
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def _mock_extract_from_pdf(pdf_path: str | Path):
    """Test helper invoking real inspect_pdf & returning deterministic ExtractedResume."""
    inspection = resume_extraction_service.inspect_pdf(pdf_path)
    text = inspection.extracted_text
    name_match = None
    for line in text.splitlines():
        if line.startswith("Candidate:"):
            name_match = line.split(":", 1)[1].strip()
            break
    cand_name = name_match or f"Scanned Candidate ({Path(pdf_path).stem})"

    # Tailor profile deterministically based on text markers for ranking/override assertions.
    if "HIGH_MATCH" in text:
        skills = ["Python", "FastAPI", "SQL", "REST API", "Docker", "PostgreSQL"]
        exp_yrs = 5.0
        rel_yrs = 4.5
        edu = [{"degree": "B.Tech", "specialization": "Computer Science", "institution": "IIT", "graduation_year": "2019"}]
        resps = ["Designed and built Python FastAPI REST API endpoints and optimized SQL queries.", "Wrote automated unit tests."]
        proj_tech = ["Python", "FastAPI", "PostgreSQL"]
    elif "MEDIUM_MATCH" in text:
        skills = ["Python", "SQL", "Flask"]
        exp_yrs = 3.0
        rel_yrs = 2.0
        edu = [{"degree": "B.Tech", "specialization": "Information Technology", "institution": "NIT", "graduation_year": "2021"}]
        resps = ["Built SQL reporting scripts and backend endpoints."]
        proj_tech = ["Python", "SQL"]
    elif "LOW_MATCH" in text:
        skills = ["Excel", "Manual Testing"]
        exp_yrs = 1.0
        rel_yrs = 0.5
        edu = [{"degree": "B.Com", "specialization": "Commerce", "institution": "State Univ", "graduation_year": "2023"}]
        resps = ["Prepared spreadsheets."]
        proj_tech = ["Excel"]
    else:
        skills = ["Python", "FastAPI", "SQL"]
        exp_yrs = 4.0
        rel_yrs = 3.5
        edu = [{"degree": "B.E.", "specialization": "Computer Science", "institution": "GTU", "graduation_year": "2020"}]
        resps = ["Built FastAPI REST API services and SQL queries."]
        proj_tech = ["Python", "FastAPI", "SQL"]

    extracted = ExtractedResume(
        candidate_name=cand_name,
        email=f"{cand_name.lower().replace(' ', '.')}@example.test",
        phone="9000000001",
        location="Vadodara",
        education=edu,
        technical_skills=skills,
        soft_skills=["Communication", "Problem Solving"],
        work_experience=[
            {
                "company_name": "Test Corp",
                "job_title": "Software Engineer",
                "employment_duration": f"{exp_yrs} years",
                "duration_years": exp_yrs,
                "responsibilities": resps,
            }
        ],
        projects=[
            {
                "project_name": "Backend API Platform",
                "description": "Service implementation project",
                "technologies_used": proj_tech,
                "candidate_contribution": "API development",
            }
        ],
        relevant_experience_years=rel_yrs,
        total_experience=exp_yrs,
        explicitly_stated_experience=f"{exp_yrs} years total experience",
        extraction_mode="text_pdf" if inspection.pdf_type == "text_based" else "scanned_pdf_gemini",
    )
    return inspection, extracted


def _mock_gemini_narrative(*args, **kwargs):
    return {
        "technical_skills_analysis": "Candidate technical skills compared against approved JD requirements.",
        "experience_analysis": "Work history aligned with Python backend expectations.",
        "education_analysis": "Degree credentials reviewed against JD qualifications.",
        "relevant_projects": ["Backend API Platform"],
        "strengths": ["Strong foundational skills found in resume evidence."],
        "potential_gaps": ["Missing skills noted where absent from resume."],
        "relevant_resume_evidence": ["Worked on API development and SQL queries at Test Corp."],
        "evidence_breakdown": {
            "facts_in_resume": ["Listed skills and employment durations verified from text."],
            "ai_interpretations": ["Skills indicate backend API implementation capability."],
            "missing_or_unverified": ["Production deployment scale not explicitly stated."],
        },
        "gemini_evaluation_summary": "Evidence-based summary completed for HR review.",
    }


@pytest.fixture(autouse=True)
def clean_queue_state():
    resume_queue_service.reset()
    yield
    resume_queue_service.reset()


def test_upload_validation_rules_and_limits() -> None:
    jd_str = json.dumps(SAMPLE_APPROVED_JD)
    with TestClient(main.app) as client:
        # 1. Invalid extension (.txt) alone -> 422
        r_ext = client.post(
            "/api/v1/resumes/upload",
            data={"approved_jd_json": jd_str},
            files=[("files", ("resume.txt", b"hello", "text/plain"))],
        )
        assert r_ext.status_code == 422

        # 2. Fake .pdf header alone -> 422
        r_hdr = client.post(
            "/api/v1/resumes/upload",
            data={"approved_jd_json": jd_str},
            files=[("files", ("fake.pdf", b"not a pdf", "application/pdf"))],
        )
        assert r_hdr.status_code == 422

        # 3. Unapproved / draft JD rejected before screening
        r_unapproved = client.post(
            "/api/v1/resumes/upload",
            data={"approved_jd_json": json.dumps({"status": "draft", "data": SAMPLE_APPROVED_JD})},
            files=[("files", ("a.pdf", make_text_pdf_bytes(["Candidate: A", "Python SQL " * 10]), "application/pdf"))],
        )
        assert r_unapproved.status_code == 422
        assert "approved" in r_unapproved.json()["error"].lower()

        # 4. More than 20 PDFs (> 20 limit)
        too_many = [
            ("files", (f"cand_{i}.pdf", make_text_pdf_bytes([f"Candidate: User {i}", "Python SQL " * 10]), "application/pdf"))
            for i in range(21)
        ]
        r_21 = client.post(
            "/api/v1/resumes/upload",
            data={"approved_jd_json": jd_str},
            files=too_many,
        )
        assert r_21.status_code == 422
        assert "20" in r_21.json()["error"]

        # 5. Mixed valid + duplicate + unsupported + empty + fake header batch:
        # Invalid/duplicate files get individual errors, NEVER blocking valid resume a.pdf!
        pdf_bytes = make_text_pdf_bytes(["Candidate: Valid Mixed", "HIGH_MATCH", "Python FastAPI SQL " * 10])
        with (
            patch("services.resume_processing.resume_processing_service.extract_resume_information", side_effect=_mock_extract_from_pdf),
            patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.8, "mock")),
            patch.object(evaluation_report_service, "call_gemini_structured", side_effect=_mock_gemini_narrative),
        ):
            r_mixed = client.post(
                "/api/v1/resumes/upload",
                data={"approved_jd_json": jd_str},
                files=[
                    ("files", ("a.pdf", pdf_bytes, "application/pdf")),
                    ("files", ("b.pdf", pdf_bytes, "application/pdf")),
                    ("files", ("notes.txt", b"plain text", "text/plain")),
                    ("files", ("empty.pdf", b"", "application/pdf")),
                    ("files", ("fake.pdf", b"not-a-pdf", "application/pdf")),
                ],
            )
            assert r_mixed.status_code == 202, r_mixed.text
            body = r_mixed.json()
            assert body["total_uploaded"] == 1
            assert body["rejected_count"] == 4
            codes = {item["filename"]: item["error_code"] for item in body["rejected_files"]}
            assert codes == {
                "b.pdf": "DUPLICATE_FILE_HASH",
                "notes.txt": "UNSUPPORTED_FILE_TYPE",
                "empty.pdf": "EMPTY_FILE",
                "fake.pdf": "INVALID_PDF_CONTENT",
            }
            import time

            bid = body["batch_id"]
            st = {}
            for _ in range(60):
                st = client.get(f"/api/v1/resumes/batches/{bid}/status").json()
                if st["is_complete"]:
                    break
                time.sleep(0.05)
            assert st["is_complete"]
            assert st["completed"] == 1


def test_pdf_inspection_text_scanned_encrypted_corrupt_empty(tmp_path: Path) -> None:
    text_pdf = tmp_path / "text.pdf"
    text_pdf.write_bytes(make_text_pdf_bytes(["Candidate: Alice", "Python FastAPI SQL REST API Docker " * 8]))
    res_text = resume_extraction_service.inspect_pdf(text_pdf)
    assert res_text.pdf_type == "text_based"

    scanned_pdf = tmp_path / "scanned.pdf"
    scanned_pdf.write_bytes(make_scanned_image_pdf_bytes("Scanned Resume"))
    res_scan = resume_extraction_service.inspect_pdf(scanned_pdf)
    assert res_scan.pdf_type == "scanned_or_image"

    enc_pdf = tmp_path / "encrypted.pdf"
    enc_pdf.write_bytes(make_encrypted_pdf_bytes(["Candidate: Secret", "Python " * 20]))
    with pytest.raises(NonRetryableResumeError, match="password-protected"):
        resume_extraction_service.inspect_pdf(enc_pdf)

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(make_zero_page_pdf_bytes())
    with pytest.raises(NonRetryableResumeError, match="no readable pages|corrupted"):
        resume_extraction_service.inspect_pdf(empty_pdf)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"%PDF-1.4\n%%corrupted_binary_payload_without_xref")
    with pytest.raises(NonRetryableResumeError, match="corrupted"):
        resume_extraction_service.inspect_pdf(corrupt_pdf)


def test_configurable_scoring_weights_and_python_math() -> None:
    with pytest.raises(ValueError):
        ScoringWeights(technical_skills=50, experience=50, education=10, semantic_similarity=0, projects_and_responsibilities=0)

    jd = JobDescription.model_validate(SAMPLE_APPROVED_JD)
    ext_high = ExtractedResume(
        candidate_name="Test High",
        technical_skills=["Python", "python", "FastAPI", "SQL", "REST API", "Docker"],
        education=[{"degree": "B.Tech", "specialization": "Computer Science"}],
        work_experience=[{"job_title": "Backend Dev", "duration_years": 5.0, "responsibilities": ["Design and maintain REST API endpoints using Python and FastAPI."]}],
        projects=[{"project_name": "API", "technologies_used": ["Python", "FastAPI"]}],
        relevant_experience_years=4.0,
        total_experience=5.0,
    )
    with patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.9, "mock")):
        analysis = jd_matching_service.match_resume_to_jd(jd, ext_high)
    # Python is not double-counted across mandatory_skills despite duplicates in candidate resume
    assert analysis.matched_mandatory_skills == ["Python", "FastAPI", "SQL", "REST API"]
    assert analysis.component_scores.final_match_score >= 85.0


def test_batch_20_resumes_ranking_and_concurrency_with_mocks() -> None:
    jd_str = json.dumps(SAMPLE_APPROVED_JD)
    files = []
    for i in range(20):
        tier = "HIGH_MATCH" if i < 5 else ("MEDIUM_MATCH" if i < 15 else "LOW_MATCH")
        pdf = make_text_pdf_bytes([f"Candidate: Resume {i:02d}", tier, f"Python FastAPI SQL Docker experience batch item {i} " * 4])
        files.append(("files", (f"resume_{i:02d}.pdf", pdf, "application/pdf")))

    with (
        patch("services.resume_processing.resume_processing_service.extract_resume_information", side_effect=_mock_extract_from_pdf),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.82, "mock_embed")),
        patch.object(evaluation_report_service, "call_gemini_structured", side_effect=_mock_gemini_narrative),
    ):
        with TestClient(main.app) as client:
            up = client.post("/api/v1/resumes/upload", data={"approved_jd_json": jd_str}, files=files)
            assert up.status_code == 202, up.text
            up_data = up.json()
            assert up_data["total_uploaded"] == 20
            assert len({j["job_id"] for j in up_data["jobs"]}) == 20
            batch_id = up_data["batch_id"]

            # Allow async worker tasks to complete inside event loop
            for _ in range(40):
                st_res = client.get(f"/api/v1/resumes/batches/{batch_id}/status").json()
                if st_res["is_complete"]:
                    break

            assert st_res["completed"] == 20
            assert st_res["failed"] == 0

            cand_res = client.get(f"/api/v1/resumes/batches/{batch_id}/candidates").json()
            ranked = cand_res["ranked_candidates"]
            assert len(ranked) == 20
            scores = [c["match_score"] for c in ranked]
            assert scores == sorted(scores, reverse=True)


def test_partial_failure_retry_and_hr_manual_override() -> None:
    jd_str = json.dumps(SAMPLE_APPROVED_JD)
    good_high = make_text_pdf_bytes(["Candidate: Strong Dev", "HIGH_MATCH", "Python FastAPI SQL REST API Docker " * 5])
    good_low = make_text_pdf_bytes(["Candidate: Junior Dev", "LOW_MATCH", "Excel spreadsheets basic office skills " * 5])
    scanned = make_scanned_image_pdf_bytes("Scanned Dev")
    corrupt = b"%PDF-1.4\ncorrupt_payload_without_valid_objects"
    encrypted = make_encrypted_pdf_bytes(["Candidate: Locked", "Python " * 15])

    files = [
        ("files", ("strong.pdf", good_high, "application/pdf")),
        ("files", ("low.pdf", good_low, "application/pdf")),
        ("files", ("scanned.pdf", scanned, "application/pdf")),
        ("files", ("corrupt.pdf", corrupt, "application/pdf")),
        ("files", ("locked.pdf", encrypted, "application/pdf")),
    ]

    with (
        patch("services.resume_processing.resume_processing_service.extract_resume_information", side_effect=_mock_extract_from_pdf),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.75, "mock_embed")),
        patch.object(evaluation_report_service, "call_gemini_structured", side_effect=_mock_gemini_narrative),
    ):
        with TestClient(main.app) as client:
            up = client.post("/api/v1/resumes/upload", data={"approved_jd_json": jd_str}, files=files)
            assert up.status_code == 202
            batch_id = up.json()["batch_id"]

            for _ in range(30):
                st = client.get(f"/api/v1/resumes/batches/{batch_id}/status").json()
                if st["is_complete"]:
                    break

            assert st["completed"] == 3
            assert st["extraction_failed"] == 2
            assert (st["failed"] + st["extraction_failed"]) == 2

            cand_body = client.get(f"/api/v1/resumes/batches/{batch_id}/candidates").json()
            assert len(cand_body["ranked_candidates"]) == 3
            assert len(cand_body["failed_candidates"]) == 2

            low_cand = next(c for c in cand_body["ranked_candidates"] if c["filename"] == "low.pdf")
            assert low_cand["ai_recommendation"] in ("Lower Match", "Moderate Match")

            # Human-in-the-loop manual shortlist override for low-scoring candidate
            dec = client.post(
                f"/api/v1/resumes/candidates/{low_cand['candidate_id']}/decision",
                json={
                    "decision": "Shortlist",
                    "override_reason": "Strong domain aptitude observed during HR call.",
                    "worker_identifier": "hr_lead_1",
                },
            )
            assert dec.status_code == 200, dec.text
            dec_data = dec.json()["decision"]
            assert dec_data["hr_decision"] == "Shortlist"
            assert dec_data["is_manual_override"] is True
            # AI score & recommendation MUST stay separate and unaltered
            assert dec_data["ai_recommendation"] == low_cand["ai_recommendation"]
            assert dec_data["ai_matching_score"] == low_cand["match_score"]

            rep = client.get(f"/api/v1/resumes/candidates/{low_cand['candidate_id']}/report")
            assert rep.status_code == 200
            assert rep.json()["report"]["ai_recommendation"] == low_cand["ai_recommendation"]
            assert rep.json()["hr_decision"]["hr_decision"] == "Shortlist"


def test_queue_retries_transient_errors() -> None:
    jd = JobDescription.model_validate(SAMPLE_APPROVED_JD)
    from datetime import datetime, timezone
    from schemas.upload_schema import UploadedResumeJob

    now = datetime.now(timezone.utc).isoformat()
    job = UploadedResumeJob(
        job_id="job_retry_1",
        candidate_id="cand_retry_1",
        batch_id="batch_retry",
        filename="retry.pdf",
        file_size_bytes=120,
        sha256_hash="hash_retry_1",
        temp_file_path="/tmp/none.pdf",
        created_at=now,
        updated_at=now,
    )
    resume_queue_service.register_batch("batch_retry", jd, [job])
    attempts = {"count": 0}

    async def flaky_processor(j, _jd, _w):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("Transient 503 rate limit")

    async def _run():
        await resume_queue_service.enqueue_and_process_batch("batch_retry", flaky_processor, max_retries=2)
        await resume_queue_service.wait_for_batch("batch_retry", timeout=10.0)

    asyncio.run(_run())
    assert attempts["count"] == 3
    assert resume_queue_service.get_job("job_retry_1").status == "completed"


def test_streamlit_upload_ui_renders() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT_DIR / "streamlit_upload_test_ui.py"), default_timeout=15)
    at.run()
    assert not at.exception, f"Module 2 Streamlit UI error: {at.exception}"

    at_m1 = AppTest.from_file(str(ROOT_DIR / "streamlit_test_ui.py"), default_timeout=15)
    at_m1.run()
    assert not at_m1.exception, f"Module 1 Streamlit UI error: {at_m1.exception}"


def test_empty_extraction_needs_review_and_null_normalization(tmp_path: Path) -> None:
    from services.jd_generation.jd_generator import sanitize_error_message

    # Verify placeholder strings normalize consistently to None and empty lists
    ext_placeholders = ExtractedResume(
        candidate_name="N/A",
        email="",
        phone="Not Specified",
        technical_skills=None,
        education=None,
    )
    assert ext_placeholders.candidate_name is None
    assert ext_placeholders.email is None
    assert ext_placeholders.phone is None
    assert ext_placeholders.technical_skills == []
    assert ext_placeholders.education == []

    # Verify secret/path sanitization never leaks keys or temp paths
    sanitized = sanitize_error_message(
        "Failed AIzaSyD12345678901234567890 reading C:\\Users\\HP\\Temp\\resume.pdf and /tmp/secret.pdf"
    )
    assert "AIza" not in sanitized
    assert "C:\\Users" not in sanitized
    assert "/tmp/" not in sanitized

    # Empty Gemini extraction produces needs_review status + uncertain skills (never fabricates)
    scanned_pdf = tmp_path / "blank_scan.pdf"
    scanned_pdf.write_bytes(make_scanned_image_pdf_bytes("   "))
    with patch.object(resume_extraction_service, "_call_gemini_with_pdf_bytes", return_value={}):
        _, extracted_empty = resume_extraction_service.extract_resume_information(scanned_pdf)
    assert extracted_empty.extraction_quality.is_empty_extraction is True
    assert extracted_empty.extraction_quality.extraction_status == "insufficient"

    jd = JobDescription.model_validate(SAMPLE_APPROVED_JD)
    with patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.0, "mock")):
        analysis = jd_matching_service.match_resume_to_jd(jd, extracted_empty)
    assert len(analysis.skill_matching_details.uncertain_skills) == len(
        analysis.skill_matching_details.missing_skills
    )
    assert len(analysis.skill_matching_details.uncertain_skills) >= 4


def test_evaluation_fallback_preserves_python_scores_and_association_guard() -> None:
    from services.jd_generation.jd_generator import JDGeneratorError

    jd_str = json.dumps(SAMPLE_APPROVED_JD)
    good_pdf = make_text_pdf_bytes(["Candidate: Fallback Check", "HIGH_MATCH", "Python FastAPI SQL " * 6])

    def _raise_eval_error(*args, **kwargs):
        raise JDGeneratorError("Gemini explanation timed out.", status_code=504, is_retryable=True)

    with (
        patch("services.resume_processing.resume_processing_service.extract_resume_information", side_effect=_mock_extract_from_pdf),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.85, "mock_embed")),
        patch.object(evaluation_report_service, "call_gemini_structured", side_effect=_raise_eval_error),
    ):
        with TestClient(main.app) as client:
            up = client.post("/api/v1/resumes/upload", data={"approved_jd_json": jd_str}, files=[("files", ("fb.pdf", good_pdf, "application/pdf"))])
            assert up.status_code == 202
            bid = up.json()["batch_id"]

            import time

            for _ in range(60):
                st = client.get(f"/api/v1/resumes/batches/{bid}/status").json()
                if st["is_complete"]:
                    break
                time.sleep(0.05)

            assert st["is_complete"]
            assert st["completed"] == 1
            assert st["failed"] == 0

            cands = client.get(f"/api/v1/resumes/batches/{bid}/candidates").json()
            assert len(cands["ranked_candidates"]) == 1
            cand = cands["ranked_candidates"][0]
            assert cand["processing_status"] == "completed"
            assert cand["match_score"] > 70.0

            # Request on-demand AI narrative; Gemini timeout must fall back without altering Python score
            rep = client.get(
                f"/api/v1/resumes/candidates/{cand['candidate_id']}/report",
                params={"batch_id": bid, "ai_explanation": True},
            )
            assert rep.status_code == 200
            rep_data = rep.json()["report"]
            assert rep_data["narrative_fallback_used"] is True
            assert rep_data["narrative_mode"] == "fallback_python"
            assert rep_data["overall_matching_score"] == cand["match_score"]

            # Cross-batch JD-candidate mismatch rejected with 409 Conflict
            bad_assoc = client.get(
                f"/api/v1/resumes/candidates/{cand['candidate_id']}/report",
                params={"batch_id": "batch_wrong_id"},
            )
            assert bad_assoc.status_code == 409

            # Unknown candidate rejected cleanly with 404
            assert client.get("/api/v1/resumes/candidates/cand_missing").status_code == 404


def test_queue_permanent_error_timeout_duplicate_batch_and_retry(tmp_path: Path) -> None:
    from datetime import datetime, timezone
    from schemas.upload_schema import UploadedResumeJob
    from services.jd_generation.jd_generator import JDGeneratorError

    jd = JobDescription.model_validate(SAMPLE_APPROVED_JD)
    now = datetime.now(timezone.utc).isoformat()

    # 1. Permanent JDGeneratorError (401) executes ONCE without retries
    job_perm = UploadedResumeJob(
        job_id="job_perm_1",
        candidate_id="cand_perm_1",
        batch_id="batch_perm",
        filename="perm.pdf",
        file_size_bytes=100,
        sha256_hash="hash_perm_1",
        temp_file_path=str(tmp_path / "perm.pdf"),
        created_at=now,
        updated_at=now,
    )
    resume_queue_service.register_batch("batch_perm", jd, [job_perm])
    perm_attempts = {"n": 0}

    async def perm_processor(j, _jd, _w):
        perm_attempts["n"] += 1
        raise JDGeneratorError("Invalid API key", status_code=401, is_retryable=False)

    async def _run_perm():
        await resume_queue_service.enqueue_and_process_batch("batch_perm", perm_processor, max_retries=2)
        await resume_queue_service.wait_for_batch("batch_perm", timeout=5.0)

    asyncio.run(_run_perm())
    assert perm_attempts["n"] == 1
    assert resume_queue_service.get_job("job_perm_1").status == "failed"

    # 2. Retry failed job cleanly recovers using retry_batch_jobs
    real_pdf = tmp_path / "retryable.pdf"
    real_pdf.write_bytes(make_text_pdf_bytes(["Candidate: Recovered", "HIGH_MATCH", "Python SQL " * 6]))
    job_rec = UploadedResumeJob(
        job_id="job_rec_1",
        candidate_id="cand_rec_1",
        batch_id="batch_rec",
        filename="retryable.pdf",
        file_size_bytes=200,
        sha256_hash="hash_rec_1",
        temp_file_path=str(real_pdf),
        status="failed",
        error_message="Temporary glitch",
        created_at=now,
        updated_at=now,
    )
    resume_queue_service.register_batch("batch_rec", jd, [job_rec])

    async def ok_processor(j, _jd, _w):
        return "completed"

    async def _run_retry():
        requeued, _ = await resume_queue_service.retry_batch_jobs("batch_rec", ok_processor)
        assert len(requeued) == 1
        await resume_queue_service.wait_for_batch("batch_rec", timeout=5.0)

    asyncio.run(_run_retry())
    assert resume_queue_service.get_job("job_rec_1").status == "completed"

    # 3. Job timeout reaches terminal 'failed' cleanly (never stays in 'processing')
    job_to = UploadedResumeJob(
        job_id="job_timeout_1",
        candidate_id="cand_timeout_1",
        batch_id="batch_timeout",
        filename="slow.pdf",
        file_size_bytes=120,
        sha256_hash="hash_timeout_1",
        temp_file_path=str(real_pdf),
        created_at=now,
        updated_at=now,
    )
    resume_queue_service.register_batch("batch_timeout", jd, [job_to])

    async def slow_processor(j, _jd, _w):
        await asyncio.sleep(1.0)
        return "completed"

    async def _run_timeout():
        from services.resume_processing import queue_service

        with patch.object(queue_service, "get_job_timeout_seconds", return_value=0.05):
            await resume_queue_service.enqueue_and_process_batch("batch_timeout", slow_processor, max_retries=0)
            await resume_queue_service.wait_for_batch("batch_timeout", timeout=5.0)

    asyncio.run(_run_timeout())
    timed_job = resume_queue_service.get_job("job_timeout_1")
    assert timed_job.status == "failed"
    assert "timed out" in (timed_job.error_message or "").lower()

    # 4. Duplicate identical active batch rejected with 409 Conflict
    from services.resume_processing.queue_service import QueueError

    job_active_1 = UploadedResumeJob(
        job_id="job_act_1",
        candidate_id="cand_act_1",
        batch_id="batch_active_1",
        filename="act.pdf",
        file_size_bytes=120,
        sha256_hash="same_active_hash",
        temp_file_path=str(real_pdf),
        status="processing",
        created_at=now,
        updated_at=now,
    )
    resume_queue_service.register_batch("batch_active_1", jd, [job_active_1])
    job_active_2 = job_active_1.model_copy(
        update={"job_id": "job_act_2", "candidate_id": "cand_act_2", "batch_id": "batch_active_2"}
    )
    with pytest.raises(QueueError) as exc_dup:
        resume_queue_service.register_batch("batch_active_2", jd, [job_active_2])
    assert exc_dup.value.status_code == 409


def test_hr_shortlisting_edge_cases_idempotency_and_failed_override() -> None:
    jd_str = json.dumps(SAMPLE_APPROVED_JD)
    corrupt = b"%PDF-1.4\ncorrupt_payload_without_valid_objects"

    with TestClient(main.app) as client:
        up = client.post(
            "/api/v1/resumes/upload",
            data={"approved_jd_json": jd_str},
            files=[("files", ("corrupt.pdf", corrupt, "application/pdf"))],
        )
        assert up.status_code == 202
        bid = up.json()["batch_id"]
        cand_id = up.json()["jobs"][0]["candidate_id"]

        import time

        for _ in range(60):
            st = client.get(f"/api/v1/resumes/batches/{bid}/status").json()
            if st["is_complete"]:
                break
            time.sleep(0.05)

        assert st["is_complete"]
        assert st["extraction_failed"] == 1

        # Missing report returns 409 cleanly
        assert client.get(f"/api/v1/resumes/candidates/{cand_id}/report").status_code == 409

        # Deciding on failed/extraction_failed resume WITHOUT reason returns 422
        r_no_reason = client.post(
            f"/api/v1/resumes/candidates/{cand_id}/decision",
            json={"decision": "Keep for Review", "override_reason": ""},
        )
        assert r_no_reason.status_code == 422

        # Deciding on failed resume WITH reason succeeds cleanly without fabricating AI score
        r_with_reason = client.post(
            f"/api/v1/resumes/candidates/{cand_id}/decision",
            json={
                "decision": "Keep for Review",
                "override_reason": "PDF unreadable; request candidate resend.",
                "worker_identifier": "hr_1",
            },
        )
        assert r_with_reason.status_code == 200
        dec1 = r_with_reason.json()["decision"]
        assert dec1["ai_recommendation"] == "Not Evaluated"
        assert dec1["ai_matching_score"] is None
        assert dec1["is_manual_override"] is True

        # Exact repeated submission is idempotent and informs unchanged state
        r_repeat = client.post(
            f"/api/v1/resumes/candidates/{cand_id}/decision",
            json={
                "decision": "Keep for Review",
                "override_reason": "PDF unreadable; request candidate resend.",
                "worker_identifier": "hr_1",
            },
        )
        assert r_repeat.status_code == 200
        assert "unchanged" in r_repeat.json()["message"].lower()


def test_jd_options_1_to_3_regression_compatibility() -> None:
    """Options 1-3 (Step 2 Approved JD, Exported JD JSON, Built-in Sample JD) continue working."""
    # Option 1: Step 2 approved JD
    approved_step2 = dict(SAMPLE_APPROVED_JD)
    parsed_1 = upload_service.parse_approved_jd_input(json.dumps(approved_step2))
    assert parsed_1.job_title == "Python Backend Developer"
    assert parsed_1.technical_skills == ["Python", "FastAPI", "SQL", "REST API"]

    # Option 2: Exported JD JSON wrapped with status/jd envelope
    exported_wrapped = {
        "status": "approved",
        "approved_by": "HR Lead",
        "jd": dict(SAMPLE_APPROVED_JD),
    }
    parsed_2 = upload_service.parse_and_normalize_jd(
        exported_wrapped,
        source_type="exported_json",
        require_approved_status=True,
    )
    assert parsed_2.jd_status == "approved"
    assert parsed_2.jd.job_title == "Python Backend Developer"

    # Reject draft/rejected/unapproved inside require_approved_status=True
    with pytest.raises(upload_service.UploadValidationError) as exc_draft:
        upload_service.parse_approved_jd_input(
            json.dumps({"status": "draft", "jd": dict(SAMPLE_APPROVED_JD)})
        )
    assert exc_draft.value.status_code == 422

    # Option 3: Sample JD compatibility
    parsed_3 = upload_service.parse_and_normalize_jd(
        dict(SAMPLE_APPROVED_JD),
        source_type="sample_jd",
        require_approved_status=True,
    )
    assert parsed_3.jd.job_type == "Full-Time"


def test_jd_option4_pdf_parsing_deterministic_gemini_cache_and_errors() -> None:
    """Option 4 handles structured text PDFs deterministically, caches Gemini fallback, and rejects bad PDFs."""
    upload_service.reset_jd_parse_cache()

    structured_pdf = make_text_pdf_bytes(
        [
            "Job Title: Senior Mechanical Engineer",
            "Seniority Level: Senior-Level",
            "Job Type: Full-Time",
            "Job Overview",
            "Design and oversee rotating equipment and piping systems for EPC hydrocarbon plants.",
            "Key Responsibilities",
            "- Prepare datasheets and technical specifications for pumps and compressors.",
            "- Review vendor drawings and coordinate multidisciplinary engineering reviews.",
            "Required Technical Skills",
            "- AutoCAD, ASME Codes, Piping Design, SolidWorks",
            "Experience Requirements",
            "- Relevant Experience: 4-7 years",
            "- Total Professional Experience: 6-10 years",
            "Education and Qualifications",
            "- Bachelor's degree in Mechanical Engineering.",
        ]
    )

    unstructured_pdf = make_text_pdf_bytes(
        [
            "We are hiring an Instrumentation Specialist to join our plant automation team.",
            "The candidate needs PLC programming, SCADA configuration, DCS integration, and P&ID expertise.",
            "At least 3 to 5 years of direct field instrumentation experience and 5 to 8 years overall career history.",
            "A Bachelor's degree in Instrumentation or Electrical Engineering is preferred for this role.",
        ]
    )

    fake_gemini_jd = {
        "job_title": "Instrumentation Specialist",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "relevant_experience": "3-5 years",
        "total_experience": "5-8 years",
        "job_overview": "Design and configure plant PLC, SCADA, and DCS automation systems.",
        "job_summary": "Instrumentation Specialist for PLC, SCADA, and DCS plant automation.",
        "responsibilities": [
            "Configure PLC and SCADA automation logic for hydrocarbon facilities.",
            "Develop and verify P&ID and control loop instrumentation documentation.",
        ],
        "core_skills": ["PLC: Control logic programming", "SCADA: Supervisory control"],
        "technical_skills": ["PLC", "SCADA", "DCS", "P&ID"],
        "mandatory_skills": ["PLC", "SCADA", "DCS"],
        "preferred_skills": ["P&ID"],
        "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-8 years",
        "experience_details": "3-5 years relevant experience; 5-8 years total experience.",
        "qualifications": ["Bachelor's degree in Instrumentation or Electrical Engineering."],
    }

    with TestClient(main.app) as client:
        with patch("services.jd_generation.jd_generator.call_gemini_structured") as mock_gem:
            mock_gem.return_value = fake_gemini_jd

            # 1. Structured PDF should parse deterministically with 0 Gemini calls
            r_det = client.post(
                "/api/v1/resumes/jd/parse-pdf",
                files={"file": ("mech_jd.pdf", structured_pdf, "application/pdf")},
            )
            assert r_det.status_code == 200
            body_det = r_det.json()
            assert body_det["used_gemini"] is False
            assert body_det["cached"] is False
            assert body_det["jd_status"] == "external_unapproved"
            assert body_det["requires_confirmation"] is True
            assert body_det["jd"]["job_title"] == "Senior Mechanical Engineer"
            assert "AutoCAD" in body_det["jd"]["technical_skills"]
            assert mock_gem.call_count == 0

            # 2. Unstructured PDF uses Gemini once and populates SHA-256 cache
            r_gem_1 = client.post(
                "/api/v1/resumes/jd/parse-pdf",
                files={"file": ("inst_jd.pdf", unstructured_pdf, "application/pdf")},
            )
            assert r_gem_1.status_code == 200
            body_gem_1 = r_gem_1.json()
            assert body_gem_1["used_gemini"] is True
            assert body_gem_1["cached"] is False
            assert body_gem_1["jd"]["job_title"] == "Instrumentation Specialist"
            assert mock_gem.call_count == 1

            # 3. Uploading identical unstructured PDF hits cache (0 extra Gemini calls)
            r_gem_2 = client.post(
                "/api/v1/resumes/jd/parse-pdf",
                files={"file": ("inst_jd_copy.pdf", unstructured_pdf, "application/pdf")},
            )
            assert r_gem_2.status_code == 200
            body_gem_2 = r_gem_2.json()
            assert body_gem_2["cached"] is True
            assert mock_gem.call_count == 1

        # 4. Invalid JD PDF error scenarios
        assert client.post(
            "/api/v1/resumes/jd/parse-pdf",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        ).status_code == 422

        assert client.post(
            "/api/v1/resumes/jd/parse-pdf",
            files={"file": ("not_pdf.txt", b"Job Title: Dev", "text/plain")},
        ).status_code == 422

        assert client.post(
            "/api/v1/resumes/jd/parse-pdf",
            files={"file": ("bad_magic.pdf", b"NOT_A_PDF_HEADER", "application/pdf")},
        ).status_code == 422

        assert client.post(
            "/api/v1/resumes/jd/parse-pdf",
            files={"file": ("enc.pdf", make_encrypted_pdf_bytes(["Job Title: Engineer"]), "application/pdf")},
        ).status_code == 422

        assert client.post(
            "/api/v1/resumes/jd/parse-pdf",
            files={"file": ("corrupt.pdf", b"%PDF-1.4\nbroken_stream_data", "application/pdf")},
        ).status_code == 422

        r_scanned = client.post(
            "/api/v1/resumes/jd/parse-pdf",
            files={"file": ("scanned_jd.pdf", make_scanned_image_pdf_bytes("Scanned JD"), "application/pdf")},
        )
        assert r_scanned.status_code == 422
        assert "ocr" in r_scanned.json()["error"].lower()


def test_jd_option5_json_normalization_aliases_and_validation_errors() -> None:
    """Option 5 normalizes external JSON variations without false 'Field must be a string' errors."""
    external_ai_engineer = {
        "job_title": "AI Engineer",
        "required_skills": ["Python", "Machine Learning", "LLMs", "FastAPI"],
        "experience": {"minimum": 2, "maximum": 4, "unit": "years"},
        "education": ["B.Tech in Computer Science", "M.Tech in AI"],
        "overview": "Design generative AI pipelines and production LLM APIs.",
        "responsibilities": [
            "Build RAG workflows and FastAPI inference endpoints.",
            "Evaluate model latency and output quality.",
        ],
    }

    nested_alias_json = {
        "Job Title": "Data Platform Engineer",
        "SeniorityLevel": "Senior",
        "Employment Type": "full time",
        "Experience": {
            "relevant": {"minimum": 4, "maximum": 6, "unit": "years"},
            "total": {"min": 6, "max": 9},
        },
        "Skills": {
            "mandatory": ["Python", "SQL", "Apache Spark"],
            "preferred": ["Airflow", "Docker"],
        },
        "Qualifications": [{"degree": "B.Tech", "field": "Computer Science"}],
        "Responsibilities": "Architect ETL pipelines; Maintain cloud data warehouses.",
    }

    with TestClient(main.app) as client:
        r_ai = client.post(
            "/api/v1/resumes/jd/parse-json",
            data={"source_type": "manual_json"},
            files={
                "file": (
                    "ai_engineer.json",
                    json.dumps(external_ai_engineer).encode("utf-8"),
                    "application/json",
                )
            },
        )
        assert r_ai.status_code == 200
        d_ai = r_ai.json()
        assert d_ai["jd_status"] == "external_unapproved"
        assert d_ai["jd"]["job_title"] == "AI Engineer"
        assert d_ai["jd"]["relevant_experience"] == "2-4 years"
        assert d_ai["jd"]["technical_skills"] == ["Python", "Machine Learning", "LLMs", "FastAPI"]
        assert d_ai["jd"]["qualifications"] == ["B.Tech in Computer Science", "M.Tech in AI"]

        r_nested = client.post(
            "/api/v1/resumes/jd/parse-json",
            data={"source_type": "manual_json"},
            files={
                "file": (
                    "nested_jd.json",
                    json.dumps(nested_alias_json).encode("utf-8"),
                    "application/json",
                )
            },
        )
        assert r_nested.status_code == 200
        d_nested = r_nested.json()
        assert d_nested["jd"]["job_title"] == "Data Platform Engineer"
        assert d_nested["jd"]["seniority_level"] == "Senior"
        assert d_nested["jd"]["job_type"] == "Full-Time"
        assert d_nested["jd"]["relevant_experience"] == "4-6 years"
        assert d_nested["jd"]["total_experience"] == "6-9 years"
        assert "Apache Spark" in d_nested["jd"]["mandatory_skills"]
        assert "Airflow" in d_nested["jd"]["preferred_skills"]
        assert d_nested["jd"]["qualifications"] == ["B.Tech in Computer Science"]

        # Error cases
        bad_payloads = [
            ("bad_syntax.json", b"{not valid json", 422),
            ("empty_obj.json", b"{}", 422),
            ("list_root.json", b'["Python", "SQL"]', 422),
            ("no_title.json", json.dumps({"required_skills": ["Python"]}).encode("utf-8"), 422),
            ("no_skills.json", json.dumps({"job_title": "Python Developer"}).encode("utf-8"), 422),
            (
                "min_gt_max.json",
                json.dumps(
                    {
                        "job_title": "Python Developer",
                        "required_skills": ["Python"],
                        "experience": {"minimum": 6, "maximum": 2},
                    }
                ).encode("utf-8"),
                422,
            ),
            (
                "negative_exp.json",
                json.dumps(
                    {
                        "job_title": "Python Developer",
                        "required_skills": ["Python"],
                        "experience": {"minimum": -1, "maximum": 3},
                    }
                ).encode("utf-8"),
                422,
            ),
            (
                "non_numeric_exp.json",
                json.dumps(
                    {
                        "job_title": "Python Developer",
                        "required_skills": ["Python"],
                        "experience": {"minimum": "abc", "maximum": 3},
                    }
                ).encode("utf-8"),
                422,
            ),
            (
                "conflicting_titles.json",
                json.dumps(
                    {
                        "job_title": "AI Engineer",
                        "role": "HR Manager",
                        "required_skills": ["Python"],
                    }
                ).encode("utf-8"),
                422,
            ),
            ("wrong_ext.txt", b'{"job_title": "AI Engineer"}', 422),
        ]
        for fname, raw, expected_code in bad_payloads:
            resp = client.post(
                "/api/v1/resumes/jd/parse-json",
                files={"file": (fname, raw, "application/json")},
            )
            assert resp.status_code == expected_code, f"{fname} returned {resp.status_code}: {resp.text}"

        # Oversized JSON (>10MB max limit) returns 413
        oversized = b'{"job_title": "Dev", "required_skills": ["Python"], "pad": "' + (b"x" * (10 * 1024 * 1024 + 128)) + b'"}'
        r_big = client.post(
            "/api/v1/resumes/jd/parse-json",
            files={"file": ("huge.json", oversized, "application/json")},
        )
        assert r_big.status_code == 413


def test_external_jd_review_confirm_lifecycle_and_resume_matching() -> None:
    """Unconfirmed external JD is blocked until validated & confirmed, then matches resumes end-to-end."""
    external_jd = {
        "job_title": "AI Engineer",
        "required_skills": ["Python", "Machine Learning", "FastAPI", "SQL"],
        "experience": {"minimum": 2, "maximum": 4, "unit": "years"},
        "education": ["B.Tech in Computer Science"],
    }
    resume_pdf = make_text_pdf_bytes(
        [
            "Candidate: Ananya Verma",
            "HIGH_MATCH",
            "Python Machine Learning FastAPI SQL experience for AI Engineer role " * 3,
        ]
    )

    with TestClient(main.app) as client:
        parsed = client.post(
            "/api/v1/resumes/jd/parse-json",
            files={"file": ("ai_jd.json", json.dumps(external_jd).encode("utf-8"), "application/json")},
        ).json()
        unapproved_payload = dict(parsed["jd"])
        unapproved_payload["status"] = "external_unapproved"

        # 1. Uploading resumes with unconfirmed external JD is rejected
        r_blocked = client.post(
            "/api/v1/resumes/upload",
            data={"approved_jd_json": json.dumps(unapproved_payload)},
            files=[("files", ("ananya.pdf", resume_pdf, "application/pdf"))],
        )
        assert r_blocked.status_code == 422

        # 2. Confirm via /jd/validate after user edit
        edited_payload = dict(parsed["jd"])
        edited_payload["job_overview"] = "Edited overview: Build scalable AI microservices in Python and FastAPI."
        r_confirm = client.post(
            "/api/v1/resumes/jd/validate",
            json={
                "jd_payload": edited_payload,
                "source_type": "manual_json",
                "confirm": True,
            },
        )
        assert r_confirm.status_code == 200
        confirmed = r_confirm.json()
        assert confirmed["jd_status"] == "confirmed_for_screening"
        assert confirmed["requires_confirmation"] is False

        # 3. Confirmed JD works seamlessly with /upload and batch matching
        confirmed_jd_for_upload = dict(confirmed["jd"])
        confirmed_jd_for_upload["status"] = "confirmed_for_screening"

        with (
            patch("services.resume_processing.resume_processing_service.extract_resume_information", side_effect=_mock_extract_from_pdf),
            patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.85, "mock_embed")),
            patch.object(evaluation_report_service, "call_gemini_structured", side_effect=_mock_gemini_narrative),
        ):
            r_up = client.post(
                "/api/v1/resumes/upload",
                data={"approved_jd_json": json.dumps(confirmed_jd_for_upload)},
                files=[("files", ("ananya.pdf", resume_pdf, "application/pdf"))],
            )
            assert r_up.status_code == 202
            bid = r_up.json()["batch_id"]

            import time

            for _ in range(60):
                st = client.get(f"/api/v1/resumes/batches/{bid}/status").json()
                if st["is_complete"]:
                    break
                time.sleep(0.05)

            assert st["is_complete"]
            assert st["completed"] == 1
            cand_res = client.get(f"/api/v1/resumes/batches/{bid}/candidates").json()
            ranked = cand_res["ranked_candidates"]
            assert len(ranked) == 1
            assert ranked[0]["match_score"] > 0.0


def test_streamlit_unified_app_renders_five_jd_sources() -> None:
    """Ensure streamlit_app.py renders cleanly with all 5 JD selection options."""
    from streamlit.testing.v1 import AppTest

    app_path = ROOT_DIR / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    markdown_text = "\n".join(getattr(m, "value", "") for m in at.markdown)
    assert "1. Approved JD from Step 02" in markdown_text
    assert "2. Load Exported JD JSON" in markdown_text
    assert "3. Load Built-in Sample JD" in markdown_text
    assert "4. Upload JD as PDF" in markdown_text
    assert "5. Manually Upload JD JSON" in markdown_text
