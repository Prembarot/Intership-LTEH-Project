"""Unit and integration tests for Phase 2-7 skill normalization, mixed PDFs, and unified UI."""

import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from schemas.jd_schema import JobDescription  # noqa: E402
from schemas.resume_schema import (  # noqa: E402
    ExtractedResume,
    ExtractedSkillEvidence,
    ExtractionQualityInfo,
)
from services.resume_processing import (  # noqa: E402
    candidate_scoring_service,
    evaluation_report_service,
    jd_matching_service,
    resume_extraction_service,
)


def make_text_pdf_bytes(text_lines: list[str]) -> bytes:
    """Create a valid minimal single-page selectable-text PDF 1.4 in memory."""
    ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(text_lines):
        safe = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"({safe}) Tj" if idx == 0 else f"T* ({safe}) Tj")
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1", errors="replace")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1") + stream + b"\nendstream\nendobj\n",
    ]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offsets = [0]
    for o in objs:
        offsets.append(buf.tell())
        buf.write(o)
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1"))
    return buf.getvalue()


def make_scanned_image_pdf_bytes(label: str = "Scanned Resume") -> bytes:
    """Create a real image-only PDF with zero selectable text."""
    img = Image.new("RGB", (600, 400), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 40), label, fill=(0, 0, 0))
    out = io.BytesIO()
    img.save(out, format="PDF")
    return out.getvalue()


def _merge_pdf_pages(*pdf_bytes_list: bytes) -> bytes:
    """Combine multiple single-page PDF byte blobs into a multi-page or mixed PDF."""
    writer = PdfWriter()
    for blob in pdf_bytes_list:
        writer.append(io.BytesIO(blob))
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize(
    ("jd_skill", "resume_skill", "expected_match", "expected_type"),
    [
        ("Python", "Python Programming", True, "alias"),
        ("Scikit-learn", "sklearn", True, "alias"),
        ("Machine Learning", "ML", True, "alias"),
        ("TensorFlow", "TensorFlow 2.x", True, "alias"),
        ("NLP", "Natural Language Processing", True, "alias"),
        ("Large Language Models", "LLM", True, "alias"),
        ("Microsoft SQL Server", "SQL Server", True, "alias"),
        ("SQL", "SQL Queries", True, "alias"),
        ("Python", "Python", True, "exact"),
        # Safety collisions MUST NOT match:
        ("Java", "JavaScript", False, None),
        ("C++", "C", False, None),
        ("SQL", "NoSQL", False, None),
        ("TensorFlow", "PyTorch", False, None),
    ],
)
def test_controlled_skill_normalization_pairs(
    jd_skill: str,
    resume_skill: str,
    expected_match: bool,
    expected_type: str | None,
) -> None:
    jd = JobDescription(
        job_title="ML Engineer",
        job_summary="Build ML systems.",
        responsibilities=["Develop ML systems."],
        technical_skills=[jd_skill],
        mandatory_skills=[jd_skill],
        experience="2-4 years",
        qualifications=["Bachelor's degree in Computer Science."],
    )
    resume = ExtractedResume(
        candidate_name="Skill Test Candidate",
        technical_skills=[resume_skill],
    )

    details, matched_m, missing_m, _, _, _, _, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd, resume)
    )
    if expected_match:
        assert jd_skill in matched_m, f"Expected match for {jd_skill} vs {resume_skill}"
        assert len(details.matched_skills) == 1
        assert details.matched_skills[0].match_type == expected_type
    else:
        assert jd_skill in missing_m, f"False match for {jd_skill} vs {resume_skill}"
        assert len(details.matched_skills) == 0


def test_contextual_deep_learning_and_missing_skills_section() -> None:
    """Skills in projects/work descriptions only (e.g. Deep Neural Networks) match contextually."""
    jd = JobDescription(
        job_title="AI / ML Engineer",
        job_summary="Develop ML and DL systems.",
        responsibilities=["Train neural networks and query SQL databases."],
        technical_skills=["Python", "Machine Learning", "TensorFlow", "Scikit-learn", "SQL", "Deep Learning"],
        mandatory_skills=["Python", "Machine Learning", "TensorFlow", "Scikit-learn", "SQL", "Deep Learning"],
        experience="2-4 years",
        qualifications=["Bachelor's degree in Computer Science."],
    )
    # No Technical Skills section entries directly for Deep Learning; skills spread across variants & projects
    resume = ExtractedResume(
        candidate_name="Priya Sharma",
        technical_skills=["Python Programming", "Machine Learning Projects", "TensorFlow 2.x", "sklearn", "SQL Queries"],
        work_experience=[
            {
                "company_name": "Analytics Labs",
                "job_title": "ML Engineer",
                "duration_years": 3.0,
                "responsibilities": [
                    "Implemented Deep Neural Networks and CNN pipelines for document classification.",
                    "Built classification models using sklearn and TensorFlow 2.x.",
                ],
            }
        ],
        projects=[
            {
                "project_name": "Telemetry Predictor",
                "description": "Queried relational tables with SQL Queries and trained predictive models.",
                "technologies_used": ["Python Programming", "TensorFlow 2.x"],
            }
        ],
    )

    with patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.86, "mock")):
        analysis = jd_matching_service.match_resume_to_jd(jd, resume)

    assert len(analysis.matched_mandatory_skills) == 6
    assert analysis.missing_mandatory_skills == []
    dl_match = next(m for m in analysis.skill_matching_details.matched_skills if m.jd_skill == "Deep Learning")
    assert dl_match.match_type == "contextual"
    assert "Neural Networks" in dl_match.evidence
    assert analysis.component_scores.technical_skills_score >= 33.0


def test_mixed_multipage_and_table_pdf_inspection(tmp_path: Path) -> None:
    # 1. Mixed PDF: Page 1 text, Page 2 scanned image
    page1_text = make_text_pdf_bytes([
        "Candidate: Mixed Format Candidate",
        "Email: mixed@example.test | Phone: 9876543210",
        "Experience: 4 years Python FastAPI SQL backend engineering at Alpha Corp.",
        "Education: B.Tech in Computer Science (2020) — Reliable University.",
    ])
    page2_scan = make_scanned_image_pdf_bytes("Page 2 Projects: TensorFlow and Deep Learning")
    mixed_pdf = tmp_path / "mixed_resume.pdf"
    mixed_pdf.write_bytes(_merge_pdf_pages(page1_text, page2_scan))

    insp_mixed = resume_extraction_service.inspect_pdf(mixed_pdf)
    assert insp_mixed.pdf_type == "mixed"
    assert insp_mixed.page_count == 2
    assert insp_mixed.text_pages == [1]
    assert insp_mixed.scanned_pages == [2]
    assert insp_mixed.ocr_or_multimodal_required is True
    assert "Mixed PDF detected" in " ".join(insp_mixed.extraction_warnings)

    # 2. Multi-page text PDF preserves all pages
    p1 = make_text_pdf_bytes([
        "Candidate: Multi Page Candidate",
        "Email: multi@example.test | Experience: 5 years",
        "Technical Skills: Python Programming, Machine Learning, SQL Queries, Git",
    ])
    p2 = make_text_pdf_bytes([
        "Projects: Built Deep Neural Networks using TensorFlow 2.x and sklearn.",
        "Education: B.E. in Information Technology, 2019",
    ])
    multi_pdf = tmp_path / "multipage.pdf"
    multi_pdf.write_bytes(_merge_pdf_pages(p1, p2))
    insp_multi = resume_extraction_service.inspect_pdf(multi_pdf)
    assert insp_multi.pdf_type == "text_based"
    assert insp_multi.page_count == 2
    assert insp_multi.text_pages == [1, 2]
    assert "TensorFlow 2.x" in insp_multi.extracted_text
    assert "Python Programming" in insp_multi.extracted_text

    # 3. Corrupted CID text detection falls back cleanly to scanned_or_image
    assert resume_extraction_service._detect_corrupted_encoding("(cid:1)(cid:2)(cid:3) abc") is True


def test_skill_extraction_and_report_evidence_integration(tmp_path: Path) -> None:
    jd = JobDescription(
        job_title="AI Engineer",
        job_summary="AI systems engineering.",
        responsibilities=["Train ML/DL models."],
        technical_skills=["Python", "Machine Learning", "TensorFlow", "Scikit-learn", "SQL", "Deep Learning"],
        mandatory_skills=["Python", "Machine Learning", "TensorFlow", "Scikit-learn", "SQL", "Deep Learning"],
        experience="2-5 years",
        qualifications=["Bachelor's degree in Computer Science."],
    )
    pdf_path = tmp_path / "ml_resume.pdf"
    pdf_path.write_bytes(
        make_text_pdf_bytes([
            "Candidate: Meera Nair",
            "Email: meera@example.test",
            "Summary: Python Programming specialist with 3 years experience.",
            "Projects: Built Deep Neural Networks in TensorFlow 2.x, sklearn classifiers, and SQL Queries.",
            "Education: B.Tech Computer Science 2021",
        ])
    )

    mock_extracted_payload = {
        "candidate_name": "Meera Nair",
        "email": "meera@example.test",
        "technical_skills": ["Python Programming", "sklearn", "TensorFlow 2.x", "SQL Queries"],
        "skill_evidence": [
            {
                "original_skill_name": "Python Programming",
                "normalized_skill_name": "Python",
                "evidence": "Python Programming specialist with 3 years experience",
                "section": "Summary",
                "evidence_type": "Explicit",
            },
            {
                "original_skill_name": "sklearn",
                "normalized_skill_name": "Scikit-learn",
                "evidence": "Built sklearn classifiers",
                "section": "Projects",
                "evidence_type": "Demonstrated",
            },
        ],
        "work_experience": [
            {
                "company_name": "AI Co",
                "job_title": "ML Developer",
                "duration_years": 3.0,
                "responsibilities": [
                    "Built Deep Neural Networks and machine learning models using TensorFlow 2.x.",
                ],
            }
        ],
        "education": [{"degree": "B.Tech", "specialization": "Computer Science"}],
        "total_experience": 3.0,
    }
    mock_narrative = {
        "technical_skills_analysis": "Matched Python, ML, TensorFlow, Scikit-learn, SQL, and Deep Learning.",
        "experience_analysis": "3 years of relevant ML experience.",
        "education_analysis": "B.Tech in Computer Science.",
        "relevant_projects": ["Neural Networks & sklearn Classifier"],
        "strengths": ["Strong ML/DL toolkit."],
        "potential_gaps": [],
        "relevant_resume_evidence": ["Built Deep Neural Networks using TensorFlow 2.x"],
        "evidence_breakdown": {
            "facts_in_resume": ["Used TensorFlow 2.x and sklearn in projects."],
            "ai_interpretations": ["Neural network implementation supports Deep Learning."],
            "missing_or_unverified": [],
        },
        "gemini_evaluation_summary": "Strong technical fit supported by extracted project evidence.",
    }

    with (
        patch.object(resume_extraction_service, "call_gemini_structured", return_value=mock_extracted_payload),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.85, "mock")),
        patch.object(evaluation_report_service, "call_gemini_structured", return_value=mock_narrative),
    ):
        inspection, extracted = resume_extraction_service.extract_resume_information(pdf_path)
        assert inspection.pdf_type == "text_based"
        assert extracted.extraction_quality.extraction_method == "pypdf_layout_text + gemini_structured"
        matching = jd_matching_service.match_resume_to_jd(jd, extracted)
        report = evaluation_report_service.generate_evaluation_report(
            candidate_id="cand_test",
            job_id="job_test",
            filename="ml_resume.pdf",
            approved_jd=jd,
            extracted_resume=extracted,
            matching_analysis=matching,
        )

    assert report.skill_matching_details.missing_skills == []
    assert len(report.skill_matching_details.alias_matches) >= 3
    assert len(report.skill_matching_details.contextual_matches) >= 1
    assert report.extraction_quality.pdf_type == "text_based"


def test_continuous_single_page_workflow_renders_and_runs_end_to_end() -> None:
    from streamlit.testing.v1 import AppTest
    import streamlit_app

    app_path = ROOT_DIR / "streamlit_app.py"
    assert app_path.is_file()

    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception, f"Initial single-page render error: {at.exception}"

    # 1. Confirm sidebar navigation was completely removed
    assert len(at.sidebar.radio) == 0, "Sidebar radio navigation must be removed"

    # 2. Confirm all 7 workflow headings appear in exact sequential order on one page
    subheaders = [elem.value for elem in at.subheader]
    expected_headings = [
        "01. DASHBOARD",
        "02. JOB DESCRIPTION GENERATION",
        "03. RESUME UPLOAD",
        "04. PROCESSING DASHBOARD",
        "05. CANDIDATE RANKING",
        "06. CANDIDATE EVALUATION",
        "07. HR SHORTLISTING",
    ]
    positions = [subheaders.index(h) for h in expected_headings]
    assert positions == sorted(positions), f"Headings out of sequence: {subheaders}"

    # 3. Run full end-to-end flow across Steps 01->07 via TestClient without switching pages
    mock_jd = {
        "job_title": "Python Backend Developer",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "relevant_experience": "3-5 years",
        "total_experience": "5-7 years",
        "job_overview": "Build FastAPI REST services with Python and SQL.",
        "job_summary": "Build Python backend REST APIs.",
        "responsibilities": ["Develop FastAPI REST endpoints and SQL queries."],
        "core_skills": ["Python: Backend.", "FastAPI: API.", "SQL: DB."],
        "technical_skills": ["Python", "FastAPI", "SQL"],
        "mandatory_skills": ["Python", "FastAPI", "SQL"],
        "preferred_skills": [],
        "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-7 years",
        "experience_details": "3-5 years backend.",
        "qualifications": ["Bachelor's degree in Computer Science."],
    }
    pdf_a = make_text_pdf_bytes(["Candidate: Candidate Alpha", "Email: alpha@example.test", "Skills: Python FastAPI SQL " * 5])
    pdf_b = make_text_pdf_bytes(["Candidate: Candidate Beta", "Email: beta@example.test", "Skills: Excel Word " * 5])

    with TestClient(main.app) as client:
        def _proxy_call(method, base_url, endpoint, payload=None, params=None):
            resp = client.request(method=method, url=endpoint, json=payload, params=params)
            body = resp.json()
            ok = 200 <= resp.status_code < 300 and (not isinstance(body, dict) or body.get("success", True) is not False)
            return ok, resp.status_code, body

        def _proxy_upload(base_url, approved_jd, staged_files, weights):
            resp = client.post(
                "/api/v1/resumes/upload",
                data={"approved_jd_json": json.dumps(approved_jd), "scoring_weights_json": json.dumps(weights)},
                files=[("files", (item["name"], item["bytes"], "application/pdf")) for item in staged_files],
            )
            return 200 <= resp.status_code < 300, resp.status_code, resp.json()

        with (
            patch.object(streamlit_app, "_call_api", side_effect=_proxy_call),
            patch("services.jd_generation.jd_generator.call_gemini_structured", return_value=mock_jd),
            patch("services.jd_generation.skill_recommender.call_gemini_structured", return_value={"recommended_skills": ["Python", "FastAPI", "SQL"]}),
            patch.object(
                resume_extraction_service,
                "call_gemini_structured",
                side_effect=[
                    {"candidate_name": "Candidate Alpha", "email": "alpha@example.test", "technical_skills": ["Python", "FastAPI", "SQL"], "total_experience": 4.0},
                    {"candidate_name": "Candidate Beta", "email": "beta@example.test", "technical_skills": ["Excel"], "total_experience": 1.0},
                ],
            ),
            patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.8, "mock")),
            patch.object(
                evaluation_report_service,
                "call_gemini_structured",
                return_value={
                    "technical_skills_analysis": "Checked.",
                    "experience_analysis": "Checked.",
                    "education_analysis": "Checked.",
                    "relevant_projects": [],
                    "strengths": ["Clear resume."],
                    "potential_gaps": [],
                    "relevant_resume_evidence": ["Python FastAPI SQL"],
                    "evidence_breakdown": {"facts_in_resume": ["Skills present"], "ai_interpretations": [], "missing_or_unverified": []},
                    "gemini_evaluation_summary": "Summary ready.",
                },
            ),
        ):
            # Upload 2 resumes using approved JD and verify Steps 04-07 update automatically
            ok_up, code_up, up_body = _proxy_upload(
                "http://127.0.0.1:8000",
                mock_jd,
                [
                    {"name": "alpha.pdf", "bytes": pdf_a},
                    {"name": "beta.pdf", "bytes": pdf_b},
                ],
                {"technical_skills": 35.0, "experience": 25.0, "education": 10.0, "semantic_similarity": 20.0, "projects_and_responsibilities": 10.0},
            )
            assert ok_up and code_up == 202
            bid = up_body["batch_id"]
            st_body = {}
            for _ in range(60):
                st_body = client.get(f"/api/v1/resumes/batches/{bid}/status").json()
                if st_body["is_complete"]:
                    break
                import time
                time.sleep(0.05)

            assert st_body.get("is_complete"), f"Batch not complete: {st_body}"
            ranked = client.get(f"/api/v1/resumes/batches/{bid}/candidates").json()["ranked_candidates"]
            assert len(ranked) == 2, f"Expected 2 ranked candidates, status={st_body}"

            # Approve JD -> Batch Active -> Re-run single-page UI with active batch loaded!
            at_live = AppTest.from_file(str(app_path), default_timeout=15)
            at_live.session_state["active_upload_jd"] = mock_jd
            at_live.session_state["approved_jds"] = [{"label": "#1 Python Backend Developer", "jd": mock_jd}]
            at_live.session_state["active_batch_id"] = bid
            at_live.run()
            assert not at_live.exception, f"Loaded single-page workflow error: {at_live.exception}"

            # Trigger Shortlist / Keep for Review / Reject decisions via Step 07 controls or endpoint
            c1, c2 = ranked[0]["candidate_id"], ranked[1]["candidate_id"]
            assert client.post(f"/api/v1/resumes/candidates/{c1}/decision", json={"decision": "Shortlist"}).status_code == 200
            assert client.post(f"/api/v1/resumes/candidates/{c2}/decision", json={"decision": "Reject", "override_reason": "Missing Python stack"}).status_code == 200
            assert client.post(f"/api/v1/resumes/candidates/{c2}/decision", json={"decision": "Keep for Review", "override_reason": "Manual review requested"}).status_code == 200


@pytest.mark.parametrize(
    ("department", "jd_skill", "resume_skills", "work_lines", "expected_min_score", "expected_match_type"),
    [
        (
            "AI/ML Engineer (Example A)",
            "Machine Learning",
            ["Supervised Learning", "Unsupervised Learning", "Random Forest", "XGBoost", "Regression"],
            ["Built Random Forest and XGBoost predictive models in structured pipelines."],
            75.0,
            "subskill",
        ),
        (
            "Software Developer",
            "JavaScript",
            ["JS", "React.js", "Node.js", "HTML"],
            ["Developed frontend SPA modules in React.js and Node.js."],
            99.0,
            "alias",
        ),
        (
            "Mechanical Engineer (Example B)",
            "Mechanical Design",
            ["SolidWorks", "CATIA", "CAD", "GD&T", "3D Modelling"],
            ["Created 3D CAD mechanical assemblies with GD&T tolerances in SolidWorks."],
            75.0,
            "subskill",
        ),
        (
            "Electrical Engineer (Example D)",
            "Power Systems",
            ["Transformers", "Switchgear", "Load Flow Analysis", "Protection Systems"],
            ["Performed load flow analysis and relay coordination for 33kV switchgear."],
            75.0,
            "subskill",
        ),
        (
            "Civil Engineer",
            "Structural Engineering",
            ["STAAD.Pro", "ETABS", "Reinforced Concrete Design", "Steel Structures"],
            ["Designed RCC and structural steel pipe racks using STAAD.Pro and ETABS."],
            75.0,
            "subskill",
        ),
        (
            "HR Recruiter (Example C)",
            "Talent Acquisition",
            ["Candidate Sourcing", "Resume Screening", "Interview Coordination", "ATS"],
            ["Managed end-to-end candidate sourcing, screening, and interview coordination."],
            75.0,
            "subskill",
        ),
        (
            "Finance Analyst",
            "Financial Analysis",
            ["Budgeting", "Forecasting", "Variance Analysis", "Financial Modelling", "Microsoft Power BI"],
            ["Prepared monthly budget vs actual variance analysis and financial forecasts."],
            75.0,
            "subskill",
        ),
        (
            "Procurement Engineer",
            "Procurement and Supply Chain",
            ["Vendor Negotiation", "Commercial Bid Evaluation", "SAP Ariba", "RFQ"],
            ["Floated RFQs and led commercial bid evaluations with global vendors."],
            75.0,
            "subskill",
        ),
        (
            "Safety Engineer",
            "Risk Assessment",
            ["HAZOP", "JSA"],
            ["Identified operational hazards, evaluated their impact and implemented mitigation plans."],
            70.0,
            "subskill",
        ),
        (
            "Project Engineer",
            "Project Management",
            ["Primavera P6", "Earned Value Management", "Scheduling", "WBS"],
            ["Managed EPC schedules, baselines, and project controls in Primavera P6."],
            75.0,
            "subskill",
        ),
        (
            "Operations & Reliability",
            "Predictive Maintenance",
            [],
            ["Developed a predictive model using historical equipment sensor data to identify possible machine failures."],
            40.0,
            "contextual",
        ),
        (
            "Cross-Department Leadership",
            "Team Leadership",
            [],
            ["Managed a team of eight engineers and coordinated project deliverables across disciplines."],
            40.0,
            "contextual",
        ),
    ],
)
def test_universal_multi_department_and_four_level_matching(
    department: str,
    jd_skill: str,
    resume_skills: list[str],
    work_lines: list[str],
    expected_min_score: float,
    expected_match_type: str,
) -> None:
    jd = JobDescription(
        job_title=department,
        job_summary=f"Execute {jd_skill} responsibilities.",
        responsibilities=[f"Apply {jd_skill} across engineering or business workflows."],
        technical_skills=[jd_skill],
        mandatory_skills=[jd_skill],
        experience="3-5 years",
        qualifications=["Bachelor's degree in relevant discipline."],
    )
    resume = ExtractedResume(
        candidate_name=f"Candidate {department}",
        technical_skills=resume_skills,
        work_experience=[
            {
                "company_name": "Industrial Corp",
                "job_title": "Specialist",
                "duration_years": 4.0,
                "responsibilities": work_lines,
            }
        ],
        total_experience=4.0,
    )
    details, matched_m, missing_m, _, _, _, skill_ratio, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd, resume)
    )
    assert jd_skill in matched_m, f"{department}: expected '{jd_skill}' matched; missing={missing_m}"
    match = details.matched_skills[0]
    assert match.match_type == expected_match_type, f"{department}: got {match.match_type}"
    assert match.requirement_score >= expected_min_score
    assert match.evidence
    assert skill_ratio > 0.0


def test_negative_alias_context_gating_and_single_tool_cap() -> None:
    # 1. AutoCAD vs Autodesk AutoCAD & Power BI vs Microsoft Power BI (Alias = 100%)
    jd_aliases = JobDescription(
        job_title="CAD & BI Analyst",
        job_summary="Drafting and BI reporting.",
        responsibilities=["Build drawings and dashboards."],
        technical_skills=["Autodesk AutoCAD", "Microsoft Power BI"],
        mandatory_skills=["Autodesk AutoCAD", "Microsoft Power BI"],
        experience="2-4 years",
        qualifications=["B.E."],
    )
    res_aliases = ExtractedResume(
        candidate_name="Tool Analyst",
        technical_skills=["AutoCAD", "Power BI"],
    )
    details_a, matched_a, _, _, _, _, _, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd_aliases, res_aliases)
    )
    assert matched_a == ["Autodesk AutoCAD", "Microsoft Power BI"]
    assert all(m.match_type == "alias" and m.requirement_score == 100.0 for m in details_a.alias_matches)

    # 2. Ambiguous 'JS' MUST NOT match JavaScript when resume is Mechanical/Safety with no software context
    jd_js = JobDescription(
        job_title="Frontend Developer",
        job_summary="Build JavaScript UIs.",
        responsibilities=["Develop UI."],
        technical_skills=["JavaScript"],
        mandatory_skills=["JavaScript"],
        experience="2-4 years",
        qualifications=["B.Tech"],
    )
    res_mech_ambiguous = ExtractedResume(
        candidate_name="Mechanical Tech",
        technical_skills=["JS", "Piping", "Valve Inspection"],
    )
    # Remove Frontend Developer context by checking bare JD skill without web cue on JD side
    jd_neutral = JobDescription(
        job_title="Technical Specialist",
        job_summary="Execute assigned technical duties.",
        responsibilities=["Perform core tasks."],
        technical_skills=["JavaScript"],
        mandatory_skills=["JavaScript"],
        experience="2-4 years",
        qualifications=["Bachelor's degree"],
    )
    _, matched_amb, missing_amb, _, _, _, _, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd_neutral, res_mech_ambiguous)
    )
    assert matched_amb == []
    assert missing_amb == ["JavaScript"]

    # 3. Single tool (AutoCAD alone) MUST NOT award full Mechanical Design proficiency
    jd_mech = JobDescription(
        job_title="Mechanical Design Engineer",
        job_summary="Design mechanical systems.",
        responsibilities=["Design equipment."],
        technical_skills=["Mechanical Design"],
        mandatory_skills=["Mechanical Design"],
        experience="3-5 years",
        qualifications=["B.E. Mechanical"],
    )
    res_autocad_only = ExtractedResume(
        candidate_name="Draftsman",
        technical_skills=["AutoCAD"],
    )
    details_single, matched_s, _, _, _, _, ratio_single, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd_mech, res_autocad_only)
    )
    assert matched_s == ["Mechanical Design"]
    assert details_single.subskill_matches[0].requirement_score <= 55.0
    assert ratio_single <= 0.55

    # 4. Negative check: JD 'Java' vs Resume 'JavaScript' must NEVER match
    jd_java = JobDescription(
        job_title="Backend Java Engineer",
        job_summary="Build Java services.",
        responsibilities=["Write Java APIs."],
        technical_skills=["Java"],
        mandatory_skills=["Java"],
        experience="2-4 years",
        qualifications=["B.Tech"],
    )
    res_js_only = ExtractedResume(
        candidate_name="Frontend Dev",
        technical_skills=["JavaScript", "JS"],
    )
    details_neg, matched_neg, missing_neg, _, _, _, ratio_neg, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd_java, res_js_only)
    )
    assert matched_neg == []
    assert missing_neg == ["Java"]
    assert ratio_neg == 0.0
    assert details_neg.exact_matches == []
    assert details_neg.alias_matches == []


def test_anti_double_counting_and_unfamiliar_taxonomy_pipeline(tmp_path: Path) -> None:
    # 1. Anti-double-counting: JD requests Parent 'Machine Learning' + Children ('Random Forest', 'XGBoost') + 'Python' + 'Deep Learning'
    jd_overlap = JobDescription(
        job_title="AI Engineer",
        job_summary="Build ML and DL pipelines.",
        responsibilities=["Develop predictive models and neural networks in Python."],
        technical_skills=["Machine Learning", "Python", "Deep Learning", "Random Forest", "XGBoost"],
        mandatory_skills=["Machine Learning", "Python", "Deep Learning", "Random Forest", "XGBoost"],
        experience="2-4 years",
        qualifications=["B.Tech"],
    )
    res_overlap = ExtractedResume(
        candidate_name="Rohan Patel",
        technical_skills=["Random Forest", "XGBoost", "Regression", "Python"],
        work_experience=[
            {
                "company_name": "DataTech",
                "job_title": "Data Scientist",
                "duration_years": 3.0,
                "responsibilities": [
                    "Trained neural networks for sensor anomaly classification.",
                ],
            }
        ],
        total_experience=3.0,
    )
    details_ov, matched_ov, _, _, _, _, _, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd_overlap, res_overlap)
    )
    ml_item = next(m for m in details_ov.matched_skills if m.jd_skill == "Machine Learning")
    py_item = next(m for m in details_ov.matched_skills if m.jd_skill == "Python")
    dl_item = next(m for m in details_ov.matched_skills if m.jd_skill == "Deep Learning")
    assert ml_item.shared_evidence_adjusted is True
    assert len(details_ov.double_counting_adjustments) >= 1
    assert py_item.match_type == "exact" and py_item.requirement_score == 100.0
    assert dl_item.match_type == "contextual" and "neural networks" in dl_item.evidence.lower()
    assert len(matched_ov) == 5

    # 2. Unfamiliar JD terminology + full end-to-end PDF -> Report pipeline (Mechanical & Custom Role)
    jd_custom = JobDescription(
        job_title="Reliability Lead",
        job_summary="Drive equipment reliability.",
        responsibilities=["Lead rotating machinery fault diagnostics."],
        technical_skills=["Mechanical Design", "Rotating Machinery Diagnostics"],
        mandatory_skills=["Mechanical Design", "Rotating Machinery Diagnostics"],
        experience="3-5 years",
        qualifications=["B.E. Mechanical"],
    )
    pdf_file = tmp_path / "mech_reliability.pdf"
    pdf_file.write_bytes(
        make_text_pdf_bytes([
            "Candidate: Vikram Desai",
            "Email: vikram@example.test",
            "Skills: SolidWorks, CATIA, CAD, GD&T, 3D Modelling",
            "Work: Performed rotating machinery vibration fault diagnostics across compressor stations.",
            "Education: B.E. Mechanical Engineering 2019",
        ])
    )
    mock_ext = {
        "candidate_name": "Vikram Desai",
        "email": "vikram@example.test",
        "technical_skills": ["SolidWorks", "CATIA", "CAD", "GD&T", "3D Modelling"],
        "work_experience": [
            {
                "company_name": "Energy Plant Co",
                "job_title": "Reliability Engineer",
                "duration_years": 4.0,
                "responsibilities": [
                    "Performed rotating machinery fault diagnostics across compressor stations."
                ],
            }
        ],
        "education": [{"degree": "B.E.", "specialization": "Mechanical Engineering"}],
        "total_experience": 4.0,
    }
    mock_eval = {
        "technical_skills_analysis": "Strong Mechanical Design subskills and contextual reliability diagnostics.",
        "experience_analysis": "4 years relevant mechanical reliability experience.",
        "education_analysis": "B.E. Mechanical Engineering matches JD.",
        "relevant_projects": [],
        "strengths": ["Strong CAD/GD&T toolkit and machinery diagnostics."],
        "potential_gaps": [],
        "relevant_resume_evidence": ["SolidWorks, CATIA, GD&T; rotating machinery diagnostics."],
        "evidence_breakdown": {
            "facts_in_resume": ["SolidWorks, CATIA, GD&T listed; rotating machinery diagnostics in Work Experience."],
            "ai_interpretations": ["Subskills cover Mechanical Design cleanly."],
            "missing_or_unverified": [],
        },
        "gemini_evaluation_summary": "Strong technical alignment across Mechanical Design and machinery diagnostics.",
    }
    with (
        patch.object(resume_extraction_service, "call_gemini_structured", return_value=mock_ext),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.78, "mock")),
        patch.object(evaluation_report_service, "call_gemini_structured", return_value=mock_eval),
    ):
        _, extracted = resume_extraction_service.extract_resume_information(pdf_file)
        matching = jd_matching_service.match_resume_to_jd(jd_custom, extracted)
        report = evaluation_report_service.generate_evaluation_report(
            candidate_id="cand_mech_1",
            job_id="job_mech_1",
            filename="mech_reliability.pdf",
            approved_jd=jd_custom,
            extracted_resume=extracted,
            matching_analysis=matching,
            batch_id="batch_mech_1",
        )

    assert len(report.skill_matching_details.subskill_matches) == 1
    assert len(report.skill_matching_details.contextual_matches) == 1
    assert len(report.skill_matching_details.taxonomy_suggestions) == 1
    assert report.skill_matching_details.taxonomy_suggestions[0].status == "pending_validation"
    assert "subskill" in report.skill_coverage_summary.lower()
    assert report.overall_matching_score >= 70.0


@pytest.mark.parametrize(
    ("jd_skill", "resume_skill", "expected_classification"),
    [
        ("Machine Learning", "Machine Learning", "exact_match"),
        ("Machine Learning", "MachineLearning", "normalized_text_match"),
        ("Machine Learning", "machine learning", "exact_match"),
        ("Machine Learning", "Machine-Learning", "normalized_text_match"),
        ("Machine Learning", "Machine_Learning", "normalized_text_match"),
        ("Machine Learning", "Machine.Learning", "normalized_text_match"),
        ("Machine Learning", "  Machine\u00a0\tLearning\n ", "normalized_text_match"),
        ("Machine Learning", "Machine\u2013Learning", "normalized_text_match"),
        ("Machine Learning", "MachineLearing", "fuzzy_spelling_match"),
        ("Machine Learning", "Machin Learning", "fuzzy_spelling_match"),
        ("Python", "Pythn", "fuzzy_spelling_match"),
        ("TensorFlow", "TensorFloww", "fuzzy_spelling_match"),
        ("Data Science", "DataScience", "normalized_text_match"),
        ("Deep Learning", "DeepLearning", "normalized_text_match"),
        ("Natural Language Processing", "NaturalLanguageProcessing", "normalized_text_match"),
        ("Python Programming", "PythonProgramming", "normalized_text_match"),
        ("Power BI", "PowerBI", "normalized_text_match"),
        ("AutoCAD", "Auto CAD", "normalized_text_match"),
    ],
)
def test_spacing_punctuation_unicode_and_fuzzy_positive_cases(
    jd_skill: str,
    resume_skill: str,
    expected_classification: str,
) -> None:
    jd = JobDescription(
        job_title="Specialist Engineer",
        job_summary="Apply core engineering skills.",
        responsibilities=["Deliver projects using required tools."],
        technical_skills=[jd_skill],
        mandatory_skills=[jd_skill],
        experience="2-4 years",
        qualifications=["Bachelor degree"],
    )
    resume = ExtractedResume(
        candidate_name="Variation Candidate",
        technical_skills=[resume_skill],
    )
    details, matched_m, missing_m, _, _, _, skill_ratio, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd, resume)
    )
    assert jd_skill in matched_m, f"Expected match for {jd_skill!r} vs {resume_skill!r}; missing={missing_m}"
    item = details.matched_skills[0]
    assert item.match_classification == expected_classification
    assert item.validation_status == "validated"
    assert item.similarity_score > 0.80
    assert item.normalized_jd_skill
    assert skill_ratio > 0.80
    if expected_classification == "fuzzy_spelling_match":
        assert item.credit_weight < 1.0
        assert item.evidence_classification == "A_listed"


@pytest.mark.parametrize(
    ("jd_skill", "resume_skill"),
    [
        ("Java", "JavaScript"),
        ("C", "C++"),
        ("SQL", "NoSQL"),
        ("TensorFlow", "PyTorch"),
        ("Machine Learning", "Mechanical Engineering"),
        ("C#", "C++"),
        (".NET", "Java"),
        ("C", "D"),
        ("SQL", "SML"),
        ("Git", "Get"),
    ],
)
def test_spacing_and_fuzzy_negative_cases(jd_skill: str, resume_skill: str) -> None:
    jd = JobDescription(
        job_title="Technical Role",
        job_summary="Execute technical tasks.",
        responsibilities=["Deliver core engineering responsibilities."],
        technical_skills=[jd_skill],
        mandatory_skills=[jd_skill],
        experience="2-4 years",
        qualifications=["Bachelor degree"],
    )
    resume = ExtractedResume(
        candidate_name="Negative Check Candidate",
        technical_skills=[resume_skill],
    )
    details, matched_m, missing_m, _, _, _, skill_ratio, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd, resume)
    )
    assert matched_m == [], f"False positive match: {jd_skill!r} vs {resume_skill!r}"
    assert missing_m == [jd_skill]
    assert skill_ratio == 0.0
    assert details.requirement_evaluations[0].match_classification == "no_match"


def test_fuzzy_edge_cases_deduplication_symbols_and_end_to_end_pipeline(tmp_path: Path) -> None:
    # 1. Protected technical identifiers survive normalization cleanly
    assert candidate_scoring_service.normalize_skill_token("C++") == "c++"
    assert candidate_scoring_service.normalize_skill_token("C#") == "c#"
    assert candidate_scoring_service.normalize_skill_token(".NET") == ".net"
    assert candidate_scoring_service.normalize_skill_token("ASP.NET") == "asp.net"
    assert candidate_scoring_service.normalize_skill_token("Node.js") == "nodejs"
    assert candidate_scoring_service.normalize_skill_token("CI/CD") == "cicd"

    # 2. Deduplicate multiple spacing/casing variants cleanly; no double credit
    deduped = candidate_scoring_service.deduplicate_skills(
        ["Machine Learning", "MachineLearning", "Machine-Learning", "  machine\u00a0\tlearning  "]
    )
    assert deduped == ["Machine Learning"]

    # 3. Uncertain borderline typo gets 0 credit & marked needs_review (not overstated)
    jd_ambig = JobDescription(
        job_title="Cloud Engineer",
        job_summary="Manage cluster deployments.",
        responsibilities=["Operate Kubernetes infrastructure."],
        technical_skills=["Kubernetes"],
        mandatory_skills=["Kubernetes"],
        experience="2-4 years",
        qualifications=["B.Tech"],
    )
    # 3+ edits ("Kubernetzz") falls in borderline uncertain similarity zone -> needs_review, 0 credit
    res_ambig = ExtractedResume(candidate_name="Borderline Typo", technical_skills=["Kubernetzz"])
    details_amb, matched_amb, missing_amb, _, _, _, ratio_amb, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd_ambig, res_ambig)
    )
    assert matched_amb == []
    assert missing_amb == ["Kubernetes"]
    assert ratio_amb == 0.0
    assert len(details_amb.uncertain_skills) == 1
    assert details_amb.uncertain_skills[0].match_classification == "uncertain_match"
    assert details_amb.uncertain_skills[0].validation_status == "needs_review"

    # 4. Unfamiliar non-taxonomy skill spelling variation works cleanly without Gemini call
    jd_unfam = JobDescription(
        job_title="Offshore Engineer",
        job_summary="Route subsea cables.",
        responsibilities=["Design subsea cable routing."],
        technical_skills=["Subsea Cable Routing"],
        mandatory_skills=["Subsea Cable Routing"],
        experience="3-5 years",
        qualifications=["B.E."],
    )
    res_unfam = ExtractedResume(
        candidate_name="Offshore Specialist",
        technical_skills=["Subsea Cabl Routing"],
    )
    details_unf, matched_unf, _, _, _, _, _, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd_unfam, res_unfam)
    )
    assert matched_unf == ["Subsea Cable Routing"]
    assert details_unf.fuzzy_spelling_matches[0].match_classification == "fuzzy_spelling_match"

    # 5. Full E2E PDF -> Extraction -> Normalization & Fuzzy -> Scoring -> Evaluation Report
    jd_full = JobDescription(
        job_title="AI Engineer",
        job_summary="Develop ML systems.",
        responsibilities=["Build Machine Learning and Power BI dashboards."],
        technical_skills=["Machine Learning", "Data Science", "Power BI", "CI/CD"],
        mandatory_skills=["Machine Learning", "Data Science", "Power BI", "CI/CD"],
        experience="2-4 years",
        qualifications=["B.Tech"],
    )
    pdf_path = tmp_path / "typo_and_spacing_resume.pdf"
    pdf_path.write_bytes(
        make_text_pdf_bytes([
            "Candidate: Aditi Rao",
            "Email: aditi@example.test",
            "Skills: MachineLearing, DataScience, PowerBI, CI-CD",
            "Projects: Applied MachineLearing models on production telemetry.",
            "Education: B.Tech Computer Science 2020",
        ])
    )
    mock_ext = {
        "candidate_name": "Aditi Rao",
        "email": "aditi@example.test",
        "technical_skills": ["MachineLearing", "DataScience", "PowerBI", "CI-CD"],
        "skill_evidence": [
            {
                "original_skill_name": "MachineLearing",
                "normalized_skill_name": "",
                "evidence": "Applied MachineLearing models on production telemetry.",
                "section": "Projects",
                "evidence_type": "Project",
            }
        ],
        "education": [{"degree": "B.Tech", "specialization": "Computer Science"}],
        "total_experience": 3.0,
    }
    mock_eval = {
        "technical_skills_analysis": "Validated fuzzy spelling MachineLearing and spacing variants DataScience, PowerBI.",
        "experience_analysis": "3 years AI/DS project experience.",
        "education_analysis": "B.Tech Computer Science.",
        "relevant_projects": ["Production Telemetry ML"],
        "strengths": ["Demonstrated practical ML project work."],
        "potential_gaps": [],
        "relevant_resume_evidence": ["Applied MachineLearing models on production telemetry."],
        "evidence_breakdown": {
            "facts_in_resume": ["Projects mention MachineLearing; Skills list DataScience, PowerBI, CI-CD."],
            "ai_interpretations": ["Validated spelling variant MachineLearing -> Machine Learning."],
            "missing_or_unverified": [],
        },
        "gemini_evaluation_summary": "Strong match across normalized and validated fuzzy skills.",
    }
    with (
        patch.object(resume_extraction_service, "call_gemini_structured", return_value=mock_ext),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.82, "mock")),
        patch.object(evaluation_report_service, "call_gemini_structured", return_value=mock_eval),
    ):
        _, extracted = resume_extraction_service.extract_resume_information(pdf_path)
        matching = jd_matching_service.match_resume_to_jd(jd_full, extracted)
        report = evaluation_report_service.generate_evaluation_report(
            candidate_id="cand_e2e_typo",
            job_id="job_e2e_typo",
            filename="typo_and_spacing_resume.pdf",
            approved_jd=jd_full,
            extracted_resume=extracted,
            matching_analysis=matching,
            batch_id="batch_e2e_typo",
        )

    assert len(report.skill_matching_details.fuzzy_spelling_matches) == 1
    assert len(report.skill_matching_details.normalized_text_matches) == 3
    ml_eval = report.skill_matching_details.fuzzy_spelling_matches[0]
    assert ml_eval.jd_skill == "Machine Learning"
    assert ml_eval.resume_skill == "MachineLearing"
    assert ml_eval.match_classification == "fuzzy_spelling_match"
    assert ml_eval.evidence_classification == "B_demonstrated"
    assert "Minor spelling variation" in ml_eval.explanation
    assert report.overall_matching_score >= 85.0
