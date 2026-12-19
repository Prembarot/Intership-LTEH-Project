"""Comprehensive 25+ JD-Resume hybrid matching, DOCX/DOC extraction, cost caching, and precision/recall tests."""

import io
import json
import struct
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from schemas.jd_schema import JobDescription  # noqa: E402
from schemas.matching_schema import ScoringWeights  # noqa: E402
from schemas.resume_schema import (  # noqa: E402
    EducationEntry,
    ExtractedResume,
    ProjectEntry,
    WorkExperienceEntry,
)
from services.resume_processing import (  # noqa: E402
    candidate_scoring_service,
    evaluation_report_service,
    jd_matching_service,
    resume_extraction_service,
)
from services.resume_processing.queue_service import resume_queue_service  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_session() -> None:
    resume_queue_service.reset()
    yield
    resume_queue_service.reset()


def _make_pdf_bytes(lines: list[str]) -> bytes:
    ops = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
    for idx, line in enumerate(lines):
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
    xref = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        buf.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buf.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("latin-1"))
    return buf.getvalue()


def _make_docx_bytes(paragraphs: list[str], table_rows: list[tuple[str, str]] | None = None, header: str = "") -> bytes:
    """Build a valid OOXML .docx ZIP file in memory including header, paragraphs, and table rows."""
    p_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    t_xml = ""
    if table_rows:
        rows_xml = "".join(
            f"<w:tr><w:tc><w:p><w:r><w:t>{c1}</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>{c2}</w:t></w:r></w:p></w:tc></w:tr>"
            for c1, c2 in table_rows
        )
        t_xml = f"<w:tbl>{rows_xml}</w:tbl>"

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}{t_xml}</w:body></w:document>"
    ).encode("utf-8")

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"></Types>',
        )
        if header:
            zf.writestr(
                "word/header1.xml",
                (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    f"<w:p><w:r><w:t>{header}</w:t></w:r></w:p></w:hdr>"
                ).encode("utf-8"),
            )
        zf.writestr("word/document.xml", doc_xml)
    return out.getvalue()


def _make_rtf_doc_bytes(lines: list[str]) -> bytes:
    body = "\\par\n".join(lines)
    return f"{{\\rtf1\\ansi\n{body}\n}}".encode("latin-1")


def _make_minimal_ole2_doc_bytes(text: str, encrypted: bool = False) -> bytes:
    """Create a minimal valid 1536-byte OLE2 Compound Binary (.doc) with Header, FAT, Directory & WordDocument stream."""
    sector_size = 512
    header = bytearray(512)
    header[0:8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    struct.pack_into("<HH", header, 0x18, 0x003E, 0x0003)
    struct.pack_into("<HH", header, 0x1C, 0xFFFE, 0x0009)  # little-endian, 512-byte sectors
    struct.pack_into("<I", header, 0x2C, 1)  # 1 FAT sector (sector 0)
    struct.pack_into("<i", header, 0x30, 1)  # Dir starts at sector 1
    struct.pack_into("<I", header, 0x38, 0x1000)
    struct.pack_into("<i", header, 0x3C, -2)  # No miniFAT
    struct.pack_into("<i", header, 0x44, -2)  # No DIFAT overflow
    for idx in range(109):
        struct.pack_into("<i", header, 0x4C + idx * 4, 0 if idx == 0 else -1)

    # Sector 0: FAT
    fat = bytearray(512)
    for idx in range(128):
        val = -1
        if idx == 0:
            val = -3  # FATSEC
        elif idx == 1:
            val = -2  # Dir end
        elif idx == 2:
            val = -2  # WordDocument end (single sector)
        struct.pack_into("<i", fat, idx * 4, val)

    # WordDocument stream (Sector 2): 12-byte FIB prefix + UTF-16LE text
    fib = bytearray(32)
    if encrypted:
        struct.pack_into("<H", fib, 0x0A, 0x0100)
    stream_payload = bytes(fib) + text.encode("utf-16-le")
    word_sec = bytearray(sector_size)
    word_sec[: min(len(stream_payload), sector_size)] = stream_payload[:sector_size]

    # Sector 1: Directory entries (Root Entry + WordDocument)
    dir_sec = bytearray(512)
    root_name = "Root Entry\x00".encode("utf-16-le")
    dir_sec[0 : len(root_name)] = root_name
    struct.pack_into("<H", dir_sec, 0x40, len(root_name))
    dir_sec[0x42] = 5  # Root storage
    struct.pack_into("<i", dir_sec, 0x4C, 1)  # Child = entry 1
    struct.pack_into("<i", dir_sec, 0x74, -2)

    wd_off = 128
    wd_name = "WordDocument\x00".encode("utf-16-le")
    dir_sec[wd_off : wd_off + len(wd_name)] = wd_name
    struct.pack_into("<H", dir_sec, wd_off + 0x40, len(wd_name))
    dir_sec[wd_off + 0x42] = 2  # Stream
    struct.pack_into("<i", dir_sec, wd_off + 0x44, -1)
    struct.pack_into("<i", dir_sec, wd_off + 0x48, -1)
    struct.pack_into("<i", dir_sec, wd_off + 0x74, 2)  # Start sector 2
    struct.pack_into("<I", dir_sec, wd_off + 0x78, len(stream_payload))

    return bytes(header) + bytes(fat) + bytes(dir_sec) + bytes(word_sec)


def test_conceptual_framework_hierarchy_and_jd_interpretation() -> None:
    """Validate Examples 1, 2, 3 and Section 3 prose JD requirement decomposition."""
    # Example 1 & 3: Conceptual + Hierarchical ML matching without literal phrase
    jd_ml = JobDescription(
        job_title="AI Engineer",
        job_summary="Design ML pipelines.",
        responsibilities=["Develop predictive models and clustering workflows."],
        technical_skills=["Machine Learning"],
        mandatory_skills=["Machine Learning"],
        experience="2-4 years",
        qualifications=["B.Tech Computer Science"],
    )
    res_concepts = ExtractedResume(
        candidate_name="Concept Candidate",
        technical_skills=[
            "Supervised Learning",
            "Unsupervised Learning",
            "Classification",
            "Regression",
            "Decision Trees",
            "Random Forest",
            "Support Vector Machines",
            "K-Means Clustering",
            "Hierarchical Clustering",
            "Ensemble Learning",
            "XGBoost",
        ],
        projects=[ProjectEntry(project_name="Churn Model", technologies_used=["Random Forest", "XGBoost"])],
    )
    details_1, matched_1, missing_1, _, _, _, ratio_1, _ = candidate_scoring_service.evaluate_skills_three_level(
        jd_ml, res_concepts
    )
    assert matched_1 == ["Machine Learning"]
    assert missing_1 == []
    assert details_1.subskill_matches[0].match_type == "subskill"
    assert ratio_1 >= 0.70

    # Example 2: Framework vs Parent Deep Learning + partial TensorFlow vs PyTorch/Keras
    jd_dl = JobDescription(
        job_title="Deep Learning Engineer",
        job_summary="Build neural network pipelines.",
        responsibilities=["Train TensorFlow deep learning and NLP models in Python."],
        technical_skills=["Deep Learning", "TensorFlow", "Natural Language Processing", "Python"],
        mandatory_skills=["Deep Learning", "TensorFlow", "Natural Language Processing", "Python"],
        experience="2-4 years",
        qualifications=["B.Tech"],
    )
    res_fw = ExtractedResume(
        candidate_name="PyTorch Specialist",
        technical_skills=["Keras", "CNN", "RNN", "LSTM", "Transformers", "PyTorch", "Python Programming"],
        projects=[ProjectEntry(project_name="Transformer NLP", technologies_used=["PyTorch", "Transformers", "Python Programming"])],
    )
    details_2, matched_2, missing_2, _, _, _, _, _ = candidate_scoring_service.evaluate_skills_three_level(jd_dl, res_fw)
    assert set(["Deep Learning", "Python"]).issubset(set(matched_2))
    # PyTorch must NOT silently replace required TensorFlow, instead appear in partially_matched_skills
    assert "TensorFlow" in missing_2
    tf_partial = [p for p in details_2.partially_matched_skills if p.jd_skill == "TensorFlow"]
    assert len(tf_partial) == 1
    assert tf_partial[0].match_type == "partial_related"
    assert "PyTorch" in tf_partial[0].resume_skill

    # Section 3: Compound JD prose sentence decomposition
    jd_prose = JobDescription(
        job_title="ML Developer",
        job_summary="Experience in developing machine learning models using Python and implementing classification and regression algorithms.",
        responsibilities=[
            "Experience in developing machine learning models using Python and implementing classification and regression algorithms."
        ],
        technical_skills=["Python", "Machine Learning"],
        mandatory_skills=[
            "Experience in developing machine learning models using Python and implementing classification and regression algorithms"
        ],
        experience="2-4 years",
        qualifications=["B.Tech Computer Science"],
    )
    interpreted = candidate_scoring_service.interpret_jd_requirements(jd_prose)
    sub_low = {s.lower() for s in interpreted.subskills_extracted + interpreted.mandatory_skills}
    assert "python" in sub_low
    assert "classification" in sub_low
    assert "regression" in sub_low
    assert any("model" in c.lower() for c in interpreted.practical_competencies)


def test_context_depth_experience_mandatory_vs_preferred_scoring() -> None:
    """Validate context-backed skills outscore list-only skills & preferred misses weigh less than mandatory."""
    jd = JobDescription(
        job_title="Senior Python Engineer",
        job_summary="Build scalable REST APIs and SQL microservices.",
        responsibilities=["Develop FastAPI REST services in Python.", "Design SQL schemas."],
        technical_skills=["Python", "FastAPI", "SQL"],
        mandatory_skills=["Python", "FastAPI", "SQL"],
        preferred_skills=["Docker", "Kubernetes"],
        relevant_experience="3-5 years",
        total_experience="4-7 years",
        experience="3-5 years",
        qualifications=["Bachelor's degree in Computer Science"],
    )

    # Candidate A: Strong practical projects + work duration linking each skill
    cand_practical = ExtractedResume(
        candidate_name="Practical Engineer",
        technical_skills=["Python", "FastAPI", "SQL"],
        work_experience=[
            WorkExperienceEntry(
                job_title="Backend Engineer",
                company_name="Core Systems",
                duration_years=4.0,
                responsibilities=["Built FastAPI microservices in Python and optimized SQL queries."],
            )
        ],
        projects=[
            ProjectEntry(
                project_name="API Gateway",
                description="Async Python and FastAPI gateway backed by SQL.",
                technologies_used=["Python", "FastAPI", "SQL"],
            )
        ],
        education=[EducationEntry(degree="B.Tech", specialization="Computer Science")],
        relevant_experience_years=4.0,
        total_experience=4.0,
    )

    # Candidate B: Lists same mandatory skills + extra fluff, zero project/work proof & misses preferred
    cand_listed_only = ExtractedResume(
        candidate_name="Listed-Only Resume",
        technical_skills=["Python", "FastAPI", "SQL"],
        education=[EducationEntry(degree="B.Tech", specialization="Computer Science")],
        relevant_experience_years=4.0,
        total_experience=4.0,
    )

    # Candidate C: Practical proof of Python + FastAPI (only missing preferred vs mandatory comparison)
    cand_miss_mandatory = ExtractedResume(
        candidate_name="Missing Mandatory",
        technical_skills=["Python", "Docker", "Kubernetes"],
        work_experience=[
            WorkExperienceEntry(
                job_title="Engineer",
                duration_years=4.0,
                responsibilities=["Python automation scripting with Docker."],
            )
        ],
        education=[EducationEntry(degree="B.Tech", specialization="Computer Science")],
        relevant_experience_years=4.0,
        total_experience=4.0,
    )

    with patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.75, "mock")):
        m_practical = jd_matching_service.match_resume_to_jd(jd, cand_practical)
        m_listed = jd_matching_service.match_resume_to_jd(jd, cand_listed_only)
        m_miss_mand = jd_matching_service.match_resume_to_jd(jd, cand_miss_mandatory)

    assert m_practical.component_scores.final_match_score > m_listed.component_scores.final_match_score
    assert m_listed.component_scores.final_match_score > m_miss_mand.component_scores.final_match_score
    assert m_practical.component_scores.weights_used.certifications_and_additional == 5.0
    assert m_practical.experience_evaluation.identified_relevant_experience_years == 4.0
    # Deterministic consistency: running again gives exact identical score
    with patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.75, "mock")):
        m_practical_repeat = jd_matching_service.match_resume_to_jd(jd, cand_practical)
    assert m_practical.component_scores.final_match_score == m_practical_repeat.component_scores.final_match_score


def test_pdf_docx_doc_extraction_and_unified_batch_upload(tmp_path: Path) -> None:
    """Validate common PDF, DOCX (paragraphs+tables+header), and DOC (RTF+OLE2) extraction and mixed batch."""
    docx_bytes = _make_docx_bytes(
        paragraphs=[
            "Skills: Python, FastAPI, PostgreSQL",
            "Experience: 4 years Backend Developer at Enterprise Tech",
            "Projects: Built high-throughput REST APIs using FastAPI",
        ],
        table_rows=[("Degree", "B.Tech in Computer Science (2019)")],
        header="Rahul Verma | rahul.verma@example.com | +91 9876543210",
    )
    rtf_doc_bytes = _make_rtf_doc_bytes(
        [
            "Neha Kapoor",
            "Skills: Mechanical Design, SolidWorks, GD&T, AutoCAD",
            "Experience: 5 years Senior Mechanical Engineer",
            "Education: B.E. Mechanical Engineering",
        ]
    )
    ole2_doc_bytes = _make_minimal_ole2_doc_bytes(
        "Vikram Singh | Electrical Engineer | Power Systems, ETAP, Switchgear, 6 years experience | B.Tech Electrical"
    )
    enc_ole2_bytes = _make_minimal_ole2_doc_bytes("Locked Resume Secret Content", encrypted=True)
    pdf_bytes = _make_pdf_bytes(
        [
            "Kiran Joshi | kiran@example.com",
            "Skills: Python, FastAPI, SQL, Docker",
            "Experience: 3 years software development",
        ]
    )

    # 1. Inspect DOCX preserving header + table + paragraphs
    docx_file = tmp_path / "cand.docx"
    docx_file.write_bytes(docx_bytes)
    insp_docx = resume_extraction_service.inspect_document(docx_file)
    assert insp_docx.document_format == "docx"
    assert "rahul.verma@example.com" in insp_docx.extracted_text
    assert "B.Tech in Computer Science" in insp_docx.extracted_text
    assert "FastAPI" in insp_docx.extracted_text

    # 2. Inspect RTF & binary OLE2 .doc cleanly, reject encrypted OLE2
    rtf_file = tmp_path / "cand_rtf.doc"
    rtf_file.write_bytes(rtf_doc_bytes)
    insp_rtf = resume_extraction_service.inspect_document(rtf_file)
    assert insp_rtf.document_format == "doc"
    assert "SolidWorks" in insp_rtf.extracted_text

    ole_file = tmp_path / "cand_ole.doc"
    ole_file.write_bytes(ole2_doc_bytes)
    insp_ole = resume_extraction_service.inspect_document(ole_file)
    assert insp_ole.document_format == "doc"
    assert "ETAP" in insp_ole.extracted_text

    enc_file = tmp_path / "locked.doc"
    enc_file.write_bytes(enc_ole2_bytes)
    with pytest.raises(Exception, match="password-protected"):
        resume_extraction_service.inspect_document(enc_file)

    # 3. JD Document endpoint (/jd/parse-document) supports DOCX & DOC cleanly
    jd_docx = _make_docx_bytes(
        paragraphs=[
            "Job Title: Cloud Backend Engineer",
            "Seniority Level: Mid-Level",
            "Job Type: Full-Time",
            "Job Overview",
            "Design resilient Python microservices.",
            "Key Responsibilities",
            "- Build FastAPI REST APIs.",
            "Required Technical Skills",
            "- Python, FastAPI, SQL",
            "Experience Requirements",
            "- Relevant Experience: 2-4 years",
            "Education and Qualifications",
            "- B.Tech Computer Science",
        ]
    )
    approved_jd_str = json.dumps(
        {
            "job_title": "Backend Engineer",
            "job_summary": "Develop Python APIs.",
            "responsibilities": ["Build FastAPI APIs."],
            "technical_skills": ["Python", "FastAPI", "SQL"],
            "mandatory_skills": ["Python", "FastAPI", "SQL"],
            "experience": "2-4 years",
            "qualifications": ["B.Tech"],
        }
    )

    with TestClient(main.app) as client:
        r_jd_docx = client.post(
            "/api/v1/resumes/jd/parse-document",
            files={"file": ("cloud_jd.docx", jd_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert r_jd_docx.status_code == 200
        assert r_jd_docx.json()["source_type"] == "manual_docx"
        assert r_jd_docx.json()["jd"]["job_title"] == "Cloud Backend Engineer"

        # 4. Upload mixed batch of valid PDF + DOCX + DOC + corrupted DOCX + fake .txt together
        fake_extracted = ExtractedResume(
            candidate_name="Multi Format Candidate",
            technical_skills=["Python", "FastAPI", "SQL"],
            work_experience=[WorkExperienceEntry(job_title="Dev", duration_years=3.0, responsibilities=["Build FastAPI APIs"])],
            education=[EducationEntry(degree="B.Tech", specialization="CS")],
            total_experience=3.0,
        )
        with (
            patch.object(resume_extraction_service, "call_gemini_structured", side_effect=lambda **kw: fake_extracted.model_dump()),
            patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.82, "mock")),
            patch.object(evaluation_report_service, "call_gemini_structured", side_effect=lambda **kw: evaluation_report_service._build_fallback_narrative(
                JobDescription.model_validate(json.loads(approved_jd_str)), fake_extracted, jd_matching_service.match_resume_to_jd(JobDescription.model_validate(json.loads(approved_jd_str)), fake_extracted)
            ).model_dump()),
        ):
            r_batch = client.post(
                "/api/v1/resumes/upload",
                data={
                    "approved_jd_json": approved_jd_str,
                    "scoring_weights_json": json.dumps(
                        {
                            "categories": [
                                {"category_name": "Technical Skills", "weight": 35.0},
                                {"category_name": "Experience", "weight": 25.0},
                                {"category_name": "Education", "weight": 10.0},
                                {"category_name": "Semantic Fit", "weight": 15.0},
                                {"category_name": "Projects & Responsibilities", "weight": 15.0},
                            ]
                        }
                    ),
                },
                files=[
                    ("files", ("one.pdf", pdf_bytes, "application/pdf")),
                    ("files", ("two.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
                    ("files", ("three.doc", rtf_doc_bytes, "application/msword")),
                    ("files", ("broken.docx", b"NOT_A_ZIP_DOCX", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
                    ("files", ("bad.txt", b"not allowed", "text/plain")),
                ],
            )
            assert r_batch.status_code == 202, r_batch.text
            body = r_batch.json()
            assert body["total_uploaded"] == 3
            assert body["rejected_count"] == 2
            bid = body["batch_id"]
            for _ in range(60):
                st = client.get(f"/api/v1/resumes/batches/{bid}/status").json()
                if st["is_complete"]:
                    break
                time.sleep(0.05)
            assert st["is_complete"]
            assert st["completed"] == 3


def test_embedding_and_extraction_cache_cost_optimization(tmp_path: Path) -> None:
    """Verify SHA-256 extraction & embedding caches avoid repeated Gemini API calls."""
    # 1. Embedding cache: 1 JD + 3 resumes should trigger only 4 embedded texts (JD embedded only once!)
    jd = JobDescription(
        job_title="AI Engineer",
        job_summary="Build ML pipelines.",
        responsibilities=["Train models."],
        technical_skills=["Python", "Machine Learning"],
        mandatory_skills=["Python", "Machine Learning"],
        experience="2-4 years",
        qualifications=["B.Tech"],
    )
    resumes = [
        ExtractedResume(candidate_name=f"Cand {i}", technical_skills=["Python", "Machine Learning", f"Tool{i}"])
        for i in range(3)
    ]
    embed_calls: list[list[str]] = []

    class _FakeClient:
        class _Models:
            @staticmethod
            def embed_content(model: str, contents: list[str]):
                embed_calls.append(list(contents))
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[0.8, 0.2, 0.1 + 0.01 * idx]) for idx, _ in enumerate(contents)]
                )

        models = _Models()

    with (
        patch.object(jd_matching_service, "get_gemini_config", return_value=("fake_key", "fake_model")),
        patch.object(jd_matching_service, "create_gemini_client", return_value=_FakeClient()),
    ):
        for res in resumes:
            jd_matching_service.compute_semantic_similarity(jd, res)
        # Re-evaluating identical resume hits cache completely (0 extra embed calls)
        _, method_repeat = jd_matching_service.compute_semantic_similarity(jd, resumes[0])

    assert len(embed_calls[0]) == 2  # Call 1 embeds JD + Resume 0
    assert len(embed_calls[1]) == 1  # Call 2 embeds ONLY Resume 1 (JD cached!)
    assert len(embed_calls[2]) == 1  # Call 3 embeds ONLY Resume 2 (JD cached!)
    assert len(embed_calls) == 3  # Call 4 did ZERO API calls!
    assert "cached" in method_repeat


@pytest.mark.parametrize(
    ("department", "jd_skills", "cand_skills", "cand_work", "expected_matched", "expected_missing", "min_ratio"),
    [
        ("AI/ML", ["Machine Learning"], ["Supervised Learning", "Random Forest", "XGBoost"], ["Built XGBoost models"], ["Machine Learning"], [], 0.70),
        ("AI/ML", ["Deep Learning", "Python"], ["CNN", "LSTM", "Transformers", "Python Programming"], ["Trained CNN and Transformers in Python"], ["Deep Learning", "Python"], [], 0.70),
        ("Data Science", ["Data Science and Analytics"], ["Exploratory Data Analysis", "Pandas", "Power BI", "SQL"], ["Built Power BI dashboards"], ["Data Science and Analytics"], [], 0.70),
        ("Data Science", ["SQL", "NoSQL"], ["SQL"], ["Wrote SQL queries"], ["SQL"], ["NoSQL"], 0.40),
        ("Software Dev", ["Software Development"], ["Backend Development", "Microservices", "Git", "Docker"], ["Built microservices"], ["Software Development"], [], 0.70),
        ("Software Dev", ["Java", "RESTful API"], ["JavaScript", "React"], ["Built React frontend"], [], ["Java", "RESTful API"], 0.0),
        ("Cybersecurity", ["Cybersecurity"], ["Penetration Testing", "SIEM", "Vulnerability Assessment", "OWASP"], ["Ran SIEM and penetration testing"], ["Cybersecurity"], [], 0.70),
        ("Cybersecurity", ["Network Security"], ["Firewalls"], [], [], ["Network Security"], 0.0),
        ("Sales & Marketing", ["Sales and Marketing"], ["B2B Sales", "Lead Generation", "Salesforce"], ["Managed B2B pipeline in Salesforce"], ["Sales and Marketing"], [], 0.70),
        ("Mechanical", ["Mechanical Design"], ["SolidWorks", "CATIA", "GD&T", "3D Modelling"], ["Designed CAD assemblies"], ["Mechanical Design"], [], 0.70),
        ("Mechanical", ["Mechanical Design"], ["AutoCAD"], [], ["Mechanical Design"], [], 0.35),
        ("Electrical", ["Power Systems"], ["Switchgear", "Load Flow Analysis", "Protection Systems", "ETAP"], ["Conducted ETAP studies"], ["Power Systems"], [], 0.70),
        ("Civil", ["Structural Engineering"], ["STAAD.Pro", "ETABS", "Reinforced Concrete Design"], ["Designed RCC structures"], ["Structural Engineering"], [], 0.65),
        ("Instrumentation", ["Instrumentation and Control"], ["PLC", "SCADA", "Control Valve Sizing", "Loop Diagrams"], ["Configured PLC & SCADA"], ["Instrumentation and Control"], [], 0.70),
        ("Chemical", ["Chemical Engineering"], ["Aspen HYSYS", "Process Simulation", "HAZOP"], ["Ran HYSYS simulations"], ["Chemical Engineering"], [], 0.70),
        ("HR", ["Talent Acquisition"], ["Candidate Sourcing", "Resume Screening", "ATS", "Onboarding"], ["Sourced candidates via ATS"], ["Talent Acquisition"], [], 0.70),
        ("Finance", ["Financial Analysis"], ["Budgeting", "Forecasting", "Variance Analysis", "Power BI"], ["Led variance analysis"], ["Financial Analysis"], [], 0.70),
        ("Procurement", ["Procurement and Supply Chain"], ["Vendor Negotiation", "RFQ", "SAP Ariba"], ["Managed RFQs in SAP Ariba"], ["Procurement and Supply Chain"], [], 0.70),
        ("QA", ["Quality Assurance"], ["ISO 9001", "CAPA", "Root Cause Analysis", "Internal Audit"], ["Conducted ISO 9001 audits"], ["Quality Assurance"], [], 0.70),
        ("HSE", ["Health Safety and Environment"], ["HAZOP", "JSA", "NEBOSH", "Risk Assessment"], ["Performed HAZOP and JSA"], ["Health Safety and Environment"], [], 0.70),
        ("Project Mgmt", ["Project Management"], ["Primavera P6", "Scheduling", "Earned Value Management"], ["Controlled schedules in Primavera P6"], ["Project Management"], [], 0.70),
        ("Operations", ["Operations and Maintenance"], ["Preventive Maintenance", "Condition Monitoring", "SAP PM"], ["Led preventive maintenance"], ["Operations and Maintenance"], [], 0.70),
        ("Business Dev", ["Business Development"], ["Tender Management", "Proposal Preparation", "CRM"], ["Prepared commercial proposals"], ["Business Development"], [], 0.65),
        ("DevOps", ["DevOps", "C++"], ["Docker", "Kubernetes", "Terraform", "C"], ["Operated Kubernetes & C code"], ["DevOps"], ["C++"], 0.35),
        ("Typography Safety", ["Machine Learning", "TensorFlow"], ["MachineLearing", "PyTorch"], ["Deployed ML pipeline"], ["Machine Learning"], ["TensorFlow"], 0.40),
    ],
)
def test_25_cross_department_precision_recall_and_fp_benchmark(
    department: str,
    jd_skills: list[str],
    cand_skills: list[str],
    cand_work: list[str],
    expected_matched: list[str],
    expected_missing: list[str],
    min_ratio: float,
) -> None:
    """25-case multi-department precision/recall/false-positive benchmark matrix."""
    jd = JobDescription(
        job_title=f"{department} Specialist",
        job_summary=f"Apply {', '.join(jd_skills)}.",
        responsibilities=[f"Deliver {s} outcomes." for s in jd_skills],
        technical_skills=jd_skills,
        mandatory_skills=jd_skills,
        experience="3-5 years",
        qualifications=["Bachelor's degree"],
    )
    resume = ExtractedResume(
        candidate_name=f"{department} Candidate",
        technical_skills=cand_skills,
        work_experience=[
            WorkExperienceEntry(
                job_title=f"{department} Engineer",
                duration_years=3.0,
                responsibilities=cand_work,
            )
        ] if cand_work else [],
        total_experience=3.0,
    )
    details, matched_m, missing_m, _, _, _, ratio, _ = (
        candidate_scoring_service.evaluate_skills_three_level(jd, resume)
    )
    # Zero false positives, zero false negatives vs manual expectations
    assert set(matched_m) == set(expected_matched), f"{department}: got matched={matched_m}, expected={expected_matched}"
    assert set(missing_m) == set(expected_missing), f"{department}: got missing={missing_m}, expected={expected_missing}"
    assert ratio >= min_ratio
    assert details.jd_required_skills == jd_skills


def _make_real_python_docx_bytes(lines: list[str], table_rows: list[tuple[str, str]] | None = None, header_text: str = "") -> bytes:
    """Create a real Microsoft Word (.docx) document using python-docx."""
    import docx

    doc = docx.Document()
    if header_text:
        doc.sections[0].header.paragraphs[0].text = header_text
    for line in lines:
        doc.add_paragraph(line)
    if table_rows:
        tbl = doc.add_table(rows=len(table_rows), cols=2)
        for idx, (c1, c2) in enumerate(table_rows):
            tbl.cell(idx, 0).text = c1
            tbl.cell(idx, 1).text = c2
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_pymupdf_and_python_docx_cross_format_equivalence_and_20_mixed_batch(tmp_path: Path) -> None:
    """Verify PDF (PyMuPDF), DOCX (python-docx), and DOC routing, format equivalence, and 20-resume mixed batch."""
    import docx as real_docx  # noqa: F401
    import fitz as real_fitz  # noqa: F401

    shared_lines = [
        "Siddharth Nair | siddharth.nair@example.com | +91 9820012345",
        "Skills: Python, FastAPI, SQL, Machine Learning",
        "Experience: 4 years Senior Python Backend Engineer building FastAPI APIs and SQL queries.",
        "Projects: Built predictive ML service with Python and FastAPI.",
        "Education: B.Tech in Computer Science",
    ]
    pdf_doc = _make_pdf_bytes(shared_lines)
    docx_doc = _make_real_python_docx_bytes(
        shared_lines[1:],
        table_rows=[("Degree", "B.Tech in Computer Science")],
        header_text=shared_lines[0],
    )
    rtf_doc = _make_rtf_doc_bytes(shared_lines)

    p_pdf = tmp_path / "same.pdf"
    p_docx = tmp_path / "same.docx"
    p_doc = tmp_path / "same.doc"
    p_pdf.write_bytes(pdf_doc)
    p_docx.write_bytes(docx_doc)
    p_doc.write_bytes(rtf_doc)

    insp_pdf = resume_extraction_service.inspect_document(p_pdf)
    insp_docx = resume_extraction_service.inspect_document(p_docx)
    insp_doc = resume_extraction_service.inspect_document(p_doc)

    assert insp_pdf.document_format == "pdf"
    assert insp_docx.document_format == "docx"
    assert insp_doc.document_format == "doc"
    for insp in (insp_pdf, insp_docx, insp_doc):
        assert "Siddharth Nair" in insp.extracted_text
        assert "FastAPI" in insp.extracted_text
        assert "B.Tech in Computer Science" in insp.extracted_text

    # Reject mismatched format masquerading with wrong extension (e.g., PDF renamed to .docx)
    mismatched_docx = tmp_path / "fake.docx"
    mismatched_docx.write_bytes(pdf_doc)
    with pytest.raises(Exception, match="PDF content"):
        resume_extraction_service.inspect_document(mismatched_docx)

    approved_jd_dict = {
        "job_title": "Python AI Engineer",
        "job_summary": "Build FastAPI and ML services in Python and SQL.",
        "responsibilities": ["Develop FastAPI APIs and SQL pipelines in Python."],
        "technical_skills": ["Python", "FastAPI", "SQL", "Machine Learning"],
        "mandatory_skills": ["Python", "FastAPI", "SQL", "Machine Learning"],
        "relevant_experience": "3-5 years",
        "total_experience": "4-6 years",
        "experience": "3-5 years",
        "qualifications": ["B.Tech in Computer Science"],
    }
    approved_jd = JobDescription.model_validate(approved_jd_dict)
    approved_jd_str = json.dumps(approved_jd_dict)

    def _mock_gemini_from_prompt(prompt: str, **_kw):
        # Return identical structured schema regardless of source document format based on extracted facts
        return {
            "candidate_name": "Siddharth Nair" if "Siddharth" in prompt else "Batch Candidate",
            "email": "siddharth.nair@example.com" if "Siddharth" in prompt else "cand@example.com",
            "technical_skills": ["Python", "FastAPI", "SQL", "Machine Learning"],
            "work_experience": [
                {
                    "job_title": "Senior Python Backend Engineer",
                    "duration_years": 4.0,
                    "responsibilities": ["Built FastAPI APIs and SQL queries in Python."],
                }
            ],
            "projects": [
                {
                    "project_name": "ML Service",
                    "description": "Predictive ML service",
                    "technologies_used": ["Python", "FastAPI", "Machine Learning"],
                }
            ],
            "education": [{"degree": "B.Tech", "specialization": "Computer Science"}],
            "relevant_experience_years": 4.0,
            "total_experience": 4.0,
        }

    with (
        patch.object(resume_extraction_service, "call_gemini_structured", side_effect=_mock_gemini_from_prompt),
        patch.object(jd_matching_service, "compute_semantic_similarity", return_value=(0.86, "mock")),
        patch.object(
            evaluation_report_service,
            "call_gemini_structured",
            side_effect=lambda **kw: evaluation_report_service._build_fallback_narrative(
                approved_jd,
                ExtractedResume(candidate_name="Siddharth Nair", technical_skills=["Python", "FastAPI", "SQL", "Machine Learning"]),
                jd_matching_service.match_resume_to_jd(
                    approved_jd,
                    ExtractedResume(candidate_name="Siddharth Nair", technical_skills=["Python", "FastAPI", "SQL", "Machine Learning"]),
                ),
            ).model_dump(),
        ),
    ):
        # 1. Identical resume profile in PDF, DOCX, DOC yields consistent standardized ExtractedResume & identical scores
        _, ext_pdf = resume_extraction_service.extract_resume_information(p_pdf)
        _, ext_docx = resume_extraction_service.extract_resume_information(p_docx)
        _, ext_doc = resume_extraction_service.extract_resume_information(p_doc)
        assert ext_pdf.technical_skills == ext_docx.technical_skills == ext_doc.technical_skills
        score_pdf = jd_matching_service.match_resume_to_jd(approved_jd, ext_pdf).component_scores.final_match_score
        score_docx = jd_matching_service.match_resume_to_jd(approved_jd, ext_docx).component_scores.final_match_score
        score_doc = jd_matching_service.match_resume_to_jd(approved_jd, ext_doc).component_scores.final_match_score
        assert score_pdf == score_docx == score_doc

        # 2. Full 20-resume mixed batch (7 PDF + 7 DOCX + 6 DOC) + 21-file cap check
        mixed_20: list[tuple[str, tuple[str, bytes, str]]] = []
        for idx in range(20):
            tag = f"Candidate {idx:02d}"
            lines = [
                f"{tag} | cand{idx:02d}@example.com",
                f"Skills: Python, FastAPI, SQL, Machine Learning (ref {idx})",
                f"Experience: {2 + (idx % 4)} years Python FastAPI Engineer",
                "Education: B.Tech in Computer Science",
            ]
            if idx < 7:
                blob = _make_pdf_bytes(lines)
                mixed_20.append(("files", (f"r_{idx:02d}.pdf", blob, "application/pdf")))
            elif idx < 14:
                blob = _make_real_python_docx_bytes(lines)
                mixed_20.append(
                    ("files", (f"r_{idx:02d}.docx", blob, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"))
                )
            else:
                blob = _make_rtf_doc_bytes(lines)
                mixed_20.append(("files", (f"r_{idx:02d}.doc", blob, "application/msword")))

        with TestClient(main.app) as client:
            # 21 files -> rejected cleanly
            valid_w_str = json.dumps(
                {
                    "categories": [
                        {"category_name": "Technical Skills", "weight": 35.0},
                        {"category_name": "Experience", "weight": 25.0},
                        {"category_name": "Education", "weight": 10.0},
                        {"category_name": "Semantic Fit", "weight": 15.0},
                        {"category_name": "Projects & Responsibilities", "weight": 15.0},
                    ]
                }
            )
            r_21 = client.post(
                "/api/v1/resumes/upload",
                data={"approved_jd_json": approved_jd_str, "scoring_weights_json": valid_w_str},
                files=mixed_20 + [("files", ("extra_21.pdf", _make_pdf_bytes(["Overflow 21 Python FastAPI " * 4]), "application/pdf"))],
            )
            assert r_21.status_code == 422

            # 20 mixed PDF + DOCX + DOC -> 202 Accepted and all 20 complete & rank
            r_20 = client.post(
                "/api/v1/resumes/upload",
                data={"approved_jd_json": approved_jd_str, "scoring_weights_json": valid_w_str},
                files=mixed_20,
            )
            assert r_20.status_code == 202, r_20.text
            b20 = r_20.json()
            assert b20["total_uploaded"] == 20
            bid = b20["batch_id"]
            st = {}
            for _ in range(80):
                st = client.get(f"/api/v1/resumes/batches/{bid}/status").json()
                if st["is_complete"]:
                    break
                time.sleep(0.05)
            assert st["is_complete"]
            assert st["completed"] == 20
            assert st["failed"] == 0
            ranked = client.get(f"/api/v1/resumes/batches/{bid}/candidates").json()["ranked_candidates"]
            assert len(ranked) == 20
            scores = [c["match_score"] for c in ranked]
            assert scores == sorted(scores, reverse=True)
