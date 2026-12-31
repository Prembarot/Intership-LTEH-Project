"""Tests for separated Common JD-Based (Option 1) and Candidate-Specific (Option 2) Interview Questions."""

import sys
import threading
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from schemas.jd_schema import JobDescription  # noqa: E402
from schemas.matching_schema import ScoringWeights  # noqa: E402
from schemas.report_schema import HRDecisionRecord  # noqa: E402
from schemas.resume_schema import (  # noqa: E402
    EducationEntry,
    ExtractionQualityInfo,
    ExtractedResume,
    ProjectEntry,
    WorkExperienceEntry,
)
from schemas.upload_schema import UploadedResumeJob  # noqa: E402
from services.interview_assistant.candidate_question_service import (  # noqa: E402
    candidate_question_service,
)
from services.interview_assistant.common_jd_question_service import (  # noqa: E402
    common_jd_question_service,
)
from services.jd_generation import jd_generator  # noqa: E402
from services.jd_generation.jd_generator import JDGeneratorError  # noqa: E402
from services.resume_processing.queue_service import resume_queue_service  # noqa: E402


def _make_ai_jd() -> JobDescription:
    return JobDescription.model_validate(
        {
            "job_title": "AI Engineer",
            "seniority_level": "Mid-Level",
            "job_type": "Full-Time",
            "relevant_experience": "2-4 years",
            "total_experience": "3-6 years",
            "job_overview": "Design production ML, LLM, RAG, and FastAPI systems in Python.",
            "job_summary": "Build ML, Deep Learning, LLM/RAG, SQL, and FastAPI services.",
            "responsibilities": [
                "Design and deploy machine learning models and RAG pipelines.",
                "Build scalable FastAPI inference APIs backed by PostgreSQL/SQL.",
                "Monitor model drift and optimize preprocessing workflows.",
            ],
            "technical_skills": ["Python", "Machine Learning", "LLMs", "RAG", "FastAPI", "SQL"],
            "mandatory_skills": ["Python", "Machine Learning", "FastAPI"],
            "preferred_skills": ["RAG", "SQL"],
            "experience": "Relevant Experience: 2-4 years; Total Professional Experience: 3-6 years",
            "qualifications": ["Bachelor's degree in Computer Science or AI/ML."],
        }
    )


def _make_backend_jd() -> JobDescription:
    return JobDescription.model_validate(
        {
            "job_title": "Java Microservices Developer",
            "seniority_level": "Senior",
            "job_type": "Full-Time",
            "relevant_experience": "4-7 years",
            "total_experience": "5-8 years",
            "job_overview": "Architect Java Spring Boot microservices and Kafka pipelines.",
            "job_summary": "Build Java microservices with Spring Boot and Kafka.",
            "responsibilities": ["Design Spring Boot microservices and event-driven APIs."],
            "technical_skills": ["Java", "Spring Boot", "Kafka", "PostgreSQL"],
            "mandatory_skills": ["Java", "Spring Boot"],
            "preferred_skills": ["Kafka"],
            "experience": "Relevant Experience: 4-7 years; Total Professional Experience: 5-8 years",
            "qualifications": ["Bachelor's degree in Computer Science."],
        }
    )


def _default_weights() -> ScoringWeights:
    return ScoringWeights.model_validate(
        {
            "categories": [
                {"category_name": "Technical Skills", "weight": 35.0},
                {"category_name": "Experience", "weight": 25.0},
                {"category_name": "Education", "weight": 10.0},
                {"category_name": "Semantic Similarity", "weight": 20.0},
                {"category_name": "Projects & Responsibilities", "weight": 10.0},
            ]
        }
    )


def _reset_all() -> None:
    resume_queue_service.reset()
    common_jd_question_service.reset()
    candidate_question_service.reset()


def _seed_batch_with_two_shortlisted_candidates() -> tuple[str, str, str, str]:
    _reset_all()
    jd = _make_ai_jd()
    jobs = [
        UploadedResumeJob(
            job_id="job_cand_a",
            candidate_id="cand_a",
            batch_id="batch_shared_1",
            filename="cand_a.pdf",
            file_size_bytes=2048,
            sha256_hash="hash_cand_a",
            temp_file_path="memory://cand_a.pdf",
            status="completed",
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:01+00:00",
        ),
        UploadedResumeJob(
            job_id="job_cand_b",
            candidate_id="cand_b",
            batch_id="batch_shared_1",
            filename="cand_b.pdf",
            file_size_bytes=2048,
            sha256_hash="hash_cand_b",
            temp_file_path="memory://cand_b.pdf",
            status="completed",
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:01+00:00",
        ),
    ]
    batch = resume_queue_service.register_batch(
        batch_id="batch_shared_1",
        approved_jd=jd,
        jobs=jobs,
        weights=_default_weights(),
    )

    rec_a = resume_queue_service.get_candidate("cand_a")
    rec_a.extracted_resume = ExtractedResume(
        candidate_name="Aarav Mehta",
        technical_skills=["Python", "FastAPI", "FAISS", "XGBoost"],
        work_experience=[
            WorkExperienceEntry(
                company_name="TechHydro AI",
                job_title="ML Engineer",
                duration_years=3.0,
                responsibilities=["Deployed FastAPI inference services and automated retraining."],
            )
        ],
        projects=[
            ProjectEntry(
                project_name="Enterprise RAG Assistant",
                description="Built chunking, hybrid retrieval, and FastAPI inference endpoints.",
                technologies_used=["Python", "FastAPI", "FAISS"],
                candidate_contribution="Designed chunking strategy and latency benchmarking.",
            ),
            ProjectEntry(
                project_name="Equipment Failure Predictor",
                description="Trained XGBoost models on noisy industrial sensor logs.",
                technologies_used=["Python", "XGBoost", "SQL"],
                candidate_contribution="Implemented missing-value imputation and precision-recall tuning.",
            ),
        ],
        education=[EducationEntry(degree="B.Tech", specialization="Computer Science")],
        total_experience=3.0,
    )

    rec_b = resume_queue_service.get_candidate("cand_b")
    rec_b.extracted_resume = ExtractedResume(
        candidate_name="Diya Rao",
        technical_skills=["Python", "PyTorch", "Kafka", "PostgreSQL"],
        work_experience=[
            WorkExperienceEntry(
                company_name="FinStream Systems",
                job_title="Backend AI Developer",
                duration_years=4.0,
                responsibilities=["Built real-time anomaly scoring pipelines using PyTorch and Kafka."],
            )
        ],
        projects=[
            ProjectEntry(
                project_name="Realtime Fraud Detector",
                description="Low-latency streaming fraud classification using PyTorch and Kafka.",
                technologies_used=["Python", "PyTorch", "Kafka", "PostgreSQL"],
                candidate_contribution="Architected feature store windows and model serving service.",
            ),
        ],
        education=[EducationEntry(degree="M.Tech", specialization="Data Science")],
        total_experience=4.0,
    )

    for cid, score in (("cand_a", 89.0), ("cand_b", 86.0)):
        resume_queue_service.save_hr_decision(
            HRDecisionRecord(
                candidate_id=cid,
                ai_recommendation="Strong Match",
                ai_matching_score=score,
                hr_decision="Shortlist",
                is_manual_override=False,
                override_reason="Shortlisted for panel interview.",
                decision_timestamp="2026-12-31T00:05:00+00:00",
                worker_identifier="hr_lead",
            )
        )
    return batch.batch_id, batch.jd_signature, "cand_a", "cand_b"


def _fake_common_jd_payload(title: str = "AI Engineer") -> dict:
    if "Java" in title:
        return {
            "questions": [
                {
                    "question_id": 1,
                    "question": "How do you design idempotent Spring Boot consumers for Kafka partitions?",
                    "topic": "APIs & Messaging",
                    "difficulty": "Hard",
                    "related_skill": "Kafka",
                    "expected_answer_points": ["Offset commits", "Idempotency keys", "Dead letter topics"],
                    "follow_up_questions": ["How would you handle consumer rebalance storms?"],
                }
            ]
        }
    return {
        "questions": [
            {
                "question_id": 1,
                "question": "How would you design a RAG indexing pipeline for hybrid dense and sparse retrieval?",
                "topic": "Generative AI & RAG",
                "difficulty": "Medium",
                "related_skill": "RAG",
                "expected_answer_points": ["Chunking strategy", "Hybrid scoring", "Metadata filtering"],
                "follow_up_questions": ["How do you measure retrieval recall vs precision?"],
            },
            {
                "question_id": 2,
                "question": "What strategies reduce FastAPI latency for synchronous CPU-heavy ML model inference?",
                "topic": "APIs & Backend Development",
                "difficulty": "Hard",
                "related_skill": "FastAPI",
                "expected_answer_points": ["Worker processes", "Threadpool offloading", "Request batching"],
                "follow_up_questions": ["When would you separate model serving into its own worker?"],
            },
            {
                "question_id": 3,
                "question": "How do you detect and mitigate data drift and concept drift in production ML models?",
                "topic": "Machine Learning",
                "difficulty": "Medium",
                "related_skill": "Machine Learning",
                "expected_answer_points": ["Feature distribution monitoring", "PSI/KS tests", "Retraining triggers"],
                "follow_up_questions": ["How do you validate a candidate replacement model before rollout?"],
            },
            {
                "question_id": 4,
                "question": "How would you index and optimize analytical SQL queries over high-volume prediction logs?",
                "topic": "SQL & Databases",
                "difficulty": "Easy",
                "related_skill": "SQL",
                "expected_answer_points": ["Composite B-tree indexes", "Partitioning", "EXPLAIN ANALYZE"],
                "follow_up_questions": ["When can extra indexes slow down writes?"],
            },
        ]
    }


def _fake_candidate_a_payload() -> dict:
    return {
        "questions": [
            {
                "question_id": 1,
                # Deliberate duplicate of Option 1 Common JD Question #1 -> formatter must filter it out!
                "question": "How would you design a RAG indexing pipeline for hybrid dense and sparse retrieval?",
                "category": "Resume-Based",
                "difficulty": "Medium",
                "related_skill": "RAG",
                "related_project": None,
                "expected_answer_points": ["Chunking"],
                "follow_up_questions": [],
            },
            {
                "question_id": 2,
                "question": "In Enterprise RAG Assistant, why did you pick your chunking strategy and how did you benchmark FAISS latency?",
                "category": "Project-Based",
                "difficulty": "Medium",
                "related_skill": "FAISS",
                "related_project": "Enterprise RAG Assistant",
                "expected_answer_points": ["Chunk overlap", "Index type selection", "p95 latency"],
                "follow_up_questions": ["What degraded retrieval quality most in practice?"],
            },
            {
                "question_id": 3,
                "question": "In Equipment Failure Predictor, how did your imputation handle missing industrial sensor windows without leakage?",
                "category": "Project-Based",
                "difficulty": "Hard",
                "related_skill": "XGBoost",
                "related_project": "Equipment Failure Predictor",
                "expected_answer_points": ["Train/test split isolation", "Time-ordered imputation"],
                "follow_up_questions": ["Why XGBoost over logistic regression here?"],
            },
            {
                "question_id": 4,
                "question": "At TechHydro AI, what triggered your automated retraining jobs and how were bad models prevented from deploying?",
                "category": "Resume-Based",
                "difficulty": "Medium",
                "related_skill": "Python",
                "related_project": None,
                "expected_answer_points": ["Validation gates", "Metric thresholds", "Rollback"],
                "follow_up_questions": ["How did you log retraining lineage?"],
            },
        ]
    }


def _fake_candidate_b_payload() -> dict:
    return {
        "questions": [
            {
                "question_id": 1,
                "question": "In Realtime Fraud Detector, how did you design PyTorch inference to keep up with Kafka event throughput?",
                "category": "Project-Based",
                "difficulty": "Hard",
                "related_skill": "PyTorch",
                "related_project": "Realtime Fraud Detector",
                "expected_answer_points": ["Micro-batching", "Async consumers", "State windowing"],
                "follow_up_questions": ["How did you handle late-arriving transactions?"],
            },
            {
                "question_id": 2,
                "question": "During your role at FinStream Systems, how did you model streaming features in PostgreSQL without blocking writes?",
                "category": "Resume-Based",
                "difficulty": "Medium",
                "related_skill": "PostgreSQL",
                "related_project": None,
                "expected_answer_points": ["Connection pooling", "Indexed lookups", "Async batch upserts"],
                "follow_up_questions": ["What bottlenecks appeared at peak traffic?"],
            },
        ]
    }


def test_option1_common_jd_questions_shared_cached_regenerated_and_isolated_by_jd() -> None:
    """Option 1 generates once per JD version, shares identically across Candidate A & B, and separates distinct JDs."""
    batch_id, jd_id, _cand_a, _cand_b = _seed_batch_with_two_shortlisted_candidates()
    client = TestClient(main.app)
    prompts_seen: list[str] = []

    def fake_gemini(*, prompt: str, response_schema, temperature: float = 0.25):
        prompts_seen.append(prompt)
        if "Java Microservices Developer" in prompt:
            return _fake_common_jd_payload("Java Microservices Developer")
        return _fake_common_jd_payload("AI Engineer")

    with patch.object(jd_generator, "call_gemini_structured", side_effect=fake_gemini) as mock_g:
        # 1. Listing & status before generation triggers 0 Gemini calls
        list_res = client.get("/interview/common/jds")
        assert list_res.status_code == 200
        assert len(list_res.json()["jds"]) == 1
        assert list_res.json()["jds"][0]["has_common_questions"] is False

        assert client.get(f"/interview/common/{jd_id}").status_code == 404
        assert client.get(f"/interview/common/{jd_id}/status").json()["status"] == "not_generated"
        assert mock_g.call_count == 0

        # 2. Explicit click -> Generate Common JD Questions once
        gen_res = client.post(
            "/interview/common/generate",
            json={"jd_id": jd_id, "batch_id": batch_id},
        )
        assert gen_res.status_code == 200
        body = gen_res.json()
        assert body["cached"] is False
        assert body["jd_id"] == jd_id
        assert body["version"] == 1
        assert body["total_questions"] == 4
        assert mock_g.call_count == 1
        # Prompt must contain ONLY JD details — NEVER candidate names/projects!
        assert "Aarav Mehta" not in prompts_seen[0]
        assert "Enterprise RAG Assistant" not in prompts_seen[0]
        assert "Realtime Fraud Detector" not in prompts_seen[0]
        for q in body["questions"]:
            assert "evaluation_objective" not in q
            assert "resume_evidence" not in q
            assert "related_project" not in q

        # 3. Candidate A and Candidate B both view Common JD questions via GET -> identical question set, 0 Gemini calls
        view_a = client.get(f"/interview/common/{jd_id}")
        view_b = client.get(f"/interview/common/{jd_id}")
        assert view_a.status_code == 200 and view_b.status_code == 200
        assert view_a.json()["question_set_id"] == view_b.json()["question_set_id"]
        assert view_a.json()["questions"] == view_b.json()["questions"]
        assert view_a.json()["cached"] is True
        assert mock_g.call_count == 1

        # 4. Repeat POST without regenerate=True returns cached v1 -> 0 Gemini calls
        repeat = client.post("/interview/common/generate", json={"jd_id": jd_id})
        assert repeat.status_code == 200
        assert repeat.json()["cached"] is True
        assert mock_g.call_count == 1

        # 5. Unconfirmed regeneration -> 422; confirmed regeneration -> v2 (1 new call)
        assert (
            client.post(
                "/interview/common/generate",
                json={"jd_id": jd_id, "regenerate": True, "confirm_regenerate": False},
            ).status_code
            == 422
        )
        assert mock_g.call_count == 1

        regen = client.post(
            "/interview/common/generate",
            json={"jd_id": jd_id, "regenerate": True, "confirm_regenerate": True},
        )
        assert regen.status_code == 200
        assert regen.json()["version"] == 2
        assert regen.json()["previous_versions_count"] == 1
        assert mock_g.call_count == 2

        # 6. A different JD has its own separate JD version and common question set
        java_res = client.post(
            "/interview/common/generate",
            json={"approved_jd": _make_backend_jd().model_dump()},
        )
        assert java_res.status_code == 200
        java_body = java_res.json()
        assert java_body["jd_id"] != jd_id
        assert "Kafka" in java_body["questions"][0]["question"]
        assert mock_g.call_count == 3


def test_option2_candidate_specific_personalized_no_overlap_and_isolated() -> None:
    """Option 2 personalizes per candidate (Resume + Project only), deduplicates Common JD questions, and isolates A vs B."""
    batch_id, jd_id, cand_a, cand_b = _seed_batch_with_two_shortlisted_candidates()
    client = TestClient(main.app)
    prompts_seen: list[str] = []

    def fake_gemini(*, prompt: str, response_schema, temperature: float = 0.25):
        prompts_seen.append(prompt)
        if "COMMON JD-BASED QUESTIONS" in prompt:
            return _fake_common_jd_payload("AI Engineer")
        if "Aarav Mehta" in prompt:
            return _fake_candidate_a_payload()
        return _fake_candidate_b_payload()

    with patch.object(jd_generator, "call_gemini_structured", side_effect=fake_gemini) as mock_g:
        # First generate Option 1 Common JD questions so Option 2 tests deduplication against them
        c_res = client.post("/interview/common/generate", json={"jd_id": jd_id, "batch_id": batch_id})
        assert c_res.status_code == 200
        common_questions_set = {q["question"] for q in c_res.json()["questions"]}
        assert mock_g.call_count == 1

        # Candidate A & B before Option 2 generation -> 404, 0 new calls
        assert client.get(f"/interview/candidate/{cand_a}").status_code == 404
        assert client.get(f"/interview/candidate/{cand_b}").status_code == 404
        assert mock_g.call_count == 1

        # Generate for Candidate A
        res_a = client.post("/interview/candidate/generate", json={"candidate_id": cand_a, "batch_id": batch_id})
        assert res_a.status_code == 200
        body_a = res_a.json()
        assert mock_g.call_count == 2
        # Duplicate Common JD question injected in fake payload was stripped!
        a_qs = {q["question"] for q in body_a["questions"]}
        assert a_qs.isdisjoint(common_questions_set)
        assert {q["category"] for q in body_a["questions"]} == {"Project-Based", "Resume-Based"}
        assert {q["related_project"] for q in body_a["questions"] if q["related_project"]} == {
            "Enterprise RAG Assistant",
            "Equipment Failure Predictor",
        }
        assert body_a["category_distribution"]["Project-Based"] == 2
        assert body_a["category_distribution"]["Resume-Based"] == 1
        # Candidate B details were NEVER injected into Candidate A's prompt
        assert "Diya Rao" not in prompts_seen[-1]
        assert "Realtime Fraud Detector" not in prompts_seen[-1]

        # Generate for Candidate B
        res_b = client.post("/interview/candidate/generate", json={"candidate_id": cand_b, "batch_id": batch_id})
        assert res_b.status_code == 200
        body_b = res_b.json()
        assert mock_g.call_count == 3
        b_projects = {q["related_project"] for q in body_b["questions"] if q["related_project"]}
        assert b_projects == {"Realtime Fraud Detector"}
        assert "Aarav Mehta" not in prompts_seen[-1]
        assert "Enterprise RAG Assistant" not in prompts_seen[-1]

        # Cached GET retrieval for both -> 0 extra Gemini calls
        assert client.get(f"/interview/candidate/{cand_a}").json()["cached"] is True
        assert client.get(f"/interview/candidate/{cand_b}").json()["cached"] is True
        assert mock_g.call_count == 3


def test_guards_concurrency_no_projects_and_error_handling() -> None:
    """Verify shortlist gate, zero-project no-fabrication, concurrent 409 lock, and Gemini error mapping."""
    _reset_all()
    jd = _make_ai_jd()
    jobs = [
        UploadedResumeJob(
            job_id="j_pend",
            candidate_id="cand_pending",
            batch_id="b_err",
            filename="pend.pdf",
            file_size_bytes=1024,
            sha256_hash="h_pend",
            temp_file_path="memory://pend.pdf",
            status="completed",
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:01+00:00",
        ),
        UploadedResumeJob(
            job_id="j_np",
            candidate_id="cand_noproj",
            batch_id="b_err",
            filename="np.pdf",
            file_size_bytes=1024,
            sha256_hash="h_np",
            temp_file_path="memory://np.pdf",
            status="completed",
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:01+00:00",
        ),
        UploadedResumeJob(
            job_id="j_conc",
            candidate_id="cand_conc",
            batch_id="b_err",
            filename="conc.pdf",
            file_size_bytes=1024,
            sha256_hash="h_conc",
            temp_file_path="memory://conc.pdf",
            status="completed",
            created_at="2026-12-31T00:00:00+00:00",
            updated_at="2026-12-31T00:00:01+00:00",
        ),
    ]
    resume_queue_service.register_batch("b_err", jd, jobs, _default_weights())

    for cid, projs in (
        ("cand_pending", []),
        ("cand_noproj", []),
        ("cand_conc", [ProjectEntry(project_name="Doc Classifier", description="NLP", technologies_used=["Python"])]),
    ):
        rec = resume_queue_service.get_candidate(cid)
        rec.extracted_resume = ExtractedResume(
            candidate_name=f"Cand {cid}",
            technical_skills=["Python", "FastAPI"],
            projects=projs,
        )
        if cid != "cand_pending":
            resume_queue_service.save_hr_decision(
                HRDecisionRecord(
                    candidate_id=cid,
                    ai_recommendation="Good Match",
                    ai_matching_score=80.0,
                    hr_decision="Shortlist",
                    is_manual_override=False,
                    override_reason="OK",
                    decision_timestamp="2026-12-31T00:02:00+00:00",
                    worker_identifier="hr",
                )
            )

    client = TestClient(main.app)

    # Not shortlisted & unknown candidate
    assert client.post("/interview/candidate/generate", json={"candidate_id": "unknown"}).status_code == 404
    assert client.post("/interview/candidate/generate", json={"candidate_id": "cand_pending"}).status_code == 409

    # Zero-project resume -> scrubs Project-Based cleanly and emits warning
    with patch.object(jd_generator, "call_gemini_structured", return_value=_fake_candidate_a_payload()):
        np_res = client.post("/interview/candidate/generate", json={"candidate_id": "cand_noproj"})
        assert np_res.status_code == 200
        np_body = np_res.json()
        assert np_body["category_distribution"].get("Project-Based", 0) == 0
        assert all(q["related_project"] is None for q in np_body["questions"])
        assert any("no listed projects" in w.lower() for w in np_body["warnings"])

    # Simultaneous duplicate Option 2 requests -> 409 lock
    entered = threading.Event()
    release = threading.Event()

    def slow_gemini(**_kwargs):
        entered.set()
        release.wait(timeout=3.0)
        return _fake_candidate_b_payload()

    out: list[int] = []

    def t_fn():
        out.append(client.post("/interview/candidate/generate", json={"candidate_id": "cand_conc"}).status_code)

    with patch.object(jd_generator, "call_gemini_structured", side_effect=slow_gemini):
        th = threading.Thread(target=t_fn)
        th.start()
        assert entered.wait(timeout=2.0)
        r_dup = client.post("/interview/candidate/generate", json={"candidate_id": "cand_conc"})
        assert r_dup.status_code == 409
        release.set()
        th.join(timeout=3.0)
        assert out == [200]

    # Rate limit error propagated cleanly
    with patch.object(
        jd_generator,
        "call_gemini_structured",
        side_effect=JDGeneratorError("Gemini API quota or rate limit exceeded.", status_code=429, is_retryable=True),
    ):
        assert client.post("/interview/common/generate", json={"batch_id": "b_err"}).status_code == 429


def test_streamlit_separated_common_and_candidate_sections() -> None:
    """Streamlit renders Section A & B independently, makes 0 auto POSTs, and explicitly triggers each option once."""
    from urllib.parse import urlparse

    import httpx
    from streamlit.testing.v1 import AppTest

    calls: list[tuple[str, str]] = []
    common_store: dict[str, dict] = {}
    cand_store: dict[str, dict] = {}
    jd_id = "jd_sig_ui_123456"

    sample_jd_item = {
        "jd_id": jd_id,
        "jd_version": "jd_jd_sig_ui_12",
        "job_title": "AI Engineer",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "batch_ids": ["batch_ui_1"],
        "has_common_questions": False,
        "question_set_id": None,
        "total_questions": 0,
        "generation_status": "not_generated",
        "version": 0,
        "generated_at": None,
    }
    sample_ranked = [
        {
            "rank": 1,
            "candidate_id": "cand_ui_1",
            "candidate_name": "Meera Nair",
            "email": "meera@example.com",
            "filename": "meera.pdf",
            "match_score": 91.0,
            "matching_skills": ["Python", "FastAPI"],
            "missing_skills": [],
            "ai_recommendation": "Strong Match",
            "processing_status": "completed",
            "category_scores": [],
            "hr_decision": {
                "candidate_id": "cand_ui_1",
                "ai_recommendation": "Strong Match",
                "ai_matching_score": 91.0,
                "hr_decision": "Shortlist",
                "is_manual_override": False,
                "override_reason": "Top candidate",
                "decision_timestamp": "2026-12-31T00:00:00+00:00",
                "worker_identifier": "hr_1",
            },
        }
    ]
    sample_status = {
        "batch_id": "batch_ui_1",
        "jd_title": "AI Engineer",
        "total_uploaded": 1,
        "pending": 0,
        "processing": 0,
        "text_extracted": 0,
        "extraction_failed": 0,
        "matching": 0,
        "needs_review": 0,
        "completed": 1,
        "failed": 0,
        "is_complete": True,
        "jobs": [],
    }
    sample_report = {
        "success": True,
        "report": {
            "candidate_info": {"candidate_name": "Meera Nair"},
            "overall_matching_score": 91.0,
            "ai_recommendation": "Strong Match",
            "component_scores": {
                "technical_skills_score": 32.0,
                "experience_score": 23.0,
                "education_score": 9.0,
                "semantic_similarity_score": 18.0,
                "projects_and_responsibilities_score": 9.0,
                "weights_used": {
                    "technical_skills": 35,
                    "experience": 25,
                    "education": 10,
                    "semantic_similarity": 20,
                    "projects_and_responsibilities": 10,
                },
                "category_scores": [],
            },
            "skill_matching_details": {"matched_skills": [], "missing_skills": []},
            "extraction_quality": {"pdf_type": "text_based", "extraction_status": "good", "char_count": 1200},
        },
    }

    def fake_httpx_request(self, method: str, url: str, **kwargs):
        path = urlparse(url).path
        calls.append((method, path))
        if path == "/api/v1/resumes/batches":
            return httpx.Response(200, json=[sample_status])
        if path == "/api/v1/resumes/batches/batch_ui_1/status":
            return httpx.Response(200, json=sample_status)
        if path == "/api/v1/resumes/batches/batch_ui_1/candidates":
            return httpx.Response(200, json={"ranked_candidates": sample_ranked, "failed_candidates": []})
        if path == "/api/v1/resumes/candidates/cand_ui_1":
            return httpx.Response(200, json={"extracted_resume": {"candidate_name": "Meera Nair"}})
        if path == "/api/v1/resumes/candidates/cand_ui_1/report":
            return httpx.Response(200, json=sample_report)
        if path == "/interview/common/jds":
            return httpx.Response(200, json={"success": True, "jds": [sample_jd_item]})
        if path == f"/interview/common/{jd_id}" and method == "GET":
            if jd_id in common_store:
                return httpx.Response(200, json=common_store[jd_id])
            return httpx.Response(404, json={"error": "Not generated"})
        if path == "/interview/common/generate" and method == "POST":
            resp = {
                "success": True,
                "message": "Generated 4 common JD questions.",
                "question_set_id": "qset_jd_1",
                "jd_id": jd_id,
                "jd_version": "jd_jd_sig_ui_12",
                "job_title": "AI Engineer",
                "generated_at": "2026-12-31T00:10:00+00:00",
                "version": 1,
                "previous_versions_count": 0,
                "cached": False,
                "generation_status": "completed",
                "total_questions": 4,
                "topic_distribution": {"Generative AI & RAG": 1, "APIs & Backend Development": 1},
                "warnings": [],
                "questions": _fake_common_jd_payload("AI Engineer")["questions"],
            }
            common_store[jd_id] = resp
            return httpx.Response(200, json=resp)
        if path == "/interview/candidate/cand_ui_1" and method == "GET":
            if "cand_ui_1" in cand_store:
                return httpx.Response(200, json=cand_store["cand_ui_1"])
            return httpx.Response(404, json={"error": "Not generated"})
        if path == "/interview/candidate/generate" and method == "POST":
            resp = {
                "success": True,
                "message": "Generated 3 candidate questions.",
                "question_set_id": "qset_cand_ui_1",
                "candidate_id": "cand_ui_1",
                "candidate_name": "Meera Nair",
                "jd_id": jd_id,
                "jd_version": "jd_jd_sig_ui_12",
                "job_title": "AI Engineer",
                "generated_at": "2026-12-31T00:11:00+00:00",
                "version": 1,
                "previous_versions_count": 0,
                "cached": False,
                "generation_status": "completed",
                "total_questions": 3,
                "category_distribution": {"Resume-Based": 1, "Project-Based": 2},
                "warnings": [],
                "questions": [q for q in _fake_candidate_a_payload()["questions"] if q["question_id"] != 1],
            }
            cand_store["cand_ui_1"] = resp
            return httpx.Response(200, json=resp)
        if path == "/debug/traces":
            return httpx.Response(200, json={"enabled": False, "traces": []})
        return httpx.Response(200, json={"status": "healthy"})

    app_path = ROOT_DIR / "streamlit_app.py"
    with patch.object(httpx.Client, "request", fake_httpx_request):
        at = AppTest.from_file(str(app_path), default_timeout=20)
        at.run()
        assert not at.exception
        # Zero automatic POSTs when opening Step 07
        assert ("POST", "/interview/common/generate") not in calls
        assert ("POST", "/interview/candidate/generate") not in calls

        # Click Option 1: Generate Common JD Questions
        btn_common = next(b for b in at.button if b.key == f"btn_gen_common_jd_{jd_id}")
        btn_common.click().run()
        assert not at.exception
        assert calls.count(("POST", "/interview/common/generate")) == 1
        assert ("POST", "/interview/candidate/generate") not in calls

        # Click Option 2: Generate Candidate-Specific Questions
        btn_cand = next(b for b in at.button if b.key == "btn_gen_interview_cand_ui_1")
        btn_cand.click().run()
        assert not at.exception
        assert calls.count(("POST", "/interview/candidate/generate")) == 1

        md_blob = "\n".join(m.value for m in at.markdown)
        assert "Option 1: Common JD-Based Interview Questions" in md_blob
        assert "Option 2: Candidate-Specific Interview Questions" in md_blob
        assert "1. Resume-Based Questions" in md_blob
        assert "2. Project-Based Questions" in md_blob
        assert "Enterprise RAG Assistant" in md_blob
        assert "Equipment Failure Predictor" in md_blob
        assert "Evaluation Objective" not in md_blob
        assert "Resume Evidence:" not in md_blob
