"""Module 1 regression tests ensuring Module 2 additions preserve Module 1 behavior."""

import sys
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from schemas.jd_schema import JDGenerateRequest  # noqa: E402
from services.jd_generation import jd_generator, skill_recommender  # noqa: E402

client = TestClient(main.app)


def test_module1_status_and_docs() -> None:
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200


def test_module1_skill_recommendation_and_jd_workflow() -> None:
    with patch.object(
        skill_recommender,
        "call_gemini_structured",
        return_value={"recommended_skills": ["Python", "FastAPI", "SQL", "REST API"]},
    ):
        rec = client.post("/recommend-skills", json={"job_title": "Python Developer"})
        assert rec.status_code == 200
        assert rec.json()["recommended_skills"] == ["Python", "FastAPI", "SQL", "REST API"]

    req = JDGenerateRequest(
        job_title="Python Backend Developer",
        skills=["Python", "FastAPI", "SQL", "REST API"],
        relevant_experience={"min_years": 3, "max_years": 5},
        total_experience={"min_years": 5, "max_years": 7},
        job_type="Full-Time",
    )
    mock_jd = {
        "job_title": "Python Backend Developer",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "relevant_experience": "3-5 years",
        "total_experience": "5-7 years",
        "job_overview": "Python Backend Developer building FastAPI and SQL services.",
        "job_summary": "Build scalable REST APIs in Python and FastAPI.",
        "responsibilities": ["Develop REST APIs using FastAPI."],
        "core_skills": ["Python: Core language.", "FastAPI: Web API framework."],
        "technical_skills": ["Python", "FastAPI", "SQL", "REST API"],
        "mandatory_skills": ["Python", "FastAPI"],
        "preferred_skills": ["SQL"],
        "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-7 years",
        "experience_details": "3-5 years backend experience.",
        "qualifications": ["Bachelor's degree in Computer Science or a related discipline."],
    }
    with patch.object(jd_generator, "call_gemini_structured", return_value=mock_jd):
        gen = client.post("/generate-jd", json=req.model_dump())
        assert gen.status_code == 200
        data = gen.json()["data"]
        assert "qualifications_source" not in data

    edit = client.put("/job-description", json=data)
    assert edit.status_code == 200
    approve = client.post("/approve-jd", json=edit.json()["data"])
    assert approve.status_code == 200
    assert approve.json()["status"] == "approved"


def test_module1_input_validation_and_duplicate_skills() -> None:
    # 1. Empty / non-alphanumeric job title
    r_empty = client.post("/recommend-skills", json={"job_title": "   "})
    assert r_empty.status_code == 422
    assert r_empty.json()["success"] is False

    r_sym = client.post("/recommend-skills", json={"job_title": "---!"})
    assert r_sym.status_code == 422

    # 2. Invalid experience ranges (min > max, total < relevant, > 60)
    bad_range = client.post(
        "/generate-jd",
        json={
            "job_title": "Python Developer",
            "skills": ["Python"],
            "relevant_experience": {"min_years": 5, "max_years": 3},
            "total_experience": {"min_years": 6, "max_years": 8},
            "job_type": "Full-Time",
        },
    )
    assert bad_range.status_code == 422

    bad_total = client.post(
        "/generate-jd",
        json={
            "job_title": "Python Developer",
            "skills": ["Python"],
            "relevant_experience": {"min_years": 4, "max_years": 6},
            "total_experience": {"min_years": 2, "max_years": 4},
            "job_type": "Full-Time",
        },
    )
    assert bad_total.status_code == 422

    # 3. Duplicate skills deduplicated cleanly & missing optional education allowed
    req = JDGenerateRequest(
        job_title="Python Developer",
        skills=["Python", "python", "FastAPI", "FASTAPI"],
        relevant_experience={"min_years": 2, "max_years": 4},
        total_experience={"min_years": 3, "max_years": 5},
        job_type="Contract",
    )
    assert req.skills == ["Python", "FastAPI"]
    assert req.education_qualifications == []


def test_module1_gemini_timeout_rate_limit_invalid_json_and_incomplete_jd() -> None:
    req_payload = {
        "job_title": "Data Engineer",
        "skills": ["Python", "SQL"],
        "relevant_experience": {"min_years": 2, "max_years": 4},
        "total_experience": {"min_years": 3, "max_years": 6},
        "job_type": "Full-Time",
    }

    # 1. Gemini Timeout -> retries MAX_GEMINI_ATTEMPTS then returns 504 safely
    class _FakeTimeoutClient:
        class models:
            @staticmethod
            def generate_content(**kwargs):
                raise httpx.ReadTimeout("timed out reading https://generativelanguage.googleapis.com")

    with (
        patch.object(jd_generator, "get_gemini_config", return_value=("AIzaFakeSecretKey1234567890", "gemini-3.5-flash-lite")),
        patch.object(jd_generator, "create_gemini_client", return_value=_FakeTimeoutClient()),
        patch.object(jd_generator.time, "sleep", return_value=None),
    ):
        r_timeout = client.post("/generate-jd", json=req_payload)
        assert r_timeout.status_code == 504
        assert r_timeout.json()["success"] is False
        assert "AIza" not in r_timeout.text

    # 2. Gemini Rate Limit (429) -> retries then returns 429 cleanly
    class _Fake429Error(jd_generator.genai_errors.APIError):
        def __init__(self):
            self.code = 429
            self.status = "RESOURCE_EXHAUSTED"
            self.message = "Quota exceeded"

    class _Fake429Client:
        calls = 0

        class models:
            @staticmethod
            def generate_content(**kwargs):
                _Fake429Client.calls += 1
                raise _Fake429Error()

    with (
        patch.object(jd_generator, "get_gemini_config", return_value=("AIzaFakeKey123456789012345", "gemini-3.5-flash-lite")),
        patch.object(jd_generator, "create_gemini_client", return_value=_Fake429Client()),
        patch.object(jd_generator.time, "sleep", return_value=None),
    ):
        r_429 = client.post("/generate-jd", json=req_payload)
        assert r_429.status_code == 429
        assert _Fake429Client.calls == jd_generator.MAX_GEMINI_ATTEMPTS

    # 3. Permanent Auth Error (401) -> fails immediately WITHOUT wasting retries
    class _Fake401Error(jd_generator.genai_errors.APIError):
        def __init__(self):
            self.code = 401
            self.status = "UNAUTHENTICATED"
            self.message = "API_KEY_INVALID"

    class _Fake401Client:
        calls = 0

        class models:
            @staticmethod
            def generate_content(**kwargs):
                _Fake401Client.calls += 1
                raise _Fake401Error()

    with (
        patch.object(jd_generator, "get_gemini_config", return_value=("AIzaFakeKey123456789012345", "gemini-3.5-flash-lite")),
        patch.object(jd_generator, "create_gemini_client", return_value=_Fake401Client()),
    ):
        r_401 = client.post("/generate-jd", json=req_payload)
        assert r_401.status_code == 401
        assert _Fake401Client.calls == 1

    # 4. Empty Gemini response & Invalid JSON
    class _EmptyResp:
        text = "   "

    class _InvalidJsonResp:
        text = "{bad json"

    with (
        patch.object(jd_generator, "get_gemini_config", return_value=("AIzaFakeKey123456789012345", "gemini-3.5-flash-lite")),
        patch.object(jd_generator, "execute_gemini_call", return_value=_EmptyResp()),
    ):
        r_empty = client.post("/generate-jd", json=req_payload)
        assert r_empty.status_code == 502

    with (
        patch.object(jd_generator, "get_gemini_config", return_value=("AIzaFakeKey123456789012345", "gemini-3.5-flash-lite")),
        patch.object(jd_generator, "execute_gemini_call", return_value=_InvalidJsonResp()),
    ):
        r_bad_json = client.post("/generate-jd", json=req_payload)
        assert r_bad_json.status_code == 502

    # 5. Incomplete generated JD (empty responsibilities / empty summary) -> 502
    with patch.object(
        jd_generator,
        "call_gemini_structured",
        return_value={"job_title": "Data Engineer", "job_summary": "", "responsibilities": []},
    ):
        r_inc = client.post("/generate-jd", json=req_payload)
        assert r_inc.status_code == 502

    # 6. Invalid JD approval (missing job_type / experience) -> 422
    r_bad_approve = client.post(
        "/approve-jd",
        json={
            "job_title": "Data Engineer",
            "job_summary": "Summary here",
            "responsibilities": ["Build pipelines"],
            "technical_skills": ["Python"],
            "mandatory_skills": ["Python"],
            "experience": "3-5 years",
            "qualifications": ["B.Tech"],
        },
    )
    assert r_bad_approve.status_code == 422
    assert r_bad_approve.json()["success"] is False

    # 7. Standardized 404 for unknown route
    r_404 = client.get("/non-existent-route")
    assert r_404.status_code == 404
    assert r_404.json()["success"] is False
