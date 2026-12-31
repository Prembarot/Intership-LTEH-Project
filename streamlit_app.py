"""Single Continuous Workflow UI for L&T Energy Hydrocarbon — Recruitment Assistant.

Unified one-page Streamlit application (no sidebar navigation) sequentially connecting:
01. DASHBOARD
02. JOB DESCRIPTION GENERATION (Module 1)
03. RESUME UPLOAD (Module 2)
04. PROCESSING DASHBOARD (Module 2)
05. CANDIDATE RANKING (Module 2)
06. CANDIDATE EVALUATION (Module 2)
07. HR SHORTLISTING (Module 2)

All business logic resides in the FastAPI backend. Temporary session data is stored
in-memory and in OS temporary files only (no database).
"""

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from schemas.matching_schema import normalize_category_name_key  # noqa: E402
from services.jd_generation.jd_generator import (  # noqa: E402
    format_jd_document,
    sanitize_error_message,
    sync_jd_from_document,
)
from services.resume_processing.upload_service import (  # noqa: E402
    DEFAULT_MAX_FILE_SIZE_MB,
    UploadValidationError,
    parse_approved_jd_input,
)

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_SECONDS = 120.0
MAX_BATCH_FILES = 20
MAX_FILE_SIZE_BYTES = DEFAULT_MAX_FILE_SIZE_MB * 1024 * 1024

JOB_TYPE_OPTIONS = [
    "Full-Time",
    "Part-Time",
    "Contract",
    "Internship",
    "Temporary",
    "Freelance",
]

SAMPLE_APPROVED_JDS: dict[str, dict[str, Any]] = {
    "Python Backend Developer (Sample)": {
        "job_title": "Python Backend Developer",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "relevant_experience": "3-5 years",
        "total_experience": "5-7 years",
        "job_overview": (
            "Full-Time Python Backend Developer responsible for designing and maintaining "
            "REST APIs using Python, FastAPI, and relational SQL databases."
        ),
        "job_summary": "Develop scalable Python backend APIs with FastAPI and SQL.",
        "responsibilities": [
            "Design, build, and maintain RESTful APIs using Python and FastAPI.",
            "Write and optimize relational SQL queries and database schemas.",
            "Write automated tests and maintain code quality.",
        ],
        "core_skills": [
            "Python: Core backend language.",
            "FastAPI: API development framework.",
            "SQL: Relational database querying.",
            "REST API: HTTP service design.",
        ],
        "technical_skills": ["Python", "FastAPI", "SQL", "REST API"],
        "mandatory_skills": ["Python", "FastAPI", "SQL", "REST API"],
        "preferred_skills": ["Docker"],
        "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-7 years",
        "experience_details": "3-5 years relevant Python backend experience.",
        "qualifications": [
            "Bachelor's degree in Computer Science, Software Engineering, or a related discipline."
        ],
    }
}


# =============================================================================
# API & Shared Helpers
# =============================================================================


def _call_api(
    method: str,
    base_url: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[bool, int | None, Any]:
    """Send a JSON HTTP request to the FastAPI backend."""
    clean_base = base_url.strip().rstrip("/")
    if not clean_base.startswith(("http://", "https://")):
        return (
            False,
            None,
            {"message": "Invalid Backend URL.", "error": "URL must start with http:// or https://"},
        )

    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            response = client.request(
                method=method,
                url=f"{clean_base}{endpoint}",
                json=payload,
                params=params,
            )
    except httpx.ConnectError:
        return (
            False,
            None,
            {
                "message": "Backend server is unreachable.",
                "error": f"Could not connect to {clean_base}. Please start Uvicorn first.",
            },
        )
    except httpx.TimeoutException:
        return (
            False,
            None,
            {"message": "Request timed out.", "error": "Backend took too long to respond."},
        )
    except httpx.HTTPError as exc:
        return False, None, {"message": "HTTP error.", "error": str(exc)}

    try:
        data = response.json()
    except ValueError:
        return (
            False,
            response.status_code,
            {"message": "Non-JSON response", "error": f"HTTP {response.status_code}"},
        )

    is_ok = 200 <= response.status_code < 300
    if isinstance(data, dict) and data.get("success", True) is False:
        is_ok = False
    return is_ok, response.status_code, data


def _mime_for_doc_filename(filename: str) -> str:
    low = filename.lower()
    if low.endswith(".docx"):
        return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    if low.endswith(".doc"):
        return "application/msword"
    return "application/pdf"


def _upload_batch_api(
    base_url: str,
    approved_jd: dict[str, Any],
    staged_files: list[dict[str, Any]],
    weights: dict[str, float],
) -> tuple[bool, int | None, dict[str, Any]]:
    """Send multipart batch resume upload request (PDF, DOCX, DOC) to Module 2."""
    url = f"{base_url.strip().rstrip('/')}/api/v1/resumes/upload"
    multipart = [
        ("files", (item["name"], item["bytes"], _mime_for_doc_filename(item["name"])))
        for item in staged_files
    ]
    form_data = {
        "approved_jd_json": json.dumps(approved_jd),
        "scoring_weights_json": json.dumps(weights),
    }
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = client.post(url, data=form_data, files=multipart)
        body = resp.json() if resp.content else {}
        if not isinstance(body, dict):
            return False, resp.status_code, {"message": "Unexpected server response."}
        ok = 200 <= resp.status_code < 300 and body.get("success", True) is not False
        return ok, resp.status_code, body
    except httpx.ConnectError:
        return False, None, {"message": f"Backend server unreachable at {base_url}."}
    except Exception as exc:  # noqa: BLE001
        return False, None, {"message": "Upload failed", "error": str(exc)}


def _upload_jd_file_api(
    base_url: str,
    endpoint: str,
    filename: str,
    file_bytes: bytes,
    mime_type: str,
    form_fields: dict[str, str] | None = None,
) -> tuple[bool, int | None, dict[str, Any]]:
    """Upload a JD PDF or JSON file to the backend ingestion endpoint."""
    url = f"{base_url.strip().rstrip('/')}{endpoint}"
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = client.post(
                url,
                data=form_fields or {},
                files={"file": (filename, file_bytes, mime_type)},
            )
        body = resp.json() if resp.content else {}
        if not isinstance(body, dict):
            return False, resp.status_code, {"message": "Unexpected server response."}
        ok = 200 <= resp.status_code < 300 and body.get("success", True) is not False
        return ok, resp.status_code, body
    except httpx.ConnectError:
        return False, None, {"message": f"Backend server unreachable at {base_url}."}
    except httpx.TimeoutException:
        return False, None, {"message": "JD parsing timed out.", "error": "Backend took too long to parse JD."}
    except Exception as exc:  # noqa: BLE001
        return False, None, {"message": "JD file upload failed", "error": str(exc)}


def _show_api_error(status_code: int | None, body: Any) -> None:
    if isinstance(body, dict):
        prefix = f"HTTP {status_code} — " if status_code is not None else ""
        msg = sanitize_error_message(body.get("message", "Request failed."))
        detail = sanitize_error_message(body.get("error", body.get("detail", "Unknown error.")))
        st.error(f"{prefix}{msg} Details: {detail}")
    else:
        st.error(f"HTTP {status_code}: {sanitize_error_message(body)}")


def _split_csv(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _deduplicate_skills(skills: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        cleaned = skill.strip()
        if cleaned and cleaned.lower() not in seen:
            unique.append(cleaned)
            seen.add(cleaned.lower())
    return unique


def _stage_badge(label: str, state: str) -> None:
    """Render an inline workflow stage header and clear status indicator."""
    if state == "Completed":
        st.success(f"{label} — Status: Completed")
    elif state == "In Progress":
        st.info(f"{label} — Status: In Progress")
    else:
        st.caption(f"{label} — Status: Not Started")


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "backend_url": DEFAULT_BACKEND_URL,
        # Module 1 state
        "generated_jds_count": 0,
        "approved_jds": [],
        "active_upload_jd": None,
        "current_jd": None,
        "jd_document_text": "",
        "is_editing": False,
        "last_generate_payload": None,
        "approved_response": None,
        "jd_version": 0,
        "last_status_msg": None,
        "recommended_skills": [],
        "last_recommended_title": "",
        "recommend_error": None,
        "selected_skills": [],
        "skills_multiselect": [],
        "manual_skill_input": "",
        # Module 2 state
        "scoring_weight_rows": [
            {"id": idx, "category_name": "", "weight": None}
            for idx in range(5)
        ],
        "next_weight_row_id": 5,
        "removed_pdf_names": set(),
        "pending_external_jd": None,
        "pending_external_jd_meta": None,
        "ext_jd_editing": False,
        "ext_jd_doc_text": "",
        "last_jd_pdf_hash": None,
        "last_jd_json_hash": None,
        "active_batch_id": None,
        "last_upload_jobs": [],
        "last_upload_rejected": [],
        "selected_candidate_eval_id": None,
        "selected_candidate_hr_id": None,
        "decision_feedback": None,
        "retry_feedback": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _register_approved_jd(jd_dict: dict[str, Any]) -> None:
    """Persist approved JD in session state and pass directly into Step 03."""
    title = jd_dict.get("job_title", "Untitled JD")
    seniority = jd_dict.get("seniority_level") or "Mid-Level"
    jtype = jd_dict.get("job_type") or ""
    idx = len(st.session_state["approved_jds"]) + 1
    label = f"#{idx} — {title} ({seniority}, {jtype})".strip(", ")
    st.session_state["approved_jds"].append({"label": label, "jd": jd_dict})
    st.session_state["active_upload_jd"] = jd_dict


# =============================================================================
# Step 01: Dashboard
# =============================================================================


def _load_session_snapshot(backend_url: str) -> dict[str, Any]:
    """Fetch live session batch and candidate summary data from Module 2 APIs."""
    snapshot: dict[str, Any] = {
        "backend_connected": False,
        "connection_error": None,
        "batches": [],
        "total_resumes": 0,
        "processed_resumes": 0,
        "pending_resumes": 0,
        "shortlisted": 0,
        "rejected": 0,
        "review_kept": 0,
        "any_completed_candidates": False,
    }
    ok_b, code_b, batches_data = _call_api("GET", backend_url, "/api/v1/resumes/batches")
    if not ok_b or not isinstance(batches_data, list):
        if isinstance(batches_data, dict):
            snapshot["connection_error"] = batches_data.get("error") or batches_data.get("message")
        else:
            snapshot["connection_error"] = f"Backend returned unexpected status ({code_b})."
        return snapshot

    snapshot["backend_connected"] = True
    snapshot["batches"] = batches_data

    for batch in batches_data:
        snapshot["total_resumes"] += batch.get("total_uploaded", 0)
        completed_cnt = batch.get("completed", 0) + batch.get("needs_review", 0)
        failed_cnt = batch.get("failed", 0) + batch.get("extraction_failed", 0)
        pending_cnt = (
            batch.get("pending", 0)
            + batch.get("processing", 0)
            + batch.get("text_extracted", 0)
            + batch.get("matching", 0)
        )
        snapshot["processed_resumes"] += completed_cnt + failed_cnt
        snapshot["pending_resumes"] += pending_cnt
        if completed_cnt > 0:
            snapshot["any_completed_candidates"] = True

        bid = batch.get("batch_id")
        if bid:
            ok_c, _, c_body = _call_api(
                "GET", backend_url, f"/api/v1/resumes/batches/{bid}/candidates"
            )
            if ok_c and isinstance(c_body, dict):
                for cand in c_body.get("ranked_candidates", []) + c_body.get("failed_candidates", []):
                    dec = cand.get("hr_decision")
                    if isinstance(dec, dict):
                        val = dec.get("hr_decision")
                        if val == "Shortlist":
                            snapshot["shortlisted"] += 1
                        elif val == "Reject":
                            snapshot["rejected"] += 1
                        elif val == "Keep for Review":
                            snapshot["review_kept"] += 1

    return snapshot


def render_step_01_dashboard(backend_url: str, snapshot: dict[str, Any]) -> None:
    st.subheader("01. DASHBOARD")

    total_jds_generated = st.session_state["generated_jds_count"]
    approved_jds_count = len(st.session_state["approved_jds"])

    jd_state = (
        "Completed"
        if st.session_state["active_upload_jd"] is not None
        else ("In Progress" if st.session_state["current_jd"] is not None else "Not Started")
    )
    upload_state = (
        "Completed"
        if st.session_state.get("active_batch_id")
        else ("In Progress" if st.session_state["active_upload_jd"] is not None else "Not Started")
    )

    active_batch = None
    if st.session_state.get("active_batch_id"):
        for b in snapshot["batches"]:
            if b.get("batch_id") == st.session_state["active_batch_id"]:
                active_batch = b
                break

    queue_state = (
        "Completed"
        if active_batch and active_batch.get("is_complete")
        else ("In Progress" if active_batch else "Not Started")
    )
    ranking_state = (
        "Completed"
        if active_batch and (active_batch.get("completed", 0) + active_batch.get("needs_review", 0)) > 0
        else ("In Progress" if active_batch else "Not Started")
    )
    eval_state = ranking_state
    hr_total_decided = snapshot["shortlisted"] + snapshot["rejected"] + snapshot["review_kept"]
    hr_state = (
        "Completed"
        if hr_total_decided > 0
        else ("In Progress" if snapshot["any_completed_candidates"] else "Not Started")
    )

    with st.container(border=True):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("JDs Generated (Session)", total_jds_generated)
        m2.metric("Approved JDs", approved_jds_count)
        m3.metric("Total Resumes Uploaded", snapshot["total_resumes"])
        m4.metric("Resumes Processed", snapshot["processed_resumes"])

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Resumes Pending", snapshot["pending_resumes"])
        m6.metric("Candidates Shortlisted", snapshot["shortlisted"])
        m7.metric("Candidates Rejected", snapshot["rejected"])
        m8.metric("Kept for Review", snapshot["review_kept"])

        st.markdown("**Current Workflow Status:**")
        st.dataframe(
            [
                {"Stage": "02. Job Description Generation", "Status": jd_state},
                {"Stage": "03. Resume Upload", "Status": upload_state},
                {"Stage": "04. Processing Dashboard", "Status": queue_state},
                {"Stage": "05. Candidate Ranking", "Status": ranking_state},
                {"Stage": "06. Candidate Evaluation", "Status": eval_state},
                {"Stage": "07. HR Shortlisting", "Status": hr_state},
            ],
            use_container_width=True,
            hide_index=True,
        )


# =============================================================================
# Step 02: Job Description Generation (Module 1)
# =============================================================================


def _fetch_skill_recommendations(backend_url: str, job_title: str) -> None:
    cleaned_title = job_title.strip()
    if len(cleaned_title) < 2:
        st.session_state["recommended_skills"] = []
        st.session_state["last_recommended_title"] = ""
        st.session_state["recommend_error"] = (
            "Enter at least 2 characters in Job Title to get AI skill recommendations."
        )
        return

    with st.spinner(f"Recommending skills for {cleaned_title}..."):
        ok, status_code, body = _call_api(
            "POST", backend_url, "/recommend-skills", payload={"job_title": cleaned_title}
        )

    st.session_state["last_recommended_title"] = cleaned_title.lower()
    if ok and isinstance(body, dict) and isinstance(body.get("recommended_skills"), list):
        st.session_state["recommended_skills"] = _deduplicate_skills(
            [str(s) for s in body["recommended_skills"]]
        )
        st.session_state["recommend_error"] = None
    else:
        detail = body.get("error") or body.get("message") or "Skill service unavailable."
        prefix = f"HTTP {status_code}: " if status_code is not None else ""
        st.session_state["recommend_error"] = (
            f"{prefix}{detail} You can still add skills manually below."
        )


def _on_skills_multiselect_change() -> None:
    st.session_state["selected_skills"] = _deduplicate_skills(
        list(st.session_state.get("skills_multiselect", []))
    )


def _add_manual_skills() -> None:
    raw = st.session_state.get("manual_skill_input", "")
    new_items = _split_csv(raw)
    if not new_items:
        return
    combined = _deduplicate_skills(list(st.session_state["selected_skills"]) + new_items)
    st.session_state["selected_skills"] = combined
    st.session_state["skills_multiselect"] = combined
    st.session_state["manual_skill_input"] = ""


def _clear_all_skills() -> None:
    st.session_state["selected_skills"] = []
    st.session_state["skills_multiselect"] = []


def _store_generated_jd(jd_data: dict[str, Any], message: str) -> None:
    doc_text = jd_data.get("formatted_jd") or format_jd_document(jd_data)
    jd_data["formatted_jd"] = doc_text
    st.session_state["current_jd"] = jd_data
    st.session_state["jd_document_text"] = doc_text
    st.session_state["is_editing"] = False
    st.session_state["approved_response"] = None
    st.session_state["jd_version"] += 1
    st.session_state["generated_jds_count"] += 1
    st.session_state["last_status_msg"] = message


def render_step_02_jd_generation(backend_url: str) -> None:
    st.subheader("02. JOB DESCRIPTION GENERATION")
    jd_state = (
        "Completed"
        if st.session_state["approved_response"] is not None or st.session_state["approved_jds"]
        else ("In Progress" if st.session_state["current_jd"] is not None else "Not Started")
    )
    _stage_badge("Step 02", jd_state)

    with st.container(border=True):
        title_col, rec_btn_col = st.columns([4, 1])
        with title_col:
            job_title_input = st.text_input(
                "Job Title *",
                placeholder="Enter Job Title (e.g., Python Developer, Machine Learning Engineer)",
                key="gen_job_title",
            )
        with rec_btn_col:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            recommend_clicked = st.button(
                "Recommend Skills",
                use_container_width=True,
                key="recommend_skills_btn",
            )

        cleaned_title_now = job_title_input.strip()
        title_changed = (
            len(cleaned_title_now) >= 2
            and cleaned_title_now.lower() != st.session_state["last_recommended_title"]
        )
        if recommend_clicked or title_changed:
            _fetch_skill_recommendations(backend_url, cleaned_title_now)

        if st.session_state["recommend_error"]:
            st.warning(st.session_state["recommend_error"])

        dropdown_options = _deduplicate_skills(
            list(st.session_state["selected_skills"])
            + list(st.session_state["recommended_skills"])
        )
        st.session_state["skills_multiselect"] = [
            s for s in st.session_state["selected_skills"] if s in dropdown_options
        ]

        skills_col, clear_col = st.columns([5, 1])
        with skills_col:
            st.multiselect(
                "Skills * (Searchable AI Recommendations & Selected Skills)",
                options=dropdown_options,
                key="skills_multiselect",
                placeholder="Select recommended skills or add custom skills below",
                on_change=_on_skills_multiselect_change,
            )
        with clear_col:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            st.button(
                "Clear All",
                use_container_width=True,
                key="clear_all_skills_btn",
                on_click=_clear_all_skills,
                disabled=len(st.session_state["selected_skills"]) == 0,
            )

        man_col, add_man_col = st.columns([4, 1])
        with man_col:
            st.text_input(
                "Add Manual Skills (comma-separated or single skill)",
                placeholder="e.g., Docker, Kubernetes, Redis",
                key="manual_skill_input",
            )
        with add_man_col:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            st.button(
                "Add Skill(s)",
                use_container_width=True,
                key="add_manual_skill_btn",
                on_click=_add_manual_skills,
            )

        if st.session_state["selected_skills"]:
            st.caption(
                f"Selected Skills ({len(st.session_state['selected_skills'])}): "
                + " | ".join(f"`{s}`" for s in st.session_state["selected_skills"])
            )

        col_exp, col_meta = st.columns(2)
        with col_exp:
            st.markdown("**Relevant Experience (Years) ***")
            rel_col1, rel_col2 = st.columns(2)
            with rel_col1:
                rel_min_exp = st.number_input("Minimum (Relevant)", 0.0, 50.0, 3.0, 0.5, key="gen_rel_min")
            with rel_col2:
                rel_max_exp = st.number_input("Maximum (Relevant)", 0.0, 50.0, 5.0, 0.5, key="gen_rel_max")

            st.markdown("**Total Experience (Years) ***")
            tot_col1, tot_col2 = st.columns(2)
            with tot_col1:
                tot_min_exp = st.number_input("Minimum (Total)", 0.0, 50.0, 5.0, 0.5, key="gen_tot_min")
            with tot_col2:
                tot_max_exp = st.number_input("Maximum (Total)", 0.0, 50.0, 10.0, 0.5, key="gen_tot_max")

        with col_meta:
            job_type_input = st.selectbox(
                "Job Type *",
                options=JOB_TYPE_OPTIONS,
                index=0,
                key="gen_job_type",
            )
            education_input = st.text_input(
                "Education Qualification (Optional)",
                placeholder="Leave empty for AI suggestion, or enter e.g., B.Tech, M.Tech",
                key="gen_education",
            )

        if st.button("Generate JD via Gemini", type="primary", key="generate_jd_btn"):
            pending_manual = _split_csv(st.session_state.get("manual_skill_input", ""))
            final_skills = _deduplicate_skills(list(st.session_state["selected_skills"]) + pending_manual)
            if pending_manual:
                st.session_state["selected_skills"] = final_skills
                st.session_state["skills_multiselect"] = final_skills
                st.session_state["manual_skill_input"] = ""

            errs: list[str] = []
            cleaned_title = job_title_input.strip()
            alnum_count = sum(1 for ch in cleaned_title if ch.isalnum())
            if len(cleaned_title) < 2 or alnum_count < 2:
                errs.append("Job Title must contain at least 2 alphanumeric characters.")
            if not final_skills:
                errs.append("At least one skill must be selected or entered.")
            if rel_min_exp > rel_max_exp:
                errs.append("Relevant min experience cannot exceed max experience.")
            if tot_min_exp > tot_max_exp:
                errs.append("Total min experience cannot exceed max experience.")
            if tot_min_exp < rel_min_exp or tot_max_exp < rel_max_exp:
                errs.append("Total experience cannot be less than relevant experience.")

            if errs:
                st.error("Validation errors:\n- " + "\n- ".join(errs))
            else:
                payload = {
                    "job_title": job_title_input.strip(),
                    "skills": final_skills,
                    "relevant_experience": {"min_years": rel_min_exp, "max_years": rel_max_exp},
                    "total_experience": {"min_years": tot_min_exp, "max_years": tot_max_exp},
                    "job_type": job_type_input,
                    "education_qualifications": _split_csv(education_input),
                }
                st.session_state["last_generate_payload"] = payload
                with st.spinner("Generating Job Description via Gemini..."):
                    ok, status_code, body = _call_api("POST", backend_url, "/generate-jd", payload=payload)
                if ok and isinstance(body, dict) and isinstance(body.get("data"), dict):
                    _store_generated_jd(body["data"], body.get("message", "Job description generated successfully."))
                    st.rerun()
                else:
                    _show_api_error(status_code, body)

        if st.session_state["last_status_msg"]:
            st.success(st.session_state["last_status_msg"])

        current_jd = st.session_state["current_jd"]
        if current_jd:
            version = st.session_state["jd_version"]
            st.markdown("#### Review, Edit & Approve Generated JD")

            h1, h2, h3 = st.columns(3)
            h1.markdown(f"**Job Title:** {current_jd.get('job_title', '-')}")
            h2.markdown(f"**Seniority Level:** {current_jd.get('seniority_level') or 'Mid-Level'}")
            h3.markdown(f"**Employment Type:** {current_jd.get('job_type') or '-'}")

            b_edit, b_save, b_approve, b_regen = st.columns(4)
            with b_edit:
                label = "Cancel Editing" if st.session_state["is_editing"] else "Edit Job Description"
                if st.button(label, use_container_width=True, key=f"toggle_edit_{version}"):
                    st.session_state["is_editing"] = not st.session_state["is_editing"]
                    st.rerun()

            if st.session_state["is_editing"]:
                edited_doc_text = st.text_area(
                    "Edit Complete Job Description Document",
                    value=st.session_state["jd_document_text"],
                    height=440,
                    key=f"doc_editor_{version}",
                )
            else:
                edited_doc_text = st.session_state["jd_document_text"]
                with st.container(border=True):
                    st.markdown(edited_doc_text)

            with b_save:
                if st.button(
                    "Save Changes",
                    use_container_width=True,
                    disabled=not st.session_state["is_editing"],
                    key=f"save_changes_{version}",
                ):
                    if not edited_doc_text.strip():
                        st.error("Job Description document cannot be empty.")
                    else:
                        synced_payload = sync_jd_from_document(current_jd, edited_doc_text)
                        ok, status_code, body = _call_api("PUT", backend_url, "/job-description", payload=synced_payload)
                        if ok and isinstance(body, dict) and isinstance(body.get("data"), dict):
                            st.session_state["current_jd"] = body["data"]
                            st.session_state["jd_document_text"] = body["data"].get("formatted_jd") or edited_doc_text.strip()
                            st.session_state["is_editing"] = False
                            st.session_state["jd_version"] += 1
                            st.session_state["last_status_msg"] = body.get("message")
                            st.rerun()
                        else:
                            _show_api_error(status_code, body)

            with b_approve:
                if st.button(
                    "Approve Job Description",
                    type="primary",
                    use_container_width=True,
                    key=f"approve_jd_{version}",
                ):
                    if st.session_state["is_editing"] and not edited_doc_text.strip():
                        st.error("Cannot approve an empty Job Description document.")
                    else:
                        payload_to_approve = (
                            sync_jd_from_document(current_jd, edited_doc_text)
                            if st.session_state["is_editing"]
                            else current_jd
                        )
                        ok, status_code, body = _call_api("POST", backend_url, "/approve-jd", payload=payload_to_approve)
                        if ok and isinstance(body, dict) and isinstance(body.get("data"), dict):
                            st.session_state["current_jd"] = body["data"]
                            st.session_state["jd_document_text"] = body["data"].get("formatted_jd") or edited_doc_text.strip()
                            st.session_state["is_editing"] = False
                            st.session_state["approved_response"] = body
                            st.session_state["jd_version"] += 1
                            _register_approved_jd(body["data"])
                            st.session_state["last_status_msg"] = None
                            st.rerun()
                        else:
                            _show_api_error(status_code, body)

            with b_regen:
                if st.button(
                    "Regenerate JD",
                    use_container_width=True,
                    disabled=st.session_state["last_generate_payload"] is None,
                    key=f"regenerate_jd_{version}",
                ):
                    with st.spinner("Regenerating Job Description via Gemini..."):
                        ok, status_code, body = _call_api(
                            "POST", backend_url, "/generate-jd", payload=st.session_state["last_generate_payload"]
                        )
                    if ok and isinstance(body, dict) and isinstance(body.get("data"), dict):
                        _store_generated_jd(body["data"], "Job description regenerated successfully.")
                        st.rerun()
                    else:
                        _show_api_error(status_code, body)

        approved = st.session_state["approved_response"]
        if approved:
            st.success("JD Approved! It has been automatically passed to Step 03 (Resume Upload) below.")
            st.download_button(
                label="Download Approved JD JSON",
                data=json.dumps(approved, indent=2),
                file_name="approved_job_description.json",
                mime="application/json",
            )


# =============================================================================
# Step 03: Resume Upload (Module 2)
# =============================================================================


def render_step_03_resume_upload(backend_url: str) -> None:
    st.subheader("03. RESUME UPLOAD")
    upload_state = (
        "Completed"
        if st.session_state.get("active_batch_id")
        else ("In Progress" if st.session_state["active_upload_jd"] is not None else "Not Started")
    )
    _stage_badge("Step 03", upload_state)

    with st.container(border=True):
        approved_session_jds = st.session_state["approved_jds"]
        source_cols = st.columns(3)

        with source_cols[0]:
            st.markdown("**1. Approved JD from Step 02**")
            if approved_session_jds:
                labels = [entry["label"] for entry in approved_session_jds]
                choice = st.selectbox(
                    "Select Session Approved JD",
                    options=labels,
                    index=len(labels) - 1,
                    key="step3_session_jd_select",
                )
                if st.button("Use Selected Session JD", key="step3_use_session_jd"):
                    chosen_entry = next(e for e in approved_session_jds if e["label"] == choice)
                    st.session_state["active_upload_jd"] = chosen_entry["jd"]
                    st.session_state["pending_external_jd"] = None
                    st.rerun()
            else:
                st.caption("Approve a JD in Step 02 to automatically load it here.")

        with source_cols[1]:
            st.markdown("**2. Load Exported JD JSON**")
            jd_file = st.file_uploader(
                "Upload approved_job_description.json",
                type=["json"],
                key="m2_jd_file_upload",
            )
            if jd_file is not None:
                try:
                    raw_jd_text = jd_file.getvalue().decode("utf-8")
                    validated_jd = parse_approved_jd_input(raw_jd_text)
                    st.session_state["active_upload_jd"] = validated_jd.model_dump()
                    st.session_state["pending_external_jd"] = None
                    st.success("Loaded & validated approved JD JSON.")
                except (UnicodeDecodeError, UploadValidationError, Exception) as exc:  # noqa: BLE001
                    st.error(f"Invalid or unapproved JD JSON: {sanitize_error_message(exc)}")

        with source_cols[2]:
            st.markdown("**3. Load Built-in Sample JD**")
            sample_key = st.selectbox(
                "Sample JD",
                options=list(SAMPLE_APPROVED_JDS.keys()),
                key="step3_sample_jd_select",
            )
            if st.button("Load Sample JD", key="m2_load_sample"):
                st.session_state["active_upload_jd"] = SAMPLE_APPROVED_JDS[sample_key]
                st.session_state["pending_external_jd"] = None
                st.rerun()

        ext_cols = st.columns(2)
        with ext_cols[0]:
            st.markdown("**4. Upload JD as PDF / Word (External / Unapproved)**")
            ext_pdf = st.file_uploader(
                "Upload text-based Job Description (PDF, DOCX, DOC)",
                type=["pdf", "docx", "doc"],
                key="m2_ext_jd_pdf_upload",
            )
            if ext_pdf is not None:
                pdf_bytes = ext_pdf.getvalue()
                pdf_hash = hashlib.sha256(pdf_bytes).hexdigest()
                if pdf_hash != st.session_state.get("last_jd_pdf_hash"):
                    jd_endpoint = (
                        "/api/v1/resumes/jd/parse-pdf"
                        if ext_pdf.name.lower().endswith(".pdf")
                        else "/api/v1/resumes/jd/parse-document"
                    )
                    with st.spinner("Extracting & normalizing JD document..."):
                        ok_p, code_p, body_p = _upload_jd_file_api(
                            backend_url,
                            jd_endpoint,
                            ext_pdf.name,
                            pdf_bytes,
                            _mime_for_doc_filename(ext_pdf.name),
                        )
                    if ok_p and isinstance(body_p, dict) and isinstance(body_p.get("jd"), dict):
                        st.session_state["last_jd_pdf_hash"] = pdf_hash
                        st.session_state["pending_external_jd"] = body_p["jd"]
                        st.session_state["pending_external_jd_meta"] = body_p
                        st.session_state["ext_jd_doc_text"] = body_p["jd"].get("formatted_jd") or format_jd_document(body_p["jd"])
                        st.session_state["ext_jd_editing"] = False
                        st.rerun()
                    else:
                        _show_api_error(code_p, body_p)

        with ext_cols[1]:
            st.markdown("**5. Manually Upload JD JSON (External Schema)**")
            ext_json = st.file_uploader(
                "Upload external Job Description JSON",
                type=["json"],
                key="m2_ext_jd_json_upload",
            )
            if ext_json is not None:
                json_bytes = ext_json.getvalue()
                json_hash = hashlib.sha256(json_bytes).hexdigest()
                if json_hash != st.session_state.get("last_jd_json_hash"):
                    with st.spinner("Normalizing & validating external JD JSON..."):
                        ok_j, code_j, body_j = _upload_jd_file_api(
                            backend_url,
                            "/api/v1/resumes/jd/parse-json",
                            ext_json.name,
                            json_bytes,
                            "application/json",
                            form_fields={"source_type": "manual_json"},
                        )
                    if ok_j and isinstance(body_j, dict) and isinstance(body_j.get("jd"), dict):
                        st.session_state["last_jd_json_hash"] = json_hash
                        st.session_state["pending_external_jd"] = body_j["jd"]
                        st.session_state["pending_external_jd_meta"] = body_j
                        st.session_state["ext_jd_doc_text"] = body_j["jd"].get("formatted_jd") or format_jd_document(body_j["jd"])
                        st.session_state["ext_jd_editing"] = False
                        st.rerun()
                    else:
                        _show_api_error(code_j, body_j)

        pending_ext = st.session_state.get("pending_external_jd")
        pending_meta = st.session_state.get("pending_external_jd_meta") or {}
        if pending_ext:
            with st.container(border=True):
                st.markdown("#### Review & Confirm Uploaded External JD (Not Auto-Approved)")
                src_label = pending_meta.get("source_type", "external").replace("_", " ").title()
                st.info(
                    f"Source: **{src_label}** | Status: **{pending_meta.get('jd_status', 'external_unapproved')}** "
                    "| Cached: " + ("Yes" if pending_meta.get("cached") else "No")
                )
                if pending_meta.get("normalization_warnings"):
                    st.warning(
                        "Normalization Notes:\n- " + "\n- ".join(pending_meta["normalization_warnings"])
                    )
                if pending_meta.get("additional_notes"):
                    st.caption(
                        "Additional Requirements Extracted: " + "; ".join(pending_meta["additional_notes"])
                    )

                ec1, ec2, ec3 = st.columns(3)
                ec1.markdown(f"**Job Title:** {pending_ext.get('job_title', '-')}")
                ec2.markdown(f"**Seniority:** {pending_ext.get('seniority_level') or 'Mid-Level'}")
                ec3.markdown(f"**Job Type:** {pending_ext.get('job_type') or '-'}")
                st.markdown(
                    f"**Skills:** {', '.join(pending_ext.get('technical_skills') or [])}"
                )
                st.markdown(f"**Experience:** {pending_ext.get('experience', 'N/A')}")
                st.markdown(f"**Qualifications:** {'; '.join(pending_ext.get('qualifications') or [])}")

                if st.session_state["ext_jd_editing"]:
                    edited_ext_text = st.text_area(
                        "Edit Parsed External JD Document",
                        value=st.session_state["ext_jd_doc_text"],
                        height=320,
                        key="ext_jd_doc_editor",
                    )
                else:
                    edited_ext_text = st.session_state["ext_jd_doc_text"]
                    with st.expander("Preview Normalized JD Document", expanded=False):
                        st.markdown(edited_ext_text)

                eb1, eb2, eb3 = st.columns(3)
                if eb1.button(
                    "Cancel Edit" if st.session_state["ext_jd_editing"] else "Edit Uploaded JD",
                    use_container_width=True,
                    key="ext_jd_toggle_edit",
                ):
                    st.session_state["ext_jd_editing"] = not st.session_state["ext_jd_editing"]
                    st.rerun()

                if eb2.button(
                    "Save JD Edits",
                    use_container_width=True,
                    disabled=not st.session_state["ext_jd_editing"],
                    key="ext_jd_save_edit",
                ):
                    ok_v, code_v, body_v = _call_api(
                        "POST",
                        backend_url,
                        "/api/v1/resumes/jd/validate",
                        payload={
                            "jd_payload": pending_ext,
                            "formatted_jd": edited_ext_text,
                            "source_type": pending_meta.get("source_type", "manual_json"),
                            "confirm": False,
                        },
                    )
                    if ok_v and isinstance(body_v, dict) and isinstance(body_v.get("jd"), dict):
                        st.session_state["pending_external_jd"] = body_v["jd"]
                        st.session_state["pending_external_jd_meta"] = body_v
                        st.session_state["ext_jd_doc_text"] = body_v["jd"].get("formatted_jd") or edited_ext_text
                        st.session_state["ext_jd_editing"] = False
                        st.success("External JD edits validated.")
                        st.rerun()
                    else:
                        _show_api_error(code_v, body_v)

                if eb3.button(
                    "Confirm JD for Resume Processing",
                    type="primary",
                    use_container_width=True,
                    key="ext_jd_confirm_btn",
                ):
                    ok_c, code_c, body_c = _call_api(
                        "POST",
                        backend_url,
                        "/api/v1/resumes/jd/validate",
                        payload={
                            "jd_payload": pending_ext,
                            "formatted_jd": edited_ext_text if st.session_state["ext_jd_editing"] else None,
                            "source_type": pending_meta.get("source_type", "manual_json"),
                            "confirm": True,
                        },
                    )
                    if ok_c and isinstance(body_c, dict) and isinstance(body_c.get("jd"), dict):
                        confirmed_jd = dict(body_c["jd"])
                        confirmed_jd["status"] = "confirmed_for_screening"
                        st.session_state["active_upload_jd"] = confirmed_jd
                        st.session_state["pending_external_jd"] = None
                        st.session_state["ext_jd_editing"] = False
                        st.success("External JD validated & confirmed for resume analysis.")
                        st.rerun()
                    else:
                        _show_api_error(code_c, body_c)

        selected_jd = st.session_state.get("active_upload_jd")
        if selected_jd:
            st.markdown("#### Active Job Description Ready for Resume Screening")
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**Job Title:** {selected_jd.get('job_title', '-')}")
            c2.markdown(f"**Seniority:** {selected_jd.get('seniority_level') or 'Mid-Level'}")
            c3.markdown(f"**Job Type:** {selected_jd.get('job_type') or '-'}")
            st.markdown(
                f"**Mandatory Skills:** {', '.join(selected_jd.get('mandatory_skills') or selected_jd.get('technical_skills') or [])}"
            )
            st.markdown(f"**Experience:** {selected_jd.get('experience', 'N/A')}")
            st.markdown(f"**Qualifications:** {'; '.join(selected_jd.get('qualifications') or [])}")
        else:
            st.warning(
                "Prerequisite: Generate & approve a JD in Step 02, or upload & confirm an external JD above before uploading resumes."
            )

        st.markdown("---")
        with st.expander("Configure Hybrid Scoring Weights", expanded=True):
            st.caption(
                "Define at least 5 scoring categories and allocate weights summing to exactly 100%. "
                "Add extra categories as needed."
            )
            weight_rows: list[dict[str, Any]] = st.session_state["scoring_weight_rows"]

            h1, h2, h3 = st.columns([5, 3, 2])
            h1.markdown("**Category Name**")
            h2.markdown("**Weight (%)**")
            h3.markdown("**Action**")

            for idx, row in enumerate(weight_rows):
                rid = row["id"]
                name_key = f"weight_cat_name_{rid}"
                pct_key = f"weight_cat_pct_{rid}"
                if name_key not in st.session_state:
                    st.session_state[name_key] = row.get("category_name", "")
                if pct_key not in st.session_state:
                    st.session_state[pct_key] = row.get("weight", None)

                c_name, c_pct, c_act = st.columns([5, 3, 2])
                entered_name = c_name.text_input(
                    f"Category Name {idx + 1}",
                    placeholder="Enter category name",
                    key=name_key,
                    label_visibility="collapsed",
                )
                entered_pct = c_pct.number_input(
                    f"Weight (%) {idx + 1}",
                    step=1.0,
                    placeholder="0.0",
                    key=pct_key,
                    label_visibility="collapsed",
                )
                row["category_name"] = entered_name
                row["weight"] = entered_pct

                if idx >= 5:
                    if c_act.button("Remove", key=f"rm_weight_row_{rid}", use_container_width=True):
                        st.session_state["scoring_weight_rows"] = [
                            r for r in weight_rows if r["id"] != rid
                        ]
                        st.session_state.pop(name_key, None)
                        st.session_state.pop(pct_key, None)
                        st.rerun()
                else:
                    c_act.caption("Required")

            if st.button("+ Add Scoring Category", key="add_scoring_category_btn"):
                new_id = int(st.session_state["next_weight_row_id"])
                st.session_state["next_weight_row_id"] = new_id + 1
                st.session_state["scoring_weight_rows"].append(
                    {"id": new_id, "category_name": "", "weight": None}
                )
                st.rerun()

            # Live validation across all dynamic scoring rows
            row_errors: list[str] = []
            seen_cat_names: dict[str, str] = {}
            w_sum = 0.0
            if len(weight_rows) < 5:
                row_errors.append(
                    f"At least 5 scoring categories are required (currently {len(weight_rows)})."
                )

            for idx, row in enumerate(weight_rows, start=1):
                cname = " ".join(str(row.get("category_name") or "").split())
                cweight = row.get("weight")
                if not cname:
                    row_errors.append(f"Row {idx}: Category name cannot be empty.")
                else:
                    norm_cat = normalize_category_name_key(cname)
                    if not norm_cat or not any(ch.isalpha() for ch in cname):
                        row_errors.append(
                            f"Row {idx}: Category '{cname}' must name a valid competency."
                        )
                    elif norm_cat in seen_cat_names:
                        row_errors.append(
                            f"Row {idx}: Duplicate category name '{cname}' conflicts with '{seen_cat_names[norm_cat]}'."
                        )
                    else:
                        seen_cat_names[norm_cat] = cname

                if cweight is None:
                    row_errors.append(
                        f"Row {idx} ({cname or 'Unnamed'}): Enter a percentage weight."
                    )
                else:
                    w_val = float(cweight)
                    w_sum += w_val
                    if w_val <= 0.0:
                        row_errors.append(
                            f"Row {idx} ({cname or 'Unnamed'}): Weight must be greater than 0% (got {w_val:g}%)."
                        )
                    elif w_val > 100.0:
                        row_errors.append(
                            f"Row {idx} ({cname or 'Unnamed'}): Weight cannot exceed 100% (got {w_val:g}%)."
                        )

            w_sum = round(w_sum, 2)
            st.markdown(f"**Total Allocated Weight: {w_sum:.2f} / 100%**")

            weights_valid = False
            if row_errors:
                for err_msg in row_errors:
                    st.error(err_msg)
            if w_sum < 100.0 - 0.01:
                st.warning(
                    f"Total weight is below 100%. Remaining percentage: {100.0 - w_sum:.2f}%."
                )
            elif w_sum > 100.0 + 0.01:
                st.error(
                    f"Total weight exceeds 100% by {w_sum - 100.0:.2f}%."
                )
            elif not row_errors and len(weight_rows) >= 5:
                weights_valid = True
                st.success("Total allocated weight equals 100.0% — ready for upload.")

        uploaded_files = st.file_uploader(
            "Upload Candidate Resumes (PDF, DOCX, DOC — max 20 files per batch)",
            type=["pdf", "docx", "doc"],
            accept_multiple_files=True,
            key="m2_pdf_uploader",
        )

        staged: list[dict[str, Any]] = []
        file_warnings: list[str] = []
        too_many_error: str | None = None
        seen_hashes: dict[str, str] = {}
        seen_names: set[str] = set()

        if uploaded_files:
            active_uploads = [
                uf for uf in uploaded_files
                if uf.name not in st.session_state["removed_pdf_names"]
            ]
            if len(active_uploads) > MAX_BATCH_FILES:
                too_many_error = (
                    f"Selected {len(active_uploads)} files. Maximum allowed is {MAX_BATCH_FILES} resumes per batch."
                )
            for uf in active_uploads:
                raw = uf.getvalue()
                lower_name = uf.name.lower()
                if not lower_name.endswith((".pdf", ".docx", ".doc")):
                    file_warnings.append(f"'{uf.name}': Only .pdf, .docx, and .doc files are allowed (skipped).")
                    continue
                if lower_name in seen_names:
                    file_warnings.append(f"'{uf.name}': Duplicate filename in batch (skipped).")
                    continue
                if len(raw) == 0:
                    file_warnings.append(f"'{uf.name}': Empty file (0 bytes) (skipped).")
                    continue
                if len(raw) > MAX_FILE_SIZE_BYTES:
                    file_warnings.append(
                        f"'{uf.name}': Exceeds {DEFAULT_MAX_FILE_SIZE_MB} MB limit (skipped)."
                    )
                    continue
                if lower_name.endswith(".pdf") and not raw.lstrip()[:16].startswith(b"%PDF-"):
                    file_warnings.append(f"'{uf.name}': Invalid PDF header signature (skipped).")
                    continue
                if lower_name.endswith(".docx") and not raw.startswith(b"PK\x03\x04"):
                    file_warnings.append(f"'{uf.name}': Invalid or encrypted DOCX content (skipped).")
                    continue
                if lower_name.endswith(".doc"):
                    sample = raw[:512]
                    is_ole2 = raw.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")
                    is_rtf = raw.lstrip()[:8].startswith(b"{\\rtf")
                    printable = sum(1 for b in sample if 32 <= b <= 126 or b in (9, 10, 13)) / max(len(sample), 1)
                    if raw.lstrip()[:16].startswith(b"%PDF-") or raw.startswith(b"PK\x03\x04") or not (
                        is_ole2 or is_rtf or printable >= 0.70
                    ):
                        file_warnings.append(f"'{uf.name}': Corrupted or invalid DOC file content (skipped).")
                        continue
                digest = hashlib.sha256(raw).hexdigest()
                if digest in seen_hashes:
                    file_warnings.append(
                        f"'{uf.name}': Duplicate content of '{seen_hashes[digest]}' (skipped)."
                    )
                    continue
                seen_names.add(lower_name)
                seen_hashes[digest] = uf.name
                staged.append({"name": uf.name, "bytes": raw, "size": len(raw)})

        st.metric("Valid Resumes Ready", f"{len(staged)}/{MAX_BATCH_FILES}")
        if too_many_error:
            st.error(too_many_error)
        if file_warnings:
            st.warning(
                "Skipped invalid or duplicate files (remaining valid PDFs can still be processed):\n- "
                + "\n- ".join(file_warnings)
            )

        if staged:
            st.markdown("**Selected Resume Files:**")
            for i, item in enumerate(staged):
                c_n, c_s, c_r = st.columns([6, 2, 2])
                c_n.write(f"{i + 1}. `{item['name']}`")
                c_s.write(f"{round(item['size'] / 1024, 1)} KB")
                if c_r.button("Remove", key=f"rm_pdf_{i}_{item['name']}"):
                    st.session_state["removed_pdf_names"].add(item["name"])
                    st.rerun()

        can_submit = (
            selected_jd is not None
            and 1 <= len(staged) <= MAX_BATCH_FILES
            and too_many_error is None
            and weights_valid
        )

        if st.button("Upload and Process", type="primary", disabled=not can_submit, key="upload_process_btn"):
            weights = {
                "categories": [
                    {
                        "category_name": str(r["category_name"]).strip(),
                        "weight": float(r["weight"]),
                    }
                    for r in st.session_state["scoring_weight_rows"]
                ]
            }
            with st.spinner(f"Submitting {len(staged)} resume(s) to queue..."):
                ok, code, body = _upload_batch_api(backend_url, selected_jd, staged, weights)
            if ok:
                bid = body["batch_id"]
                st.session_state["active_batch_id"] = bid
                st.session_state["last_upload_jobs"] = body.get("jobs", [])
                st.session_state["last_upload_rejected"] = body.get("rejected_files", [])
                st.session_state["removed_pdf_names"] = set()
                st.success(f"{body.get('message')} (Batch ID: `{bid}`)")
                st.rerun()
            else:
                _show_api_error(code, body)

        if st.session_state.get("last_upload_rejected"):
            st.warning(
                "Backend skipped invalid/duplicate file(s):\n- "
                + "\n- ".join(
                    f"{r.get('filename')}: {r.get('reason')}"
                    for r in st.session_state["last_upload_rejected"]
                )
            )

        if st.session_state.get("last_upload_jobs"):
            with st.expander("Last Submitted Batch Jobs & IDs", expanded=False):
                st.dataframe(st.session_state["last_upload_jobs"], use_container_width=True)


# =============================================================================
# Batch Resolution Helper for Steps 04-07
# =============================================================================


def _resolve_active_batch_id(backend_url: str, snapshot: dict[str, Any]) -> str | None:
    batch_ids = [
        b["batch_id"]
        for b in snapshot.get("batches", [])
        if isinstance(b, dict) and b.get("batch_id")
    ]
    if not batch_ids and st.session_state.get("active_batch_id"):
        batch_ids = [st.session_state["active_batch_id"]]
    if not batch_ids:
        return None
    if st.session_state.get("active_batch_id") in batch_ids:
        return st.session_state["active_batch_id"]
    st.session_state["active_batch_id"] = batch_ids[-1]
    return batch_ids[-1]


# =============================================================================
# Step 04: Processing Dashboard (Module 2)
# =============================================================================


def render_step_04_processing(backend_url: str, snapshot: dict[str, Any]) -> dict[str, Any] | None:
    st.subheader("04. PROCESSING DASHBOARD")
    batch_id = _resolve_active_batch_id(backend_url, snapshot)
    if not batch_id:
        _stage_badge("Step 04", "Not Started")
        st.info("Upload resumes in Step 03 to monitor real-time queue processing here.")
        return None

    batches = [
        b["batch_id"] for b in snapshot.get("batches", []) if isinstance(b, dict) and b.get("batch_id")
    ]
    if len(batches) > 1:
        default_idx = batches.index(batch_id) if batch_id in batches else len(batches) - 1
        batch_id = st.selectbox("Select Batch", options=batches, index=default_idx, key="step4_batch_select")
        st.session_state["active_batch_id"] = batch_id

    ok, code, status_body = _call_api(
        "GET", backend_url, f"/api/v1/resumes/batches/{batch_id}/status"
    )
    if not ok or not isinstance(status_body, dict):
        _stage_badge("Step 04", "In Progress")
        _show_api_error(code, status_body)
        return None

    queue_state = "Completed" if status_body.get("is_complete") else "In Progress"
    _stage_badge("Step 04", queue_state)

    with st.container(border=True):
        c_ref, c_retry, c_auto = st.columns([2, 2, 3])
        c_ref.button("Refresh Processing Status", key="step4_refresh_btn")
        retry_available = (
            status_body.get("failed", 0)
            + status_body.get("extraction_failed", 0)
            + status_body.get("needs_review", 0)
        ) > 0
        if c_retry.button(
            "Retry Failed / Review Jobs",
            key="step4_retry_btn",
            disabled=not retry_available,
            use_container_width=True,
        ):
            ok_r, code_r, retry_body = _call_api(
                "POST", backend_url, f"/api/v1/resumes/batches/{batch_id}/retry"
            )
            if ok_r and isinstance(retry_body, dict):
                st.session_state["retry_feedback"] = retry_body.get("message")
                st.rerun()
            else:
                _show_api_error(code_r, retry_body)

        auto_refresh = c_auto.checkbox("Auto-refresh while queue is running", value=True, key="step4_auto_poll")

        if st.session_state.get("retry_feedback"):
            st.success(st.session_state["retry_feedback"])

        total = max(status_body.get("total_uploaded", 0), 1)
        done_count = (
            status_body.get("completed", 0)
            + status_body.get("needs_review", 0)
            + status_body.get("failed", 0)
            + status_body.get("extraction_failed", 0)
        )
        st.progress(
            min(1.0, done_count / total),
            text=f"Processed {done_count} of {status_body.get('total_uploaded', 0)} resumes (Batch: {batch_id})",
        )

        m1, m2, m3, m4, m5, m6, m7, m8 = st.columns(8)
        m1.metric("Pending", status_body.get("pending", 0))
        m2.metric("Processing", status_body.get("processing", 0))
        m3.metric("Text Extracted", status_body.get("text_extracted", 0))
        m4.metric("Extraction Failed", status_body.get("extraction_failed", 0))
        m5.metric("Matching", status_body.get("matching", 0))
        m6.metric("Needs Review", status_body.get("needs_review", 0))
        m7.metric("Completed", status_body.get("completed", 0))
        m8.metric("Failed", status_body.get("failed", 0))

        st.dataframe(status_body.get("jobs", []), use_container_width=True)

    if auto_refresh and not status_body.get("is_complete", False):
        time.sleep(1.5)
        st.rerun()

    return status_body


# =============================================================================
# Step 05: Candidate Ranking (Module 2)
# =============================================================================


def render_step_05_ranking(
    backend_url: str, status_body: dict[str, Any] | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    st.subheader("05. CANDIDATE RANKING")
    if not status_body:
        _stage_badge("Step 05", "Not Started")
        st.info("Completed candidates will appear ranked here after Step 03 and Step 04 finish.")
        return [], []

    batch_id = status_body["batch_id"]

    f1, f2, f3 = st.columns(3)
    sort_by = f1.selectbox("Sort By", ["score", "name"], key="step5_sort_by")
    min_score = f2.slider("Minimum Match Score (%)", 0.0, 100.0, 0.0, 5.0, key="step5_min_score")
    decision_filter = f3.selectbox(
        "HR Decision Filter",
        ["All", "Undecided", "Shortlist", "Keep for Review", "Reject"],
        key="step5_dec_filter",
    )

    ok, code, body = _call_api(
        "GET",
        backend_url,
        f"/api/v1/resumes/batches/{batch_id}/candidates",
        params={"sort_by": sort_by, "min_score": min_score, "decision_filter": decision_filter},
    )
    if not ok or not isinstance(body, dict):
        _stage_badge("Step 05", "In Progress")
        _show_api_error(code, body)
        return [], []

    ranked = body.get("ranked_candidates", [])
    failed = body.get("failed_candidates", [])

    # Fetch unfiltered ranked list too so Steps 06/07 always see all completed candidates
    ok_all, _, all_body = _call_api(
        "GET", backend_url, f"/api/v1/resumes/batches/{batch_id}/candidates"
    )
    all_ranked = all_body.get("ranked_candidates", []) if (ok_all and isinstance(all_body, dict)) else ranked

    rank_state = "Completed" if all_ranked else "In Progress"
    _stage_badge("Step 05", rank_state)

    with st.container(border=True):
        if ranked:
            rows = []
            for r in ranked:
                row_dict: dict[str, Any] = {
                    "Rank": r["rank"],
                    "Candidate Name": r.get("candidate_name") or "Not Specified",
                    "Email": r.get("email") or "-",
                    "Match Score (%)": r.get("match_score"),
                }
                for cs in r.get("category_scores") or []:
                    c_name = cs.get("category_name")
                    if c_name:
                        row_dict[f"{c_name} ({cs.get('weight_percentage', 0):g}%)"] = (
                            f"{cs.get('category_score', round(float(cs.get('raw_ratio', 0)) * 100.0, 1))}% "
                            f"({cs.get('weighted_score')}/{cs.get('max_score', cs.get('weight_percentage'))})"
                        )
                row_dict.update(
                    {
                        "Status": r.get("processing_status", "completed").replace("_", " ").title(),
                        "Matching Skills": ", ".join(r.get("matching_skills", [])),
                        "Missing Skills": ", ".join(r.get("missing_skills", [])) or "None",
                        "AI Recommendation": r.get("ai_recommendation"),
                        "HR Decision": (
                            r["hr_decision"]["hr_decision"]
                            if isinstance(r.get("hr_decision"), dict)
                            else "Pending Review"
                        ),
                        "File": r["filename"],
                    }
                )
                rows.append(row_dict)
            st.dataframe(rows, use_container_width=True)
            st.download_button(
                "Export Ranked Batch Results (JSON)",
                data=json.dumps(body, indent=2),
                file_name=f"ranked_candidates_{batch_id}.json",
                mime="application/json",
                key="export_ranked_batch_json",
            )
        else:
            st.info("No completed candidates match the selected filter yet.")

        if failed:
            with st.expander(f"Failed Resumes ({len(failed)}) — Excluded from Ranking"):
                st.dataframe(failed, use_container_width=True)

    return all_ranked, failed


# =============================================================================
# Step 06: Candidate Evaluation (Module 2)
# =============================================================================


def render_step_06_evaluation(backend_url: str, ranked: list[dict[str, Any]]) -> None:
    st.subheader("06. CANDIDATE EVALUATION")
    if not ranked:
        _stage_badge("Step 06", "Not Started")
        st.info("Select a completed candidate once Step 05 has ranked results to inspect their evaluation report.")
        return

    _stage_badge("Step 06", "Completed")

    with st.container(border=True):
        label_map = {
            f"Rank #{r['rank']} | {r.get('candidate_name') or r['filename']} ({r['match_score']}%) [{r['candidate_id']}]": r["candidate_id"]
            for r in ranked
        }
        chosen_label = st.selectbox(
            "Select Candidate Evaluation Report",
            options=list(label_map.keys()),
            key="step6_candidate_select",
        )
        candidate_id = label_map[chosen_label]
        st.session_state["selected_candidate_eval_id"] = candidate_id

        ok_det, code_det, det_body = _call_api(
            "GET",
            backend_url,
            f"/api/v1/resumes/candidates/{candidate_id}",
            params={"batch_id": st.session_state.get("active_batch_id")}
            if st.session_state.get("active_batch_id")
            else None,
        )
        ok_rep, code_rep, rep_body = _call_api(
            "GET",
            backend_url,
            f"/api/v1/resumes/candidates/{candidate_id}/report",
            params={"batch_id": st.session_state.get("active_batch_id")}
            if st.session_state.get("active_batch_id")
            else None,
        )
        if not (ok_det and ok_rep):
            _show_api_error(code_rep if not ok_rep else code_det, rep_body if not ok_rep else det_body)
            return

        report = rep_body["report"]
        scores = report["component_scores"]
        skill_details = report.get("skill_matching_details", {})
        ext_quality = report.get("extraction_quality", {})
        extracted = det_body.get("extracted_resume", {})

        if report.get("narrative_fallback_used") or report.get("evaluation_warnings"):
            warns = list(report.get("evaluation_warnings") or [])
            if report.get("narrative_fallback_used") and not warns:
                warns.append(
                    "Gemini explanation was unavailable; displaying preserved Python scores and resume facts."
                )
            st.warning("Evaluation & Extraction Notices:\n- " + "\n- ".join(warns))

        st.markdown(
            f"#### {report['candidate_info'].get('candidate_name')} — Score: {report['overall_matching_score']}% ({report['ai_recommendation']})"
        )
        st.caption(scores.get("formula_description", ""))
        if report.get("skill_coverage_summary"):
            st.info(f"**Skill Coverage:** {report['skill_coverage_summary']}")

        cat_scores = scores.get("category_scores") or []
        if cat_scores:
            cols = st.columns(min(len(cat_scores), 5))
            for idx_c, cat_item in enumerate(cat_scores):
                c_pct = cat_item.get("category_score", round(float(cat_item.get("raw_ratio", 0)) * 100.0, 1))
                cols[idx_c % len(cols)].metric(
                    cat_item["category_name"],
                    f"{cat_item['weighted_score']} / {cat_item.get('max_score', cat_item['weight_percentage'])}",
                    delta=f"{c_pct}% (Weight {cat_item['weight_percentage']}%)",
                )
            st.dataframe(
                [
                    {
                        "Category": c["category_name"],
                        "Weight (%)": c["weight_percentage"],
                        "Obtained Score (/100)": c.get("category_score", round(float(c["raw_ratio"]) * 100.0, 1)),
                        "Weighted Pts": c["weighted_score"],
                        "Max Pts": c.get("max_score", c["weight_percentage"]),
                        "Confidence": c.get("confidence_level", "Medium"),
                        "Matching Evidence": "; ".join(c.get("matching_evidence") or []) or "-",
                        "Relevant JD Req.": "; ".join(c.get("relevant_jd_requirements") or []) or "-",
                        "Missing / Weak": "; ".join(c.get("missing_or_weak_evidence") or []) or "None",
                        "Evaluation Method": c["evaluation_method"],
                        "Explanation": c.get("explanation", ""),
                    }
                    for c in cat_scores
                ],
                use_container_width=True,
            )
            st.download_button(
                "Export Candidate Evaluation Report (JSON)",
                data=json.dumps(rep_body, indent=2),
                file_name=f"evaluation_{candidate_id}.json",
                mime="application/json",
                key=f"export_eval_json_{candidate_id}",
            )
        else:
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Technical Skills", f"{scores['technical_skills_score']} / {scores['weights_used']['technical_skills']}")
            s2.metric("Experience", f"{scores['experience_score']} / {scores['weights_used']['experience']}")
            s3.metric("Education", f"{scores['education_score']} / {scores['weights_used']['education']}")
            s4.metric("Semantic", f"{scores['semantic_similarity_score']} / {scores['weights_used']['semantic_similarity']}")
            s5.metric("Projects/Resp.", f"{scores['projects_and_responsibilities_score']} / {scores['weights_used']['projects_and_responsibilities']}")

        st.markdown("**Four-Level Universal Skill Matching & Evidence Breakdown**")
        matched_rows = [
            {
                "JD Skill": m["jd_skill"],
                "Resume Evidence / Subskills": m["resume_skill"],
                "Match Level": m["match_type"].title(),
                "Relation": m.get("relationship_type", m["match_type"]).replace("_", " ").title(),
                "Req. Score (%)": m.get("requirement_score", 100.0),
                "Section": m.get("section", "Resume"),
                "Evidence Quote": m["evidence"],
                "Explanation": m.get("explanation", ""),
            }
            for m in skill_details.get("matched_skills", [])
        ]
        if matched_rows:
            st.dataframe(matched_rows, use_container_width=True)
        if skill_details.get("double_counting_adjustments"):
            st.caption(
                "Anti-Double-Counting: "
                + "; ".join(skill_details["double_counting_adjustments"])
            )
        if skill_details.get("missing_skills"):
            st.warning(f"**Missing Skills:** {', '.join(skill_details['missing_skills'])}")
        if skill_details.get("uncertain_skills"):
            uncertain_rows = [
                {
                    "JD Skill": u.get("jd_skill"),
                    "Status": u.get("resume_skill"),
                    "Note": u.get("evidence"),
                }
                for u in skill_details["uncertain_skills"]
            ]
            st.info("**Unverified / Uncertain Skills (Not Confirmed Absent):**")
            st.dataframe(uncertain_rows, use_container_width=True)
        if skill_details.get("taxonomy_suggestions"):
            with st.expander("Suggested Taxonomy Relationships (Pending Validation)"):
                st.dataframe(skill_details["taxonomy_suggestions"], use_container_width=True)

        c_l, c_r = st.columns(2)
        with c_l:
            st.markdown("**Gemini Evaluation Summary**")
            st.write(report.get("gemini_evaluation_summary"))
            st.markdown("**Technical Skills Analysis**")
            st.write(report.get("technical_skills_analysis"))
            st.markdown("**Experience Analysis**")
            st.write(report.get("experience_analysis"))
            st.markdown("**Education Analysis**")
            st.write(report.get("education_analysis"))
        with c_r:
            st.markdown("**Strengths**")
            st.write(report.get("strengths") or ["None"])
            st.markdown("**Potential Gaps / Weaknesses**")
            st.write(report.get("potential_gaps") or ["None"])
            st.markdown("**Relevant Projects**")
            st.write(report.get("relevant_projects") or ["None"])
            st.markdown("**Resume Evidence Snippets**")
            st.write(report.get("relevant_resume_evidence") or ["None"])

        with st.expander("PDF Extraction Quality & Diagnostics"):
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("PDF Type", ext_quality.get("pdf_type", "unknown"))
            q2.metric("Status", ext_quality.get("extraction_status", "unknown"))
            q3.metric("OCR/Vision Used", "Yes" if ext_quality.get("ocr_or_multimodal_required") else "No")
            q4.metric("Extracted Chars", ext_quality.get("char_count", 0))
            st.caption(f"Method: `{ext_quality.get('extraction_method', '-')}`")
            if ext_quality.get("extraction_warnings"):
                st.warning("\n".join(ext_quality["extraction_warnings"]))
            if ext_quality.get("missing_or_uncertain_sections"):
                st.info("Section Notes: " + "; ".join(ext_quality["missing_or_uncertain_sections"]))

        with st.expander("Facts vs AI Interpretations vs Missing Evidence"):
            st.json(report.get("evidence_breakdown", {}))

        with st.expander("Extracted Candidate Profile JSON"):
            st.json(extracted)


# =============================================================================
# Step 07: HR Shortlisting (Module 2 Human-in-the-Loop)
# =============================================================================


def render_step_07_shortlisting(
    backend_url: str,
    ranked: list[dict[str, Any]],
    failed: list[dict[str, Any]] | None = None,
) -> None:
    st.subheader("07. HR SHORTLISTING")
    failed = failed or []
    all_selectable = list(ranked) + list(failed)
    if not all_selectable:
        _stage_badge("Step 07", "Not Started")
        st.info("Complete resume processing in Steps 03–06 to record HR shortlisting decisions here.")
        return

    decided_count = sum(1 for r in all_selectable if isinstance(r.get("hr_decision"), dict))
    hr_state = "Completed" if decided_count > 0 else "In Progress"
    _stage_badge("Step 07", hr_state)

    with st.container(border=True):
        label_map: dict[str, str] = {}
        for r in ranked:
            status_tag = " [Needs Review]" if r.get("processing_status") == "needs_review" else ""
            label = (
                f"Rank #{r['rank']} | {r.get('candidate_name') or r['filename']} "
                f"({r['match_score']}%, AI: {r['ai_recommendation']}){status_tag} [{r['candidate_id']}]"
            )
            label_map[label] = r["candidate_id"]
        for r in failed:
            label = (
                f"Failed ({r.get('processing_status')}) | {r['filename']} "
                f"[Not Evaluated] [{r['candidate_id']}]"
            )
            label_map[label] = r["candidate_id"]

        chosen_label = st.selectbox(
            "Select Candidate for HR Decision",
            options=list(label_map.keys()),
            key="step7_candidate_select",
        )
        candidate_id = label_map[chosen_label]
        row = next(r for r in all_selectable if r["candidate_id"] == candidate_id)
        is_failed_row = row.get("processing_status") in ("failed", "extraction_failed")

        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Candidate:** {row.get('candidate_name') or row['filename']}")
        c2.markdown(f"**AI Score:** {row.get('match_score') if row.get('match_score') is not None else 'Not Evaluated'}")
        c3.markdown(f"**AI Recommendation (Advisory):** {row.get('ai_recommendation') or 'Not Evaluated'}")

        if is_failed_row:
            st.warning(
                "Automated extraction/evaluation failed for this candidate. "
                "You may still record a manual HR decision by providing a mandatory reason below."
            )
        elif row.get("processing_status") == "needs_review":
            st.warning(
                "This candidate is marked 'Needs Review' due to partial extraction or explanation fallback. "
                "Verify Step 06 diagnostics alongside the decision."
            )

        existing_decision = row.get("hr_decision")
        if isinstance(existing_decision, dict):
            st.success(
                f"Current HR Decision: **{existing_decision['hr_decision']}** | "
                f"Manual Override: **{existing_decision['is_manual_override']}** | "
                f"Reason: {existing_decision.get('override_reason') or 'N/A'} | "
                f"Timestamp: {existing_decision['decision_timestamp']}"
            )

        override_reason = st.text_area(
            "Reason for Decision / Manual Override Note (Required for failed/incomplete candidates; allowed for low AI scores)",
            placeholder="e.g., Candidate has strong core domain fundamentals; manually shortlisting.",
            key=f"step7_reason_{candidate_id}",
        )
        worker_id = st.text_input(
            "HR Worker Identifier (Optional)",
            placeholder="e.g., hr_specialist_1",
            key=f"step7_worker_{candidate_id}",
        )

        b1, b2, b3 = st.columns(3)
        chosen_decision = None
        if b1.button("Shortlist", type="primary", use_container_width=True, key=f"btn_sl_{candidate_id}"):
            chosen_decision = "Shortlist"
        if b2.button("Keep for Review", use_container_width=True, key=f"btn_kr_{candidate_id}"):
            chosen_decision = "Keep for Review"
        if b3.button("Reject", use_container_width=True, key=f"btn_rj_{candidate_id}"):
            chosen_decision = "Reject"

        if chosen_decision:
            if is_failed_row and not override_reason.strip():
                st.error("Please enter a decision reason before submitting a manual decision for a failed resume.")
            else:
                batch_param = (
                    {"batch_id": st.session_state.get("active_batch_id")}
                    if st.session_state.get("active_batch_id")
                    else None
                )
                ok_d, code_d, dec_body = _call_api(
                    "POST",
                    backend_url,
                    f"/api/v1/resumes/candidates/{candidate_id}/decision",
                    payload={
                        "decision": chosen_decision,
                        "override_reason": override_reason,
                        "worker_identifier": worker_id or None,
                    },
                    params=batch_param,
                )
                if ok_d and isinstance(dec_body, dict):
                    st.session_state["decision_feedback"] = dec_body.get("message")
                    st.rerun()
                else:
                    _show_api_error(code_d, dec_body)

        if st.session_state.get("decision_feedback"):
            st.success(st.session_state["decision_feedback"])

        st.markdown("#### HR Decision Summary")
        summary_rows = []
        for r in all_selectable:
            s_row: dict[str, Any] = {
                "Rank": r.get("rank") if r.get("rank") is not None else "-",
                "Candidate": r.get("candidate_name") or r["filename"],
                "AI Score (%)": r.get("match_score") if r.get("match_score") is not None else "Not Evaluated",
            }
            for cs in r.get("category_scores") or []:
                s_row[cs["category_name"]] = f"{cs.get('category_score', round(float(cs.get('raw_ratio', 0)) * 100.0, 1))}%"
            s_row.update(
                {
                    "AI Recommendation": r.get("ai_recommendation") or "Not Evaluated",
                    "HR Decision": (
                        r["hr_decision"]["hr_decision"]
                        if isinstance(r.get("hr_decision"), dict)
                        else "Pending Review"
                    ),
                    "Manual Override": (
                        r["hr_decision"]["is_manual_override"]
                        if isinstance(r.get("hr_decision"), dict)
                        else False
                    ),
                    "Reason": (
                        r["hr_decision"].get("override_reason") or "-"
                        if isinstance(r.get("hr_decision"), dict)
                        else "-"
                    ),
                }
            )
            summary_rows.append(s_row)
        st.dataframe(summary_rows, use_container_width=True)

        from interview_assistant_ui import render_interview_assistant_section

        render_interview_assistant_section(
            backend_url=backend_url,
            all_selectable=all_selectable,
            selected_candidate_id=candidate_id,
            call_api_fn=_call_api,
            show_api_error_fn=_show_api_error,
        )


# =============================================================================
# Main Continuous One-Page Workflow Application
# =============================================================================


def main() -> None:
    st.set_page_config(
        page_title="L&T Recruitment Assistant",
        page_icon="🏢",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _init_state()

    st.title("L&T RECRUITMENT ASSISTANT")
    st.caption("Recruitment Workflow — End-to-End Internal HR Support Platform (Temporary Session Mode — No Database)")

    with st.expander("Backend Connection Settings", expanded=False):
        u_col, btn_col = st.columns([4, 1])
        backend_url = u_col.text_input("FastAPI Server URL", value=st.session_state["backend_url"])
        st.session_state["backend_url"] = backend_url
        with btn_col:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("Check Health", use_container_width=True, key="top_health_check"):
                ok_h, code_h, body_h = _call_api("GET", backend_url, "/health")
                if ok_h and isinstance(body_h, dict):
                    st.success(f"Online ({code_h}): {body_h.get('status')}")
                else:
                    _show_api_error(code_h, body_h)

    backend_url = st.session_state["backend_url"]
    snapshot = _load_session_snapshot(backend_url)
    if not snapshot["backend_connected"] and snapshot.get("connection_error"):
        st.warning(
            f"Backend connection notice ({backend_url}): {sanitize_error_message(snapshot['connection_error'])} "
            "Start FastAPI with Uvicorn before running AI actions."
        )

    st.markdown("---")
    render_step_01_dashboard(backend_url, snapshot)

    st.markdown("---")
    render_step_02_jd_generation(backend_url)

    st.markdown("---")
    render_step_03_resume_upload(backend_url)

    st.markdown("---")
    status_body = render_step_04_processing(backend_url, snapshot)

    st.markdown("---")
    ranked_candidates, failed_candidates = render_step_05_ranking(backend_url, status_body)

    st.markdown("---")
    render_step_06_evaluation(backend_url, ranked_candidates)

    st.markdown("---")
    render_step_07_shortlisting(backend_url, ranked_candidates, failed_candidates)

    # TEMPORARY Developer Mode Monitor (zero impact when disabled or backend/debug/ is deleted)
    try:
        from debug.streamlit_monitor import render_developer_monitor_section

        st.markdown("---")
        render_developer_monitor_section(backend_url)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
