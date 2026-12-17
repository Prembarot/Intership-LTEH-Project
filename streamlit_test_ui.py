"""Standalone Streamlit UI for Module 1: AI-Based Job Description Generator.

Run this file against the running FastAPI backend server to get AI skill
recommendations, generate, review/edit as a single document, and approve JDs.
You can delete this single file anytime without affecting the backend module.
"""

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

BACKEND_DIR = Path(__file__).resolve().parent / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.jd_generation.jd_generator import (  # noqa: E402
    format_jd_document,
    sync_jd_from_document,
)

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_SECONDS = 90.0
JOB_TYPE_OPTIONS = [
    "Full-Time",
    "Part-Time",
    "Contract",
    "Internship",
    "Temporary",
    "Freelance",
]


def _call_api(
    method: str,
    base_url: str,
    endpoint: str,
    payload: dict[str, Any] | None = None,
) -> tuple[bool, int | None, dict[str, Any]]:
    """Send an HTTP request to the FastAPI backend with complete error handling."""
    clean_base = base_url.strip().rstrip("/")
    if not clean_base.startswith(("http://", "https://")):
        return (
            False,
            None,
            {
                "success": False,
                "message": "Invalid Backend URL.",
                "error": "Backend URL must start with http:// or https://",
            },
        )

    url = f"{clean_base}{endpoint}"
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            response = client.request(method=method, url=url, json=payload)
    except httpx.ConnectError:
        return (
            False,
            None,
            {
                "success": False,
                "message": "Backend server is unreachable.",
                "error": (
                    f"Could not connect to {clean_base}. "
                    "Please make sure the FastAPI Uvicorn server is running."
                ),
            },
        )
    except httpx.TimeoutException:
        return (
            False,
            None,
            {
                "success": False,
                "message": "Request timed out.",
                "error": "The backend server took too long to respond. Please try again.",
            },
        )
    except httpx.HTTPError as exc:
        return (
            False,
            None,
            {
                "success": False,
                "message": "HTTP communication error.",
                "error": str(exc) or "Failed to communicate with the backend server.",
            },
        )

    try:
        data = response.json()
    except ValueError:
        return (
            False,
            response.status_code,
            {
                "success": False,
                "message": "Invalid response from backend.",
                "error": f"Server returned status {response.status_code} with non-JSON content.",
            },
        )

    if not isinstance(data, dict):
        return (
            False,
            response.status_code,
            {
                "success": False,
                "message": "Unexpected response format.",
                "error": f"Expected JSON object from {endpoint}.",
            },
        )

    is_ok = 200 <= response.status_code < 300 and data.get("success", True) is not False
    return is_ok, response.status_code, data


def _show_api_error(status_code: int | None, body: dict[str, Any]) -> None:
    """Render a clean, readable error banner from a failed API call."""
    prefix = f"HTTP {status_code} — " if status_code is not None else ""
    message = body.get("message", "Request failed.")
    detail = body.get("error", body.get("detail", "Unknown error."))
    st.error(f"{prefix}{message}\n\nDetails: {detail}")


def _split_csv(text: str) -> list[str]:
    """Split comma-separated input into a list of stripped non-empty strings."""
    return [item.strip() for item in text.split(",") if item.strip()]


def _deduplicate_skills(skills: list[str]) -> list[str]:
    """Deduplicate skill names case-insensitively while preserving order."""
    unique: list[str] = []
    seen_lower: set[str] = set()
    for skill in skills:
        cleaned = skill.strip()
        if cleaned and cleaned.lower() not in seen_lower:
            unique.append(cleaned)
            seen_lower.add(cleaned.lower())
    return unique


def _init_state() -> None:
    """Initialize Streamlit session state keys cleanly."""
    defaults: dict[str, Any] = {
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
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _fetch_skill_recommendations(backend_url: str, job_title: str) -> None:
    """Call POST /recommend-skills for job_title without overwriting selected skills."""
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
            "POST",
            backend_url,
            "/recommend-skills",
            payload={"job_title": cleaned_title},
        )

    st.session_state["last_recommended_title"] = cleaned_title.lower()
    if ok and isinstance(body.get("recommended_skills"), list):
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
    """Keep master selected_skills synchronized when user edits dropdown tags."""
    st.session_state["selected_skills"] = _deduplicate_skills(
        list(st.session_state.get("skills_multiselect", []))
    )


def _add_manual_skills() -> None:
    """Add manually entered skills (single or comma-separated) without duplicates."""
    raw = st.session_state.get("manual_skill_input", "")
    new_items = _split_csv(raw)
    if not new_items:
        return
    combined = _deduplicate_skills(list(st.session_state["selected_skills"]) + new_items)
    st.session_state["selected_skills"] = combined
    st.session_state["skills_multiselect"] = combined
    st.session_state["manual_skill_input"] = ""


def _clear_all_skills() -> None:
    """Clear all currently selected skills."""
    st.session_state["selected_skills"] = []
    st.session_state["skills_multiselect"] = []


def _validate_generate_inputs(
    job_title: str,
    skills: list[str],
    rel_min: float,
    rel_max: float,
    tot_min: float,
    tot_max: float,
    job_type: str | None,
) -> list[str]:
    """Validate mandatory and optional form fields and return any error messages."""
    errors: list[str] = []

    cleaned_title = job_title.strip()
    if not cleaned_title:
        errors.append("Job Title is required.")
    elif len(cleaned_title) < 2:
        errors.append("Job Title must contain at least 2 characters.")

    if not skills:
        errors.append("At least one Skill must be selected or entered manually.")

    if rel_min < 0 or rel_max < 0 or tot_min < 0 or tot_max < 0:
        errors.append("Experience values cannot be negative.")
    if rel_min > rel_max:
        errors.append("Relevant minimum experience must not exceed maximum experience.")
    if tot_min > tot_max:
        errors.append("Total minimum experience must not exceed maximum experience.")
    if tot_min < rel_min or tot_max < rel_max:
        errors.append("Total experience cannot be less than relevant experience.")

    if not job_type or job_type not in JOB_TYPE_OPTIONS:
        errors.append("Job Type must be selected.")

    return errors


def _store_generated_jd(jd_data: dict[str, Any], message: str) -> None:
    """Save newly generated JD and its document representation into session state."""
    doc_text = jd_data.get("formatted_jd") or format_jd_document(jd_data)
    jd_data["formatted_jd"] = doc_text
    st.session_state["current_jd"] = jd_data
    st.session_state["jd_document_text"] = doc_text
    st.session_state["is_editing"] = False
    st.session_state["approved_response"] = None
    st.session_state["jd_version"] += 1
    st.session_state["last_status_msg"] = message


def main() -> None:
    st.set_page_config(
        page_title="L&T GenAI Recruitment Assistant - Module 1",
        page_icon="📄",
        layout="wide",
    )
    _init_state()

    st.title("L&T GenAI Recruitment Assistant — Module 1")
    st.caption(
        "Internal HR-support tool to recommend skills, generate, review, edit, and approve Job Descriptions."
    )

    with st.sidebar:
        st.header("Backend Server")
        backend_url = st.text_input(
            "FastAPI Server URL",
            value=DEFAULT_BACKEND_URL,
            help="URL where Uvicorn is running (default: http://127.0.0.1:8000).",
        )

        col_status, col_reset = st.columns(2)
        with col_status:
            if st.button("Check Health", use_container_width=True):
                ok_root, code_root, body_root = _call_api("GET", backend_url, "/")
                ok_health, code_health, body_health = _call_api(
                    "GET", backend_url, "/health"
                )
                if ok_root and ok_health:
                    st.success(f"Online ({body_health.get('status', 'healthy')})")
                else:
                    _show_api_error(
                        code_health or code_root,
                        body_health if not ok_health else body_root,
                    )

        with col_reset:
            if st.button("Reset Form", use_container_width=True):
                st.session_state["current_jd"] = None
                st.session_state["jd_document_text"] = ""
                st.session_state["is_editing"] = False
                st.session_state["last_generate_payload"] = None
                st.session_state["approved_response"] = None
                st.session_state["last_status_msg"] = None
                st.session_state["recommended_skills"] = []
                st.session_state["last_recommended_title"] = ""
                st.session_state["recommend_error"] = None
                st.session_state["selected_skills"] = []
                st.session_state["skills_multiselect"] = []
                st.session_state["manual_skill_input"] = ""
                st.session_state["jd_version"] += 1
                for form_key in (
                    "gen_job_title",
                    "gen_job_type",
                    "gen_rel_min",
                    "gen_rel_max",
                    "gen_tot_min",
                    "gen_tot_max",
                    "gen_education",
                ):
                    st.session_state.pop(form_key, None)
                st.rerun()

        st.markdown("---")
        st.info(
            "Start backend first:\n\n"
            "`cd backend`\n\n"
            "`.\\venv\\Scripts\\uvicorn.exe main:app --reload`"
        )

    st.subheader("1. Generate Job Description")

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
            f"Final Skills ({len(st.session_state['selected_skills'])}): "
            + " | ".join(f"`{s}`" for s in st.session_state["selected_skills"])
        )

    col_exp, col_meta = st.columns(2)
    with col_exp:
        st.markdown("**Relevant Experience (Years) ***")
        rel_col1, rel_col2 = st.columns(2)
        with rel_col1:
            rel_min_exp = st.number_input(
                "Minimum (Relevant)",
                min_value=0.0,
                max_value=50.0,
                value=3.0,
                step=0.5,
                key="gen_rel_min",
            )
        with rel_col2:
            rel_max_exp = st.number_input(
                "Maximum (Relevant)",
                min_value=0.0,
                max_value=50.0,
                value=5.0,
                step=0.5,
                key="gen_rel_max",
            )

        st.markdown("**Total Experience (Years) ***")
        tot_col1, tot_col2 = st.columns(2)
        with tot_col1:
            tot_min_exp = st.number_input(
                "Minimum (Total)",
                min_value=0.0,
                max_value=50.0,
                value=5.0,
                step=0.5,
                key="gen_tot_min",
            )
        with tot_col2:
            tot_max_exp = st.number_input(
                "Maximum (Total)",
                min_value=0.0,
                max_value=50.0,
                value=10.0,
                step=0.5,
                key="gen_tot_max",
            )

    with col_meta:
        job_type_input = st.selectbox(
            "Job Type *",
            options=JOB_TYPE_OPTIONS,
            index=None,
            placeholder="Select Job Type",
            key="gen_job_type",
        )
        education_input = st.text_input(
            "Education Qualification (Optional)",
            placeholder="Enter required qualifications (e.g., B.Tech, B.E., M.Tech, MCA, MBA)",
            key="gen_education",
        )

    st.markdown("")
    if st.button("Generate JD via Gemini", type="primary", key="generate_jd_btn"):
        pending_manual = _split_csv(st.session_state.get("manual_skill_input", ""))
        final_skills = _deduplicate_skills(
            list(st.session_state["selected_skills"]) + pending_manual
        )
        if pending_manual:
            st.session_state["selected_skills"] = final_skills
            st.session_state["skills_multiselect"] = final_skills
            st.session_state["manual_skill_input"] = ""

        validation_errors = _validate_generate_inputs(
            job_title=job_title_input,
            skills=final_skills,
            rel_min=rel_min_exp,
            rel_max=rel_max_exp,
            tot_min=tot_min_exp,
            tot_max=tot_max_exp,
            job_type=job_type_input,
        )

        if validation_errors:
            st.error(
                "Please fix the following validation issues:\n- "
                + "\n- ".join(validation_errors)
            )
        else:
            payload = {
                "job_title": job_title_input.strip(),
                "skills": final_skills,
                "relevant_experience": {
                    "min_years": rel_min_exp,
                    "max_years": rel_max_exp,
                },
                "total_experience": {
                    "min_years": tot_min_exp,
                    "max_years": tot_max_exp,
                },
                "job_type": job_type_input,
                "education_qualifications": _split_csv(education_input),
            }
            st.session_state["last_generate_payload"] = payload
            with st.spinner("Generating professional Job Description via Gemini..."):
                ok, status_code, body = _call_api(
                    "POST", backend_url, "/generate-jd", payload=payload
                )

            if ok and isinstance(body.get("data"), dict):
                _store_generated_jd(
                    body["data"],
                    body.get("message", "Job description generated successfully."),
                )
                st.rerun()
            else:
                _show_api_error(status_code, body)

    if st.session_state["last_status_msg"]:
        st.success(st.session_state["last_status_msg"])

    current_jd = st.session_state["current_jd"]
    if current_jd:
        version = st.session_state["jd_version"]
        st.markdown("---")
        st.subheader("2. Review & Edit Job Description")

        with st.container(border=True):
            h1, h2, h3 = st.columns(3)
            h1.markdown(f"**Job Title**\n\n{current_jd.get('job_title', '-')}")
            h2.markdown(
                f"**Seniority Level**\n\n{current_jd.get('seniority_level') or 'Not Specified'}"
            )
            h3.markdown(f"**Employment Type**\n\n{current_jd.get('job_type') or '-'}")

        btn_edit, btn_save, btn_approve, btn_regen = st.columns(4)

        with btn_edit:
            edit_label = (
                "Cancel Editing" if st.session_state["is_editing"] else "Edit Job Description"
            )
            if st.button(edit_label, use_container_width=True, key=f"toggle_edit_{version}"):
                st.session_state["is_editing"] = not st.session_state["is_editing"]
                st.rerun()

        if st.session_state["is_editing"]:
            st.info(
                "Edit the complete Job Description document below. "
                "Click **Save Changes** to store your edits without calling Gemini."
            )
            edited_doc_text = st.text_area(
                "Edit Complete Job Description Document",
                value=st.session_state["jd_document_text"],
                height=620,
                key=f"doc_editor_{version}",
            )
        else:
            edited_doc_text = st.session_state["jd_document_text"]
            with st.container(border=True):
                st.markdown(edited_doc_text)

        with btn_save:
            if st.button(
                "Save Changes",
                use_container_width=True,
                disabled=not st.session_state["is_editing"],
                key=f"save_changes_{version}",
            ):
                synced_payload = sync_jd_from_document(current_jd, edited_doc_text)
                ok, status_code, body = _call_api(
                    "PUT", backend_url, "/job-description", payload=synced_payload
                )
                if ok and isinstance(body.get("data"), dict):
                    st.session_state["current_jd"] = body["data"]
                    st.session_state["jd_document_text"] = (
                        body["data"].get("formatted_jd") or edited_doc_text.strip()
                    )
                    st.session_state["is_editing"] = False
                    st.session_state["approved_response"] = None
                    st.session_state["jd_version"] += 1
                    st.session_state["last_status_msg"] = body.get(
                        "message", "Job description updated successfully."
                    )
                    st.rerun()
                else:
                    _show_api_error(status_code, body)

        with btn_approve:
            if st.button(
                "Approve Job Description",
                type="primary",
                use_container_width=True,
                key=f"approve_jd_{version}",
            ):
                payload_to_approve = (
                    sync_jd_from_document(current_jd, edited_doc_text)
                    if st.session_state["is_editing"]
                    else current_jd
                )
                ok, status_code, body = _call_api(
                    "POST", backend_url, "/approve-jd", payload=payload_to_approve
                )
                if ok and isinstance(body.get("data"), dict):
                    st.session_state["current_jd"] = body["data"]
                    st.session_state["jd_document_text"] = (
                        body["data"].get("formatted_jd") or edited_doc_text.strip()
                    )
                    st.session_state["is_editing"] = False
                    st.session_state["approved_response"] = body
                    st.session_state["last_status_msg"] = None
                    st.session_state["jd_version"] += 1
                    st.rerun()
                else:
                    _show_api_error(status_code, body)

        with btn_regen:
            if st.button(
                "Regenerate JD",
                use_container_width=True,
                disabled=st.session_state["last_generate_payload"] is None,
                key=f"regenerate_jd_{version}",
            ):
                regen_payload = st.session_state["last_generate_payload"]
                with st.spinner("Regenerating Job Description via Gemini..."):
                    ok, status_code, body = _call_api(
                        "POST", backend_url, "/generate-jd", payload=regen_payload
                    )
                if ok and isinstance(body.get("data"), dict):
                    _store_generated_jd(
                        body["data"],
                        "Job description regenerated successfully.",
                    )
                    st.rerun()
                else:
                    _show_api_error(status_code, body)

        with st.expander("View Synchronized Structured JSON (for Module 2)"):
            st.json(current_jd)

    approved = st.session_state["approved_response"]
    if approved:
        st.markdown("---")
        st.subheader("3. Approved Job Description (Ready for Module 2)")
        st.success(
            f"{approved.get('message', 'Job description approved successfully.')} "
            f"(status: {approved.get('status', 'approved')})"
        )
        with st.container(border=True):
            st.markdown(approved["data"].get("formatted_jd", ""))
        with st.expander("Approved Structured JSON Payload"):
            st.json(approved)
        st.download_button(
            label="Download Approved JD JSON",
            data=json.dumps(approved, indent=2),
            file_name="approved_job_description.json",
            mime="application/json",
        )
        
if __name__ == "__main__":
    main()
