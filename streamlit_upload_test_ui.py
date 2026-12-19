"""Standalone Streamlit UI for Module 2: Resume Upload, Matching & HR Shortlisting.

Communicates exclusively with the FastAPI backend via REST endpoints.
All batch/candidate/shortlisting data is temporary (in-memory session & temp files).
"""

import hashlib
import json
import time
from typing import Any

import httpx
import streamlit as st

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
MAX_BATCH_FILES = 20
REQUEST_TIMEOUT_SECONDS = 120.0

SAMPLE_APPROVED_JDS: dict[str, dict[str, Any]] = {
    "Python Backend Developer (Full-Time, Mid-Level)": {
        "job_title": "Python Backend Developer",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "relevant_experience": "3-5 years",
        "total_experience": "5-7 years",
        "job_overview": (
            "Full-Time Python Backend Developer responsible for building and maintaining "
            "scalable backend services, REST APIs with FastAPI, and relational SQL databases."
        ),
        "job_summary": "Design and maintain Python backend APIs with FastAPI and SQL.",
        "responsibilities": [
            "Design, build, and maintain RESTful APIs using Python and FastAPI.",
            "Write and optimize relational SQL queries and database schemas.",
            "Implement unit tests, API validation, and error handling.",
        ],
        "core_skills": [
            "Python: Core backend language.",
            "FastAPI: Async REST API framework.",
            "SQL: Relational querying and schema optimization.",
            "REST API: HTTP service design and validation.",
        ],
        "technical_skills": ["Python", "FastAPI", "SQL", "REST API"],
        "mandatory_skills": ["Python", "FastAPI", "SQL", "REST API"],
        "preferred_skills": ["Docker"],
        "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-7 years",
        "experience_details": "3-5 years relevant Python backend experience within 5-7 years total.",
        "qualifications": [
            "Bachelor's degree in Computer Science, Information Technology, Software Engineering, or a related discipline."
        ],
    },
    "Data Scientist (Full-Time, Mid-Level)": {
        "job_title": "Data Scientist",
        "seniority_level": "Mid-Level",
        "job_type": "Full-Time",
        "relevant_experience": "2-4 years",
        "total_experience": "3-6 years",
        "job_overview": (
            "Full-Time Data Scientist developing machine learning models, statistical analyses, "
            "and data pipelines using Python and SQL."
        ),
        "job_summary": "Build and evaluate ML models and analytics pipelines with Python and SQL.",
        "responsibilities": [
            "Develop predictive machine learning models using Python and Scikit-learn.",
            "Perform exploratory data analysis, feature engineering, and SQL querying.",
            "Evaluate and validate model performance for production readiness.",
        ],
        "core_skills": [
            "Python: Data processing and modeling.",
            "Machine Learning: Supervised and unsupervised modeling.",
            "SQL: Data extraction and aggregation.",
            "Statistics: Experiment design and hypothesis testing.",
        ],
        "technical_skills": ["Python", "Machine Learning", "SQL", "Statistics"],
        "mandatory_skills": ["Python", "Machine Learning", "SQL"],
        "preferred_skills": ["Statistics"],
        "experience": "Relevant Experience: 2-4 years; Total Professional Experience: 3-6 years",
        "experience_details": "2-4 years relevant ML/data science experience within 3-6 years total.",
        "qualifications": [
            "Bachelor's or Master's degree in Statistics, Data Science, Computer Science, Mathematics, or a related discipline."
        ],
    },
}


def _call_json_api(
    method: str,
    base_url: str,
    endpoint: str,
    json_body: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[bool, int | None, dict[str, Any]]:
    url = f"{base_url.strip().rstrip('/')}{endpoint}"
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = client.request(method=method, url=url, json=json_body, params=params)
        data = resp.json() if resp.content else {}
        if not isinstance(data, dict):
            return False, resp.status_code, {"message": "Unexpected response format."}
        ok = 200 <= resp.status_code < 300 and data.get("success", True) is not False
        return ok, resp.status_code, data
    except httpx.ConnectError:
        return False, None, {"message": f"Cannot reach backend at {base_url}."}
    except Exception as exc:  # noqa: BLE001
        return False, None, {"message": "Request error", "error": str(exc)}


def _upload_batch_api(
    base_url: str,
    approved_jd: dict[str, Any],
    staged_files: list[dict[str, Any]],
    weights: dict[str, float],
) -> tuple[bool, int | None, dict[str, Any]]:
    url = f"{base_url.strip().rstrip('/')}/api/v1/resumes/upload"
    multipart_files = [
        ("files", (item["name"], item["bytes"], "application/pdf"))
        for item in staged_files
    ]
    form_data = {
        "approved_jd_json": json.dumps(approved_jd),
        "scoring_weights_json": json.dumps(weights),
    }
    try:
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            resp = client.post(url, data=form_data, files=multipart_files)
        data = resp.json() if resp.content else {}
        ok = 200 <= resp.status_code < 300 and data.get("success", True) is not False
        return ok, resp.status_code, data
    except httpx.ConnectError:
        return False, None, {"message": f"Cannot reach backend at {base_url}."}
    except Exception as exc:  # noqa: BLE001
        return False, None, {"message": "Upload error", "error": str(exc)}


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "selected_jd": None,
        "scoring_weight_rows": [{"id": idx, "category_name": "", "weight": None} for idx in range(5)],
        "next_weight_row_id": 5,
        "staged_pdfs": [],  # list of {"name", "bytes", "size", "sha256"}
        "removed_names": set(),
        "active_batch_id": None,
        "batch_status": None,
        "batch_candidates": None,
        "selected_candidate_id": None,
        "decision_feedback": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _extract_jd_dict(raw_json: dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw_json.get("data"), dict):
        return raw_json["data"]
    return raw_json


def main() -> None:
    st.set_page_config(
        page_title="L&T GenAI Recruitment Assistant — Module 2",
        page_icon="📋",
        layout="wide",
    )
    _init_state()

    st.title("L&T GenAI Recruitment Assistant — Module 2")
    st.caption(
        "Resume Upload, Queue Processing, Hybrid AI Matching, Candidate Ranking & HR Shortlisting"
    )
    st.warning(
        "Temporary Session Mode: Uploaded PDFs and processing results are kept only in memory "
        "and temporary local files (no database). Data clears when the backend restarts."
    )

    with st.sidebar:
        st.header("Backend Connection")
        backend_url = st.text_input("FastAPI Server URL", value=DEFAULT_BACKEND_URL)
        if st.button("Check Backend Health", use_container_width=True):
            ok, code, body = _call_json_api("GET", backend_url, "/health")
            if ok:
                st.success(f"Online (HTTP {code}): {body.get('status')}")
            else:
                st.error(body.get("message", "Health check failed"))

        st.markdown("---")
        st.info(
            "Run backend from `backend/`:\n\n"
            "`uvicorn main:app --reload`"
        )

    # =========================================================================
    # Screen 1 – Job Description Selection (from Module 1)
    # =========================================================================
    st.header("Screen 1 — Select Approved Job Description (Module 1)")
    jd_source_tab1, jd_source_tab2 = st.tabs(
        ["Load Approved JD JSON", "Select Sample / Module 1 JD"]
    )

    with jd_source_tab1:
        jd_file = st.file_uploader(
            "Upload approved_job_description.json exported from Module 1",
            type=["json"],
            key="module1_jd_json_upload",
        )
        if jd_file is not None:
            try:
                loaded = json.loads(jd_file.getvalue().decode("utf-8"))
                st.session_state["selected_jd"] = _extract_jd_dict(loaded)
                st.success(
                    f"Loaded Approved JD: {st.session_state['selected_jd'].get('job_title', 'JD')}"
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Invalid JD JSON file: {exc}")

    with jd_source_tab2:
        sample_choice = st.selectbox(
            "Choose a pre-approved Module 1 sample JD or paste JSON below",
            options=list(SAMPLE_APPROVED_JDS.keys()),
        )
        if st.button("Use Selected Sample JD", key="use_sample_jd_btn"):
            st.session_state["selected_jd"] = SAMPLE_APPROVED_JDS[sample_choice]

    selected_jd = st.session_state.get("selected_jd")
    if selected_jd:
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.markdown(f"**Job Title:** {selected_jd.get('job_title', '-')}")
            c2.markdown(f"**Seniority:** {selected_jd.get('seniority_level') or 'N/A'}")
            c3.markdown(f"**Job Type:** {selected_jd.get('job_type') or 'N/A'}")
            st.markdown(
                f"**Mandatory Skills:** {', '.join(selected_jd.get('mandatory_skills') or selected_jd.get('technical_skills') or [])}"
            )
            st.markdown(f"**Experience:** {selected_jd.get('experience', 'N/A')}")
            st.markdown(
                f"**Qualifications:** {'; '.join(selected_jd.get('qualifications') or [])}"
            )
    else:
        st.info("Please select or upload an approved Module 1 Job Description to proceed.")

    st.markdown("---")

    # =========================================================================
    # Screen 2 – Resume Upload (Drag & Drop, Max 20 PDFs, Validation)
    # =========================================================================
    st.header("Screen 2 — Upload Candidate Resumes (PDF Batch)")

    with st.expander("Configure Hybrid Scoring Weights", expanded=True):
        weight_rows = st.session_state["scoring_weight_rows"]
        h1, h2, h3 = st.columns([5, 3, 2])
        h1.markdown("**Category Name**")
        h2.markdown("**Weight (%)**")
        h3.markdown("**Action**")
        for idx, row in enumerate(weight_rows):
            rid = row["id"]
            n_key = f"u_cat_name_{rid}"
            p_key = f"u_cat_pct_{rid}"
            st.session_state.setdefault(n_key, row.get("category_name", ""))
            st.session_state.setdefault(p_key, row.get("weight", None))
            c_n, c_p, c_a = st.columns([5, 3, 2])
            row["category_name"] = c_n.text_input(
                f"Category Name {idx + 1}", placeholder="Enter category name", key=n_key, label_visibility="collapsed"
            )
            row["weight"] = c_p.number_input(
                f"Weight (%) {idx + 1}", step=1.0, placeholder="0.0", key=p_key, label_visibility="collapsed"
            )
            if idx >= 5:
                if c_a.button("Remove", key=f"u_rm_cat_{rid}"):
                    st.session_state["scoring_weight_rows"] = [r for r in weight_rows if r["id"] != rid]
                    st.session_state.pop(n_key, None)
                    st.session_state.pop(p_key, None)
                    st.rerun()
            else:
                c_a.caption("Required")
        if st.button("+ Add Scoring Category", key="u_add_cat_btn"):
            nid = int(st.session_state["next_weight_row_id"])
            st.session_state["next_weight_row_id"] = nid + 1
            st.session_state["scoring_weight_rows"].append({"id": nid, "category_name": "", "weight": None})
            st.rerun()

        row_errors: list[str] = []
        seen_names: set[str] = set()
        weights_sum = 0.0
        for idx, row in enumerate(weight_rows, start=1):
            cn = str(row.get("category_name") or "").strip()
            cw = row.get("weight")
            if not cn:
                row_errors.append(f"Row {idx}: Category name cannot be empty.")
            elif cn.lower() in seen_names:
                row_errors.append(f"Row {idx}: Duplicate category '{cn}'.")
            seen_names.add(cn.lower())
            if cw is None:
                row_errors.append(f"Row {idx}: Enter weight (%).")
            else:
                weights_sum += float(cw)
                if float(cw) <= 0 or float(cw) > 100:
                    row_errors.append(f"Row {idx}: Weight must be > 0 and <= 100.")
        weights_sum = round(weights_sum, 2)
        st.markdown(f"**Total Allocated Weight: {weights_sum:.2f} / 100%**")
        for msg in row_errors:
            st.error(msg)
        if weights_sum < 100.0 - 0.01:
            st.warning(f"Remaining percentage: {100.0 - weights_sum:.2f}%")
        elif weights_sum > 100.0 + 0.01:
            st.error(f"Exceeds 100% by {weights_sum - 100.0:.2f}%")
        elif not row_errors and len(weight_rows) >= 5:
            st.success("Total weight equals 100.0%.")
        weights_valid = (not row_errors) and len(weight_rows) >= 5 and abs(weights_sum - 100.0) <= 0.01

    uploaded_widgets = st.file_uploader(
        "Drag and drop candidate resumes (PDF only, max 20 files per batch)",
        type=["pdf"],
        accept_multiple_files=True,
        key="resume_batch_uploader",
    )

    valid_staged: list[dict[str, Any]] = []
    validation_errors: list[str] = []
    seen_hashes: dict[str, str] = {}

    if uploaded_widgets:
        if len(uploaded_widgets) > MAX_BATCH_FILES:
            validation_errors.append(
                f"Selected {len(uploaded_widgets)} files. Maximum allowed is {MAX_BATCH_FILES} PDFs per batch."
            )

        for uf in uploaded_widgets:
            if uf.name in st.session_state["removed_names"]:
                continue
            raw_bytes = uf.getvalue()
            if not uf.name.lower().endswith(".pdf"):
                validation_errors.append(f"'{uf.name}': Only .pdf extension is allowed.")
                continue
            if len(raw_bytes) == 0:
                validation_errors.append(f"'{uf.name}': Empty file (0 bytes).")
                continue
            if not raw_bytes.lstrip()[:16].startswith(b"%PDF-"):
                validation_errors.append(f"'{uf.name}': Invalid PDF header signature.")
                continue
            file_hash = hashlib.sha256(raw_bytes).hexdigest()
            if file_hash in seen_hashes:
                validation_errors.append(
                    f"'{uf.name}': Duplicate file content of '{seen_hashes[file_hash]}'."
                )
                continue
            seen_hashes[file_hash] = uf.name
            valid_staged.append(
                {
                    "name": uf.name,
                    "bytes": raw_bytes,
                    "size": len(raw_bytes),
                    "sha256": file_hash,
                }
            )

    st.metric("Total Files", f"{len(valid_staged)}/{MAX_BATCH_FILES}")

    if validation_errors:
        st.error("Upload validation issues:\n- " + "\n- ".join(validation_errors))

    if valid_staged:
        st.write("**Selected Resumes:**")
        for idx, item in enumerate(valid_staged):
            col_name, col_size, col_rm = st.columns([6, 2, 2])
            col_name.write(f"{idx + 1}. `{item['name']}`")
            col_size.write(f"{round(item['size'] / 1024, 1)} KB")
            if col_rm.button("Remove", key=f"rm_{idx}_{item['name']}"):
                st.session_state["removed_names"].add(item["name"])
                st.rerun()

    can_submit = (
        selected_jd is not None
        and 1 <= len(valid_staged) <= MAX_BATCH_FILES
        and not validation_errors
        and weights_valid
    )

    if st.button("Upload and Process", type="primary", disabled=not can_submit):
        weights_payload = {
            "categories": [
                {"category_name": str(r["category_name"]).strip(), "weight": float(r["weight"])}
                for r in st.session_state["scoring_weight_rows"]
            ]
        }
        with st.spinner(f"Uploading {len(valid_staged)} PDF(s) to queue..."):
            ok, code, body = _upload_batch_api(
                backend_url, selected_jd, valid_staged, weights_payload
            )
        if ok:
            st.session_state["active_batch_id"] = body["batch_id"]
            st.session_state["removed_names"] = set()
            st.session_state["selected_candidate_id"] = None
            st.session_state["decision_feedback"] = None
            st.success(f"{body.get('message')} (Batch ID: `{body['batch_id']}`)")
        else:
            st.error(
                f"Upload failed (HTTP {code}): {body.get('error', body.get('message'))}"
            )

    batch_id = st.session_state.get("active_batch_id")
    if not batch_id:
        return

    st.markdown("---")

    # =========================================================================
    # Screen 3 – Processing Dashboard
    # =========================================================================
    st.header("Screen 3 — Queue Processing Dashboard")
    col_ref, col_auto = st.columns([2, 3])
    refresh_clicked = col_ref.button("Refresh Batch Status")
    auto_poll = col_auto.checkbox("Auto-refresh until batch completes", value=True)

    ok_st, _, status_body = _call_json_api(
        "GET", backend_url, f"/api/v1/resumes/batches/{batch_id}/status"
    )
    if ok_st:
        st.session_state["batch_status"] = status_body
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Uploaded", status_body["total_uploaded"])
        m2.metric("Pending", status_body["pending"])
        m3.metric("Processing", status_body["processing"])
        m4.metric("Completed", status_body["completed"])
        m5.metric("Failed", status_body["failed"])

        st.dataframe(status_body["jobs"], use_container_width=True)

        if auto_poll and not status_body["is_complete"]:
            time.sleep(1.5)
            st.rerun()

    st.markdown("---")

    # =========================================================================
    # Screen 4 – Candidate Results & Ranking
    # =========================================================================
    st.header("Screen 4 — Candidate Results & Ranking")
    f1, f2, f3 = st.columns(3)
    sort_by = f1.selectbox("Sort Ranked Candidates By", ["score", "name"])
    min_score = f2.slider("Minimum Match Score (%)", 0.0, 100.0, 0.0, 5.0)
    decision_filter = f3.selectbox(
        "Filter by HR Decision",
        ["All", "Undecided", "Shortlist", "Reject", "Keep for Review"],
    )

    ok_cand, _, cand_body = _call_json_api(
        "GET",
        backend_url,
        f"/api/v1/resumes/batches/{batch_id}/candidates",
        params={
            "sort_by": sort_by,
            "min_score": min_score,
            "decision_filter": decision_filter,
        },
    )
    if not ok_cand:
        st.error(cand_body.get("error", cand_body.get("message", "Unable to fetch candidates")))
        return

    ranked = cand_body.get("ranked_candidates", [])
    failed = cand_body.get("failed_candidates", [])

    if ranked:
        table_rows = [
            {
                "Rank": row["rank"],
                "Candidate ID": row["candidate_id"],
                "Name": row["candidate_name"] or "Not Specified",
                "Email": row["email"] or "-",
                "File": row["filename"],
                "Match Score (%)": row["match_score"],
                "AI Recommendation": row["ai_recommendation"],
                "HR Decision": (row["hr_decision"]["hr_decision"] if row.get("hr_decision") else "Pending Review"),
                "Status": row["processing_status"],
            }
            for row in ranked
        ]
        st.dataframe(table_rows, use_container_width=True)
    else:
        st.info("No completed ranked candidates match the current filter yet.")

    if failed:
        with st.expander(f"Failed Resumes ({len(failed)}) — Excluded from Ranking"):
            st.dataframe(failed, use_container_width=True)

    if not ranked:
        return

    st.markdown("---")

    # =========================================================================
    # Screen 5 – Candidate Evaluation & Report
    # =========================================================================
    st.header("Screen 5 — Detailed Candidate Evaluation Report")
    label_map = {
        f"Rank #{r['rank']} | {r.get('candidate_name') or r['filename']} ({r['match_score']}%) [{r['candidate_id']}]": r["candidate_id"]
        for r in ranked
    }
    chosen_label = st.selectbox("Select Candidate to Inspect", options=list(label_map.keys()))
    candidate_id = label_map[chosen_label]

    ok_det, _, det_body = _call_json_api(
        "GET", backend_url, f"/api/v1/resumes/candidates/{candidate_id}"
    )
    ok_rep, _, rep_body = _call_json_api(
        "GET", backend_url, f"/api/v1/resumes/candidates/{candidate_id}/report"
    )

    if ok_det and ok_rep:
        report = rep_body["report"]
        scores = report["component_scores"]
        matching = det_body["matching_analysis"]
        extracted = det_body["extracted_resume"]

        st.subheader(
            f"{report['candidate_info'].get('candidate_name')} — Score: {report['overall_matching_score']}% ({report['ai_recommendation']})"
        )
        st.caption(scores["formula_description"])

        cat_scores = scores.get("category_scores") or []
        if cat_scores:
            cols = st.columns(min(len(cat_scores), 5))
            for idx_c, cat_item in enumerate(cat_scores):
                cols[idx_c % len(cols)].metric(
                    cat_item["category_name"],
                    f"{cat_item['weighted_score']} / {cat_item['weight_percentage']}",
                )
        else:
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.metric("Technical Skills", f"{scores['technical_skills_score']} / {scores['weights_used']['technical_skills']}")
            s2.metric("Experience", f"{scores['experience_score']} / {scores['weights_used']['experience']}")
            s3.metric("Education", f"{scores['education_score']} / {scores['weights_used']['education']}")
            s4.metric("Semantic", f"{scores['semantic_similarity_score']} / {scores['weights_used']['semantic_similarity']}")
            s5.metric("Projects/Resp.", f"{scores['projects_and_responsibilities_score']} / {scores['weights_used']['projects_and_responsibilities']}")

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Matching Skills**")
            st.write(report.get("matching_skills") or ["None"])
            st.markdown("**Missing Skills**")
            st.write(report.get("missing_skills") or ["None"])
            st.markdown("**Strengths**")
            st.write(report.get("strengths") or ["None"])
            st.markdown("**Potential Gaps**")
            st.write(report.get("potential_gaps") or ["None"])
        with col_r:
            st.markdown("**Gemini Evaluation Summary**")
            st.write(report.get("gemini_evaluation_summary"))
            st.markdown("**Technical Skills Analysis**")
            st.write(report.get("technical_skills_analysis"))
            st.markdown("**Experience & Education Analysis**")
            st.write(report.get("experience_analysis"))
            st.write(report.get("education_analysis"))

        with st.expander("Facts vs AI Interpretations vs Missing Evidence"):
            st.json(report.get("evidence_breakdown"))

        with st.expander("Full Extracted Resume JSON & Matching Analysis"):
            st.json({"extracted_resume": extracted, "matching_analysis": matching})

        # =====================================================================
        # Screen 6 – Human-in-the-Loop HR Shortlisting
        # =====================================================================
        st.markdown("---")
        st.header("Screen 6 — Human-in-the-Loop HR Shortlisting")
        st.info(
            f"AI Recommendation (Advisory Only): **{report['ai_recommendation']}** "
            f"(Score: **{report['overall_matching_score']}%**). HR workers retain full "
            "authority to Shortlist, Reject, or Keep for Review regardless of AI score."
        )

        existing_decision = rep_body.get("hr_decision")
        if existing_decision:
            st.success(
                f"Current HR Decision: **{existing_decision['hr_decision']}** "
                f"| Manual Override: **{existing_decision['is_manual_override']}** "
                f"| Reason: {existing_decision.get('override_reason') or 'N/A'} "
                f"| Recorded: {existing_decision['decision_timestamp']}"
            )

        override_reason = st.text_area(
            "Reason for Decision / Manual Override Note (Optional)",
            placeholder="e.g., Strong core Python & systems background; manually shortlisting despite missing preferred Docker experience.",
            key=f"reason_{candidate_id}",
        )
        worker_id = st.text_input(
            "HR Worker Identifier (Optional)",
            placeholder="e.g., hr_worker_1",
            key=f"worker_{candidate_id}",
        )

        b1, b2, b3 = st.columns(3)
        chosen_decision = None
        if b1.button("Shortlist", type="primary", use_container_width=True, key=f"sl_{candidate_id}"):
            chosen_decision = "Shortlist"
        if b2.button("Keep for Review", use_container_width=True, key=f"kr_{candidate_id}"):
            chosen_decision = "Keep for Review"
        if b3.button("Reject", use_container_width=True, key=f"rj_{candidate_id}"):
            chosen_decision = "Reject"

        if chosen_decision:
            ok_dec, code_dec, dec_body = _call_json_api(
                "POST",
                backend_url,
                f"/api/v1/resumes/candidates/{candidate_id}/decision",
                json_body={
                    "decision": chosen_decision,
                    "override_reason": override_reason,
                    "worker_identifier": worker_id or None,
                },
            )
            if ok_dec:
                st.session_state["decision_feedback"] = dec_body.get("message")
                st.rerun()
            else:
                st.error(f"HTTP {code_dec}: {dec_body.get('error', dec_body.get('message'))}")

        if st.session_state.get("decision_feedback"):
            st.success(st.session_state["decision_feedback"])


if __name__ == "__main__":
    main()
