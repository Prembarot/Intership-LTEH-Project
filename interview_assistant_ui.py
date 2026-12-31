"""Optional Streamlit UI component with separated Common JD & Candidate-Specific Questions."""

import hashlib
import json
from typing import Any, Callable

import streamlit as st

_DIFFICULTY_COLORS: dict[str, str] = {
    "Easy": "green",
    "Medium": "orange",
    "Hard": "red",
}


def _init_interview_ui_state() -> None:
    st.session_state.setdefault("common_jd_questions_cache", {})
    st.session_state.setdefault("common_jd_fetched_keys", set())
    st.session_state.setdefault("common_jd_in_flight_ids", set())
    st.session_state.setdefault("common_jd_last_error", {})

    st.session_state.setdefault("candidate_questions_cache", {})
    st.session_state.setdefault("candidate_fetched_keys", set())
    st.session_state.setdefault("candidate_in_flight_ids", set())
    st.session_state.setdefault("candidate_last_error", {})


def _compute_local_jd_id(jd_dict: dict[str, Any]) -> str:
    """Compute canonical JD fingerprint matching backend compute_jd_signature."""
    canonical = {
        "job_title": str(jd_dict.get("job_title") or ""),
        "job_type": str(jd_dict.get("job_type") or ""),
        "relevant_experience": str(jd_dict.get("relevant_experience") or ""),
        "total_experience": str(jd_dict.get("total_experience") or ""),
        "technical_skills": list(jd_dict.get("technical_skills") or []),
        "mandatory_skills": list(jd_dict.get("mandatory_skills") or []),
        "preferred_skills": list(jd_dict.get("preferred_skills") or []),
        "responsibilities": list(jd_dict.get("responsibilities") or []),
        "qualifications": list(jd_dict.get("qualifications") or []),
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def _render_question_card(
    q: dict[str, Any],
    *,
    show_project: bool = False,
) -> None:
    """Render a clean HR question card without Resume Evidence, Evaluation Objective, or null fields."""
    q_num = q.get("question_id")
    diff = str(q.get("difficulty") or "Medium")
    diff_color = _DIFFICULTY_COLORS.get(diff, "blue")
    rel_skill = str(q.get("related_skill") or "").strip()
    rel_project = str(q.get("related_project") or "").strip() if show_project else ""

    with st.container(border=True):
        meta_parts = [
            f"**Question {q_num}**",
            f"**Difficulty:** :{diff_color}[{diff}]",
        ]
        if rel_skill:
            meta_parts.append(f"**Related Skill:** {rel_skill}")
        if rel_project:
            meta_parts.append(f"**Related Project:** {rel_project}")

        st.markdown(" &nbsp;|&nbsp; ".join(meta_parts))
        st.markdown(f"#### {q.get('question', '')}")

        pts = [str(p).strip() for p in (q.get("expected_answer_points") or []) if str(p).strip()]
        fups = [str(f).strip() for f in (q.get("follow_up_questions") or []) if str(f).strip()]
        if pts or fups:
            with st.expander("Expected Answer Points & Follow-up Questions", expanded=False):
                if pts:
                    st.markdown("**Expected Answer Points**")
                    st.markdown("\n".join(f"- {p}" for p in pts))
                if fups:
                    st.markdown("**Follow-up Questions**")
                    st.markdown("\n".join(f"- {f}" for f in fups))


def _render_common_jd_section(
    *,
    backend_url: str,
    call_api_fn: Callable[..., tuple[bool, int, Any]],
    show_api_error_fn: Callable[[int, Any], None],
) -> None:
    """Section A: Common JD-Based Interview Questions (shared across all candidates for that JD)."""
    st.markdown("#### Option 1: Common JD-Based Interview Questions")
    st.caption(
        "Generate one fixed set of JD-based questions per approved JD version. "
        "The exact same questions are reused across every shortlisted candidate for that JD."
    )

    ok_jds, _, jds_body = call_api_fn("GET", backend_url, "/interview/common/jds")
    backend_jds: list[dict[str, Any]] = (
        jds_body.get("jds", [])
        if ok_jds and isinstance(jds_body, dict) and isinstance(jds_body.get("jds"), list)
        else []
    )

    # Merge any approved JD stored in Streamlit session (before or alongside batches)
    jd_options: dict[str, dict[str, Any]] = {}
    for item in backend_jds:
        jid = item["jd_id"]
        jver = item.get("jd_version") or f"jd_{jid[:12]}"
        label = f"{item.get('job_title', 'Job Description')} ({jver})"
        jd_options[label] = {
            "jd_id": jid,
            "jd_version": jver,
            "job_title": item.get("job_title", "Job Description"),
            "batch_id": (item.get("batch_ids") or [None])[-1],
            "approved_jd": None,
            "summary": item,
        }

    session_jds: list[dict[str, Any]] = []
    if isinstance(st.session_state.get("active_upload_jd"), dict):
        session_jds.append(st.session_state["active_upload_jd"])
    for entry in st.session_state.get("approved_jds") or []:
        if isinstance(entry, dict) and isinstance(entry.get("jd"), dict):
            session_jds.append(entry["jd"])

    for s_jd in session_jds:
        jid = _compute_local_jd_id(s_jd)
        jver = f"jd_{jid[:12]}"
        label = f"{s_jd.get('job_title', 'Job Description')} ({jver})"
        if label not in jd_options:
            jd_options[label] = {
                "jd_id": jid,
                "jd_version": jver,
                "job_title": s_jd.get("job_title", "Job Description"),
                "batch_id": st.session_state.get("active_batch_id"),
                "approved_jd": s_jd,
                "summary": None,
            }
        elif jd_options[label]["approved_jd"] is None:
            jd_options[label]["approved_jd"] = s_jd

    if not jd_options:
        st.info(
            "Approve a Job Description in Step 02 or upload a JD/batch in Step 03 to enable Common JD Questions."
        )
        return

    with st.container(border=True):
        chosen_jd_label = st.selectbox(
            "Select Approved Job Description",
            options=list(jd_options.keys()),
            key="common_interview_jd_select",
        )
        selected = jd_options[chosen_jd_label]
        jd_id = selected["jd_id"]
        jd_ver = selected["jd_version"]
        batch_id = selected["batch_id"]

        # Retrieve saved common questions via GET (zero Gemini calls) once per JD selection
        if (
            jd_id not in st.session_state["common_jd_questions_cache"]
            and jd_id not in st.session_state["common_jd_fetched_keys"]
        ):
            st.session_state["common_jd_fetched_keys"].add(jd_id)
            ok_get, _, get_body = call_api_fn(
                "GET",
                backend_url,
                f"/interview/common/{jd_id}",
                params={"batch_id": batch_id} if batch_id else None,
            )
            if ok_get and isinstance(get_body, dict) and get_body.get("questions"):
                st.session_state["common_jd_questions_cache"][jd_id] = get_body

        common_data: dict[str, Any] | None = st.session_state["common_jd_questions_cache"].get(jd_id)
        summary = selected.get("summary") or {}
        in_flight = jd_id in st.session_state["common_jd_in_flight_ids"]

        q_count = (
            common_data.get("total_questions", 0)
            if common_data
            else summary.get("total_questions", 0)
        )
        gen_status = (
            "Completed"
            if common_data
            else str(summary.get("generation_status") or "not_generated").replace("_", " ").title()
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected JD", selected["job_title"])
        m2.metric("JD Version", jd_ver)
        m3.metric("Generated Questions", q_count)
        m4.metric("Generation Status", gen_status)

        if common_data is None:
            if st.button(
                "Generate Common JD Questions",
                type="primary",
                disabled=in_flight,
                key=f"btn_gen_common_jd_{jd_id}",
            ):
                st.session_state["common_jd_in_flight_ids"].add(jd_id)
                st.session_state["common_jd_last_error"].pop(jd_id, None)
                try:
                    req_payload: dict[str, Any] = {
                        "jd_id": jd_id,
                        "batch_id": batch_id,
                        "regenerate": False,
                        "confirm_regenerate": False,
                    }
                    if selected["approved_jd"] is not None:
                        req_payload["approved_jd"] = selected["approved_jd"]
                    with st.spinner("Generating shared JD-based interview questions..."):
                        ok_p, code_p, body_p = call_api_fn(
                            "POST",
                            backend_url,
                            "/interview/common/generate",
                            payload=req_payload,
                        )
                    if ok_p and isinstance(body_p, dict):
                        st.session_state["common_jd_questions_cache"][jd_id] = body_p
                        st.rerun()
                    else:
                        st.session_state["common_jd_last_error"][jd_id] = (code_p, body_p)
                finally:
                    st.session_state["common_jd_in_flight_ids"].discard(jd_id)
        else:
            st.success(
                f"Shared JD question bank active ({common_data.get('total_questions', 0)} questions, "
                f"v{common_data.get('version', 1)}). Same questions apply to all shortlisted candidates for this JD."
            )
            with st.expander("Regenerate Common Questions", expanded=False):
                st.warning(
                    "Regenerating creates a new common JD question set and calls Gemini."
                )
                confirm_common_regen = st.checkbox(
                    "Confirm regeneration of Common JD Questions",
                    value=False,
                    key=f"chk_common_regen_{jd_id}",
                )
                if st.button(
                    "Regenerate Common Questions",
                    disabled=(not confirm_common_regen) or in_flight,
                    key=f"btn_regen_common_jd_{jd_id}",
                ):
                    st.session_state["common_jd_in_flight_ids"].add(jd_id)
                    st.session_state["common_jd_last_error"].pop(jd_id, None)
                    try:
                        req_payload = {
                            "jd_id": jd_id,
                            "batch_id": batch_id,
                            "regenerate": True,
                            "confirm_regenerate": True,
                        }
                        if selected["approved_jd"] is not None:
                            req_payload["approved_jd"] = selected["approved_jd"]
                        with st.spinner("Regenerating Common JD Questions..."):
                            ok_r, code_r, body_r = call_api_fn(
                                "POST",
                                backend_url,
                                "/interview/common/generate",
                                payload=req_payload,
                            )
                        if ok_r and isinstance(body_r, dict):
                            st.session_state["common_jd_questions_cache"][jd_id] = body_r
                            st.rerun()
                        else:
                            st.session_state["common_jd_last_error"][jd_id] = (code_r, body_r)
                    finally:
                        st.session_state["common_jd_in_flight_ids"].discard(jd_id)

        err_entry = st.session_state["common_jd_last_error"].get(jd_id)
        if err_entry is not None:
            show_api_error_fn(err_entry[0], err_entry[1])

        if common_data:
            for w in common_data.get("warnings") or []:
                st.warning(w)
            questions: list[dict[str, Any]] = common_data.get("questions") or []
            topics: list[str] = []
            for q in questions:
                t = str(q.get("topic") or "Technical Concepts")
                if t not in topics:
                    topics.append(t)
            for topic in topics:
                topic_items = [q for q in questions if str(q.get("topic") or "Technical Concepts") == topic]
                st.markdown(f"##### {topic} ({len(topic_items)})")
                for q in topic_items:
                    _render_question_card(q, show_project=False)


def _render_candidate_specific_section(
    *,
    backend_url: str,
    all_selectable: list[dict[str, Any]],
    selected_candidate_id: str | None,
    call_api_fn: Callable[..., tuple[bool, int, Any]],
    show_api_error_fn: Callable[[int, Any], None],
) -> None:
    """Section B: Candidate-Specific Resume & Project Questions (unique per shortlisted candidate)."""
    st.markdown("#### Option 2: Candidate-Specific Interview Questions")
    st.caption(
        "Generate personalized questions for one shortlisted candidate using ONLY their resume and projects "
        "(Project-Based prioritized 65%, Resume-Based 35%, without repeating Common JD questions)."
    )

    shortlisted = [
        r
        for r in all_selectable
        if isinstance(r.get("hr_decision"), dict)
        and r["hr_decision"].get("hr_decision") == "Shortlist"
    ]
    if not shortlisted:
        st.info(
            "Shortlist one or more candidates above to enable Candidate-Specific Questions."
        )
        return

    with st.container(border=True):
        option_map: dict[str, str] = {}
        default_idx = 0
        for idx, r in enumerate(shortlisted):
            cname = r.get("candidate_name") or r["filename"]
            score_label = f"{r['match_score']}%" if r.get("match_score") is not None else "Manual Shortlist"
            label = f"{cname} ({score_label}) [{r['candidate_id']}]"
            option_map[label] = r["candidate_id"]
            if selected_candidate_id and r["candidate_id"] == selected_candidate_id:
                default_idx = idx

        chosen_label = st.selectbox(
            "Select Shortlisted Candidate",
            options=list(option_map.keys()),
            index=default_idx,
            key="interview_shortlisted_candidate_select",
        )
        cand_id = option_map[chosen_label]
        cand_row = next(r for r in shortlisted if r["candidate_id"] == cand_id)
        cand_name = cand_row.get("candidate_name") or cand_row["filename"]
        batch_id = st.session_state.get("active_batch_id")
        cache_key = f"{batch_id or 'session'}:{cand_id}"

        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Candidate Name:** {cand_name}")
        c2.markdown(f"**Candidate ID:** `{cand_id}`")
        c3.markdown("**HR Status:** Shortlisted")

        # Retrieve saved candidate-specific questions via GET (zero Gemini calls)
        if (
            cache_key not in st.session_state["candidate_questions_cache"]
            and cache_key not in st.session_state["candidate_fetched_keys"]
        ):
            st.session_state["candidate_fetched_keys"].add(cache_key)
            ok_get, _, get_body = call_api_fn(
                "GET",
                backend_url,
                f"/interview/candidate/{cand_id}",
                params={"batch_id": batch_id} if batch_id else None,
            )
            if ok_get and isinstance(get_body, dict) and get_body.get("questions"):
                st.session_state["candidate_questions_cache"][cache_key] = get_body

        cand_data: dict[str, Any] | None = st.session_state["candidate_questions_cache"].get(cache_key)
        in_flight = cand_id in st.session_state["candidate_in_flight_ids"]

        if cand_data is None:
            if st.button(
                "Generate Candidate-Specific Questions",
                type="primary",
                disabled=in_flight,
                key=f"btn_gen_interview_{cand_id}",
            ):
                st.session_state["candidate_in_flight_ids"].add(cand_id)
                st.session_state["candidate_last_error"].pop(cache_key, None)
                try:
                    with st.spinner(f"Generating personalized resume & project questions for {cand_name}..."):
                        ok_p, code_p, body_p = call_api_fn(
                            "POST",
                            backend_url,
                            "/interview/candidate/generate",
                            payload={
                                "candidate_id": cand_id,
                                "batch_id": batch_id,
                                "regenerate": False,
                                "confirm_regenerate": False,
                            },
                        )
                    if ok_p and isinstance(body_p, dict):
                        st.session_state["candidate_questions_cache"][cache_key] = body_p
                        st.rerun()
                    else:
                        st.session_state["candidate_last_error"][cache_key] = (code_p, body_p)
                finally:
                    st.session_state["candidate_in_flight_ids"].discard(cand_id)
        else:
            st.success(
                f"**{cand_data.get('total_questions', 0)}** personalized questions ready for "
                f"**{cand_name}** (v{cand_data.get('version', 1)})"
            )
            with st.expander("Regenerate Candidate Questions", expanded=False):
                st.warning(
                    "Regenerating creates a fresh candidate-specific question set and calls Gemini."
                )
                confirm_regen = st.checkbox(
                    "Confirm regeneration of Candidate-Specific Questions",
                    value=False,
                    key=f"chk_regen_{cand_id}",
                )
                if st.button(
                    "Regenerate Candidate Questions",
                    disabled=(not confirm_regen) or in_flight,
                    key=f"btn_regen_interview_{cand_id}",
                ):
                    st.session_state["candidate_in_flight_ids"].add(cand_id)
                    st.session_state["candidate_last_error"].pop(cache_key, None)
                    try:
                        with st.spinner(f"Regenerating personalized questions for {cand_name}..."):
                            ok_r, code_r, body_r = call_api_fn(
                                "POST",
                                backend_url,
                                "/interview/candidate/generate",
                                payload={
                                    "candidate_id": cand_id,
                                    "batch_id": batch_id,
                                    "regenerate": True,
                                    "confirm_regenerate": True,
                                },
                            )
                        if ok_r and isinstance(body_r, dict):
                            st.session_state["candidate_questions_cache"][cache_key] = body_r
                            st.rerun()
                        else:
                            st.session_state["candidate_last_error"][cache_key] = (code_r, body_r)
                    finally:
                        st.session_state["candidate_in_flight_ids"].discard(cand_id)

        err_entry = st.session_state["candidate_last_error"].get(cache_key)
        if err_entry is not None:
            show_api_error_fn(err_entry[0], err_entry[1])

        if cand_data:
            for w in cand_data.get("warnings") or []:
                st.warning(w)

            dist = cand_data.get("category_distribution") or {}
            d1, d2 = st.columns(2)
            d1.metric("Resume-Based Questions", dist.get("Resume-Based", 0))
            d2.metric("Project-Based Questions", dist.get("Project-Based", 0))

            questions: list[dict[str, Any]] = cand_data.get("questions") or []
            resume_items = [q for q in questions if q.get("category") == "Resume-Based"]
            project_items = [q for q in questions if q.get("category") == "Project-Based"]

            if resume_items:
                st.markdown(f"##### 1. Resume-Based Questions ({len(resume_items)})")
                for q in resume_items:
                    _render_question_card(q, show_project=False)

            if project_items:
                st.markdown(f"##### 2. Project-Based Questions ({len(project_items)})")
                for q in project_items:
                    _render_question_card(q, show_project=True)


def render_interview_assistant_section(
    *,
    backend_url: str,
    all_selectable: list[dict[str, Any]],
    selected_candidate_id: str | None,
    call_api_fn: Callable[..., tuple[bool, int, Any]],
    show_api_error_fn: Callable[[int, Any], None],
) -> None:
    """Render separated Common JD-Based and Candidate-Specific sections inside Step 07."""
    _init_interview_ui_state()

    st.divider()
    st.markdown("### Interview Assistant")
    st.caption(
        "Optional HR interview preparation split into Common JD-Based Questions (shared per JD) "
        "and Candidate-Specific Resume & Project Questions (generated only when explicitly clicked)."
    )

    _render_common_jd_section(
        backend_url=backend_url,
        call_api_fn=call_api_fn,
        show_api_error_fn=show_api_error_fn,
    )

    st.divider()

    _render_candidate_specific_section(
        backend_url=backend_url,
        all_selectable=all_selectable,
        selected_candidate_id=selected_candidate_id,
        call_api_fn=call_api_fn,
        show_api_error_fn=show_api_error_fn,
    )
