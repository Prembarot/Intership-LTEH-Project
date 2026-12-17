"""Isolated Temporary Developer Mode UI for Streamlit (AI Execution & Python Processing Monitor).

TEMPORARY MODULE: Located strictly inside `backend/debug/` so deleting `backend/debug/`
removes the entire Developer Monitor without affecting `streamlit_app.py` or backend logic.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import streamlit as st

_HTTP_TIMEOUT = 15.0


def _trace_api(
    method: str,
    backend_url: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
) -> tuple[bool, Any]:
    """Call /debug/* trace endpoints cleanly without throwing unhandled exceptions into Streamlit."""
    url = f"{backend_url.strip().rstrip('/')}{path}"
    try:
        with httpx.Client(timeout=_HTTP_TIMEOUT) as client:
            resp = client.request(method, url, params=params)
        data = resp.json() if resp.content else {}
        return 200 <= resp.status_code < 300, data
    except Exception as exc:  # noqa: BLE001
        return False, {"error": str(exc)}


def _classify_module_bucket(stage_name: str) -> str:
    low = stage_name.lower()
    if "skill recommendation" in low or "jd generation" in low or "jd review" in low or "jd approval" in low:
        return "Module 1: JD Generation"
    if "jd parsing" in low or "jd document" in low or "batch resume upload" in low or "resume extraction" in low:
        return "Module 2: Resume Upload & Extraction"
    if "skill matching" in low or "semantic" in low or "taxonomy" in low or "candidate scoring" in low or "candidate ranking" in low:
        return "Module 3: JD & Resume Matching"
    if "evaluation report" in low or "shortlisting" in low:
        return "Module 4: Evaluation & Shortlisting"
    if "queue" in low or "worker" in low:
        return "Module 5: Queue & Background Worker"
    return "Other"


def _status_badge(entry: dict[str, Any]) -> str:
    exec_info = entry.get("execution_info") or {}
    fin = entry.get("final_result") or {}
    err = exec_info.get("error") or fin.get("error_message")
    if err:
        return "FAILED / ERROR"
    src = str(entry.get("result_source") or "PYTHON_LOCAL")
    retries = int(exec_info.get("retry_attempts") or 0)
    retry_tag = f" | {retries} retries" if retries > 0 else ""
    ai_used = str(entry.get("ai_api_used") or "NO")
    if ai_used == "YES":
        return f"GEMINI LIVE_API{retry_tag}"
    if src == "CACHE":
        return "CACHE HIT (0 API Calls)"
    if src == "SKIPPED":
        return "SKIPPED (Python Bypass)"
    if src == "FALLBACK_PYTHON":
        return "PYTHON FALLBACK"
    return f"PYTHON LOCAL{retry_tag}"


def _render_stage_details(entry: dict[str, Any]) -> None:
    """Render structured Sections A-F inside an expandable stage block."""
    inp = entry.get("input_info") or {}
    prm = entry.get("prompt_info") or {}
    exc = entry.get("execution_info") or {}
    out = entry.get("output_info") or {}
    py_proc = entry.get("python_processing") or {}
    post = entry.get("post_processing") or []
    fin = entry.get("final_result") or {}

    tabs = st.tabs(
        [
            "A. Input Received",
            "B. AI Prompt",
            "C. AI Execution Details",
            "D. AI Response",
            "E. Python Processing",
            "F. Final Output",
        ]
    )

    with tabs[0]:
        st.caption("Input received by the function/service, context IDs, and upstream payload:")
        meta_ids = {
            k: entry.get(k)
            for k in ("trace_id", "flow_id", "batch_id", "job_id", "candidate_id", "filename")
            if entry.get(k)
        }
        if meta_ids:
            st.json(meta_ids)
        st.json(inp)

    with tabs[1]:
        if entry.get("ai_api_used") != "YES" and not prm:
            st.info("No Gemini prompt was sent for this stage (executed locally in Python or bypassed via cache/guardrail).")
        else:
            st.caption("Exact rendered prompt & schema sent to the API (secrets and optional PII scrubbed):")
            if prm.get("system_prompt"):
                st.markdown("**System Prompt:**")
                st.code(str(prm["system_prompt"]), language="markdown")
            rendered = prm.get("rendered_prompt") or prm.get("user_prompt")
            if rendered:
                st.markdown("**Rendered Final Prompt:**")
                st.code(str(rendered), language="markdown")
            extra_prm = {k: v for k, v in prm.items() if k not in ("system_prompt", "rendered_prompt", "user_prompt")}
            if extra_prm:
                st.markdown("**Schema & Context Parameters:**")
                st.json(extra_prm)

    with tabs[2]:
        tok = exc.get("token_usage") or {}
        tokens_reported = bool(tok.get("tokens_reported"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Provider", str(exc.get("provider") or ("Google Gemini API" if entry.get("ai_api_used") == "YES" else "Local Python Runtime")))
        c2.metric("Model", str(exc.get("model_name") or ("N/A (Python)" if entry.get("ai_api_used") == "NO" else "Not Captured")))
        c3.metric("Duration (ms)", str(exc.get("duration_ms") if exc.get("duration_ms") is not None else "0.0"))
        c4.metric("Retries", str(exc.get("retry_attempts", 0)))

        if entry.get("ai_api_used") == "YES":
            if tokens_reported:
                t1, t2, t3 = st.columns(3)
                t1.metric("Input Tokens (API)", str(tok.get("prompt_tokens") if tok.get("prompt_tokens") is not None else "Not Returned"))
                t2.metric("Output Tokens (API)", str(tok.get("output_tokens") if tok.get("output_tokens") is not None else "Not Returned"))
                t3.metric("Total Tokens (API)", str(tok.get("total_tokens") if tok.get("total_tokens") is not None else "Not Returned"))
            else:
                st.info("Token usage: Not returned by the API / mocked client for this call (no fabricated estimates).")

        exec_meta = {
            "stage": entry.get("stage"),
            "timestamp": entry.get("timestamp"),
            "result_source": entry.get("result_source"),
            "api_operation": exc.get("api_operation"),
            "request_id": exc.get("request_id") or None,
            "generation_config": exc.get("generation_config") or None,
            "error": exc.get("error") or None,
        }
        st.json({k: v for k, v in exec_meta.items() if v is not None})

    with tabs[3]:
        if entry.get("ai_api_used") != "YES" and not out:
            st.info("No AI response object for this stage.")
        else:
            if out.get("raw_response"):
                st.markdown("**Raw AI Response:**")
                st.code(str(out["raw_response"]), language="json")
            parsed_view = {k: v for k, v in out.items() if k != "raw_response"}
            if parsed_view:
                st.markdown("**Parsed JSON / Structured Output:**")
                st.json(parsed_view)
            if exc.get("error"):
                st.error(f"Execution / Parsing Error: {exc['error']}")

    with tabs[4]:
        st.caption("Actual Python files, functions, normalizations, validation rules, and calculations executed:")
        if py_proc.get("source_file") or py_proc.get("function_name"):
            st.markdown(
                f"**Source:** `{py_proc.get('source_file') or 'N/A'}` — **Function:** `{py_proc.get('function_name') or entry.get('operation_name')}`"
            )
        if py_proc:
            st.json(py_proc)
        if post:
            st.markdown("**Post-Processing Pipeline Steps:**")
            st.json(post)

    with tabs[5]:
        err_msg = (exc.get("error") or fin.get("error_message"))
        if err_msg:
            st.error(f"Stage Error / Warning: {err_msg}")
        else:
            st.success(f"Next Stage -> {fin.get('next_stage', 'Completed / Ready')}")
        st.json(fin)


def render_developer_monitor_section(backend_url: str) -> None:
    """Render the toggleable temporary 'AI Execution Monitor - Developer Mode' inside Streamlit."""
    ok_state, state_body = _trace_api("GET", backend_url, "/debug/ai-traces", params={"limit": 1})
    backend_enabled = bool(state_body.get("enabled", False)) if ok_state and isinstance(state_body, dict) else False
    backend_redact_pii = bool(state_body.get("pii_redacted", True)) if ok_state and isinstance(state_body, dict) else True

    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        dev_enabled = st.toggle(
            "AI Execution Monitor — Developer Mode (Temporary Debug Panel)",
            value=bool(st.session_state.get("dev_monitor_enabled", backend_enabled)),
            key="dev_monitor_toggle_widget",
            help="When disabled, the recruitment UI remains completely clean. Delete backend/debug/ to remove this tool permanently.",
        )
    st.session_state["dev_monitor_enabled"] = dev_enabled

    # Sync runtime toggle with backend only when user flips it cleanly
    if ok_state and dev_enabled != backend_enabled:
        _trace_api(
            "POST",
            backend_url,
            "/debug/ai-traces/toggle",
            params={"enabled": dev_enabled},
        )

    if not dev_enabled:
        return

    with st.container(border=True):
        st.markdown("### AI Execution Monitor – Developer Mode")
        st.warning(
            "LOCAL DEVELOPER TRACE ONLY: Prompts, intermediate Python transforms, and model responses are kept in local memory/JSONL only. "
            "API keys, tokens, auth headers, and filesystem paths are scrubbed automatically."
        )

        b1, b2, b3 = st.columns([3, 1, 1])
        redact_pii = b1.checkbox(
            "Redact Candidate PII (email, phone, name, location)",
            value=bool(st.session_state.get("dev_redact_pii", backend_redact_pii)),
            key="dev_monitor_redact_pii",
        )
        st.session_state["dev_redact_pii"] = redact_pii
        if ok_state and redact_pii != backend_redact_pii:
            _trace_api(
                "POST",
                backend_url,
                "/debug/ai-traces/toggle",
                params={"redact_pii": redact_pii},
            )

        if b2.button("Refresh Traces", use_container_width=True, key="dev_refresh_traces"):
            st.rerun()

        if b3.button("Clear Trace Logs", use_container_width=True, key="dev_clear_traces"):
            _trace_api("DELETE", backend_url, "/debug/ai-traces")
            st.rerun()

        ok_t, trace_body = _trace_api("GET", backend_url, "/debug/ai-traces", params={"limit": 500})
        ok_tok, tok_body = _trace_api("GET", backend_url, "/debug/ai-traces/tokens")

        if not ok_t or not isinstance(trace_body, dict):
            st.error("Unable to fetch traces from FastAPI backend (`/debug/ai-traces`). Check backend server status.")
            return

        traces: list[dict[str, Any]] = list(trace_body.get("traces") or [])
        summary = (tok_body.get("traced_summary") or {}) if ok_tok and isinstance(tok_body, dict) else {}
        op_table = list(tok_body.get("operations_table") or []) if ok_tok and isinstance(tok_body, dict) else []

        # Top Token & Execution Metrics
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Traced Events", len(traces))
        m2.metric("Live Gemini Calls", int(summary.get("live_api_traces", 0)))
        m3.metric("Cache Hits", int(summary.get("cached_traces", 0)))
        m4.metric("Python / Skipped", int(summary.get("python_or_skipped_traces", 0)))
        m5.metric(
            "Input Tokens (API)",
            str(summary["prompt_tokens"]) if summary.get("tokens_reported") and summary.get("prompt_tokens") is not None else "N/A",
        )
        m6.metric(
            "Total Tokens (API)",
            str(summary["total_tokens"]) if summary.get("tokens_reported") and summary.get("total_tokens") is not None else "N/A",
        )

        # Operation Consumption Table (Gemini vs Embeddings vs Python)
        if op_table:
            with st.expander("Token Usage & Execution Breakdown Table (Gemini vs Embeddings vs Python)", expanded=False):
                display_ops = [
                    {
                        "Stage": row.get("stage"),
                        "Operation": row.get("operation"),
                        "Execution Type": row.get("execution_type"),
                        "Gemini API Used": row.get("gemini_api_used"),
                        "Runs": row.get("executions"),
                        "Live API": row.get("live_api_calls"),
                        "Cache Hits": row.get("cache_hits"),
                        "Python/Skip": row.get("python_or_skipped"),
                        "Retries": row.get("retries"),
                        "Input Tokens": row["prompt_tokens"] if row.get("tokens_reported") and row.get("prompt_tokens") is not None else "Not Returned",
                        "Output Tokens": row["output_tokens"] if row.get("tokens_reported") and row.get("output_tokens") is not None else "Not Returned",
                        "Total Tokens": row["total_tokens"] if row.get("tokens_reported") and row.get("total_tokens") is not None else "Not Returned",
                        "Avg ms": row.get("avg_duration_ms"),
                    }
                    for row in op_table
                ]
                st.dataframe(display_ops, use_container_width=True)

        # Module 5 Background Queue & Worker Summary
        queue_traces = [t for t in traces if "Module 5:" in str(t.get("stage", ""))]
        if queue_traces:
            with st.expander(f"Module 5 — Queue & Background Worker Monitor ({len(queue_traces)} jobs)", expanded=False):
                q_rows = []
                for qt in queue_traces:
                    fin = qt.get("final_result") or {}
                    q_rows.append(
                        {
                            "Job ID": qt.get("job_id") or fin.get("job_id"),
                            "Candidate ID": qt.get("candidate_id") or fin.get("candidate_id"),
                            "File": qt.get("filename") or "-",
                            "Queue Status": fin.get("queue_status", "-"),
                            "Retry Count": fin.get("retry_count", 0),
                            "Started": fin.get("started_at", "-"),
                            "Completed": fin.get("completed_at", "-"),
                            "Failed Stage": fin.get("failed_stage") or "-",
                            "Error Details": fin.get("error_message") or "-",
                        }
                    )
                st.dataframe(q_rows, use_container_width=True)

        if not traces:
            st.info("Developer Mode is active. Run any action above (Recommend Skills, Generate JD, Upload Resumes, Evaluate, or Shortlist) to inspect live execution traces.")
            return

        # Filters: Module, Candidate / Job, AI vs Python
        f1, f2, f3 = st.columns(3)
        module_options = [
            "All Modules",
            "Module 1: JD Generation",
            "Module 2: Resume Upload & Extraction",
            "Module 3: JD & Resume Matching",
            "Module 4: Evaluation & Shortlisting",
            "Module 5: Queue & Background Worker",
        ]
        sel_module = f1.selectbox("Filter by Workflow Module", options=module_options, key="dev_filter_module")

        candidate_labels: dict[str, str] = {"ALL": "All Candidates & JD Steps"}
        for t in traces:
            cid = str(t.get("candidate_id") or "").strip()
            jid = str(t.get("job_id") or "").strip()
            fname = str(t.get("filename") or "").strip()
            if cid:
                label = f"{fname or cid} ({cid} / {jid})"
                candidate_labels[cid] = label
        sel_candidate = f2.selectbox(
            "Inspect Candidate / File History",
            options=list(candidate_labels.keys()),
            format_func=lambda k: candidate_labels[k],
            key="dev_filter_candidate",
        )

        sel_ai_filter = f3.selectbox(
            "Filter Execution Mode",
            options=["All Operations", "Gemini API Used (YES)", "Python / Cache / Skipped (NO)", "Errors & Retries Only"],
            key="dev_filter_ai_mode",
        )

        filtered = []
        for t in traces:
            if sel_module != "All Modules" and _classify_module_bucket(str(t.get("stage", ""))) != sel_module:
                continue
            if sel_candidate != "ALL" and str(t.get("candidate_id") or "") != sel_candidate:
                continue
            exec_i = t.get("execution_info") or {}
            fin_i = t.get("final_result") or {}
            has_err_or_retry = bool(exec_i.get("error") or fin_i.get("error_message") or int(exec_i.get("retry_attempts") or 0) > 0)
            if sel_ai_filter == "Gemini API Used (YES)" and t.get("ai_api_used") != "YES":
                continue
            if sel_ai_filter == "Python / Cache / Skipped (NO)" and t.get("ai_api_used") != "NO":
                continue
            if sel_ai_filter == "Errors & Retries Only" and not has_err_or_retry:
                continue
            filtered.append(t)

        st.caption(f"Showing {len(filtered)} of {len(traces)} captured execution stages (chronological order).")

        for idx, entry in enumerate(filtered, start=1):
            badge = _status_badge(entry)
            file_part = f" | File: {entry['filename']}" if entry.get("filename") else ""
            cand_part = f" | {entry['candidate_id']}" if entry.get("candidate_id") else ""
            title = f"{idx}. [{badge}] {entry.get('stage')} → {entry.get('operation_name')}{file_part}{cand_part}"
            is_err = "FAILED" in badge
            with st.expander(title, expanded=is_err):
                _render_stage_details(entry)

        st.download_button(
            "Download Filtered Traces (JSON)",
            data=json.dumps(filtered, indent=2, default=str),
            file_name="ai_execution_traces.json",
            mime="application/json",
            key="dev_save_trace_json",
        )
