"""Temporary, optional AI Execution Trace and Prompt Monitoring System.

CONFIDENTIALITY WARNING:
When enabled, debug trace records and local JSONL files may capture internal recruitment
inputs, normalized JD snippets, redacted prompt payloads, and model outputs.
Keep trace files strictly local, never commit them to Git, and delete this module
(`backend/debug/`) cleanly once debugging is complete.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import contextvars
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid
from typing import Any, Iterator

from fastapi import APIRouter, FastAPI, Query
from fastapi.responses import JSONResponse

AI_EXECUTION_TRACE_ENABLED: bool = (
    (os.getenv("AI_EXECUTION_TRACE_ENABLED") or "false").strip().lower() == "true"
)

_LOCK = threading.Lock()
_TRACE_OVERRIDE: bool | None = None
_PII_REDACT_OVERRIDE: bool | None = None
_TRACE_BUFFER: deque[dict[str, Any]] = deque(maxlen=1000)
_TRACE_DIR = Path(__file__).resolve().parent / "traces"
_TRACE_SCOPE: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "_AI_TRACE_SCOPE", default=None
)

CONFIDENTIALITY_NOTICE = (
    "CONFIDENTIALITY WARNING: AI execution traces may contain confidential internal "
    "recruitment data. Store locally only and clear or delete before distribution."
)


def is_trace_enabled() -> bool:
    """Return True only when runtime override or AI_EXECUTION_TRACE_ENABLED is enabled."""
    if _TRACE_OVERRIDE is not None:
        return _TRACE_OVERRIDE
    raw = (os.getenv("AI_EXECUTION_TRACE_ENABLED") or "").strip().lower()
    if raw:
        return raw == "true"
    return bool(AI_EXECUTION_TRACE_ENABLED)


def set_trace_enabled(enabled: bool | None) -> bool:
    """Dynamically enable/disable tracing (None resets to env configuration)."""
    global _TRACE_OVERRIDE
    with _LOCK:
        _TRACE_OVERRIDE = enabled
    return is_trace_enabled()


def _should_capture_full_prompts() -> bool:
    return (os.getenv("AI_TRACE_CAPTURE_FULL_PROMPTS") or "true").strip().lower() != "false"


def _should_redact_pii() -> bool:
    if _PII_REDACT_OVERRIDE is not None:
        return _PII_REDACT_OVERRIDE
    return (os.getenv("AI_TRACE_REDACT_PII") or "true").strip().lower() != "false"


def set_pii_redaction(enabled: bool | None) -> bool:
    """Dynamically enable/disable candidate PII redaction while keeping secret scrubbing always active."""
    global _PII_REDACT_OVERRIDE
    with _LOCK:
        _PII_REDACT_OVERRIDE = enabled
    return _should_redact_pii()


@contextmanager
def trace_scope(**kwargs: Any) -> Iterator[dict[str, str]]:
    """Bind batch_id, job_id, candidate_id, filename, and flow_id across sync/async worker execution."""
    prev = _TRACE_SCOPE.get()
    merged = dict(prev or {})
    for k, v in kwargs.items():
        if v is not None and str(v).strip():
            merged[str(k)] = str(v).strip()
    if "flow_id" not in merged:
        merged["flow_id"] = (
            merged.get("job_id")
            or merged.get("candidate_id")
            or f"flow_{uuid.uuid4().hex[:8]}"
        )
    token = _TRACE_SCOPE.set(merged)
    try:
        yield merged
    finally:
        _TRACE_SCOPE.reset(token)


def _sanitize_trace_text(value: Any, *, allow_full: bool = True) -> str:
    """Scrub secrets, auth headers, local paths, and optional PII from trace text."""
    text = str(value or "")
    if not text:
        return ""
    # Always strip secrets, API keys, auth headers, and filesystem paths unconditionally
    text = re.sub(r"AIza[0-9A-Za-z_-]{16,}", "[REDACTED_API_KEY]", text)
    text = re.sub(
        r"(?i)(authorization|bearer|x-api-key|api[_-]?key|gemini_api_key|token)\s*[:=]\s*[^\s,;\"']+",
        r"\1=[REDACTED]",
        text,
    )
    text = re.sub(r"[A-Za-z]:\\(?:[^\s\"'<>|]+\\)*[^\s\"'<>|]*", "[REDACTED_PATH]", text)
    if _should_redact_pii():
        text = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
            "[EMAIL_REDACTED]",
            text,
        )
        text = re.sub(
            r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4}(?!\d)",
            "[PHONE_REDACTED]",
            text,
        )
    if not allow_full and len(text) > 320:
        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]
        return f"{text[:280]}... [TRUNCATED sha256={digest} len={len(text)}]"
    return text


def _sanitize_trace_obj(obj: Any, *, depth: int = 0) -> Any:
    """Recursively sanitize nested dicts/lists for safe local trace storage."""
    if depth > 6:
        return "[MAX_DEPTH]"
    if obj is None or isinstance(obj, (int, float, bool)):
        return obj
    if isinstance(obj, str):
        return _sanitize_trace_text(obj, allow_full=_should_capture_full_prompts())
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("api_key", "gemini_api_key", "authorization", "password", "secret", "token", "headers"):
                cleaned[str(k)] = "[REDACTED]"
            elif _should_redact_pii() and kl in ("email", "phone", "candidate_name", "location"):
                cleaned[str(k)] = "[PII_REDACTED]" if v else None
            else:
                cleaned[str(k)] = _sanitize_trace_obj(v, depth=depth + 1)
        return cleaned
    if isinstance(obj, (list, tuple, set)):
        items = list(obj)[:50]
        return [_sanitize_trace_obj(i, depth=depth + 1) for i in items]
    if hasattr(obj, "model_dump"):
        try:
            return _sanitize_trace_obj(obj.model_dump(), depth=depth + 1)
        except Exception:
            return _sanitize_trace_text(repr(obj), allow_full=False)
    return _sanitize_trace_text(repr(obj), allow_full=False)


def _estimate_cost_usd(model_name: str, prompt_tokens: int, output_tokens: int) -> float | None:
    """Estimate cost ONLY when AI_TRACE_PRICING_JSON pricing config is supplied."""
    raw_pricing = (os.getenv("AI_TRACE_PRICING_JSON") or "").strip()
    if not raw_pricing:
        return None
    try:
        table = json.loads(raw_pricing)
        model_cfg = table.get(model_name) or table.get("default")
        if not isinstance(model_cfg, dict):
            return None
        in_rate = float(model_cfg.get("input_per_1m", 0.0))
        out_rate = float(model_cfg.get("output_per_1m", 0.0))
        cost = (prompt_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate
        return round(cost, 8)
    except Exception:
        return None


def _persist_trace_entry(entry: dict[str, Any]) -> None:
    """Append sanitized trace entry to local JSONL file (never invoked when tracing is disabled)."""
    _TRACE_DIR.mkdir(parents=True, exist_ok=True)
    day_stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    trace_file = _TRACE_DIR / f"ai_trace_{day_stamp}.jsonl"
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def record_trace_event(
    *,
    stage: str,
    operation_name: str,
    ai_api_used: bool,
    result_source: str = "PYTHON_LOCAL",
    flow_id: str = "",
    input_info: dict[str, Any] | None = None,
    prompt_info: dict[str, Any] | None = None,
    execution_info: dict[str, Any] | None = None,
    output_info: dict[str, Any] | None = None,
    post_processing_steps: list[dict[str, Any]] | None = None,
    python_processing: dict[str, Any] | None = None,
    final_result: dict[str, Any] | None = None,
    context_ids: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Capture one structured trace stage if and only if AI_EXECUTION_TRACE_ENABLED is active."""
    if not is_trace_enabled():
        return None

    scope = dict(_TRACE_SCOPE.get() or {})
    if context_ids:
        for k, v in context_ids.items():
            if v is not None and str(v).strip():
                scope[str(k)] = str(v).strip()

    full_prompts = _should_capture_full_prompts()
    exec_clean = _sanitize_trace_obj(execution_info or {})
    if isinstance(exec_clean, dict):
        if not exec_clean.get("model_name") and exec_clean.get("model"):
            exec_clean["model_name"] = exec_clean["model"]
        if not exec_clean.get("provider"):
            exec_clean["provider"] = (
                "Google Gemini API"
                if ai_api_used or "embedding" in operation_name.lower() and result_source in ("LIVE_API", "CACHE")
                else "Local Python Runtime"
            )
        if "token_usage" not in exec_clean:
            has_tokens = bool(exec_clean.get("tokens_reported")) or any(
                exec_clean.get(k) is not None
                for k in ("prompt_tokens", "output_tokens", "total_tokens")
            )
            if has_tokens and (
                exec_clean.get("tokens_reported", True)
                and any(exec_clean.get(k) is not None for k in ("prompt_tokens", "output_tokens", "total_tokens"))
            ):
                p_t = exec_clean.get("prompt_tokens")
                o_t = exec_clean.get("output_tokens")
                t_t = exec_clean.get("total_tokens")
                if t_t is None and p_t is not None and o_t is not None:
                    t_t = int(p_t) + int(o_t)
                exec_clean["token_usage"] = {
                    "tokens_reported": True,
                    "prompt_tokens": int(p_t) if p_t is not None else None,
                    "output_tokens": int(o_t) if o_t is not None else None,
                    "total_tokens": int(t_t) if t_t is not None else None,
                }
            else:
                exec_clean["token_usage"] = {
                    "tokens_reported": False,
                    "prompt_tokens": None,
                    "output_tokens": None,
                    "total_tokens": None,
                }
    tok = exec_clean.get("token_usage") if isinstance(exec_clean, dict) else None
    if isinstance(tok, dict) and tok.get("tokens_reported") and tok.get("prompt_tokens") is not None:
        model_n = str(exec_clean.get("model_name") or "")
        cost = _estimate_cost_usd(
            model_n,
            int(tok.get("prompt_tokens") or 0),
            int(tok.get("output_tokens") or 0),
        )
        if cost is not None:
            tok["estimated_cost_usd"] = cost

    raw_prompt_block = dict(prompt_info or {})
    sanitized_prompt = {
        k: (
            _sanitize_trace_text(v, allow_full=full_prompts)
            if isinstance(v, str)
            else _sanitize_trace_obj(v)
        )
        for k, v in raw_prompt_block.items()
    }

    raw_output_block = dict(output_info or {})
    if isinstance(exec_clean, dict) and exec_clean.get("raw_response") and "raw_response" not in raw_output_block:
        raw_output_block["raw_response"] = str(exec_clean.pop("raw_response"))
    sanitized_output = {
        k: (
            _sanitize_trace_text(v, allow_full=full_prompts)
            if isinstance(v, str)
            else _sanitize_trace_obj(v)
        )
        for k, v in raw_output_block.items()
    }

    sanitized_python = _sanitize_trace_obj(
        python_processing
        or {
            "source_file": "",
            "function_name": operation_name,
            "operations_performed": [p.get("step", "") for p in (post_processing_steps or []) if isinstance(p, dict)],
            "post_processing_steps": post_processing_steps or [],
        }
    )

    resolved_flow = flow_id or scope.get("flow_id") or f"flow_{uuid.uuid4().hex[:8]}"
    entry: dict[str, Any] = {
        "trace_id": f"tr_{uuid.uuid4().hex[:12]}",
        "flow_id": resolved_flow,
        "batch_id": scope.get("batch_id", ""),
        "job_id": scope.get("job_id", ""),
        "candidate_id": scope.get("candidate_id", ""),
        "filename": scope.get("filename", ""),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "operation_name": operation_name,
        "ai_api_used": "YES" if ai_api_used else "NO",
        "result_source": result_source,
        "pii_redacted": _should_redact_pii(),
        "confidentiality_notice": CONFIDENTIALITY_NOTICE,
        "input_info": _sanitize_trace_obj(input_info or {}),
        "prompt_info": sanitized_prompt,
        "execution_info": exec_clean,
        "output_info": sanitized_output,
        "post_processing": _sanitize_trace_obj(post_processing_steps or []),
        "python_processing": sanitized_python,
        "final_result": _sanitize_trace_obj(final_result or {}),
    }

    with _LOCK:
        _TRACE_BUFFER.append(entry)
        _persist_trace_entry(entry)
    return entry


# Context-local Gemini call capture so execute_gemini_call shares raw prompt/response metadata safely
_ACTIVE_GEMINI_CALL: threading.local = threading.local()


@contextmanager
def capture_next_gemini_call() -> Iterator[dict[str, Any]]:
    """Temporarily capture low-level prompt, model, usage, and raw response for the calling stage."""
    bucket: dict[str, Any] = {
        "captured": False,
        "model_name": "",
        "tokens_reported": False,
        "prompt_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "retry_attempts": 0,
        "duration_ms": 0.0,
        "request_id": "",
        "raw_response": "",
        "generation_config": {},
        "error": None,
    }
    prev = getattr(_ACTIVE_GEMINI_CALL, "bucket", None)
    _ACTIVE_GEMINI_CALL.bucket = bucket
    t0 = time.monotonic()
    try:
        yield bucket
    finally:
        bucket["duration_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        _ACTIVE_GEMINI_CALL.bucket = prev


def observe_gemini_execution(
    *,
    model_name: str,
    operation_name: str,
    retry_attempts: int = 0,
    generation_config: dict[str, Any] | None = None,
    response: Any = None,
    error: str | None = None,
) -> None:
    """Populate active capture bucket from jd_generator.execute_gemini_call without modifying behavior."""
    if not is_trace_enabled():
        return
    bucket = getattr(_ACTIVE_GEMINI_CALL, "bucket", None)
    if not isinstance(bucket, dict):
        return
    usage = getattr(response, "usage_metadata", None) if response is not None else None
    bucket["captured"] = True
    bucket["model_name"] = model_name
    bucket["operation_name"] = operation_name
    bucket["retry_attempts"] = retry_attempts
    if generation_config:
        bucket["generation_config"] = generation_config
    if response is not None:
        if usage is not None:
            p_raw = getattr(usage, "prompt_token_count", None)
            o_raw = getattr(usage, "candidates_token_count", None)
            t_raw = getattr(usage, "total_token_count", None)
            if p_raw is not None or o_raw is not None or t_raw is not None:
                bucket["tokens_reported"] = True
                bucket["prompt_tokens"] = int(p_raw or 0) if p_raw is not None else None
                bucket["output_tokens"] = int(o_raw or 0) if o_raw is not None else None
                bucket["total_tokens"] = (
                    int(t_raw)
                    if t_raw is not None
                    else (
                        int(p_raw or 0) + int(o_raw or 0)
                        if (p_raw is not None and o_raw is not None)
                        else None
                    )
                )
        raw_txt = getattr(response, "text", None)
        if raw_txt:
            bucket["raw_response"] = str(raw_txt)
        bucket["request_id"] = str(getattr(response, "response_id", "") or "")
    if error:
        bucket["error"] = error


def format_trace_flow(entry: dict[str, Any]) -> str:
    """Render an entry into clean structured human-readable Input -> AI -> Output flow text."""
    inp = entry.get("input_info") or {}
    prm = entry.get("prompt_info") or {}
    out = entry.get("output_info") or {}
    post = entry.get("post_processing") or []
    fin = entry.get("final_result") or {}
    exc = entry.get("execution_info") or {}

    post_lines = "\n".join(
        f"  {idx}. {p.get('step', 'Step')}: "
        f"{p.get('output_summary') or p.get('details') or json.dumps({k: v for k, v in p.items() if k != 'step'}, default=str)}"
        for idx, p in enumerate(post, start=1)
    ) or "  None"

    prompt_txt = prm.get("user_prompt") or prm.get("rendered_prompt") or "N/A (No AI prompt sent)"
    resp_txt = out.get("raw_response") or (
        json.dumps(out, indent=2, default=str) if out else "N/A (Python-only stage)"
    )
    final_txt = fin.get("final_output_summary") or json.dumps(
        {k: v for k, v in fin.items() if k != "next_stage"}, indent=2, default=str
    )

    return (
        f"STAGE: {entry.get('stage')} ({entry.get('operation_name')})\n"
        f"AI API USED: {entry.get('ai_api_used')} | RESULT SOURCE: {entry.get('result_source')} | "
        f"MODEL: {exc.get('model_name') or exc.get('model') or 'N/A (Python)'}\n"
        f"INPUT:\n{json.dumps(inp, indent=2, default=str)}\n"
        f"AI PROMPT:\n{prompt_txt}\n"
        f"AI RESPONSE:\n{resp_txt}\n"
        f"POST-PROCESSING:\n{post_lines}\n"
        f"FINAL OUTPUT:\n{final_txt}\n"
        f"NEXT STAGE: {fin.get('next_stage', 'Terminal')}\n"
    )


def get_traces(
    *,
    stage: str | None = None,
    ai_api_used: str | None = None,
    batch_id: str | None = None,
    candidate_id: str | None = None,
    job_id: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Return buffered trace entries filtered cleanly by stage, AI usage, batch, job, or candidate."""
    with _LOCK:
        items = list(_TRACE_BUFFER)
    if stage:
        s_low = stage.strip().lower()
        items = [t for t in items if s_low in str(t.get("stage", "")).lower()]
    if ai_api_used:
        u_up = ai_api_used.strip().upper()
        items = [t for t in items if str(t.get("ai_api_used", "")).upper() == u_up]
    if batch_id:
        items = [t for t in items if str(t.get("batch_id", "")) == batch_id]
    if candidate_id:
        items = [t for t in items if str(t.get("candidate_id", "")) == candidate_id]
    if job_id:
        items = [t for t in items if str(t.get("job_id", "")) == job_id]
    return items[-max(1, min(limit, 1000)) :]


def clear_traces() -> int:
    """Clear in-memory buffer and local debug JSONL trace files without touching business data."""
    with _LOCK:
        cleared_count = len(_TRACE_BUFFER)
        _TRACE_BUFFER.clear()
        if _TRACE_DIR.exists():
            for fp in _TRACE_DIR.glob("ai_trace_*.jsonl"):
                try:
                    fp.unlink()
                except OSError:
                    pass
    return cleared_count


def register_debug_routes(app: FastAPI) -> None:
    """Attach optional temporary /debug/* observability routes cleanly to FastAPI."""
    debug_router = APIRouter(prefix="/debug", tags=["Temporary AI Execution Trace"])

    @debug_router.get("/ai-traces")
    def list_ai_traces(
        stage: str | None = Query(default=None),
        ai_api_used: str | None = Query(default=None, description="'YES' or 'NO'"),
        batch_id: str | None = Query(default=None),
        candidate_id: str | None = Query(default=None),
        job_id: str | None = Query(default=None),
        format_view: str = Query(default="json", description="'json' or 'text'"),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> JSONResponse:
        if not is_trace_enabled():
            return JSONResponse(
                content={
                    "enabled": False,
                    "pii_redacted": _should_redact_pii(),
                    "message": "AI execution tracing is currently disabled (set AI_EXECUTION_TRACE_ENABLED=true).",
                    "traces": [],
                }
            )
        entries = get_traces(
            stage=stage,
            ai_api_used=ai_api_used,
            batch_id=batch_id,
            candidate_id=candidate_id,
            job_id=job_id,
            limit=limit,
        )
        if format_view.lower() == "text":
            return JSONResponse(
                content={
                    "enabled": True,
                    "pii_redacted": _should_redact_pii(),
                    "confidentiality_notice": CONFIDENTIALITY_NOTICE,
                    "count": len(entries),
                    "flows": [format_trace_flow(e) for e in entries],
                }
            )
        return JSONResponse(
            content={
                "enabled": True,
                "pii_redacted": _should_redact_pii(),
                "confidentiality_notice": CONFIDENTIALITY_NOTICE,
                "count": len(entries),
                "traces": entries,
            }
        )

    @debug_router.get("/ai-traces/tokens")
    def get_trace_token_summary(batch_id: str | None = Query(default=None)) -> JSONResponse:
        from services.jd_generation.jd_generator import get_gemini_usage_metrics

        entries = get_traces(batch_id=batch_id, limit=1000)
        trace_prompt_tokens = 0
        trace_output_tokens = 0
        trace_total_tokens = 0
        any_tokens_reported = False
        live_calls = 0
        cached_ops = 0
        skipped_ops = 0
        models: set[str] = set()
        op_stats: dict[tuple[str, str], dict[str, Any]] = {}

        for e in entries:
            ex = e.get("execution_info") or {}
            tok = ex.get("token_usage") or {}
            reported = bool(tok.get("tokens_reported"))
            if reported:
                any_tokens_reported = True
            p_val = int(tok.get("prompt_tokens") or 0) if reported and tok.get("prompt_tokens") is not None else 0
            o_val = int(tok.get("output_tokens") or 0) if reported and tok.get("output_tokens") is not None else 0
            t_val = int(tok.get("total_tokens") or 0) if reported and tok.get("total_tokens") is not None else 0
            trace_prompt_tokens += p_val
            trace_output_tokens += o_val
            trace_total_tokens += t_val
            if ex.get("model_name"):
                models.add(str(ex["model_name"]))
            src = str(e.get("result_source") or "PYTHON_LOCAL")
            if src == "LIVE_API":
                live_calls += 1
            elif src == "CACHE":
                cached_ops += 1
            elif src in ("SKIPPED", "PYTHON_LOCAL", "FALLBACK_PYTHON"):
                skipped_ops += 1

            st_name = str(e.get("stage") or "")
            op_name = str(e.get("operation_name") or "")
            ai_used = str(e.get("ai_api_used") or "NO") == "YES"
            if "semantic" in st_name.lower() and src in ("LIVE_API", "CACHE"):
                exec_type = "Gemini Embeddings"
            elif ai_used:
                exec_type = "Gemini API"
            else:
                exec_type = "Python"

            key = (st_name, op_name)
            row = op_stats.setdefault(
                key,
                {
                    "stage": st_name,
                    "operation": op_name,
                    "execution_type": exec_type,
                    "gemini_api_used": "Yes" if ai_used else "No",
                    "executions": 0,
                    "live_api_calls": 0,
                    "cache_hits": 0,
                    "python_or_skipped": 0,
                    "retries": 0,
                    "tokens_reported": False,
                    "prompt_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "total_duration_ms": 0.0,
                },
            )
            row["executions"] += 1
            row["retries"] += int(ex.get("retry_attempts") or 0)
            row["total_duration_ms"] = round(row["total_duration_ms"] + float(ex.get("duration_ms") or 0.0), 2)
            if src == "LIVE_API":
                row["live_api_calls"] += 1
            elif src == "CACHE":
                row["cache_hits"] += 1
            else:
                row["python_or_skipped"] += 1
            if reported:
                row["tokens_reported"] = True
                row["prompt_tokens"] += p_val
                row["output_tokens"] += o_val
                row["total_tokens"] += t_val

        operations_table = []
        for row in op_stats.values():
            cnt = max(row["executions"], 1)
            operations_table.append(
                {
                    **row,
                    "avg_duration_ms": round(row["total_duration_ms"] / cnt, 2),
                    "prompt_tokens": row["prompt_tokens"] if row["tokens_reported"] else None,
                    "output_tokens": row["output_tokens"] if row["tokens_reported"] else None,
                    "total_tokens": row["total_tokens"] if row["tokens_reported"] else None,
                }
            )

        return JSONResponse(
            content={
                "enabled": is_trace_enabled(),
                "pii_redacted": _should_redact_pii(),
                "confidentiality_notice": CONFIDENTIALITY_NOTICE,
                "traced_summary": {
                    "tokens_reported": any_tokens_reported,
                    "prompt_tokens": trace_prompt_tokens if any_tokens_reported else None,
                    "output_tokens": trace_output_tokens if any_tokens_reported else None,
                    "total_tokens": trace_total_tokens if any_tokens_reported else None,
                    "live_api_traces": live_calls,
                    "cached_traces": cached_ops,
                    "python_or_skipped_traces": skipped_ops,
                    "models_seen": sorted(models),
                },
                "operations_table": operations_table,
                "global_api_usage": get_gemini_usage_metrics(),
            }
        )

    @debug_router.post("/ai-traces/toggle")
    def toggle_ai_tracing(
        enabled: bool | None = Query(default=None),
        redact_pii: bool | None = Query(default=None),
    ) -> JSONResponse:
        state = is_trace_enabled() if enabled is None else set_trace_enabled(enabled)
        pii_state = _should_redact_pii() if redact_pii is None else set_pii_redaction(redact_pii)
        return JSONResponse(content={"enabled": state, "pii_redacted": pii_state})

    @debug_router.delete("/ai-traces")
    def delete_all_ai_traces() -> JSONResponse:
        removed = clear_traces()
        return JSONResponse(
            content={
                "cleared_buffered_traces": removed,
                "message": "Temporary trace buffer and local trace JSONL files cleared cleanly.",
            }
        )

    app.include_router(debug_router)
    