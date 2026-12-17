"""Service orchestrator for generating and validating Job Descriptions via Google Gemini."""

from collections import deque
from contextlib import nullcontext
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from prompts.jd_prompts import build_jd_prompt
from schemas.jd_schema import JDGenerateRequest, JobDescription
from services.jd_generation.jd_parser import (
    JDParseError,
    extract_response_text,
    format_jd_document,
    parse_gemini_json,
    reconcile_generated_jd,
    sync_jd_from_document,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

__all__ = [
    "JDGeneratorError",
    "ENV_PATH",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_GEMINI_TIMEOUT_SECONDS",
    "MAX_GEMINI_ATTEMPTS",
    "RETRY_BACKOFF_SECONDS",
    "configure_structured_logging",
    "log_structured_event",
    "sanitize_error_message",
    "get_gemini_config",
    "get_gemini_timeout_seconds",
    "get_gemini_usage_metrics",
    "record_gemini_cache_event",
    "record_gemini_usage",
    "reset_gemini_guardrails",
    "emit_trace_stage",
    "trace_ai_context",
    "trace_scope_context",
    "create_gemini_client",
    "execute_gemini_call",
    "call_gemini_structured",
    "build_jd_prompt",
    "format_jd_document",
    "sync_jd_from_document",
    "generate_job_description",
]


# =============================================================================
# 1. Configuration, Structured Logging & Error Sanitization
# =============================================================================

# Load environment variables from backend/.env without overriding OS env vars.
ENV_PATH = Path(__file__).resolve().parent.parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_TIMEOUT_SECONDS = 60.0
PLACEHOLDER_API_KEY = "your_gemini_api_key_here"
MAX_GEMINI_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 1.5

_LOGGER = logging.getLogger("lt_recruitment")
_SENSITIVE_LOG_KEYS = frozenset(
    {
        "api_key",
        "gemini_api_key",
        "password",
        "secret",
        "token",
        "email",
        "phone",
        "candidate_name",
        "raw_text",
        "raw_text_preview",
        "temp_file_path",
        "file_path",
    }
)


def configure_structured_logging() -> None:
    """Configure root/application logging cleanly without duplicate handlers."""
    if not _LOGGER.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        _LOGGER.addHandler(handler)
    _LOGGER.setLevel(logging.INFO)
    _LOGGER.propagate = False


configure_structured_logging()


def sanitize_error_message(message: object) -> str:
    """Strip API keys, internal filesystem paths, and emails from error messages."""
    text = str(message or "").strip()
    if not text:
        return "An internal processing error occurred."

    # Redact Gemini-like API keys and bearer tokens
    text = re.sub(r"AIza[0-9A-Za-z_-]{16,}", "[REDACTED_KEY]", text)
    text = re.sub(
        r"(?i)(api[_-]?key|authorization|token)\s*[:=]\s*[^\s,;]+",
        r"\1=[REDACTED]",
        text,
    )
    # Redact Windows/Unix filesystem paths
    text = re.sub(r"[A-Za-z]:\\(?:[^\s\"'<>|]+\\)*[^\s\"'<>|]*", "[REDACTED_PATH]", text)
    text = re.sub(r"(?:/(?:tmp|var|home|Users|app|opt|etc)/[^\s\"']+)", "[REDACTED_PATH]", text)
    # Truncate overly verbose multi-line trace messages
    first_line = text.splitlines()[0].strip()
    return first_line[:300]


def log_structured_event(
    event: str,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a structured JSON log record while excluding PII, keys, and temp paths."""
    safe_fields: dict[str, Any] = {"event": event}
    for key, val in fields.items():
        if key.lower() in _SENSITIVE_LOG_KEYS:
            continue
        if isinstance(val, str):
            safe_fields[key] = sanitize_error_message(val)
        elif isinstance(val, (int, float, bool)) or val is None:
            safe_fields[key] = val
        else:
            safe_fields[key] = sanitize_error_message(repr(val))
    try:
        _LOGGER.log(level, json.dumps(safe_fields, default=str))
    except Exception:
        pass


def get_gemini_timeout_seconds() -> float:
    """Return configured Gemini API HTTP timeout in seconds (bounded cleanly)."""
    raw_val = (os.getenv("GEMINI_TIMEOUT_SECONDS") or "").strip()
    if raw_val:
        try:
            parsed = float(raw_val)
            if 5.0 <= parsed <= 300.0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_GEMINI_TIMEOUT_SECONDS


def get_gemini_config() -> tuple[str, str]:
    """Read Gemini API key and model name from environment variables."""
    load_dotenv(dotenv_path=ENV_PATH, override=True)

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    model_name = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()

    if not api_key or api_key == PLACEHOLDER_API_KEY:
        raise JDGeneratorError(
            "Gemini API key is missing or not configured. Please set GEMINI_API_KEY in .env.",
            status_code=500,
            is_retryable=False,
        )

    return api_key, model_name or DEFAULT_GEMINI_MODEL


def create_gemini_client(
    api_key: str, timeout_seconds: float | None = None
) -> genai.Client:
    """Create an authenticated Google GenAI client with an explicit HTTP timeout."""
    effective_timeout = (
        timeout_seconds if timeout_seconds is not None else get_gemini_timeout_seconds()
    )
    timeout_ms = max(1000, int(effective_timeout * 1000))
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )


# =============================================================================
# 1B. Circuit Breaker, Rate Limiter & Token Usage Accounting
# =============================================================================

_GUARDRAIL_LOCK = threading.Lock()
_CB_STATE: dict[str, Any] = {
    "consecutive_failures": 0,
    "opened_until": 0.0,
    "state": "closed",
}
_RPM_TIMESTAMPS: deque[float] = deque()
_USAGE_LEDGER: dict[str, Any] = {
    "total_api_calls": 0,
    "total_prompt_tokens": 0,
    "total_output_tokens": 0,
    "total_tokens": 0,
    "calls_by_operation": {},
    "cache_hits_by_operation": {},
    "python_skips_by_operation": {},
    "circuit_breaker_trips": 0,
}


def reset_gemini_guardrails() -> None:
    """Reset in-memory Gemini circuit breaker, rate limiter, and token metrics (for tests)."""
    with _GUARDRAIL_LOCK:
        _CB_STATE["consecutive_failures"] = 0
        _CB_STATE["opened_until"] = 0.0
        _CB_STATE["state"] = "closed"
        _RPM_TIMESTAMPS.clear()
        _USAGE_LEDGER["total_api_calls"] = 0
        _USAGE_LEDGER["total_prompt_tokens"] = 0
        _USAGE_LEDGER["total_output_tokens"] = 0
        _USAGE_LEDGER["total_tokens"] = 0
        _USAGE_LEDGER["calls_by_operation"] = {}
        _USAGE_LEDGER["cache_hits_by_operation"] = {}
        _USAGE_LEDGER["python_skips_by_operation"] = {}
        _USAGE_LEDGER["circuit_breaker_trips"] = 0


def _get_cb_threshold() -> int:
    raw = (os.getenv("GEMINI_CB_FAILURE_THRESHOLD") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return 5


def _get_cb_cooldown() -> float:
    raw = (os.getenv("GEMINI_CB_COOLDOWN_SECONDS") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val >= 0.5:
                return val
        except ValueError:
            pass
    return 30.0


def _get_max_rpm() -> int:
    raw = (os.getenv("GEMINI_MAX_RPM") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return 60


def _check_circuit_and_rate_limit(operation_name: str) -> None:
    """Enforce circuit breaker and sliding-window RPM rate limit before invoking Gemini."""
    now = time.monotonic()
    max_rpm = _get_max_rpm()
    with _GUARDRAIL_LOCK:
        opened_until = float(_CB_STATE["opened_until"])
        if opened_until > now:
            raise JDGeneratorError(
                "Gemini API circuit breaker is open after repeated failures; deterministic fallback remains available.",
                status_code=503,
                is_retryable=True,
            )
        if _CB_STATE["state"] == "open" and opened_until <= now:
            _CB_STATE["state"] = "half_open"

        if max_rpm > 0:
            cutoff = now - 60.0
            while _RPM_TIMESTAMPS and _RPM_TIMESTAMPS[0] < cutoff:
                _RPM_TIMESTAMPS.popleft()
            if len(_RPM_TIMESTAMPS) >= max_rpm:
                log_structured_event(
                    "gemini_rate_limit_guard",
                    level=logging.WARNING,
                    operation=operation_name,
                    max_rpm=max_rpm,
                )
                raise JDGeneratorError(
                    f"Local Gemini API rate limit guard ({max_rpm} RPM) exceeded; retry shortly.",
                    status_code=429,
                    is_retryable=True,
                )
            _RPM_TIMESTAMPS.append(now)


def _record_cb_success() -> None:
    with _GUARDRAIL_LOCK:
        _CB_STATE["consecutive_failures"] = 0
        _CB_STATE["opened_until"] = 0.0
        _CB_STATE["state"] = "closed"


def _record_cb_failure(is_retryable_service_failure: bool) -> None:
    if not is_retryable_service_failure:
        return
    threshold = _get_cb_threshold()
    cooldown = _get_cb_cooldown()
    with _GUARDRAIL_LOCK:
        _CB_STATE["consecutive_failures"] = int(_CB_STATE["consecutive_failures"]) + 1
        if int(_CB_STATE["consecutive_failures"]) >= threshold:
            _CB_STATE["state"] = "open"
            _CB_STATE["opened_until"] = time.monotonic() + cooldown
            _USAGE_LEDGER["circuit_breaker_trips"] = int(_USAGE_LEDGER["circuit_breaker_trips"]) + 1
            log_structured_event(
                "gemini_circuit_breaker_opened",
                level=logging.ERROR,
                consecutive_failures=_CB_STATE["consecutive_failures"],
                cooldown_seconds=cooldown,
            )


def record_gemini_usage(operation_name: str, response: Any = None, model_name: str = "") -> None:
    """Record Gemini invocation and token metadata without logging any PII or raw text."""
    usage = getattr(response, "usage_metadata", None) if response is not None else None
    p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    t_tok = int(getattr(usage, "total_token_count", 0) or (p_tok + c_tok))

    with _GUARDRAIL_LOCK:
        _USAGE_LEDGER["total_api_calls"] += 1
        _USAGE_LEDGER["total_prompt_tokens"] += p_tok
        _USAGE_LEDGER["total_output_tokens"] += c_tok
        _USAGE_LEDGER["total_tokens"] += t_tok
        calls_map: dict[str, int] = _USAGE_LEDGER["calls_by_operation"]
        calls_map[operation_name] = calls_map.get(operation_name, 0) + 1

    log_structured_event(
        "gemini_api_usage",
        operation=operation_name,
        model=model_name or DEFAULT_GEMINI_MODEL,
        prompt_tokens=p_tok,
        output_tokens=c_tok,
        total_tokens=t_tok,
    )


def record_gemini_cache_event(operation_name: str, kind: str = "cache_hit") -> None:
    """Track token-saving cache hits and Python-only bypasses."""
    bucket = "cache_hits_by_operation" if kind == "cache_hit" else "python_skips_by_operation"
    with _GUARDRAIL_LOCK:
        target: dict[str, int] = _USAGE_LEDGER[bucket]
        target[operation_name] = target.get(operation_name, 0) + 1


def emit_trace_stage(**kwargs: Any) -> dict[str, Any] | None:
    """Zero-coupling adapter into optional backend.debug.ai_execution_trace."""
    try:
        from debug.ai_execution_trace import record_trace_event
    except ImportError:
        return None
    try:
        return record_trace_event(**kwargs)
    except Exception:
        return None


def trace_ai_context():
    """Zero-coupling context adapter capturing live Gemini telemetry when debug tracing is enabled."""
    try:
        from debug.ai_execution_trace import capture_next_gemini_call
    except ImportError:
        return nullcontext({})
    try:
        return capture_next_gemini_call()
    except Exception:
        return nullcontext({})


def trace_scope_context(**kwargs: Any):
    """Zero-coupling scope adapter propagating batch_id, job_id, and candidate_id across workers."""
    try:
        from debug.ai_execution_trace import trace_scope
    except ImportError:
        return nullcontext({})
    try:
        return trace_scope(**kwargs)
    except Exception:
        return nullcontext({})


def _observe_trace_execution(
    *,
    model_name: str,
    operation_name: str,
    retry_attempts: int = 0,
    generation_config: dict[str, Any] | None = None,
    response: Any = None,
    error: str | None = None,
) -> None:
    """Zero-coupling observer invoked inside execute_gemini_call."""
    try:
        from debug.ai_execution_trace import observe_gemini_execution
    except ImportError:
        return
    try:
        observe_gemini_execution(
            model_name=model_name,
            operation_name=operation_name,
            retry_attempts=retry_attempts,
            generation_config=generation_config,
            response=response,
            error=error,
        )
    except Exception:
        return


def get_gemini_usage_metrics() -> dict[str, Any]:
    """Return a clean snapshot of API calls, tokens, cache saves, and circuit breaker state."""
    with _GUARDRAIL_LOCK:
        return {
            "total_api_calls": _USAGE_LEDGER["total_api_calls"],
            "total_prompt_tokens": _USAGE_LEDGER["total_prompt_tokens"],
            "total_output_tokens": _USAGE_LEDGER["total_output_tokens"],
            "total_tokens": _USAGE_LEDGER["total_tokens"],
            "calls_by_operation": dict(_USAGE_LEDGER["calls_by_operation"]),
            "cache_hits_by_operation": dict(_USAGE_LEDGER["cache_hits_by_operation"]),
            "python_skips_by_operation": dict(_USAGE_LEDGER["python_skips_by_operation"]),
            "circuit_breaker": {
                "state": _CB_STATE["state"],
                "consecutive_failures": _CB_STATE["consecutive_failures"],
                "trips": _USAGE_LEDGER["circuit_breaker_trips"],
            },
        }


# =============================================================================
# 2. Error Handling and Exception Classification
# =============================================================================


class JDGeneratorError(Exception):
    """Domain exception carrying a safe user-facing error message and HTTP status."""

    def __init__(
        self,
        message: str,
        status_code: int = 500,
        is_retryable: bool = False,
    ) -> None:
        safe_msg = sanitize_error_message(message)
        super().__init__(safe_msg)
        self.message = safe_msg
        self.status_code = status_code
        self.is_retryable = is_retryable


def _classify_gemini_api_error(exc: genai_errors.APIError) -> JDGeneratorError:
    """Convert a Google GenAI APIError into a safe, informative JDGeneratorError."""
    status_code = getattr(exc, "code", None)
    raw_detail = f"{getattr(exc, 'status', '')} {getattr(exc, 'message', '')}".lower()

    if (
        status_code in (401, 403)
        or "api_key_invalid" in raw_detail
        or "api key not valid" in raw_detail
        or "permission_denied" in raw_detail
        or "unauthenticated" in raw_detail
    ):
        return JDGeneratorError(
            "Invalid or unauthorized Gemini API key. Please verify GEMINI_API_KEY.",
            status_code=401,
            is_retryable=False,
        )

    if (
        status_code == 429
        or "resource_exhausted" in raw_detail
        or "quota" in raw_detail
        or "rate limit" in raw_detail
    ):
        return JDGeneratorError(
            "Gemini API quota or rate limit exceeded. Please try again later.",
            status_code=429,
            is_retryable=True,
        )

    if status_code == 504 or "deadline_exceeded" in raw_detail or "timed out" in raw_detail:
        return JDGeneratorError(
            "Gemini API request timed out. Please try again.",
            status_code=504,
            is_retryable=True,
        )

    if status_code in (500, 502, 503) or "unavailable" in raw_detail:
        return JDGeneratorError(
            "Gemini API service is temporarily unavailable. Please try again later.",
            status_code=503,
            is_retryable=True,
        )

    if status_code == 404 or "not_found" in raw_detail:
        return JDGeneratorError(
            "Configured Gemini model was not found or is no longer available. "
            "Please check GEMINI_MODEL in .env (for example, gemini-3.5-flash-lite).",
            status_code=502,
            is_retryable=False,
        )

    if status_code == 400 or "invalid_argument" in raw_detail:
        return JDGeneratorError(
            "Gemini API rejected the request due to invalid input parameters.",
            status_code=400,
            is_retryable=False,
        )

    return JDGeneratorError(
        "Gemini API returned an error while processing the request.",
        status_code=502,
        is_retryable=False,
    )


# =============================================================================
# 3. Gemini API Execution, Validation & Public Orchestration
# =============================================================================


def _request_gemini_content(
    client: genai.Client,
    model_name: str,
    prompt: str,
    response_schema: type[SchemaT],
    temperature: float,
) -> Any:
    """Execute a single structured generation call against the Gemini API."""
    return client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            temperature=temperature,
        ),
    )


def execute_gemini_call(
    caller: Callable[[genai.Client, str], Any],
    operation_name: str = "gemini_structured_call",
    generation_config: dict[str, Any] | None = None,
) -> Any:
    """Shared circuit-breaker, RPM rate-limit, retry, timeout, and cost-logging wrapper."""
    _check_circuit_and_rate_limit(operation_name)
    api_key, model_name = get_gemini_config()
    client = create_gemini_client(api_key)

    for attempt in range(1, MAX_GEMINI_ATTEMPTS + 1):
        try:
            response = caller(client, model_name)
            _record_cb_success()
            record_gemini_usage(operation_name, response=response, model_name=model_name)
            _observe_trace_execution(
                model_name=model_name,
                operation_name=operation_name,
                retry_attempts=attempt - 1,
                generation_config=generation_config,
                response=response,
            )
            return response
        except JDGeneratorError as exc:
            _record_cb_failure(exc.is_retryable)
            _observe_trace_execution(
                model_name=model_name,
                operation_name=operation_name,
                retry_attempts=attempt - 1,
                generation_config=generation_config,
                error=exc.message,
            )
            raise
        except genai_errors.APIError as exc:
            classified = _classify_gemini_api_error(exc)
            log_structured_event(
                f"{operation_name}_api_error",
                level=logging.WARNING,
                attempt=attempt,
                status_code=classified.status_code,
                retryable=classified.is_retryable,
            )
            if classified.is_retryable and attempt < MAX_GEMINI_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue
            _record_cb_failure(classified.is_retryable)
            _observe_trace_execution(
                model_name=model_name,
                operation_name=operation_name,
                retry_attempts=attempt - 1,
                generation_config=generation_config,
                error=classified.message,
            )
            raise classified from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            log_structured_event(
                f"{operation_name}_timeout",
                level=logging.WARNING,
                attempt=attempt,
            )
            if attempt < MAX_GEMINI_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue
            _record_cb_failure(True)
            _observe_trace_execution(
                model_name=model_name,
                operation_name=operation_name,
                retry_attempts=attempt - 1,
                generation_config=generation_config,
                error="Gemini API request timed out.",
            )
            raise JDGeneratorError(
                "Gemini API request timed out. Please try again.",
                status_code=504,
                is_retryable=True,
            ) from exc
        except (
            httpx.ConnectError,
            httpx.NetworkError,
            ConnectionError,
            OSError,
        ) as exc:
            log_structured_event(
                f"{operation_name}_network_error",
                level=logging.WARNING,
                attempt=attempt,
            )
            if attempt < MAX_GEMINI_ATTEMPTS:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue
            _record_cb_failure(True)
            raise JDGeneratorError(
                "Unable to connect to the Gemini API. Please check your network connection.",
                status_code=503,
                is_retryable=True,
            ) from exc
        except Exception as exc:
            log_structured_event(
                f"{operation_name}_unexpected_error",
                level=logging.ERROR,
                error_type=type(exc).__name__,
            )
            raise JDGeneratorError(
                "Unexpected error while communicating with the Gemini API.",
                status_code=502,
                is_retryable=False,
            ) from exc

    _record_cb_failure(True)
    raise JDGeneratorError(
        "Gemini API failed after exhausting retry attempts.",
        status_code=503,
        is_retryable=True,
    )


def call_gemini_structured(
    prompt: str,
    response_schema: type[SchemaT],
    temperature: float = 0.25,
) -> dict[str, Any]:
    """Send a structured JSON generation request to Gemini with retry and parsing."""
    response = execute_gemini_call(
        lambda client, model_name: _request_gemini_content(
            client=client,
            model_name=model_name,
            prompt=prompt,
            response_schema=response_schema,
            temperature=temperature,
        ),
        operation_name=f"gemini_{response_schema.__name__}",
        generation_config={
            "response_mime_type": "application/json",
            "response_schema": response_schema.__name__,
            "temperature": temperature,
        },
    )

    try:
        raw_text = extract_response_text(response)
        return parse_gemini_json(raw_text)
    except JDParseError as exc:
        raise JDGeneratorError(
            str(exc), status_code=502, is_retryable=False
        ) from exc


def validate_jd_payload(parsed_json: dict[str, Any]) -> JobDescription:
    """Validate the reconciled JD dictionary against the JobDescription Pydantic model."""
    try:
        return JobDescription.model_validate(parsed_json)
    except ValidationError as exc:
        raise JDGeneratorError(
            "Generated job description did not match the required output schema.",
            status_code=502,
            is_retryable=False,
        ) from exc


def generate_job_description(request: JDGenerateRequest) -> JobDescription:
    """Coordinate prompt creation, Gemini generation, normalization, and validation."""
    started = time.perf_counter()
    prompt = build_jd_prompt(request)
    with trace_ai_context() as ai_cap:
        parsed_json = call_gemini_structured(
            prompt=prompt,
            response_schema=JobDescription,
            temperature=0.25,
        )
    try:
        reconciled = reconcile_generated_jd(parsed_json, request)
    except JDParseError as exc:
        raise JDGeneratorError(
            str(exc), status_code=502, is_retryable=False
        ) from exc
    validated = validate_jd_payload(reconciled)
    emit_trace_stage(
        stage="Module 1: JD Generation",
        operation_name="generate_job_description",
        ai_api_used=True,
        result_source="LIVE_API",
        input_info={
            "job_title": request.job_title,
            "skills": request.skills,
            "relevant_experience": request.relevant_experience.model_dump(),
            "total_experience": request.total_experience.model_dump(),
            "job_type": request.job_type,
            "qualifications_supplied": bool(request.education_qualifications),
            "education_qualifications": request.education_qualifications,
            "source": "internal_worker_form",
        },
        prompt_info={
            "rendered_prompt": prompt,
            "response_schema": "JobDescription",
            "temperature": 0.25,
            "context_injected": {
                "education_mode": "worker_provided" if request.education_qualifications else "ai_optional_inference",
                "skills_count": len(request.skills),
            },
        },
        execution_info={
            **ai_cap,
            "api_operation": "client.models.generate_content",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
        output_info={
            "raw_parsed_json": parsed_json,
        },
        post_processing_steps=[
            {
                "step": "reconcile_generated_jd",
                "details": "Enforced exact Job Title, normalized skills, formatted seniority & experience strings, removed empty/disallowed sections, preserved worker qualifications.",
            },
            {
                "step": "validate_jd_payload",
                "details": "Validated against Pydantic JobDescription schema.",
            },
        ],
        python_processing={
            "source_file": "backend/services/jd_generation/jd_generator.py",
            "function_name": "generate_job_description",
            "input_received": {
                "job_title": request.job_title,
                "skills": request.skills,
                "job_type": request.job_type,
                "education_supplied": bool(request.education_qualifications),
            },
            "operations_performed": [
                "build_jd_prompt(request) -> rendered domain/seniority/schema instructions",
                "call_gemini_structured(response_schema=JobDescription, temperature=0.25)",
                "reconcile_generated_jd() -> enforce exact job_title, deduplicate skills, strip banned fields",
                "validate_jd_payload() -> JobDescription.model_validate()",
            ],
            "normalizations_and_transformations": {
                "education_handling": "Preserved worker qualifications" if request.education_qualifications else "Accepted AI-inferred qualifications",
                "experience_strings_normalized": True,
                "disallowed_sections_removed": ["additional_requirements", "soft_skills", "location", "expected_outcomes"],
            },
            "validation_rules": [
                "Exact job_title preserved",
                "Minimum <= Maximum experience enforced",
                "Non-empty responsibilities, overview, and technical_skills verified",
            ],
            "final_processed_output": {
                "job_title": validated.job_title,
                "seniority_level": validated.seniority_level,
                "technical_skills": validated.technical_skills,
                "qualifications": validated.qualifications,
            },
        },
        final_result={
            "job_title": validated.job_title,
            "seniority_level": validated.seniority_level,
            "technical_skills": validated.technical_skills,
            "qualifications": validated.qualifications,
            "next_stage": "Module 1: JD Review & Approval (edit_jd / approve_jd)",
        },
    )
    return validated
