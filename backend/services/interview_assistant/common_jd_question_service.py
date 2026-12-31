"""Option 1 Service: Common JD-Based Interview Question Generation shared across candidates."""

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pydantic import ValidationError

from prompts.interview_prompts import build_common_jd_question_prompt
from schemas.interview_schema import (
    CommonJDGenerationRequest,
    CommonJDListResponse,
    CommonJDQuestionsResponse,
    CommonJDStatusResponse,
    CommonJDSummaryItem,
    GeminiCommonJDQuestionsPayload,
    GenerationStatus,
)
from schemas.jd_schema import JobDescription
from services.interview_assistant.interview_validators import validate_regeneration_request
from services.interview_assistant.question_formatter import (
    format_and_validate_common_jd_questions,
)
from services.jd_generation import jd_generator
from services.jd_generation.jd_generator import (
    DEFAULT_GEMINI_MODEL,
    JDGeneratorError,
    emit_trace_stage,
    log_structured_event,
    sanitize_error_message,
    trace_ai_context,
)
from services.resume_processing.queue_service import QueueError, resume_queue_service
from services.resume_processing.upload_service import compute_jd_signature


@dataclass
class _CommonJDState:
    """In-memory versioned common question bank tied to one JD version."""

    jd_id: str
    jd_version: str
    approved_jd: JobDescription | None = None
    source_batch_ids: set[str] = field(default_factory=set)
    versions: list[CommonJDQuestionsResponse] = field(default_factory=list)
    status: GenerationStatus = "not_generated"
    error_message: str | None = None
    in_flight: bool = False


class CommonJDQuestionService:
    """Manages shared JD-based interview question generation cached per JD version."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[str, _CommonJDState] = {}

    def reset(self) -> None:
        """Clear in-memory common JD question bank."""
        with self._lock:
            self._store.clear()

    def _prune_stale_queue_entries_locked(self) -> None:
        """Clear queue-originated JD cache entries if resume_queue_service.reset() wiped all batches."""
        if resume_queue_service._batches:
            return
        stale_keys = [k for k, st in self._store.items() if st.source_batch_ids]
        for k in stale_keys:
            self._store.pop(k, None)

    @staticmethod
    def _format_jd_version(jd_id: str) -> str:
        return f"jd_{jd_id[:12]}"

    def _resolve_jd_context(
        self,
        *,
        jd_id: str | None = None,
        batch_id: str | None = None,
        approved_jd: JobDescription | None = None,
    ) -> tuple[JobDescription, str, str, str | None]:
        """Resolve (JobDescription, jd_id, jd_version, source_batch_id) without modifying completed services."""
        if batch_id:
            batch = resume_queue_service.get_batch(batch_id)
            sig = batch.jd_signature or compute_jd_signature(batch.approved_jd)
            if jd_id and jd_id != sig:
                raise QueueError(
                    f"Provided jd_id '{jd_id}' does not match batch '{batch_id}' approved JD.",
                    status_code=409,
                )
            return batch.approved_jd, sig, self._format_jd_version(sig), batch.batch_id

        if approved_jd is not None:
            sig = compute_jd_signature(approved_jd)
            if jd_id and jd_id != sig:
                raise QueueError(
                    f"Provided jd_id '{jd_id}' does not match supplied Job Description content.",
                    status_code=409,
                )
            return approved_jd, sig, self._format_jd_version(sig), None

        if jd_id:
            for batch in resume_queue_service._batches.values():
                sig = batch.jd_signature or compute_jd_signature(batch.approved_jd)
                if sig == jd_id:
                    return batch.approved_jd, sig, self._format_jd_version(sig), batch.batch_id
            with self._lock:
                self._prune_stale_queue_entries_locked()
                existing = self._store.get(jd_id)
                if existing and existing.approved_jd is not None:
                    return existing.approved_jd, jd_id, existing.jd_version, None
            raise QueueError(
                f"Approved Job Description '{jd_id}' not found in current session.",
                status_code=404,
            )

        # Fallback: if session has exactly one batch or latest batch, resolve cleanly
        batches = list(resume_queue_service._batches.values())
        if batches:
            latest = batches[-1]
            sig = latest.jd_signature or compute_jd_signature(latest.approved_jd)
            return latest.approved_jd, sig, self._format_jd_version(sig), latest.batch_id

        raise QueueError(
            "Approved Job Description information is unavailable. Select or approve a JD first.",
            status_code=422,
        )

    def list_available_jds(self) -> CommonJDListResponse:
        """Return unique approved JD versions present in session batches or common cache (0 Gemini calls)."""
        grouped: dict[str, dict] = {}
        for batch in resume_queue_service._batches.values():
            sig = batch.jd_signature or compute_jd_signature(batch.approved_jd)
            entry = grouped.setdefault(
                sig,
                {
                    "jd": batch.approved_jd,
                    "batch_ids": [],
                },
            )
            entry["batch_ids"].append(batch.batch_id)

        with self._lock:
            self._prune_stale_queue_entries_locked()
            for sig, st in self._store.items():
                if sig not in grouped and st.approved_jd is not None:
                    grouped[sig] = {"jd": st.approved_jd, "batch_ids": []}

            items: list[CommonJDSummaryItem] = []
            for sig, info in grouped.items():
                jd: JobDescription = info["jd"]
                st = self._store.get(sig)
                latest = st.versions[-1] if (st and st.versions) else None
                items.append(
                    CommonJDSummaryItem(
                        jd_id=sig,
                        jd_version=self._format_jd_version(sig),
                        job_title=jd.job_title,
                        seniority_level=jd.seniority_level or "",
                        job_type=jd.job_type or "",
                        batch_ids=info["batch_ids"],
                        has_common_questions=bool(latest),
                        question_set_id=latest.question_set_id if latest else None,
                        total_questions=latest.total_questions if latest else 0,
                        generation_status=st.status if st else "not_generated",
                        version=len(st.versions) if st else 0,
                        generated_at=latest.generated_at if latest else None,
                    )
                )
        return CommonJDListResponse(jds=items)

    def get_common_questions(
        self, jd_id: str, batch_id: str | None = None
    ) -> CommonJDQuestionsResponse:
        """Retrieve saved Common JD questions for a JD version without calling Gemini."""
        _, resolved_id, _, _ = self._resolve_jd_context(jd_id=jd_id, batch_id=batch_id)
        with self._lock:
            self._prune_stale_queue_entries_locked()
            state = self._store.get(resolved_id)
            if state is None or not state.versions:
                raise QueueError(
                    f"No common JD interview questions generated yet for JD '{self._format_jd_version(resolved_id)}'.",
                    status_code=404,
                )
            latest = state.versions[-1]
            return latest.model_copy(
                update={
                    "cached": True,
                    "message": "Retrieved saved common JD interview questions (0 Gemini calls).",
                }
            )

    def get_common_status(
        self, jd_id: str, batch_id: str | None = None
    ) -> CommonJDStatusResponse:
        """Check Common JD question availability without calling Gemini."""
        jd, resolved_id, jd_ver, _ = self._resolve_jd_context(jd_id=jd_id, batch_id=batch_id)
        with self._lock:
            self._prune_stale_queue_entries_locked()
            state = self._store.get(resolved_id)
            if state is None:
                return CommonJDStatusResponse(
                    jd_id=resolved_id,
                    jd_version=jd_ver,
                    job_title=jd.job_title,
                    status="not_generated",
                    has_cached_questions=False,
                )
            latest = state.versions[-1] if state.versions else None
            return CommonJDStatusResponse(
                jd_id=resolved_id,
                jd_version=jd_ver,
                job_title=jd.job_title,
                status=state.status,
                has_cached_questions=bool(latest),
                question_set_id=latest.question_set_id if latest else None,
                latest_version=len(state.versions),
                generated_at=latest.generated_at if latest else None,
                error_message=state.error_message,
            )

    def get_cached_question_texts(self, jd_id: str) -> list[str]:
        """Return saved Common JD question strings for Option 2 deduplication (0 Gemini calls)."""
        with self._lock:
            self._prune_stale_queue_entries_locked()
            state = self._store.get(jd_id)
            if state is None or not state.versions:
                return []
            return [q.question for q in state.versions[-1].questions]

    def generate_common_questions(
        self, request: CommonJDGenerationRequest
    ) -> CommonJDQuestionsResponse:
        """Generate common JD-based questions once per JD version strictly upon explicit action."""
        approved_jd, jd_id, jd_ver, src_batch_id = self._resolve_jd_context(
            jd_id=request.jd_id,
            batch_id=request.batch_id,
            approved_jd=request.approved_jd,
        )
        validate_regeneration_request(
            regenerate=request.regenerate,
            confirm_regenerate=request.confirm_regenerate,
        )

        with self._lock:
            self._prune_stale_queue_entries_locked()
            state = self._store.get(jd_id)
            if state is None:
                state = _CommonJDState(
                    jd_id=jd_id,
                    jd_version=jd_ver,
                    approved_jd=approved_jd,
                )
                self._store[jd_id] = state
            elif state.approved_jd is None:
                state.approved_jd = approved_jd
            if src_batch_id:
                state.source_batch_ids.add(src_batch_id)

            if state.in_flight:
                raise QueueError(
                    f"Common JD question generation is already in progress for JD '{jd_ver}'. "
                    "Duplicate concurrent requests are blocked.",
                    status_code=409,
                )

            if state.versions and not request.regenerate:
                latest = state.versions[-1]
                return latest.model_copy(
                    update={
                        "cached": True,
                        "message": (
                            f"Returned saved common JD questions (v{latest.version}) "
                            "for this JD version without calling Gemini."
                        ),
                    }
                )

            state.in_flight = True
            state.status = "in_progress"
            state.error_message = None

        prompt = build_common_jd_question_prompt(
            approved_jd=approved_jd,
            target_questions=request.target_questions,
        )
        started = time.perf_counter()

        try:
            with trace_ai_context() as ai_cap:
                raw_payload = jd_generator.call_gemini_structured(
                    prompt=prompt,
                    response_schema=GeminiCommonJDQuestionsPayload,
                    temperature=0.25,
                )
            try:
                parsed = GeminiCommonJDQuestionsPayload.model_validate(raw_payload)
            except ValidationError as exc:
                raise JDGeneratorError(
                    "Gemini returned malformed common JD question structure.",
                    status_code=502,
                    is_retryable=False,
                ) from exc

            questions, topic_counts, warnings = format_and_validate_common_jd_questions(
                payload=parsed,
                target_questions=request.target_questions,
            )
            if not questions:
                raise JDGeneratorError(
                    "Gemini did not return any valid common JD interview questions.",
                    status_code=502,
                    is_retryable=False,
                )

            generated_at = datetime.now(timezone.utc).isoformat()
            with self._lock:
                state = self._store[jd_id]
                version = len(state.versions) + 1
                prev_count = len(state.versions)
                qset_id = f"qset_jd_{jd_id[:10]}_v{version}"
                response = CommonJDQuestionsResponse(
                    message=(
                        f"Generated {len(questions)} common JD interview questions (v{version}) "
                        f"shared across all candidates for '{approved_jd.job_title}'."
                    ),
                    question_set_id=qset_id,
                    jd_id=jd_id,
                    jd_version=jd_ver,
                    job_title=approved_jd.job_title,
                    generated_at=generated_at,
                    version=version,
                    previous_versions_count=prev_count,
                    cached=False,
                    generation_status="completed",
                    total_questions=len(questions),
                    topic_distribution=topic_counts,
                    warnings=warnings,
                    questions=questions,
                )
                state.versions.append(response)
                state.status = "completed"
                state.error_message = None
                state.in_flight = False

            log_structured_event(
                "common_jd_interview_questions_generated",
                jd_version=jd_ver,
                job_title=approved_jd.job_title,
                version=version,
                total_questions=len(questions),
            )
            emit_trace_stage(
                stage="Module 3: Common JD Question Generation",
                operation_name="generate_common_jd_questions",
                ai_api_used=True,
                result_source="LIVE_API",
                context_ids={"jd_id": jd_id, "batch_id": src_batch_id or ""},
                input_info={
                    "jd_id": jd_id,
                    "jd_version": jd_ver,
                    "job_title": approved_jd.job_title,
                    "target_questions": request.target_questions,
                    "regenerate": request.regenerate,
                    "version": version,
                },
                prompt_info={
                    "rendered_prompt": prompt,
                    "response_schema": "GeminiCommonJDQuestionsPayload",
                    "temperature": 0.25,
                },
                execution_info={
                    "model": DEFAULT_GEMINI_MODEL,
                    **ai_cap,
                    "api_operation": "client.models.generate_content",
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                },
                final_result={
                    "question_set_id": qset_id,
                    "total_questions": len(questions),
                    "topic_distribution": topic_counts,
                    "version": version,
                },
            )
            return response

        except JDGeneratorError as exc:
            with self._lock:
                state = self._store[jd_id]
                state.in_flight = False
                state.status = "failed"
                state.error_message = sanitize_error_message(exc.message)
            raise
        except Exception as exc:  # noqa: BLE001
            safe_err = sanitize_error_message(
                "Unable to generate common JD interview questions right now. Please try again."
            )
            with self._lock:
                state = self._store[jd_id]
                state.in_flight = False
                state.status = "failed"
                state.error_message = safe_err
            raise JDGeneratorError(safe_err, status_code=502, is_retryable=True) from exc


common_jd_question_service = CommonJDQuestionService()
