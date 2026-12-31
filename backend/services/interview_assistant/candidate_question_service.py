"""Option 2 Service: Candidate-Specific Resume & Project Interview Question Generation."""

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from pydantic import ValidationError

from prompts.interview_prompts import build_candidate_specific_question_prompt
from schemas.interview_schema import (
    CandidateSpecificDistributionConfig,
    CandidateSpecificGenerationRequest,
    CandidateSpecificQuestionsResponse,
    CandidateSpecificStatusResponse,
    GeminiCandidateQuestionsPayload,
    GenerationStatus,
)
from services.interview_assistant.common_jd_question_service import (
    common_jd_question_service,
)
from services.interview_assistant.interview_validators import (
    validate_regeneration_request,
    verify_shortlisted_candidate_context,
)
from services.interview_assistant.question_formatter import (
    format_and_validate_candidate_questions,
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
from services.resume_processing.queue_service import (
    CandidateSessionRecord,
    QueueError,
    resume_queue_service,
)
from services.resume_processing.upload_service import compute_jd_signature


@dataclass
class _CandidateQuestionState:
    """In-memory versioned cache and execution state per candidate & JD version."""

    versions: list[CandidateSpecificQuestionsResponse] = field(default_factory=list)
    status: GenerationStatus = "not_generated"
    error_message: str | None = None
    in_flight: bool = False


class CandidateQuestionService:
    """Manages personalized resume & project question generation for shortlisted candidates."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._store: dict[tuple[str, str, str], _CandidateQuestionState] = {}

    def reset(self) -> None:
        """Clear in-memory candidate-specific question cache."""
        with self._lock:
            self._store.clear()

    @staticmethod
    def _format_jd_version(jd_id: str) -> str:
        return f"jd_{jd_id[:12]}"

    def _resolve_context(
        self, candidate_id: str, batch_id: str | None = None
    ) -> tuple[CandidateSessionRecord, str, str, str]:
        record = resume_queue_service.get_candidate(candidate_id)
        batch = resume_queue_service.get_batch(record.batch_id)
        jd_id = batch.jd_signature or compute_jd_signature(batch.approved_jd)
        if batch_id and record.batch_id != batch_id:
            raise QueueError(
                f"Candidate '{candidate_id}' does not belong to batch '{batch_id}'.",
                status_code=409,
            )
        return record, batch.created_at, jd_id, self._format_jd_version(jd_id)

    def _get_or_create_state(
        self, candidate_id: str, batch_created_at: str, jd_id: str
    ) -> _CandidateQuestionState:
        key = (candidate_id, batch_created_at, jd_id)
        if key not in self._store:
            self._store[key] = _CandidateQuestionState()
        return self._store[key]

    def get_status(
        self, candidate_id: str, batch_id: str | None = None
    ) -> CandidateSpecificStatusResponse:
        """Return candidate-specific question status without invoking Gemini."""
        record, batch_created_at, jd_id, jd_ver = self._resolve_context(candidate_id, batch_id)
        with self._lock:
            state = self._store.get((record.candidate_id, batch_created_at, jd_id))
            if state is None:
                return CandidateSpecificStatusResponse(
                    candidate_id=record.candidate_id,
                    jd_id=jd_id,
                    jd_version=jd_ver,
                    status="not_generated",
                    has_cached_questions=False,
                    latest_version=0,
                )
            latest = state.versions[-1] if state.versions else None
            return CandidateSpecificStatusResponse(
                candidate_id=record.candidate_id,
                jd_id=jd_id,
                jd_version=jd_ver,
                status=state.status,
                has_cached_questions=bool(state.versions),
                question_set_id=latest.question_set_id if latest else None,
                latest_version=len(state.versions),
                generated_at=latest.generated_at if latest else None,
                error_message=state.error_message,
            )

    def get_cached_questions(
        self, candidate_id: str, batch_id: str | None = None
    ) -> CandidateSpecificQuestionsResponse:
        """Retrieve previously generated candidate-specific questions without calling Gemini."""
        record, batch_created_at, jd_id, _ = self._resolve_context(candidate_id, batch_id)
        with self._lock:
            state = self._store.get((record.candidate_id, batch_created_at, jd_id))
            if state is None or not state.versions:
                raise QueueError(
                    f"No candidate-specific questions have been generated yet for '{candidate_id}'. "
                    "Click 'Generate Candidate-Specific Questions' first.",
                    status_code=404,
                )
            latest = state.versions[-1]
            return latest.model_copy(
                update={
                    "cached": True,
                    "message": "Retrieved saved candidate-specific interview questions (0 Gemini calls).",
                }
            )

    def generate_questions(
        self, request: CandidateSpecificGenerationRequest
    ) -> CandidateSpecificQuestionsResponse:
        """Generate personalized Resume & Project questions strictly upon explicit HR action."""
        record, batch_created_at, jd_id, jd_ver = self._resolve_context(
            request.candidate_id, request.batch_id
        )
        batch = resume_queue_service.get_batch(record.batch_id)
        approved_jd, extracted_resume, validation_warnings = (
            verify_shortlisted_candidate_context(
                record,
                batch.approved_jd,
                batch_id=request.batch_id,
            )
        )
        validate_regeneration_request(
            regenerate=request.regenerate,
            confirm_regenerate=request.confirm_regenerate,
        )

        key = (record.candidate_id, batch_created_at, jd_id)
        with self._lock:
            state = self._get_or_create_state(record.candidate_id, batch_created_at, jd_id)
            if state.in_flight:
                raise QueueError(
                    f"Candidate-specific question generation is already in progress for '{record.candidate_id}'. "
                    "Duplicate concurrent requests are blocked.",
                    status_code=409,
                )
            if state.versions and not request.regenerate:
                latest = state.versions[-1]
                return latest.model_copy(
                    update={
                        "cached": True,
                        "message": (
                            f"Returned saved candidate-specific questions (v{latest.version}) "
                            "without calling Gemini."
                        ),
                    }
                )
            state.in_flight = True
            state.status = "in_progress"
            state.error_message = None

        distribution = request.distribution or CandidateSpecificDistributionConfig()
        excluded_common = common_jd_question_service.get_cached_question_texts(jd_id)

        prompt = build_candidate_specific_question_prompt(
            extracted_resume=extracted_resume,
            distribution=distribution,
            excluded_common_questions=excluded_common,
        )
        started = time.perf_counter()

        try:
            with trace_ai_context() as ai_cap:
                raw_payload = jd_generator.call_gemini_structured(
                    prompt=prompt,
                    response_schema=GeminiCandidateQuestionsPayload,
                    temperature=0.25,
                )
            try:
                parsed = GeminiCandidateQuestionsPayload.model_validate(raw_payload)
            except ValidationError as exc:
                raise JDGeneratorError(
                    "Gemini returned malformed candidate-specific question structure.",
                    status_code=502,
                    is_retryable=False,
                ) from exc

            questions, dist_counts, fmt_warnings = format_and_validate_candidate_questions(
                payload=parsed,
                resume_projects=extracted_resume.projects,
                distribution=distribution,
                excluded_questions=excluded_common,
            )
            if not questions:
                raise JDGeneratorError(
                    "Gemini did not return any valid candidate-specific interview questions.",
                    status_code=502,
                    is_retryable=False,
                )

            all_warnings = list(dict.fromkeys(validation_warnings + fmt_warnings))
            generated_at = datetime.now(timezone.utc).isoformat()

            with self._lock:
                state = self._store[key]
                version = len(state.versions) + 1
                prev_count = len(state.versions)
                qset_id = f"qset_cand_{record.candidate_id}_{jd_id[:8]}_v{version}"
                response = CandidateSpecificQuestionsResponse(
                    message=(
                        f"Generated {len(questions)} personalized candidate-specific questions (v{version}) "
                        f"for shortlisted candidate."
                    ),
                    question_set_id=qset_id,
                    candidate_id=record.candidate_id,
                    candidate_name=extracted_resume.candidate_name,
                    jd_id=jd_id,
                    jd_version=jd_ver,
                    job_title=approved_jd.job_title,
                    generated_at=generated_at,
                    version=version,
                    previous_versions_count=prev_count,
                    cached=False,
                    generation_status="completed",
                    total_questions=len(questions),
                    category_distribution=dist_counts,
                    warnings=all_warnings,
                    questions=questions,
                )
                state.versions.append(response)
                state.status = "completed"
                state.error_message = None
                state.in_flight = False

            log_structured_event(
                "candidate_interview_questions_generated",
                candidate_id=record.candidate_id,
                jd_version=jd_ver,
                version=version,
                total_questions=len(questions),
            )
            emit_trace_stage(
                stage="Module 3: Candidate-Specific Question Generation",
                operation_name="generate_candidate_specific_questions",
                ai_api_used=True,
                result_source="LIVE_API",
                context_ids={
                    "batch_id": record.batch_id,
                    "job_id": record.job_id,
                    "candidate_id": record.candidate_id,
                    "filename": record.filename,
                    "flow_id": record.job_id,
                },
                input_info={
                    "candidate_id": record.candidate_id,
                    "jd_version": jd_ver,
                    "projects_count": len(extracted_resume.projects),
                    "regenerate": request.regenerate,
                    "version": version,
                },
                prompt_info={
                    "rendered_prompt": prompt,
                    "response_schema": "GeminiCandidateQuestionsPayload",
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
                    "category_distribution": dist_counts,
                    "version": version,
                },
            )
            return response

        except JDGeneratorError as exc:
            with self._lock:
                state = self._store[key]
                state.in_flight = False
                state.status = "failed"
                state.error_message = sanitize_error_message(exc.message)
            raise
        except Exception as exc:  # noqa: BLE001
            safe_err = sanitize_error_message(
                "Unable to generate candidate-specific interview questions right now. Please try again."
            )
            with self._lock:
                state = self._store[key]
                state.in_flight = False
                state.status = "failed"
                state.error_message = safe_err
            raise JDGeneratorError(safe_err, status_code=502, is_retryable=True) from exc


candidate_question_service = CandidateQuestionService()
