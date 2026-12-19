"""Phase 2 service: Isolated in-process asynchronous queue and temporary session state.

Supports granular job lifecycle statuses:
    pending -> processing -> text_extracted -> matching -> completed / needs_review
    (or extraction_failed / failed on errors).
"""

import asyncio
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable

from schemas.jd_schema import JobDescription
from schemas.matching_schema import MatchingAnalysis, ScoringWeights
from schemas.report_schema import (
    AuditTrailEntry,
    CandidateEvaluationReport,
    HRDecisionRecord,
)
from schemas.resume_schema import ExtractedResume
from schemas.upload_schema import (
    TERMINAL_JOB_STATUSES,
    BatchJobStatusItem,
    BatchStatusResponse,
    JobStatus,
    UploadedResumeJob,
)
from services.jd_generation.jd_generator import (
    JDGeneratorError,
    emit_trace_stage,
    log_structured_event,
    reset_gemini_guardrails,
    sanitize_error_message,
)
from services.resume_processing.upload_service import (
    compute_jd_signature,
    reset_jd_parse_cache,
)

DEFAULT_JOB_TIMEOUT_SECONDS = 180.0


def get_max_concurrency() -> int:
    """Return configurable worker concurrency cap (default 3 simultaneous tasks)."""
    raw = (os.getenv("RESUME_QUEUE_CONCURRENCY") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return 3


def get_max_queue_retries() -> int:
    """Return configurable maximum retry count for failed resume jobs (default 2)."""
    raw = (os.getenv("RESUME_QUEUE_MAX_RETRIES") or "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 0:
                return val
        except ValueError:
            pass
    return 2


def get_job_timeout_seconds() -> float:
    """Return per-resume job processing timeout in seconds (default 180s)."""
    raw = (os.getenv("RESUME_JOB_TIMEOUT_SECONDS") or "").strip()
    if raw:
        try:
            val = float(raw)
            if val >= 5.0:
                return val
        except ValueError:
            pass
    return DEFAULT_JOB_TIMEOUT_SECONDS


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class QueueError(Exception):
    """Domain error for queue lookups, duplicates, and state operations."""

    def __init__(self, message: str, status_code: int = 404) -> None:
        safe_msg = sanitize_error_message(message)
        super().__init__(safe_msg)
        self.message = safe_msg
        self.status_code = status_code


class NonRetryableResumeError(Exception):
    """Error indicating a permanent PDF/extraction defect that should not retry."""


class ExtractionStageError(Exception):
    """Error raised when resume extraction fails after exhausting retries."""

    def __init__(self, message: str, is_retryable: bool = True) -> None:
        super().__init__(sanitize_error_message(message))
        self.is_retryable = is_retryable


@dataclass
class BatchSessionRecord:
    """Ephemeral in-memory container for one uploaded resume batch."""

    batch_id: str
    approved_jd: JobDescription
    weights: ScoringWeights
    jobs: list[UploadedResumeJob]
    created_at: str
    jd_signature: str = ""
    submitted_hashes: set[str] = field(default_factory=set)
    worker_task: asyncio.Task[None] | None = None


@dataclass
class CandidateSessionRecord:
    """Ephemeral in-memory container holding per-candidate extraction and evaluation."""

    candidate_id: str
    job_id: str
    batch_id: str
    filename: str
    extracted_resume: ExtractedResume | None = None
    matching_analysis: MatchingAnalysis | None = None
    evaluation_report: CandidateEvaluationReport | None = None
    hr_decision: HRDecisionRecord | None = None


JobProcessor = Callable[
    [UploadedResumeJob, JobDescription, ScoringWeights],
    Awaitable[JobStatus | None],
]


class InMemoryResumeQueueService:
    """In-process asynchronous queue managing independent PDF resume tasks."""

    def __init__(self) -> None:
        self._batches: dict[str, BatchSessionRecord] = {}
        self._jobs: dict[str, UploadedResumeJob] = {}
        self._candidates: dict[str, CandidateSessionRecord] = {}
        self._loop_queues: dict[int, asyncio.Queue[str]] = {}
        self._loop_semaphores: dict[int, asyncio.Semaphore] = {}
        self._audit_trail: list[AuditTrailEntry] = []

    def reset(self) -> None:
        """Clear all temporary session state."""
        self._batches.clear()
        self._jobs.clear()
        self._candidates.clear()
        self._loop_queues.clear()
        self._loop_semaphores.clear()
        self._audit_trail.clear()
        reset_jd_parse_cache()
        reset_gemini_guardrails()
        from services.resume_processing.candidate_scoring_service import (
            reset_category_interpretation_cache,
            reset_taxonomy_suggestion_cache,
        )
        from services.resume_processing.jd_matching_service import reset_semantic_embedding_cache
        from services.resume_processing.resume_extraction_service import reset_resume_extraction_cache

        reset_resume_extraction_cache()
        reset_semantic_embedding_cache()
        reset_taxonomy_suggestion_cache()
        reset_category_interpretation_cache()

    def _get_loop_primitives(self) -> tuple[asyncio.Queue[str], asyncio.Semaphore]:
        """Bind queue and semaphore cleanly to the currently active event loop."""
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        if loop_id not in self._loop_queues:
            self._loop_queues[loop_id] = asyncio.Queue()
        if loop_id not in self._loop_semaphores:
            self._loop_semaphores[loop_id] = asyncio.Semaphore(get_max_concurrency())
        return self._loop_queues[loop_id], self._loop_semaphores[loop_id]

    def update_job_status(
        self, job_id: str, new_status: JobStatus, error_message: str | None = None
    ) -> None:
        """Update granular status and timestamp for a queued job."""
        job = self.get_job(job_id)
        job.status = new_status
        if error_message is not None:
            job.error_message = error_message
        job.updated_at = _utc_now_iso()

    def register_batch(
        self,
        batch_id: str,
        approved_jd: JobDescription,
        jobs: list[UploadedResumeJob],
        weights: ScoringWeights | None = None,
    ) -> BatchSessionRecord:
        """Register a batch and prevent duplicate job or in-flight batch submissions."""
        if batch_id in self._batches:
            raise QueueError(f"Duplicate batch submission '{batch_id}'.", status_code=409)

        jd_sig = compute_jd_signature(approved_jd)
        seen_batch_hashes: set[str] = set()
        for job in jobs:
            if job.job_id in self._jobs:
                raise QueueError(
                    f"Duplicate job submission '{job.job_id}'.", status_code=409
                )
            if job.sha256_hash in seen_batch_hashes:
                raise QueueError(
                    f"Duplicate resume content detected for '{job.filename}'.",
                    status_code=409,
                )
            seen_batch_hashes.add(job.sha256_hash)

        # Prevent duplicate identical batch submissions while a matching batch is still active.
        for existing in self._batches.values():
            if existing.jd_signature == jd_sig and existing.submitted_hashes == seen_batch_hashes:
                is_active = any(j.status not in TERMINAL_JOB_STATUSES for j in existing.jobs)
                if is_active:
                    raise QueueError(
                        f"Duplicate submission: batch '{existing.batch_id}' with identical resumes is already in progress for this Job Description.",
                        status_code=409,
                    )

        session = BatchSessionRecord(
            batch_id=batch_id,
            approved_jd=approved_jd,
            weights=weights or ScoringWeights(),
            jobs=list(jobs),
            created_at=_utc_now_iso(),
            jd_signature=jd_sig,
            submitted_hashes=seen_batch_hashes,
        )
        self._batches[batch_id] = session

        for job in jobs:
            self._jobs[job.job_id] = job
            self._candidates[job.candidate_id] = CandidateSessionRecord(
                candidate_id=job.candidate_id,
                job_id=job.job_id,
                batch_id=batch_id,
                filename=job.filename,
            )

        return session

    async def _run_jobs_subset(
        self,
        batch: BatchSessionRecord,
        target_jobs: list[UploadedResumeJob],
        processor: JobProcessor,
        max_retries: int | None = None,
    ) -> asyncio.Task[None]:
        """Enqueue target jobs independently and guarantee every job reaches a terminal status."""
        queue, semaphore = self._get_loop_primitives()
        retry_limit = get_max_queue_retries() if max_retries is None else max_retries
        job_timeout = get_job_timeout_seconds()

        batch_queue: asyncio.Queue[str] = asyncio.Queue()
        for job in target_jobs:
            await queue.put(job.job_id)
            await batch_queue.put(job.job_id)

        async def _consume_job(job_id: str) -> None:
            job = self._jobs[job_id]
            started_at = _utc_now_iso()
            async with semaphore:
                failed_stage = ""
                try:
                    for attempt in range(retry_limit + 1):
                        job.status = "processing"
                        job.retry_count = attempt
                        job.updated_at = _utc_now_iso()
                        try:
                            result_status = await asyncio.wait_for(
                                processor(job, batch.approved_jd, batch.weights),
                                timeout=job_timeout,
                            )
                            if result_status == "needs_review":
                                job.status = "needs_review"
                                if not job.error_message:
                                    job.error_message = (
                                        "Completed with partial/fallback diagnostics; HR review recommended."
                                    )
                            else:
                                job.status = "completed"
                                job.error_message = None
                            job.updated_at = _utc_now_iso()
                            log_structured_event(
                                "resume_job_finished",
                                batch_id=batch.batch_id,
                                job_id=job.job_id,
                                status=job.status,
                                retry_count=attempt,
                            )
                            emit_trace_stage(
                                stage="Module 5: Queue & Background Worker",
                                operation_name="_consume_job",
                                ai_api_used=False,
                                result_source="PYTHON_LOCAL",
                                context_ids={
                                    "batch_id": batch.batch_id,
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "filename": job.filename,
                                    "flow_id": job.job_id,
                                },
                                input_info={
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "filename": job.filename,
                                    "started_at": started_at,
                                    "completed_at": job.updated_at,
                                },
                                execution_info={
                                    "api_operation": "asyncio_semaphore_worker_task",
                                    "retry_attempts": attempt,
                                },
                                python_processing={
                                    "source_file": "backend/services/resume_processing/queue_service.py",
                                    "function_name": "_consume_job",
                                    "operations_performed": [
                                        "Acquire asyncio.Semaphore concurrency slot",
                                        "Invoke process_resume_pipeline inside asyncio.wait_for timeout guard",
                                        f"Record terminal job status '{job.status}'",
                                    ],
                                    "intermediate_results": {"started_at": started_at, "completed_at": job.updated_at, "retry_count": attempt},
                                    "final_processed_output": {"queue_status": job.status, "error_message": job.error_message},
                                },
                                final_result={
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "queue_status": job.status,
                                    "retry_count": attempt,
                                    "started_at": started_at,
                                    "completed_at": job.updated_at,
                                    "error_message": job.error_message,
                                    "next_stage": "Module 2/4: Candidate Ranking & HR Evaluation",
                                },
                            )
                            return
                        except NonRetryableResumeError as exc:
                            failed_stage = "extraction_non_retryable"
                            job.status = "extraction_failed"
                            job.error_message = sanitize_error_message(exc)
                            job.updated_at = _utc_now_iso()
                            log_structured_event(
                                "resume_job_non_retryable",
                                level=logging.WARNING,
                                batch_id=batch.batch_id,
                                job_id=job.job_id,
                                error=job.error_message,
                            )
                            emit_trace_stage(
                                stage="Module 5: Queue & Background Worker",
                                operation_name="_consume_job",
                                ai_api_used=False,
                                result_source="FALLBACK_PYTHON",
                                context_ids={
                                    "batch_id": batch.batch_id,
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "filename": job.filename,
                                    "flow_id": job.job_id,
                                },
                                execution_info={"api_operation": "asyncio_worker_failure", "retry_attempts": attempt, "error": job.error_message},
                                final_result={
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "queue_status": job.status,
                                    "retry_count": attempt,
                                    "started_at": started_at,
                                    "completed_at": job.updated_at,
                                    "failed_stage": failed_stage,
                                    "error_message": job.error_message,
                                    "next_stage": "Manual HR Retry / Review",
                                },
                            )
                            return
                        except JDGeneratorError as exc:
                            failed_stage = "gemini_api_or_parsing"
                            job.error_message = sanitize_error_message(exc.message)
                            job.updated_at = _utc_now_iso()
                            if exc.is_retryable and attempt < retry_limit:
                                await asyncio.sleep(min(1.0 * (attempt + 1), 2.0))
                                continue
                            job.status = "failed"
                            emit_trace_stage(
                                stage="Module 5: Queue & Background Worker",
                                operation_name="_consume_job",
                                ai_api_used=False,
                                result_source="FALLBACK_PYTHON",
                                context_ids={
                                    "batch_id": batch.batch_id,
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "filename": job.filename,
                                    "flow_id": job.job_id,
                                },
                                execution_info={"api_operation": "asyncio_worker_failure", "retry_attempts": attempt, "error": job.error_message},
                                final_result={
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "queue_status": job.status,
                                    "retry_count": attempt,
                                    "started_at": started_at,
                                    "completed_at": job.updated_at,
                                    "failed_stage": failed_stage,
                                    "error_message": job.error_message,
                                    "next_stage": "Retry Eligible",
                                },
                            )
                            return
                        except ExtractionStageError as exc:
                            failed_stage = "resume_extraction"
                            job.error_message = sanitize_error_message(exc) or "Resume extraction failed."
                            job.updated_at = _utc_now_iso()
                            if exc.is_retryable and attempt < retry_limit:
                                await asyncio.sleep(min(1.0 * (attempt + 1), 2.0))
                                continue
                            job.status = "extraction_failed"
                            emit_trace_stage(
                                stage="Module 5: Queue & Background Worker",
                                operation_name="_consume_job",
                                ai_api_used=False,
                                result_source="FALLBACK_PYTHON",
                                context_ids={
                                    "batch_id": batch.batch_id,
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "filename": job.filename,
                                    "flow_id": job.job_id,
                                },
                                execution_info={"api_operation": "asyncio_worker_failure", "retry_attempts": attempt, "error": job.error_message},
                                final_result={
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "queue_status": job.status,
                                    "retry_count": attempt,
                                    "started_at": started_at,
                                    "completed_at": job.updated_at,
                                    "failed_stage": failed_stage,
                                    "error_message": job.error_message,
                                    "next_stage": "Retry Eligible",
                                },
                            )
                            return
                        except asyncio.TimeoutError:
                            failed_stage = "worker_timeout"
                            job.error_message = "Resume processing timed out."
                            job.updated_at = _utc_now_iso()
                            if attempt < retry_limit:
                                await asyncio.sleep(min(1.0 * (attempt + 1), 2.0))
                                continue
                            job.status = "failed"
                            emit_trace_stage(
                                stage="Module 5: Queue & Background Worker",
                                operation_name="_consume_job",
                                ai_api_used=False,
                                result_source="FALLBACK_PYTHON",
                                context_ids={
                                    "batch_id": batch.batch_id,
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "filename": job.filename,
                                    "flow_id": job.job_id,
                                },
                                execution_info={"api_operation": "asyncio_worker_timeout", "retry_attempts": attempt, "error": job.error_message},
                                final_result={
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "queue_status": job.status,
                                    "retry_count": attempt,
                                    "started_at": started_at,
                                    "completed_at": job.updated_at,
                                    "failed_stage": failed_stage,
                                    "error_message": job.error_message,
                                    "next_stage": "Retry Eligible",
                                },
                            )
                            return
                        except asyncio.CancelledError:
                            job.status = "failed"
                            job.error_message = "Resume processing task was cancelled."
                            job.updated_at = _utc_now_iso()
                            return
                        except Exception as exc:  # noqa: BLE001
                            failed_stage = "unexpected_worker_error"
                            job.error_message = sanitize_error_message(exc) or "Resume processing failed."
                            job.updated_at = _utc_now_iso()
                            if attempt < retry_limit:
                                await asyncio.sleep(min(1.0 * (attempt + 1), 2.0))
                                continue
                            job.status = "failed"
                            log_structured_event(
                                "resume_job_failed",
                                level=logging.WARNING,
                                batch_id=batch.batch_id,
                                job_id=job.job_id,
                                retry_count=attempt,
                                error=job.error_message,
                            )
                            emit_trace_stage(
                                stage="Module 5: Queue & Background Worker",
                                operation_name="_consume_job",
                                ai_api_used=False,
                                result_source="FALLBACK_PYTHON",
                                context_ids={
                                    "batch_id": batch.batch_id,
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "filename": job.filename,
                                    "flow_id": job.job_id,
                                },
                                execution_info={"api_operation": "asyncio_worker_failure", "retry_attempts": attempt, "error": job.error_message},
                                final_result={
                                    "job_id": job.job_id,
                                    "candidate_id": job.candidate_id,
                                    "queue_status": job.status,
                                    "retry_count": attempt,
                                    "started_at": started_at,
                                    "completed_at": job.updated_at,
                                    "failed_stage": failed_stage,
                                    "error_message": job.error_message,
                                    "next_stage": "Retry Eligible",
                                },
                            )
                            return
                finally:
                    # Safety guard ensuring no job ever stays stuck in an active state.
                    if job.status not in TERMINAL_JOB_STATUSES:
                        job.status = "failed"
                        job.error_message = job.error_message or "Resume processing did not reach a valid terminal state."
                        job.updated_at = _utc_now_iso()
                    if not queue.empty():
                        try:
                            queue.get_nowait()
                            queue.task_done()
                        except asyncio.QueueEmpty:
                            pass

        async def _run_batch() -> None:
            tasks: list[asyncio.Task[None]] = []
            while not batch_queue.empty():
                job_id = await batch_queue.get()
                tasks.append(asyncio.create_task(_consume_job(job_id)))
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        runner = asyncio.create_task(_run_batch())
        batch.worker_task = runner
        return runner

    async def enqueue_and_process_batch(
        self,
        batch_id: str,
        processor: JobProcessor,
        max_retries: int | None = None,
    ) -> asyncio.Task[None]:
        """Enqueue every PDF independently and run controlled-concurrency worker tasks."""
        batch = self.get_batch(batch_id)
        return await self._run_jobs_subset(
            batch=batch,
            target_jobs=batch.jobs,
            processor=processor,
            max_retries=max_retries,
        )

    async def retry_batch_jobs(
        self,
        batch_id: str,
        processor: JobProcessor,
        job_ids: list[str] | None = None,
        max_retries: int | None = None,
    ) -> tuple[list[UploadedResumeJob], list[str]]:
        """Retry failed, extraction_failed, or needs_review jobs in an existing batch."""
        batch = self.get_batch(batch_id)
        retryable_statuses = {"failed", "extraction_failed", "needs_review"}
        requested_set = set(job_ids) if job_ids else None

        to_retry: list[UploadedResumeJob] = []
        skipped_reasons: list[str] = []
        for job in batch.jobs:
            if requested_set is not None and job.job_id not in requested_set:
                continue
            if job.status not in retryable_statuses:
                continue
            if not Path(job.temp_file_path).exists():
                skipped_reasons.append(
                    f"'{job.filename}' cannot be retried because temporary file is no longer available."
                )
                continue
            job.status = "pending"
            job.error_message = None
            job.retry_count = 0
            job.updated_at = _utc_now_iso()
            to_retry.append(job)

        if not to_retry:
            detail = (
                "; ".join(skipped_reasons)
                if skipped_reasons
                else "No retryable failed or needs-review jobs found in this batch."
            )
            raise QueueError(detail, status_code=409)

        await self._run_jobs_subset(
            batch=batch,
            target_jobs=to_retry,
            processor=processor,
            max_retries=max_retries,
        )
        return to_retry, skipped_reasons

    async def wait_for_batch(self, batch_id: str, timeout: float | None = 120.0) -> None:
        """Await completion of an in-flight batch worker task."""
        batch = self.get_batch(batch_id)
        if batch.worker_task is not None:
            await asyncio.wait_for(batch.worker_task, timeout=timeout)

    def list_batches(self) -> list[BatchStatusResponse]:
        """Return status summaries for all batches stored in the current session."""
        return [self.get_batch_status(bid) for bid in self._batches]

    def get_batch(self, batch_id: str) -> BatchSessionRecord:
        if batch_id not in self._batches:
            raise QueueError(f"Batch '{batch_id}' not found in current session.", status_code=404)
        return self._batches[batch_id]

    def get_job(self, job_id: str) -> UploadedResumeJob:
        if job_id not in self._jobs:
            raise QueueError(f"Job '{job_id}' not found.", status_code=404)
        return self._jobs[job_id]

    def get_candidate(self, candidate_id: str) -> CandidateSessionRecord:
        if candidate_id not in self._candidates:
            raise QueueError(
                f"Candidate '{candidate_id}' not found in current session.",
                status_code=404,
            )
        return self._candidates[candidate_id]

    def save_candidate_results(
        self,
        candidate_id: str,
        extracted_resume: ExtractedResume,
        matching_analysis: MatchingAnalysis,
        evaluation_report: CandidateEvaluationReport,
    ) -> None:
        record = self.get_candidate(candidate_id)
        record.extracted_resume = extracted_resume
        record.matching_analysis = matching_analysis
        record.evaluation_report = evaluation_report
        self.record_audit_event(
            event_type="matching_evaluated",
            batch_id=record.batch_id,
            candidate_id=candidate_id,
            actor="python_scoring_engine",
            summary=f"Evaluated {record.filename}: score={evaluation_report.overall_matching_score}/100 ({evaluation_report.ai_recommendation})",
            details={
                "score": evaluation_report.overall_matching_score,
                "ai_recommendation": evaluation_report.ai_recommendation,
                "narrative_mode": evaluation_report.narrative_mode,
                "requires_manual_hr_review": evaluation_report.confidence_indicators.requires_manual_hr_review,
            },
        )

    def save_hr_decision(self, decision: HRDecisionRecord) -> HRDecisionRecord:
        record = self.get_candidate(decision.candidate_id)
        record.hr_decision = decision
        self.record_audit_event(
            event_type="hr_decision",
            batch_id=record.batch_id,
            candidate_id=decision.candidate_id,
            actor=decision.worker_identifier or "hr_worker",
            summary=f"HR decision '{decision.hr_decision}' recorded (override={decision.is_manual_override})",
            details={
                "hr_decision": decision.hr_decision,
                "is_manual_override": decision.is_manual_override,
                "ai_recommendation": decision.ai_recommendation,
                "ai_matching_score": decision.ai_matching_score,
            },
        )
        return decision

    def record_audit_event(
        self,
        *,
        event_type: str,
        batch_id: str = "",
        candidate_id: str = "",
        actor: str = "system",
        summary: str,
        details: dict | None = None,
    ) -> AuditTrailEntry:
        entry = AuditTrailEntry(
            timestamp=_utc_now_iso(),
            event_type=event_type,  # type: ignore[arg-type]
            batch_id=batch_id,
            candidate_id=candidate_id,
            actor=actor,
            summary=sanitize_error_message(summary),
            details=details or {},
        )
        self._audit_trail.append(entry)
        return entry

    def get_audit_trail(
        self, batch_id: str | None = None, candidate_id: str | None = None
    ) -> list[AuditTrailEntry]:
        items = list(self._audit_trail)
        if batch_id:
            items = [e for e in items if e.batch_id == batch_id]
        if candidate_id:
            items = [e for e in items if e.candidate_id == candidate_id]
        return items

    def get_batch_status(self, batch_id: str) -> BatchStatusResponse:
        batch = self.get_batch(batch_id)
        counts = {
            "pending": 0,
            "processing": 0,
            "text_extracted": 0,
            "extraction_failed": 0,
            "matching": 0,
            "needs_review": 0,
            "completed": 0,
            "failed": 0,
        }
        job_items: list[BatchJobStatusItem] = []

        for job in batch.jobs:
            counts[job.status] = counts.get(job.status, 0) + 1
            job_items.append(
                BatchJobStatusItem(
                    job_id=job.job_id,
                    candidate_id=job.candidate_id,
                    filename=job.filename,
                    status=job.status,
                    retry_count=job.retry_count,
                    error_message=job.error_message,
                    updated_at=job.updated_at,
                )
            )

        is_complete = all(job.status in TERMINAL_JOB_STATUSES for job in batch.jobs)
        return BatchStatusResponse(
            batch_id=batch.batch_id,
            jd_title=batch.approved_jd.job_title,
            total_uploaded=len(batch.jobs),
            pending=counts["pending"],
            processing=counts["processing"],
            text_extracted=counts["text_extracted"],
            extraction_failed=counts["extraction_failed"],
            matching=counts["matching"],
            needs_review=counts["needs_review"],
            completed=counts["completed"],
            failed=counts["failed"],
            is_complete=is_complete,
            jobs=job_items,
        )


resume_queue_service = InMemoryResumeQueueService()
