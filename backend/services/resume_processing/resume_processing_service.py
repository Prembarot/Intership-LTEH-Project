"""Orchestration service for processing a single queued PDF resume end-to-end."""

import asyncio

from schemas.jd_schema import JobDescription
from schemas.matching_schema import ScoringWeights
from schemas.upload_schema import JobStatus, UploadedResumeJob
from services.jd_generation.jd_generator import JDGeneratorError, emit_trace_stage, trace_scope_context
from services.resume_processing.evaluation_report_service import generate_evaluation_report
from services.resume_processing.jd_matching_service import match_resume_to_jd
from services.resume_processing.queue_service import (
    ExtractionStageError,
    NonRetryableResumeError,
    resume_queue_service,
)
from services.resume_processing.resume_extraction_service import extract_resume_information


def process_resume_sync(
    job: UploadedResumeJob,
    approved_jd: JobDescription,
    weights: ScoringWeights,
) -> JobStatus:
    """Run extraction, hybrid JD matching, Python scoring, and report generation."""
    with trace_scope_context(
        batch_id=job.batch_id,
        job_id=job.job_id,
        candidate_id=job.candidate_id,
        filename=job.filename,
        flow_id=job.job_id,
    ):
        try:
            _, extracted_resume = extract_resume_information(job.temp_file_path)
        except NonRetryableResumeError:
            raise
        except JDGeneratorError as exc:
            raise ExtractionStageError(exc.message, is_retryable=exc.is_retryable) from exc
        except Exception as exc:
            raise ExtractionStageError(str(exc), is_retryable=True) from exc

        resume_queue_service.update_job_status(job.job_id, "text_extracted")
        resume_queue_service.update_job_status(job.job_id, "matching")

        matching_analysis = match_resume_to_jd(
            approved_jd=approved_jd,
            extracted_resume=extracted_resume,
            weights=weights,
        )
        # Token-efficient architecture: generate deterministic Python report by default;
        # Gemini narrative is generated strictly on-demand when requested by HR.
        report = generate_evaluation_report(
            candidate_id=job.candidate_id,
            job_id=job.job_id,
            filename=job.filename,
            approved_jd=approved_jd,
            extracted_resume=extracted_resume,
            matching_analysis=matching_analysis,
            batch_id=job.batch_id,
            include_ai_narrative=False,
        )
        resume_queue_service.save_candidate_results(
            candidate_id=job.candidate_id,
            extracted_resume=extracted_resume,
            matching_analysis=matching_analysis,
            evaluation_report=report,
        )

        if extracted_resume.extraction_quality.is_empty_extraction:
            resume_queue_service.update_job_status(
                job.job_id,
                "needs_review",
                error_message="No structured candidate details could be extracted; manual review required.",
            )
            return "needs_review"

        if report.narrative_fallback_used:
            resume_queue_service.update_job_status(
                job.job_id,
                "needs_review",
                error_message="Gemini narrative explanation unavailable; deterministic matching scores preserved.",
            )
            return "needs_review"

        return "completed"


async def process_resume_pipeline(
    job: UploadedResumeJob,
    approved_jd: JobDescription,
    weights: ScoringWeights,
) -> JobStatus:
    """Execute blocking PDF I/O and Gemini calls in a worker thread without blocking FastAPI."""
    return await asyncio.to_thread(process_resume_sync, job, approved_jd, weights)
