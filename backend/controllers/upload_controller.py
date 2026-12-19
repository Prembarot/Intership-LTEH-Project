"""Controller for batch PDF resume upload and queue status monitoring."""

import asyncio
import json

from fastapi import APIRouter, Body, File, Form, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from schemas.jd_schema import ErrorResponse
from schemas.matching_schema import ScoringWeights
from schemas.upload_schema import (
    BatchJobSummary,
    BatchStatusResponse,
    BatchUploadResponse,
    JDParseResponse,
    JDSourceType,
    JDValidateRequest,
)
from services.jd_generation.jd_generator import sanitize_error_message
from services.resume_processing.candidate_scoring_service import (
    validate_scoring_categories_for_jd,
)
from services.resume_processing.queue_service import QueueError, resume_queue_service
from services.resume_processing.upload_service import (
    UploadValidationError,
    parse_approved_jd_input,
    parse_jd_document_file,
    parse_jd_json_file,
    parse_jd_pdf_file,
    revalidate_reviewed_jd,
    validate_and_stage_batch,
)
from workers.resume_processing_worker import process_single_resume_job

router = APIRouter(prefix="/api/v1/resumes", tags=["Module 2 - Resume Upload & Queue"])


class RetryBatchRequest(BaseModel):
    """Optional filter of job IDs to retry within an existing batch."""

    job_ids: list[str] = Field(default_factory=list)


class RetryBatchResponse(BaseModel):
    """Response confirming which failed or needs-review jobs were re-queued."""

    success: bool = True
    message: str
    batch_id: str
    requeued_job_ids: list[str]
    skipped_reasons: list[str] = Field(default_factory=list)


@router.post(
    "/upload",
    response_model=BatchUploadResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        409: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
async def upload_resumes_batch(
    approved_jd_json: str = Form(
        ...,
        description="JSON string of the approved Job Description generated in Module 1.",
    ),
    scoring_weights_json: str | None = Form(
        default=None,
        description="Required worker-configured JSON of >=5 scoring categories summing to 100%.",
    ),
    files: list[UploadFile] = File(
        ...,
        description="Up to 20 candidate resume documents (.pdf, .docx, .doc).",
    ),
) -> BatchUploadResponse | JSONResponse:
    """Validate up to 20 resume files (.pdf, .docx, .doc), stage temp files, and enqueue jobs."""
    try:
        approved_jd = parse_approved_jd_input(approved_jd_json)

        if not scoring_weights_json or not scoring_weights_json.strip():
            raise UploadValidationError(
                "Scoring weights configuration is required. Configure at least 5 categories totaling 100% before uploading.",
                status_code=422,
            )

        try:
            raw_weights = json.loads(scoring_weights_json)
            weights = ScoringWeights.model_validate(raw_weights)
            if weights.categories:
                validate_scoring_categories_for_jd(weights, approved_jd)
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise UploadValidationError(
                f"Invalid scoring weights configuration: {sanitize_error_message(exc)}",
                status_code=422,
            ) from exc

        batch_id, staged_jobs, rejected_files = await validate_and_stage_batch(
            files=files,
            approved_jd=approved_jd,
        )
        resume_queue_service.register_batch(
            batch_id=batch_id,
            approved_jd=approved_jd,
            jobs=staged_jobs,
            weights=weights,
        )
        await resume_queue_service.enqueue_and_process_batch(
            batch_id=batch_id,
            processor=process_single_resume_job,
        )
    except UploadValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Resume batch upload rejected.",
                error=sanitize_error_message(exc.message),
            ).model_dump(),
        )
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to enqueue resume batch.",
                error=sanitize_error_message(exc.message),
            ).model_dump(),
        )

    msg = f"Uploaded {len(staged_jobs)} resume(s) and queued each PDF independently."
    if rejected_files:
        msg = (
            f"Uploaded {len(staged_jobs)} valid resume(s); "
            f"{len(rejected_files)} invalid/duplicate file(s) were skipped."
        )

    return BatchUploadResponse(
        message=msg,
        batch_id=batch_id,
        jd_title=approved_jd.job_title,
        total_uploaded=len(staged_jobs),
        rejected_count=len(rejected_files),
        rejected_files=rejected_files,
        jobs=[
            BatchJobSummary(
                job_id=job.job_id,
                candidate_id=job.candidate_id,
                filename=job.filename,
                file_size_bytes=job.file_size_bytes,
                status=job.status,
            )
            for job in staged_jobs
        ],
    )


@router.post(
    "/batches/{batch_id}/retry",
    response_model=RetryBatchResponse,
    status_code=status.HTTP_202_ACCEPTED,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
async def retry_failed_jobs(
    batch_id: str,
    payload: RetryBatchRequest | None = Body(default=None),
) -> RetryBatchResponse | JSONResponse:
    """Retry failed, extraction_failed, or needs_review resume jobs in a batch."""
    try:
        requeued, skipped = await resume_queue_service.retry_batch_jobs(
            batch_id=batch_id,
            processor=process_single_resume_job,
            job_ids=payload.job_ids if payload and payload.job_ids else None,
        )
        return RetryBatchResponse(
            message=f"Re-queued {len(requeued)} resume job(s) for processing.",
            batch_id=batch_id,
            requeued_job_ids=[job.job_id for job in requeued],
            skipped_reasons=skipped,
        )
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to retry batch jobs.",
                error=sanitize_error_message(exc.message),
            ).model_dump(),
        )


@router.get(
    "/batches",
    response_model=list[BatchStatusResponse],
)
def list_session_batches() -> list[BatchStatusResponse]:
    """Return status summaries for all batches processed in the current session."""
    return resume_queue_service.list_batches()


@router.get(
    "/batches/{batch_id}/status",
    response_model=BatchStatusResponse,
    responses={404: {"model": ErrorResponse}},
)
def get_batch_status(batch_id: str) -> BatchStatusResponse | JSONResponse:
    """Return pending, processing, completed, and failed counts for a batch."""
    try:
        return resume_queue_service.get_batch_status(batch_id)
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Batch status unavailable.",
                error=exc.message,
            ).model_dump(),
        )


@router.post(
    "/jd/parse-document",
    response_model=JDParseResponse,
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def parse_jd_document_endpoint(
    file: UploadFile = File(..., description="Job Description document (.pdf, .docx, or .doc)."),
) -> JDParseResponse | JSONResponse:
    """Extract, normalize, and validate an external Job Description document (PDF, DOCX, or DOC)."""
    try:
        content = await file.read()
        return await asyncio.to_thread(parse_jd_document_file, content, file.filename or "")
    except UploadValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Invalid or unreadable JD document.",
                error=sanitize_error_message(exc.message),
            ).model_dump(),
        )


@router.post(
    "/jd/parse-pdf",
    response_model=JDParseResponse,
    responses={
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
async def parse_jd_pdf_endpoint(
    file: UploadFile = File(..., description="Text-based Job Description PDF file."),
) -> JDParseResponse | JSONResponse:
    """Option 4: Extract, normalize, and validate an external Job Description PDF."""
    try:
        content = await file.read()
        return await asyncio.to_thread(parse_jd_pdf_file, content, file.filename or "")
    except UploadValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Invalid or unreadable JD PDF.",
                error=sanitize_error_message(exc.message),
            ).model_dump(),
        )


@router.post(
    "/jd/parse-json",
    response_model=JDParseResponse,
    responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
)
async def parse_jd_json_endpoint(
    file: UploadFile = File(..., description="Exported or external Job Description JSON file."),
    source_type: JDSourceType = Form(
        default="manual_json",
        description="Origin option ('exported_json' or 'manual_json').",
    ),
) -> JDParseResponse | JSONResponse:
    """Option 2 & 5: Parse, normalize, and validate an uploaded JD JSON file."""
    try:
        content = await file.read()
        return parse_jd_json_file(
            file_bytes=content,
            filename=file.filename or "",
            source_type=source_type,
        )
    except UploadValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Invalid Job Description JSON file.",
                error=sanitize_error_message(exc.message),
            ).model_dump(),
        )


@router.post(
    "/jd/validate",
    response_model=JDParseResponse,
    responses={422: {"model": ErrorResponse}},
)
def validate_external_jd_endpoint(
    payload: JDValidateRequest,
) -> JDParseResponse | JSONResponse:
    """Re-validate reviewed/edited external JD and optionally confirm for resume processing."""
    try:
        return revalidate_reviewed_jd(
            jd_payload=payload.jd_payload,
            formatted_jd=payload.formatted_jd,
            source_type=payload.source_type,
            confirm=payload.confirm,
        )
    except UploadValidationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Job Description validation failed.",
                error=sanitize_error_message(exc.message),
            ).model_dump(),
        )
