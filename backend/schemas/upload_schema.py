"""Pydantic schemas for Module 2 resume batch upload and granular queue tracking."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from schemas.jd_schema import JobDescription

MAX_BATCH_FILES = 20
DEFAULT_MAX_FILE_SIZE_MB = 10
TEMPORARY_STORAGE_NOTICE = (
    "Temporary session storage is active (in-memory state and temporary local PDF files). "
    "Data will not persist after the server restarts."
)

JobStatus = Literal[
    "pending",
    "processing",
    "text_extracted",
    "extraction_failed",
    "matching",
    "needs_review",
    "completed",
    "failed",
]

TERMINAL_JOB_STATUSES = frozenset(
    {"completed", "failed", "extraction_failed", "needs_review"}
)


class UploadedResumeJob(BaseModel):
    """Represents a single queued resume task stored in temporary session memory."""

    job_id: str
    candidate_id: str
    batch_id: str
    filename: str
    file_size_bytes: int
    sha256_hash: str
    temp_file_path: str
    status: JobStatus = "pending"
    retry_count: int = 0
    error_message: str | None = None
    created_at: str
    updated_at: str


class BatchJobSummary(BaseModel):
    """Lightweight job summary returned immediately on batch upload."""

    job_id: str
    candidate_id: str
    filename: str
    file_size_bytes: int
    status: JobStatus


class BatchJobStatusItem(BaseModel):
    """Per-file status item returned in batch status polling."""

    job_id: str
    candidate_id: str
    filename: str
    status: JobStatus
    retry_count: int
    error_message: str | None = None
    updated_at: str


class RejectedFileInfo(BaseModel):
    """Individual validation failure details for a rejected file in a mixed batch."""

    filename: str
    reason: str
    error_code: str


class BatchUploadResponse(BaseModel):
    """API response returned by POST /api/v1/resumes/upload."""

    success: Literal[True] = True
    message: str
    temporary_notice: str = TEMPORARY_STORAGE_NOTICE
    batch_id: str
    jd_title: str
    total_uploaded: int
    rejected_count: int = 0
    rejected_files: list[RejectedFileInfo] = Field(default_factory=list)
    max_batch_limit: int = MAX_BATCH_FILES
    jobs: list[BatchJobSummary]


class BatchStatusResponse(BaseModel):
    """API response returned by GET /api/v1/resumes/batches/{batch_id}/status."""

    success: Literal[True] = True
    temporary_notice: str = TEMPORARY_STORAGE_NOTICE
    batch_id: str
    jd_title: str
    total_uploaded: int
    pending: int
    processing: int
    text_extracted: int = 0
    extraction_failed: int = 0
    matching: int = 0
    needs_review: int = 0
    completed: int
    failed: int
    is_complete: bool
    jobs: list[BatchJobStatusItem] = Field(default_factory=list)


JDSourceType = Literal[
    "step2_approved",
    "exported_json",
    "sample_jd",
    "manual_pdf",
    "manual_docx",
    "manual_doc",
    "manual_json",
]
JDApprovalStatus = Literal["approved", "external_unapproved", "confirmed_for_screening"]


class JDParseResponse(BaseModel):
    """Unified API response returned after parsing, normalizing, and validating any JD input."""

    success: Literal[True] = True
    message: str
    source_type: JDSourceType
    jd_status: JDApprovalStatus
    requires_confirmation: bool = True
    cached: bool = False
    used_gemini: bool = False
    jd: JobDescription
    additional_notes: list[str] = Field(default_factory=list)
    normalization_warnings: list[str] = Field(default_factory=list)


class JDValidateRequest(BaseModel):
    """Request body for normalizing, syncing, and validating reviewed or edited external JDs."""

    jd_payload: dict[str, Any]
    formatted_jd: str | None = None
    source_type: JDSourceType = "manual_json"
    confirm: bool = False
