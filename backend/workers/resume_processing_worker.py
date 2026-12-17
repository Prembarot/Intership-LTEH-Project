"""Background worker task handler for Module 2 queued PDF resume jobs."""

from schemas.jd_schema import JobDescription
from schemas.matching_schema import ScoringWeights
from schemas.upload_schema import JobStatus, UploadedResumeJob
from services.resume_processing.resume_processing_service import process_resume_pipeline


async def process_single_resume_job(
    job: UploadedResumeJob,
    approved_jd: JobDescription,
    weights: ScoringWeights,
) -> JobStatus:
    """Worker entrypoint invoked per PDF by the isolated queue service."""
    return await process_resume_pipeline(job=job, approved_jd=approved_jd, weights=weights)
