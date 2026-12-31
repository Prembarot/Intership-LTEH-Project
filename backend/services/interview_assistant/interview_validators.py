"""Validation guards for optional AI Interview Question Generation."""

from schemas.jd_schema import JobDescription
from schemas.resume_schema import ExtractedResume
from services.resume_processing.queue_service import CandidateSessionRecord, QueueError


def verify_shortlisted_candidate_context(
    candidate_record: CandidateSessionRecord,
    approved_jd: JobDescription | None,
    *,
    batch_id: str | None = None,
) -> tuple[JobDescription, ExtractedResume, list[str]]:
    """Validate candidate batch link, Shortlist status, JD availability, and resume completeness."""
    if batch_id and candidate_record.batch_id != batch_id:
        raise QueueError(
            f"Candidate '{candidate_record.candidate_id}' does not belong to batch '{batch_id}'.",
            status_code=409,
        )

    decision = candidate_record.hr_decision
    if decision is None or decision.hr_decision != "Shortlist":
        current = decision.hr_decision if decision is not None else "Pending Review"
        raise QueueError(
            f"Interview questions can only be generated for shortlisted candidates "
            f"(candidate '{candidate_record.candidate_id}' current HR decision: '{current}').",
            status_code=409,
        )

    if approved_jd is None:
        raise QueueError(
            "Approved Job Description information is unavailable for this candidate.",
            status_code=422,
        )

    resume = candidate_record.extracted_resume
    if resume is None:
        raise QueueError(
            "Extracted resume information is unavailable for this candidate. "
            "Ensure resume extraction completed before generating interview questions.",
            status_code=422,
        )

    has_actionable_content = any(
        [
            bool(resume.technical_skills),
            bool(resume.work_experience),
            bool(resume.projects),
            bool(resume.education),
            bool(resume.certifications),
            bool(resume.internships),
            bool(resume.achievements),
        ]
    )
    if not has_actionable_content:
        raise QueueError(
            "Candidate resume has no structured skills, experience, projects, or education extracted; "
            "cannot generate grounded interview questions.",
            status_code=422,
        )

    warnings: list[str] = []
    if resume.extraction_quality.extraction_status != "good" or resume.extraction_quality.is_empty_extraction:
        warnings.append(
            f"Resume extraction quality is '{resume.extraction_quality.extraction_status}'; "
            "questions are grounded only in the partial information extracted."
        )
    if not resume.projects:
        warnings.append(
            "Candidate resume contains no listed projects; project-specific questions were omitted "
            "to avoid fabricating project details."
        )
    return approved_jd, resume, warnings


def validate_regeneration_request(*, regenerate: bool, confirm_regenerate: bool) -> None:
    """Require explicit confirmation before making a new Gemini API call on cached questions."""
    if regenerate and not confirm_regenerate:
        raise QueueError(
            "Regenerating interview questions triggers a new Gemini API call. "
            "Set confirm_regenerate=true to proceed.",
            status_code=422,
        )
