"""Controller for ranked candidate listings, extracted profiles, and reports."""

from typing import Literal

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from schemas.jd_schema import ErrorResponse
from schemas.report_schema import (
    AuditTrailEntry,
    BatchCandidatesResponse,
    CandidateDetailResponse,
    CandidateReportResponse,
    HRDecisionType,
)
from services.jd_generation.jd_generator import get_gemini_usage_metrics
from services.resume_processing.candidate_scoring_service import rank_batch_candidates
from services.resume_processing.evaluation_report_service import generate_evaluation_report
from services.resume_processing.queue_service import QueueError, resume_queue_service

router = APIRouter(prefix="/api/v1/resumes", tags=["Module 2 - Candidates & Reports"])


@router.get(
    "/batches/{batch_id}/candidates",
    response_model=BatchCandidatesResponse,
    responses={404: {"model": ErrorResponse}},
)
def list_batch_candidates(
    batch_id: str,
    sort_by: Literal["score", "name"] = Query(
        default="score",
        description="Sort ranked candidates by 'score' (descending) or 'name' (alphabetical).",
    ),
    min_score: float | None = Query(
        default=None,
        ge=0.0,
        le=100.0,
        description="Optional minimum match score filter.",
    ),
    decision_filter: HRDecisionType | Literal["All", "Undecided"] = Query(
        default="All",
        description="Optional filter by HR decision status.",
    ),
) -> BatchCandidatesResponse | JSONResponse:
    """Return ranked processed candidates alongside separate failed/in-progress entries."""
    try:
        batch = resume_queue_service.get_batch(batch_id)
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to fetch batch candidates.",
                error=exc.message,
            ).model_dump(),
        )

    candidate_records = {
        job.candidate_id: resume_queue_service.get_candidate(job.candidate_id)
        for job in batch.jobs
    }
    ranked, failed, pending = rank_batch_candidates(batch, candidate_records)

    if min_score is not None:
        ranked = [c for c in ranked if (c.match_score or 0.0) >= min_score]

    if decision_filter == "Undecided":
        ranked = [c for c in ranked if c.hr_decision is None]
    elif decision_filter != "All":
        ranked = [
            c
            for c in ranked
            if c.hr_decision is not None and c.hr_decision.hr_decision == decision_filter
        ]

    if sort_by == "name":
        ranked = sorted(
            ranked,
            key=lambda c: ((c.candidate_name or c.filename).lower(), c.rank or 9999),
        )

    return BatchCandidatesResponse(
        batch_id=batch.batch_id,
        jd_title=batch.approved_jd.job_title,
        total_candidates=len(batch.jobs),
        ranked_candidates=ranked,
        failed_candidates=failed,
        pending_or_processing=pending,
    )


@router.get(
    "/candidates/{candidate_id}",
    response_model=CandidateDetailResponse,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
def get_candidate_details(
    candidate_id: str,
    batch_id: str | None = Query(
        default=None,
        description="Optional batch ID to verify correct JD-candidate association.",
    ),
) -> CandidateDetailResponse | JSONResponse:
    """Return extracted resume JSON and hybrid matching analysis for a candidate."""
    try:
        record = resume_queue_service.get_candidate(candidate_id)
        if batch_id and record.batch_id != batch_id:
            return JSONResponse(
                status_code=409,
                content=ErrorResponse(
                    message="JD-candidate association mismatch.",
                    error=f"Candidate '{candidate_id}' does not belong to batch '{batch_id}'.",
                ).model_dump(),
            )
        job = resume_queue_service.get_job(record.job_id)
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Candidate not found.",
                error=exc.message,
            ).model_dump(),
        )

    return CandidateDetailResponse(
        candidate_id=record.candidate_id,
        job_id=record.job_id,
        batch_id=record.batch_id,
        filename=record.filename,
        processing_status=job.status,
        error_message=job.error_message,
        extracted_resume=record.extracted_resume,
        matching_analysis=record.matching_analysis,
        hr_decision=record.hr_decision,
    )


@router.get(
    "/candidates/{candidate_id}/report",
    response_model=CandidateReportResponse,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
def get_candidate_report(
    candidate_id: str,
    batch_id: str | None = Query(
        default=None,
        description="Optional batch ID to verify correct JD-candidate association.",
    ),
    ai_explanation: bool = Query(
        default=False,
        description="On-demand flag: when true, generates and caches a Gemini narrative without changing scores.",
    ),
) -> CandidateReportResponse | JSONResponse:
    """Return the candidate evaluation report (deterministic Python by default; AI narrative on-demand)."""
    try:
        record = resume_queue_service.get_candidate(candidate_id)
        if batch_id and record.batch_id != batch_id:
            return JSONResponse(
                status_code=409,
                content=ErrorResponse(
                    message="JD-candidate association mismatch.",
                    error=f"Candidate '{candidate_id}' does not belong to batch '{batch_id}'.",
                ).model_dump(),
            )
        job = resume_queue_service.get_job(record.job_id)
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Candidate not found.",
                error=exc.message,
            ).model_dump(),
        )

    if job.status not in ("completed", "needs_review") or record.evaluation_report is None:
        return JSONResponse(
            status_code=409,
            content=ErrorResponse(
                message="Candidate evaluation report is not available yet.",
                error=job.error_message or f"Current processing status: {job.status}.",
            ).model_dump(),
        )

    report = record.evaluation_report
    if ai_explanation and not report.ai_narrative_generated and record.extracted_resume is not None and record.matching_analysis is not None:
        batch = resume_queue_service.get_batch(record.batch_id)
        upgraded = generate_evaluation_report(
            candidate_id=record.candidate_id,
            job_id=record.job_id,
            filename=record.filename,
            approved_jd=batch.approved_jd,
            extracted_resume=record.extracted_resume,
            matching_analysis=record.matching_analysis,
            batch_id=record.batch_id,
            include_ai_narrative=True,
        )
        record.evaluation_report = upgraded
        resume_queue_service.record_audit_event(
            event_type="ai_narrative_requested",
            batch_id=record.batch_id,
            candidate_id=record.candidate_id,
            actor="hr_worker",
            summary=f"On-demand AI narrative requested (mode={upgraded.narrative_mode})",
            details={"narrative_fallback_used": upgraded.narrative_fallback_used},
        )
        report = upgraded

    return CandidateReportResponse(
        report=report,
        hr_decision=record.hr_decision,
    )


@router.post(
    "/candidates/{candidate_id}/report/ai-explanation",
    response_model=CandidateReportResponse,
    responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}},
)
def generate_on_demand_ai_report(
    candidate_id: str,
    batch_id: str | None = Query(default=None),
) -> CandidateReportResponse | JSONResponse:
    """Explicitly trigger cached on-demand Gemini narrative explanation for a candidate."""
    return get_candidate_report(candidate_id=candidate_id, batch_id=batch_id, ai_explanation=True)


@router.get("/audit-trail", response_model=list[AuditTrailEntry])
def get_recruitment_audit_trail(
    batch_id: str | None = Query(default=None),
    candidate_id: str | None = Query(default=None),
) -> list[AuditTrailEntry]:
    """Return structured audit trail for matching evaluations, AI requests, and HR decisions."""
    return resume_queue_service.get_audit_trail(batch_id=batch_id, candidate_id=candidate_id)


@router.get("/metrics/ai-usage")
def get_ai_token_usage_metrics() -> dict:
    """Return Gemini API token usage, cache savings, Python skips, and circuit breaker telemetry."""
    return {"success": True, "metrics": get_gemini_usage_metrics()}
