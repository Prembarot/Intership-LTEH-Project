"""Controller for human-in-the-loop HR candidate shortlisting decisions."""

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from schemas.jd_schema import ErrorResponse
from schemas.report_schema import HRDecisionRequest, HRDecisionResponse
from services.resume_processing.queue_service import (
    QueueError,
    resume_queue_service,
)
from services.resume_processing.shortlisting_service import record_hr_decision

router = APIRouter(prefix="/api/v1/resumes", tags=["Module 2 - HR Shortlisting"])


@router.post(
    "/candidates/{candidate_id}/decision",
    response_model=HRDecisionResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
def submit_hr_decision(
    candidate_id: str,
    payload: HRDecisionRequest,
    batch_id: str | None = Query(
        default=None,
        description="Optional batch ID to verify JD-candidate association.",
    ),
) -> HRDecisionResponse | JSONResponse:
    """Record HR decision (Shortlist, Reject, Keep for Review) with optional override."""
    try:
        existing = resume_queue_service.get_candidate(candidate_id).hr_decision
        decision = record_hr_decision(
            candidate_id=candidate_id, request=payload, batch_id=batch_id
        )
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to record HR decision.",
                error=exc.message,
            ).model_dump(),
        )

    unchanged = (
        existing is not None
        and existing.decision_timestamp == decision.decision_timestamp
    )
    msg = (
        f"HR decision '{decision.hr_decision}' already recorded (unchanged)."
        if unchanged
        else f"HR decision '{decision.hr_decision}' recorded successfully."
    )
    return HRDecisionResponse(
        message=msg,
        decision=decision,
    )
