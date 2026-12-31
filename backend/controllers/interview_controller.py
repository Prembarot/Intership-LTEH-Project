"""Controller exposing separated Common JD-Based and Candidate-Specific Interview Assistant endpoints."""

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from schemas.interview_schema import (
    CandidateSpecificGenerationRequest,
    CandidateSpecificQuestionsResponse,
    CandidateSpecificStatusResponse,
    CommonJDGenerationRequest,
    CommonJDListResponse,
    CommonJDQuestionsResponse,
    CommonJDStatusResponse,
)
from schemas.jd_schema import ErrorResponse
from services.interview_assistant.candidate_question_service import (
    candidate_question_service,
)
from services.interview_assistant.common_jd_question_service import (
    common_jd_question_service,
)
from services.resume_processing.queue_service import QueueError

router = APIRouter(
    prefix="/interview",
    tags=["Module 3 - Optional Interview Assistant"],
)


# =============================================================================
# Option 1: Common JD-Based Interview Questions Endpoints
# =============================================================================


@router.get(
    "/common/jds",
    response_model=CommonJDListResponse,
)
def list_common_interview_jds() -> CommonJDListResponse:
    """List approved JD versions available for Option 1 Common JD Questions (0 Gemini calls)."""
    return common_jd_question_service.list_available_jds()


@router.post(
    "/common/generate",
    response_model=CommonJDQuestionsResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
def generate_common_jd_questions(
    payload: CommonJDGenerationRequest,
) -> CommonJDQuestionsResponse | JSONResponse:
    """Explicitly generate (or retrieve cached) Common JD questions shared across candidates."""
    try:
        return common_jd_question_service.generate_common_questions(payload)
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Common JD interview question generation could not be started.",
                error=exc.message,
            ).model_dump(),
        )


@router.get(
    "/common/{jd_id}",
    response_model=CommonJDQuestionsResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def get_common_jd_questions(
    jd_id: str,
    batch_id: str | None = Query(default=None),
) -> CommonJDQuestionsResponse | JSONResponse:
    """Retrieve saved Common JD questions for a JD version without calling Gemini."""
    try:
        return common_jd_question_service.get_common_questions(
            jd_id=jd_id, batch_id=batch_id
        )
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to retrieve common JD interview questions.",
                error=exc.message,
            ).model_dump(),
        )


@router.get(
    "/common/{jd_id}/status",
    response_model=CommonJDStatusResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def get_common_jd_status(
    jd_id: str,
    batch_id: str | None = Query(default=None),
) -> CommonJDStatusResponse | JSONResponse:
    """Check Common JD question availability without calling Gemini."""
    try:
        return common_jd_question_service.get_common_status(
            jd_id=jd_id, batch_id=batch_id
        )
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to check common JD interview question status.",
                error=exc.message,
            ).model_dump(),
        )


# =============================================================================
# Option 2: Candidate-Specific Resume & Project Questions Endpoints
# =============================================================================


@router.post(
    "/candidate/generate",
    response_model=CandidateSpecificQuestionsResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
def generate_candidate_specific_questions(
    payload: CandidateSpecificGenerationRequest,
) -> CandidateSpecificQuestionsResponse | JSONResponse:
    """Explicitly generate personalized Resume & Project questions for a shortlisted candidate."""
    try:
        return candidate_question_service.generate_questions(payload)
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Candidate-specific question generation could not be started.",
                error=exc.message,
            ).model_dump(),
        )


@router.get(
    "/candidate/{candidate_id}",
    response_model=CandidateSpecificQuestionsResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def get_candidate_specific_questions(
    candidate_id: str,
    batch_id: str | None = Query(default=None),
) -> CandidateSpecificQuestionsResponse | JSONResponse:
    """Retrieve saved candidate-specific interview questions without calling Gemini."""
    try:
        return candidate_question_service.get_cached_questions(
            candidate_id=candidate_id, batch_id=batch_id
        )
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to retrieve candidate-specific interview questions.",
                error=exc.message,
            ).model_dump(),
        )


@router.get(
    "/candidate/{candidate_id}/status",
    response_model=CandidateSpecificStatusResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def get_candidate_specific_status(
    candidate_id: str,
    batch_id: str | None = Query(default=None),
) -> CandidateSpecificStatusResponse | JSONResponse:
    """Check candidate-specific question availability without calling Gemini."""
    try:
        return candidate_question_service.get_status(
            candidate_id=candidate_id, batch_id=batch_id
        )
    except QueueError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                message="Unable to retrieve candidate-specific question status.",
                error=exc.message,
            ).model_dump(),
        )


# =============================================================================
# Compatibility Aliases (delegating cleanly to Option 2 Candidate-Specific Service)
# =============================================================================


@router.post(
    "/generate-questions",
    response_model=CandidateSpecificQuestionsResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
)
def generate_interview_questions(
    payload: CandidateSpecificGenerationRequest,
) -> CandidateSpecificQuestionsResponse | JSONResponse:
    """Compatibility alias delegating to Option 2 Candidate-Specific Question Generation."""
    return generate_candidate_specific_questions(payload)


@router.get(
    "/questions/{candidate_id}",
    response_model=CandidateSpecificQuestionsResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def get_interview_questions(
    candidate_id: str,
    batch_id: str | None = Query(default=None),
) -> CandidateSpecificQuestionsResponse | JSONResponse:
    """Compatibility alias retrieving Option 2 candidate-specific questions."""
    return get_candidate_specific_questions(candidate_id=candidate_id, batch_id=batch_id)


@router.get(
    "/status/{candidate_id}",
    response_model=CandidateSpecificStatusResponse,
    responses={
        404: {"model": ErrorResponse},
        409: {"model": ErrorResponse},
    },
)
def get_interview_generation_status(
    candidate_id: str,
    batch_id: str | None = Query(default=None),
) -> CandidateSpecificStatusResponse | JSONResponse:
    """Compatibility alias checking Option 2 candidate-specific status."""
    return get_candidate_specific_status(candidate_id=candidate_id, batch_id=batch_id)
