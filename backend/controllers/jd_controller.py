"""API router controller for Module 1: AI-Based Job Description Generator."""

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from schemas.jd_schema import (
    ErrorResponse,
    JDApproveRequest,
    JDApproveResponse,
    JDEditRequest,
    JDGenerateRequest,
    JDResponse,
    SkillRecommendRequest,
    SkillRecommendResponse,
)
from schemas.jd_validators import validate_job_type_option
from services.jd_generation.jd_generator import (
    JDGeneratorError,
    emit_trace_stage,
    format_jd_document,
    generate_job_description,
    log_structured_event,
    sanitize_error_message,
)
from services.jd_generation.skill_recommender import recommend_skills

router = APIRouter()


def _serialize_clean_jd_response(
    response_obj: JDResponse | JDApproveResponse,
) -> dict[str, object]:
    """Serialize JD response while omitting empty optional fields from data."""
    payload = response_obj.model_dump()
    raw_data = payload.get("data")
    if isinstance(raw_data, dict):
        payload["data"] = {
            key: value
            for key, value in raw_data.items()
            if value not in (None, "", [])
        }
    return payload


def _validate_jd_for_approval(payload: JDApproveRequest) -> str | None:
    """Verify a Job Description has all mandatory fields before approval."""
    if not payload.job_type or not payload.job_type.strip():
        return "Job Type is required before approving a Job Description."
    try:
        validate_job_type_option(payload.job_type)
    except ValueError as exc:
        return str(exc)

    if not payload.relevant_experience.strip() or not payload.total_experience.strip():
        return (
            "Relevant experience and total experience ranges are required before approval."
        )
    if not payload.technical_skills or not payload.mandatory_skills:
        return "At least one required technical skill is required before approval."
    if not payload.responsibilities:
        return "At least one key responsibility is required before approval."
    if not payload.qualifications:
        return "At least one educational qualification is required before approval."
    return None


## Recommend Skills Endpoint
@router.post(
    "/recommend-skills",
    response_model=SkillRecommendResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
    tags=["Skills"],
)
def recommend_skills_endpoint(
    payload: SkillRecommendRequest,
) -> SkillRecommendResponse | JSONResponse:
    """Recommend role-specific skills based on the entered job title using Gemini."""
    try:
        skills = recommend_skills(payload.job_title)
        return SkillRecommendResponse(
            message="Skills recommended successfully.",
            job_title=payload.job_title,
            recommended_skills=skills,
        )
    except JDGeneratorError as exc:
        log_structured_event(
            "recommend_skills_failed",
            level=logging.WARNING,
            status_code=exc.status_code,
            error=exc.message,
        )
        error_payload = ErrorResponse(
            message="Unable to recommend skills.",
            error=sanitize_error_message(exc.message),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload.model_dump(),
        )


## Generate JD Endpoint
@router.post(
    "/generate-jd",
    response_model=JDResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        502: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
        504: {"model": ErrorResponse},
    },
    tags=["Job Description"],
)
def generate_jd(payload: JDGenerateRequest) -> JSONResponse:
    """Generate a structured Job Description using the Google Gemini API."""
    try:
        generated_jd = generate_job_description(payload)
        response_obj = JDResponse(
            message="Job description generated successfully.",
            data=generated_jd,
        )
        return JSONResponse(content=_serialize_clean_jd_response(response_obj))
    except JDGeneratorError as exc:
        log_structured_event(
            "generate_jd_failed",
            level=logging.WARNING,
            status_code=exc.status_code,
            error=exc.message,
        )
        error_payload = ErrorResponse(
            message="Unable to generate job description.",
            error=sanitize_error_message(exc.message),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=error_payload.model_dump(),
        )


## Edit JD Endpoint
@router.put(
    "/job-description",
    response_model=JDResponse,
    responses={422: {"model": ErrorResponse}},
    tags=["Job Description"],
)
def edit_jd(payload: JDEditRequest) -> JSONResponse:
    """Validate and return worker-edited Job Description without calling Gemini."""
    if not payload.formatted_jd:
        payload = payload.model_copy(
            update={"formatted_jd": format_jd_document(payload)}
        )
    response_obj = JDResponse(
        message="Job description updated successfully.",
        data=payload,
    )
    emit_trace_stage(
        stage="Module 1: JD Review & Edit",
        operation_name="edit_jd",
        ai_api_used=False,
        result_source="PYTHON_LOCAL",
        input_info={
            "job_title": payload.job_title,
            "skills_count": len(payload.technical_skills),
            "source": "worker_edited_jd",
        },
        execution_info={"api_operation": "python_pydantic_validation_and_formatting"},
        post_processing_steps=[
            {"step": "format_jd_document", "details": "Ensured clean formatted Markdown JD document."},
        ],
        final_result={
            "status": "edited_draft",
            "job_title": payload.job_title,
            "next_stage": "Module 1: JD Approval (approve_jd)",
        },
    )
    return JSONResponse(content=_serialize_clean_jd_response(response_obj))


## Approve JD Endpoint
@router.post(
    "/approve-jd",
    response_model=JDApproveResponse,
    responses={422: {"model": ErrorResponse}},
    tags=["Job Description"],
)
def approve_jd(payload: JDApproveRequest) -> JSONResponse:
    """Validate and approve the final Job Description for downstream modules."""
    approval_err = _validate_jd_for_approval(payload)
    if approval_err:
        log_structured_event(
            "approve_jd_rejected",
            level=logging.WARNING,
            error=approval_err,
        )
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                message="Invalid Job Description for approval.",
                error=approval_err,
            ).model_dump(),
        )

    if not payload.formatted_jd:
        payload = payload.model_copy(
            update={"formatted_jd": format_jd_document(payload)}
        )
    response_obj = JDApproveResponse(
        message="Job description approved successfully.",
        status="approved",
        data=payload,
    )
    emit_trace_stage(
        stage="Module 1: JD Approval",
        operation_name="approve_jd",
        ai_api_used=False,
        result_source="PYTHON_LOCAL",
        input_info={
            "job_title": payload.job_title,
            "mandatory_skills": payload.mandatory_skills,
            "preferred_skills": payload.preferred_skills,
        },
        execution_info={"api_operation": "python_approval_gate_and_validation"},
        post_processing_steps=[
            {"step": "_validate_jd_for_approval", "details": "Confirmed title, summary/overview, responsibilities, and skills."},
        ],
        final_result={
            "status": "approved",
            "job_title": payload.job_title,
            "next_stage": "Module 2: Resume Upload & JD Selection",
        },
    )
    return JSONResponse(content=_serialize_clean_jd_response(response_obj))
