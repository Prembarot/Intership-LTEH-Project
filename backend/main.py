"""FastAPI application entrypoint for L&T GenAI Recruitment Assistant backend."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from controllers.candidate_controller import router as candidate_router
from controllers.interview_controller import router as interview_router
from controllers.jd_controller import router as jd_router
from controllers.shortlist_controller import router as shortlist_router
from controllers.upload_controller import router as upload_router
from schemas.jd_schema import ErrorResponse
from services.jd_generation.jd_generator import (
    JDGeneratorError,
    log_structured_event,
    sanitize_error_message,
)
from services.resume_processing.queue_service import QueueError
from services.resume_processing.upload_service import UploadValidationError

## Creating FastAPI Application
app = FastAPI(
    title="L&T GenAI Recruitment Assistant - Module 1: JD Generator",
    description=(
        "Internal HR-support backend API for recommending skills and generating, "
        "reviewing, editing, and approving structured Job Descriptions using Google Gemini."
    ),
    version="1.0.0",
)


## Formatting Validation Errors
def _format_validation_error(exc: RequestValidationError) -> str:
    """Convert Pydantic/FastAPI validation errors into a readable single string."""
    messages: list[str] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ()) if part != "body"]
        field_path = ".".join(loc_parts) if loc_parts else "request"
        detail = err.get("msg", "Invalid value")
        if detail.startswith("Value error, "):
            detail = detail[len("Value error, "):]
        messages.append(f"{field_path}: {detail}")
    formatted = "; ".join(messages) if messages else "Invalid request payload."
    return sanitize_error_message(formatted)


## Validation Exception Handler
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a consistent JSON error structure on invalid worker input."""
    error_detail = _format_validation_error(exc)
    log_structured_event(
        "request_validation_failed",
        level=logging.WARNING,
        path=request.url.path,
        error=error_detail,
    )
    error_payload = ErrorResponse(
        message="Invalid request data.",
        error=error_detail,
    )
    return JSONResponse(
        status_code=422,
        content=error_payload.model_dump(),
    )


## HTTP Exception Handler
@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(
    request: Request, exc: StarletteHTTPException
) -> JSONResponse:
    """Normalize FastAPI/Starlette HTTP exceptions to standard ErrorResponse."""
    safe_detail = sanitize_error_message(exc.detail or "HTTP request failed.")
    log_structured_event(
        "http_exception",
        level=logging.WARNING,
        path=request.url.path,
        status_code=exc.status_code,
        error=safe_detail,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            message="Request could not be completed.",
            error=safe_detail,
        ).model_dump(),
    )


## Domain Exception Handlers
@app.exception_handler(JDGeneratorError)
async def jd_generator_exception_handler(
    request: Request, exc: JDGeneratorError
) -> JSONResponse:
    """Centralized safe handler for Gemini/JD domain exceptions."""
    log_structured_event(
        "jd_domain_error",
        level=logging.WARNING,
        path=request.url.path,
        status_code=exc.status_code,
        error=exc.message,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            message="Unable to complete AI processing request.",
            error=sanitize_error_message(exc.message),
        ).model_dump(),
    )


@app.exception_handler(UploadValidationError)
async def upload_validation_exception_handler(
    request: Request, exc: UploadValidationError
) -> JSONResponse:
    """Centralized safe handler for resume upload validation failures."""
    log_structured_event(
        "upload_validation_error",
        level=logging.WARNING,
        path=request.url.path,
        status_code=exc.status_code,
        error=exc.message,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            message="Resume batch upload rejected.",
            error=sanitize_error_message(exc.message),
        ).model_dump(),
    )


@app.exception_handler(QueueError)
async def queue_exception_handler(
    request: Request, exc: QueueError
) -> JSONResponse:
    """Centralized safe handler for queue and lookup exceptions."""
    log_structured_event(
        "queue_domain_error",
        level=logging.WARNING,
        path=request.url.path,
        status_code=exc.status_code,
        error=exc.message,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            message="Queue or candidate lookup failed.",
            error=sanitize_error_message(exc.message),
        ).model_dump(),
    )


## Unexpected Exception Handler
@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all handler ensuring internal stack traces, keys, and paths are never exposed."""
    log_structured_event(
        "unexpected_internal_error",
        level=logging.ERROR,
        path=request.url.path,
        error_type=type(exc).__name__,
    )
    error_payload = ErrorResponse(
        message="An unexpected internal server error occurred.",
        error="Unable to process request right now. Please try again.",
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=error_payload.model_dump(),
    )


## Root Endpoint
@app.get("/", tags=["Status"])
def read_root() -> dict[str, object]:
    """Root endpoint confirming the backend service is running."""
    return {
        "success": True,
        "message": "L&T GenAI Recruitment Assistant - Module 1 (JD Generator) is running.",
        "docs_url": "/docs",
    }


## Health Check Endpoint
@app.get("/health", tags=["Status"])
def health_check() -> dict[str, str]:
    """Health-check endpoint for service monitoring."""
    return {
        "status": "healthy",
        "service": "jd-generator-backend",
    }


## Register JD Generation Router (Module 1)
app.include_router(jd_router)

## Register Resume Upload, Matching & Shortlisting Routers (Module 2)
app.include_router(upload_router)
app.include_router(candidate_router)
app.include_router(shortlist_router)

## Optional Interview Question Generation Router (Module 3)
app.include_router(interview_router)

## Optional temporary AI execution trace endpoints (zero-impact when debug module is removed)
try:
    from debug.ai_execution_trace import register_debug_routes

    register_debug_routes(app)
except ImportError:
    pass
