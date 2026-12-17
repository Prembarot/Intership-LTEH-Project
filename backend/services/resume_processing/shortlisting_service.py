"""Phase 8 service: Human-in-the-loop candidate shortlisting and manual override."""

from datetime import datetime, timezone

from schemas.report_schema import HRDecisionRecord, HRDecisionRequest
from services.jd_generation.jd_generator import emit_trace_stage
from services.resume_processing.queue_service import QueueError, resume_queue_service


def record_hr_decision(
    candidate_id: str,
    request: HRDecisionRequest,
    batch_id: str | None = None,
) -> HRDecisionRecord:
    """Record HR decision in session state without altering AI score or AI recommendation."""
    record = resume_queue_service.get_candidate(candidate_id)
    if batch_id and record.batch_id != batch_id:
        raise QueueError(
            f"Candidate '{candidate_id}' does not belong to batch '{batch_id}'.",
            status_code=409,
        )

    job = resume_queue_service.get_job(record.job_id)

    if job.status in ("pending", "processing", "text_extracted", "matching"):
        raise QueueError(
            f"Candidate '{candidate_id}' is still processing (status: {job.status}). Wait for completion before deciding.",
            status_code=409,
        )

    reason = request.override_reason.strip()
    worker_id = request.worker_identifier.strip() if request.worker_identifier else None

    if record.evaluation_report is not None:
        ai_rec = record.evaluation_report.ai_recommendation
        ai_score = record.evaluation_report.overall_matching_score
        is_override = (
            (request.decision == "Shortlist" and ai_rec in ("Moderate Match", "Lower Match"))
            or (request.decision == "Reject" and ai_rec in ("Strong Match", "Good Match"))
            or bool(reason)
        )
    else:
        # Handle candidates whose automated extraction or evaluation failed.
        if not reason:
            raise QueueError(
                f"Candidate '{candidate_id}' has an incomplete/failed evaluation (status: {job.status}). "
                "Provide a decision reason before recording a manual HR decision.",
                status_code=422,
            )
        ai_rec = "Not Evaluated"
        ai_score = None
        is_override = True

    existing = record.hr_decision
    if (
        existing is not None
        and existing.hr_decision == request.decision
        and existing.override_reason == reason
        and existing.worker_identifier == worker_id
    ):
        return existing

    decision_record = HRDecisionRecord(
        candidate_id=candidate_id,
        ai_recommendation=ai_rec,
        ai_matching_score=ai_score,
        hr_decision=request.decision,
        is_manual_override=is_override,
        override_reason=reason,
        decision_timestamp=datetime.now(timezone.utc).isoformat(),
        worker_identifier=worker_id,
    )

    saved = resume_queue_service.save_hr_decision(decision_record)
    emit_trace_stage(
        stage="Module 4: HR Shortlisting Decision",
        operation_name="record_hr_decision",
        ai_api_used=False,
        result_source="PYTHON_LOCAL",
        context_ids={
            "batch_id": record.batch_id,
            "job_id": record.job_id,
            "candidate_id": candidate_id,
            "filename": record.filename,
            "flow_id": record.job_id,
        },
        input_info={
            "candidate_id": candidate_id,
            "requested_decision": request.decision,
            "override_reason": reason,
            "ai_score": ai_score,
            "ai_recommendation": ai_rec,
        },
        execution_info={"api_operation": "python_hr_human_in_the_loop_decision"},
        python_processing={
            "source_file": "backend/services/resume_processing/shortlisting_service.py",
            "function_name": "record_hr_decision",
            "input_received": {"decision": request.decision, "override_reason": reason},
            "validation_rules": [
                "Verify job has reached terminal state before recording HR decision.",
                "Require explicit override_reason for failed/incomplete candidates.",
            ],
            "calculations_and_scoring": {"is_manual_override": is_override, "ai_score_preserved": ai_score},
            "final_processed_output": decision_record.model_dump(),
        },
        final_result={
            "hr_decision": decision_record.hr_decision,
            "is_manual_override": decision_record.is_manual_override,
            "ai_matching_score": decision_record.ai_matching_score,
            "next_stage": "Terminal (Session Shortlisting State)",
        },
    )
    return saved
