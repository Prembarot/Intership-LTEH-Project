"""Phase 7 service: Evidence-based Gemini candidate evaluation report generation."""

import logging
import time

from pydantic import ValidationError

from prompts.candidate_evaluation_prompt import (
    build_candidate_evaluation_prompt,
)
from schemas.jd_schema import JobDescription
from schemas.matching_schema import MatchingAnalysis
from schemas.report_schema import (
    CandidateEvaluationReport,
    EvidenceClaimDistinction,
    GeminiEvaluationNarrative,
)
from schemas.resume_schema import ExtractedResume
from services.jd_generation.jd_generator import (
    JDGeneratorError,
    call_gemini_structured,
    emit_trace_stage,
    log_structured_event,
    record_gemini_cache_event,
    trace_ai_context,
)
from services.resume_processing.candidate_scoring_service import determine_ai_recommendation


def _build_fallback_narrative(
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    matching_analysis: MatchingAnalysis,
    *,
    is_fallback: bool = True,
) -> GeminiEvaluationNarrative:
    """Build deterministic evidence-based narrative if Gemini explanation generation fails."""
    details = matching_analysis.skill_matching_details
    matched_desc = [
        f"{m.jd_skill} [{m.match_type}: {m.resume_skill} — {m.requirement_score}%]"
        for m in details.matched_skills
    ]
    missing_desc = list(details.missing_skills)
    uncertain_desc = [
        f"{u.jd_skill} ({u.evidence})"
        for u in details.uncertain_skills
    ]

    facts: list[str] = []
    if extracted_resume.technical_skills:
        facts.append(
            "Extracted skills: " + ", ".join(extracted_resume.technical_skills[:12])
        )
    if matching_analysis.experience_match_summary:
        facts.append(matching_analysis.experience_match_summary)
    if matching_analysis.education_match_summary:
        facts.append(matching_analysis.education_match_summary)

    evidence_snippets = [
        f"{m.jd_skill} -> {m.evidence}" for m in details.matched_skills[:8] if m.evidence
    ]

    projects = [
        p.project_name or p.description or "Project"
        for p in extracted_resume.projects[:5]
        if (p.project_name or p.description)
    ]

    strengths = (
        [f"Matched {len(matched_desc)} JD skill(s): {', '.join(matched_desc[:6])}."]
        if matched_desc
        else ["Deterministic matching analysis completed; review extracted profile below."]
    )
    gaps = (
        [f"Not detected in extracted resume: {', '.join(missing_desc[:6])}."]
        if missing_desc
        else []
    )
    if uncertain_desc:
        gaps.extend(uncertain_desc[:4])

    score = matching_analysis.component_scores.final_match_score
    cat_scores = matching_analysis.component_scores.category_scores
    if cat_scores:
        strong_cats = [
            f"{c.category_name}: {c.category_score}% ({c.weighted_score}/{c.max_score})"
            for c in cat_scores
            if c.category_score >= 70.0
        ]
        weak_cats = [
            f"{c.category_name}: {c.category_score}% — {c.missing_or_weak_evidence[0] if c.missing_or_weak_evidence else c.explanation}"
            for c in cat_scores
            if c.category_score < 50.0
        ]
        for sc in strong_cats[:4]:
            if sc not in strengths:
                strengths.append(sc)
        for wc in weak_cats[:4]:
            if wc not in gaps:
                gaps.append(wc)

    interp_note = (
        "AI narrative explanation was unavailable; Python deterministic scores and skill evidence are preserved."
        if is_fallback
        else "Deterministic Python evaluation active (on-demand AI explanation not requested)."
    )
    cat_summary_str = (
        "; ".join(f"{c.category_name}={c.category_score}%" for c in cat_scores)
        if cat_scores
        else ""
    )
    summary_text = (
        f"Overall Evaluation Score: {score}/100"
        + (f" [{cat_summary_str}]. " if cat_summary_str else ". ")
        + (
            "Gemini narrative explanation could not be generated; numeric scores and extracted resume facts remain intact for HR review."
            if is_fallback
            else "Dynamic category scores, evidence breakdown, and extracted resume facts ready; HR can optionally request an AI narrative summary."
        )
    )

    return GeminiEvaluationNarrative(
        technical_skills_analysis=(
            f"Deterministic Python skill analysis for {approved_jd.job_title}: "
            f"matched {len(matched_desc)} skill(s)"
            + (f" ({', '.join(matched_desc[:6])})" if matched_desc else "")
            + (f"; unverified/not detected: {', '.join(missing_desc[:6])}." if missing_desc else ".")
        ),
        experience_analysis=matching_analysis.experience_match_summary,
        education_analysis=matching_analysis.education_match_summary,
        relevant_projects=projects,
        strengths=strengths,
        potential_gaps=gaps,
        relevant_resume_evidence=evidence_snippets,
        evidence_breakdown=EvidenceClaimDistinction(
            facts_in_resume=facts,
            ai_interpretations=[interp_note],
            missing_or_unverified=uncertain_desc or missing_desc,
        ),
        gemini_evaluation_summary=summary_text,
    )


def generate_evaluation_report(
    candidate_id: str,
    job_id: str,
    filename: str,
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    matching_analysis: MatchingAnalysis,
    batch_id: str = "",
    *,
    include_ai_narrative: bool = True,
) -> CandidateEvaluationReport:
    """Combine Python scores, 4-level skill breakdown, confidence indicators, and optional Gemini narrative."""
    warnings = list(extracted_resume.extraction_quality.extraction_warnings)
    narrative_fallback_used = False
    ai_narrative_generated = False
    narrative_mode = "deterministic_python"

    started = time.perf_counter()
    prompt_used: str | None = None
    ai_cap: dict[str, object] = {}
    raw_narrative: dict[str, object] | None = None

    if include_ai_narrative:
        prompt_used = build_candidate_evaluation_prompt(
            approved_jd=approved_jd,
            extracted_resume=extracted_resume,
            matching_analysis=matching_analysis,
        )
        try:
            with trace_ai_context() as ai_cap:
                raw_narrative = call_gemini_structured(
                    prompt=prompt_used,
                    response_schema=GeminiEvaluationNarrative,
                    temperature=0.2,
                )
            narrative = GeminiEvaluationNarrative.model_validate(raw_narrative)
            ai_narrative_generated = True
            narrative_mode = "on_demand_gemini"
        except (JDGeneratorError, ValidationError, Exception) as exc:  # noqa: BLE001
            narrative_fallback_used = True
            narrative_mode = "fallback_python"
            log_structured_event(
                "evaluation_narrative_fallback",
                level=logging.WARNING,
                candidate_id=candidate_id,
                job_id=job_id,
                error_type=type(exc).__name__,
            )
            warnings.append(
                "Gemini explanation generation failed; preserved deterministic Python matching scores and resume evidence."
            )
            narrative = _build_fallback_narrative(
                approved_jd=approved_jd,
                extracted_resume=extracted_resume,
                matching_analysis=matching_analysis,
                is_fallback=True,
            )
    else:
        record_gemini_cache_event("gemini_evaluation_narrative", "python_skip")
        narrative = _build_fallback_narrative(
            approved_jd=approved_jd,
            extracted_resume=extracted_resume,
            matching_analysis=matching_analysis,
            is_fallback=False,
        )

    final_score = matching_analysis.component_scores.final_match_score
    ai_rec = determine_ai_recommendation(final_score)

    emit_trace_stage(
        stage="Module 2: Evaluation Report",
        operation_name="generate_evaluation_report",
        ai_api_used=ai_narrative_generated,
        result_source=(
            "LIVE_API"
            if ai_narrative_generated
            else ("FALLBACK_PYTHON" if narrative_fallback_used else "SKIPPED")
        ),
        input_info={
            "candidate_id": candidate_id,
            "job_id": job_id,
            "filename": filename,
            "include_ai_narrative": include_ai_narrative,
            "overall_matching_score": final_score,
        },
        prompt_info=(
            {"rendered_prompt": prompt_used, "response_schema": "GeminiEvaluationNarrative", "temperature": 0.2}
            if prompt_used
            else None
        ),
        execution_info={
            **ai_cap,
            "api_operation": "client.models.generate_content" if ai_narrative_generated else "_build_fallback_narrative",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
        output_info={"raw_narrative": raw_narrative} if raw_narrative is not None else None,
        python_processing={
            "source_file": "backend/services/resume_processing/evaluation_report_service.py",
            "function_name": "generate_evaluation_report",
            "operations_performed": [
                "determine_ai_recommendation(final_score)",
                "_build_fallback_narrative()" if not ai_narrative_generated else "GeminiEvaluationNarrative.model_validate()",
                "Assemble strengths, gaps, evidence breakdown, and HR verification areas",
            ],
            "intermediate_results": {
                "strengths": narrative.strengths[:5],
                "potential_gaps": narrative.potential_gaps[:5],
                "narrative_mode": narrative_mode,
            },
            "final_processed_output": {
                "overall_matching_score": final_score,
                "ai_recommendation": ai_rec,
            },
        },
        context_ids={
            "batch_id": batch_id,
            "job_id": job_id,
            "candidate_id": candidate_id,
            "filename": filename,
            "flow_id": job_id,
        },
        final_result={
            "narrative_mode": narrative_mode,
            "ai_narrative_generated": ai_narrative_generated,
            "overall_matching_score": final_score,
            "ai_recommendation": ai_rec,
            "next_stage": "Module 2: Candidate Ranking & HR Shortlisting",
        },
    )

    candidate_info = {
        "candidate_name": extracted_resume.candidate_name or "Not Specified in Resume",
        "email": extracted_resume.email,
        "phone": extracted_resume.phone,
        "location": extracted_resume.location,
        "total_experience": extracted_resume.total_experience,
        "relevant_experience_years": extracted_resume.relevant_experience_years,
        "explicitly_stated_experience": extracted_resume.explicitly_stated_experience,
        "extraction_mode": extracted_resume.extraction_mode,
    }

    matching_skills = (
        matching_analysis.matched_mandatory_skills
        + matching_analysis.matched_preferred_skills
    )
    missing_skills = (
        matching_analysis.missing_mandatory_skills
        + matching_analysis.missing_preferred_skills
    )

    details = matching_analysis.skill_matching_details
    total_reqs = max(len(details.jd_required_skills), 1)
    coverage_pct = round(details.skill_coverage_ratio * 100.0, 1)
    skill_coverage_summary = (
        f"{len(details.matched_skills)}/{len(details.jd_required_skills)} JD requirements "
        f"evidenced ({coverage_pct}% coverage: {len(details.exact_matches)} exact, "
        f"{len(details.normalized_text_matches)} normalized, {len(details.alias_matches)} alias, "
        f"{len(details.fuzzy_spelling_matches)} fuzzy spelling, "
        f"{len(details.subskill_matches)} subskill, {len(details.contextual_matches)} contextual, "
        f"{len(details.partially_matched_skills)} partial, "
        f"{len(details.uncertain_skills)} uncertain)."
    )

    hr_verification_areas: list[str] = list(
        matching_analysis.experience_evaluation.uncertainty_notes
    )
    for u in details.uncertain_skills:
        hr_verification_areas.append(f"Verify '{u.jd_skill}': {u.explanation}")
    listed_only = [
        m.jd_skill
        for m in details.matched_skills
        if m.evidence_classification == "A_listed" and m.evidence_strength < 0.70
    ]
    if listed_only:
        hr_verification_areas.append(
            f"Verify practical depth for listed-only skills (no project/work proof): {', '.join(listed_only[:6])}."
        )
    if matching_analysis.missing_mandatory_skills:
        hr_verification_areas.append(
            f"Confirm whether missing mandatory skills are required day-one: {', '.join(matching_analysis.missing_mandatory_skills[:6])}."
        )

    return CandidateEvaluationReport(
        candidate_id=candidate_id,
        job_id=job_id,
        batch_id=batch_id,
        jd_title=approved_jd.job_title,
        filename=filename,
        candidate_info=candidate_info,
        overall_matching_score=final_score,
        technical_skills_analysis=narrative.technical_skills_analysis,
        experience_analysis=narrative.experience_analysis,
        education_analysis=narrative.education_analysis,
        certifications_analysis=matching_analysis.certifications_match_summary,
        experience_evaluation=matching_analysis.experience_evaluation,
        relevant_projects=narrative.relevant_projects,
        matching_skills=matching_skills,
        partially_matched_skills=list(details.partially_matched_skills),
        missing_skills=missing_skills,
        missing_mandatory_skills=list(matching_analysis.missing_mandatory_skills),
        missing_preferred_skills=list(matching_analysis.missing_preferred_skills),
        hr_verification_areas=list(dict.fromkeys(hr_verification_areas)),
        skill_matching_details=matching_analysis.skill_matching_details,
        extraction_quality=extracted_resume.extraction_quality,
        confidence_indicators=matching_analysis.confidence_indicators,
        ai_narrative_generated=ai_narrative_generated,
        narrative_mode=narrative_mode,  # type: ignore[arg-type]
        narrative_fallback_used=narrative_fallback_used,
        evaluation_warnings=list(dict.fromkeys(warnings)),
        skill_coverage_summary=skill_coverage_summary,
        strengths=narrative.strengths,
        potential_gaps=narrative.potential_gaps,
        relevant_resume_evidence=narrative.relevant_resume_evidence,
        evidence_breakdown=narrative.evidence_breakdown,
        gemini_evaluation_summary=narrative.gemini_evaluation_summary,
        ai_recommendation=ai_rec,
        component_scores=matching_analysis.component_scores,
    )
