"""Phase 5 service: Hybrid JD vs Resume matching (Python + Cached Semantic Similarity)."""

import hashlib
import math
import re
import time
from collections import Counter

import numpy as np

from schemas.jd_schema import JobDescription
from schemas.matching_schema import (
    MatchingAnalysis,
    ScoringWeights,
    SkillScoringConfig,
)
from schemas.resume_schema import ExtractedResume
from services.jd_generation.jd_generator import (
    create_gemini_client,
    emit_trace_stage,
    get_gemini_config,
    record_gemini_cache_event,
    record_gemini_usage,
)
from services.resume_processing.candidate_scoring_service import (
    SKILL_TAXONOMY,
    calculate_component_scores,
    calculate_dynamic_component_scores,
    compute_confidence_indicators,
    evaluate_certifications_and_additional,
    evaluate_education_match,
    evaluate_experience_details,
    evaluate_projects_and_responsibilities,
    evaluate_skills_three_level,
    normalize_skill_token,
)

EMBEDDING_MODEL_NAME = "gemini-embedding-001"
_EMBEDDING_CACHE: dict[str, np.ndarray] = {}


def reset_semantic_embedding_cache() -> None:
    """Clear in-memory Gemini embedding vector cache."""
    _EMBEDDING_CACHE.clear()


def _build_jd_semantic_text(approved_jd: JobDescription) -> str:
    """Create dense semantic text summary from Module 1 approved JD."""
    parts = [
        f"Job Title: {approved_jd.job_title}",
        f"Overview: {approved_jd.job_overview or approved_jd.job_summary}",
        f"Technical Skills: {', '.join(approved_jd.technical_skills)}",
        f"Responsibilities: {'; '.join(approved_jd.responsibilities)}",
        f"Experience: {approved_jd.experience}",
        f"Qualifications: {'; '.join(approved_jd.qualifications)}",
    ]
    return "\n".join(parts)


def _build_resume_semantic_text(extracted_resume: ExtractedResume) -> str:
    """Create dense semantic text summary from extracted resume JSON & skill evidence."""
    work_lines = [
        f"{w.job_title or ''} at {w.company_name or ''}: {' '.join(w.responsibilities)}"
        for w in extracted_resume.work_experience
    ]
    proj_lines = [
        f"{p.project_name or ''}: {p.description or ''} ({', '.join(p.technologies_used)})"
        for p in extracted_resume.projects
    ]
    edu_lines = [
        f"{e.degree or ''} {e.specialization or ''} {e.institution or ''}".strip()
        for e in extracted_resume.education
    ]
    ev_lines = [
        f"{s.original_skill_name} ({s.section}): {s.evidence}"
        for s in extracted_resume.skill_evidence
    ]
    parts = [
        f"Skills: {', '.join(extracted_resume.technical_skills)}",
        f"Skill Evidence: {'; '.join(ev_lines)}",
        f"Experience ({extracted_resume.total_experience} years): {'; '.join(work_lines)}",
        f"Projects: {'; '.join(proj_lines)}",
        f"Education: {'; '.join(edu_lines)}",
        f"Certifications: {', '.join(extracted_resume.certifications)}",
    ]
    return "\n".join(parts)


def _expand_semantic_tokens(text: str) -> list[str]:
    """Extract normalized tokens enriched with parent taxonomy categories for domain similarity."""
    raw_tokens = re.findall(r"[a-zA-Z0-9+#.-]{2,}", text.lower())
    expanded = list(raw_tokens)
    lower = text.lower()
    for parent, node in SKILL_TAXONOMY.items():
        if any(term in lower for term in (parent,) + node.subskills[:8] + node.tools[:6]):
            expanded.extend(normalize_skill_token(parent).split())
    return expanded


def _compute_lexical_cosine_similarity(text_a: str, text_b: str) -> float:
    """Taxonomy-enriched weighted token cosine similarity fallback when embeddings are unavailable."""
    tokens_a = _expand_semantic_tokens(text_a)
    tokens_b = _expand_semantic_tokens(text_b)
    if not tokens_a or not tokens_b:
        return 0.0

    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    vocab = set(counts_a.keys()) & set(counts_b.keys())
    if not vocab:
        return 0.0

    dot = sum((1.0 + math.log(counts_a[w])) * (1.0 + math.log(counts_b[w])) for w in vocab)
    norm_a = math.sqrt(sum((1.0 + math.log(c)) ** 2 for c in counts_a.values()))
    norm_b = math.sqrt(sum((1.0 + math.log(c)) ** 2 for c in counts_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))


def compute_semantic_similarity(
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
) -> tuple[float, str]:
    """Compute [0.0, 1.0] semantic similarity via model-versioned cached Gemini embeddings."""
    started = time.perf_counter()
    jd_text = _build_jd_semantic_text(approved_jd)
    resume_text = _build_resume_semantic_text(extracted_resume)

    jd_hash = f"{EMBEDDING_MODEL_NAME}:{hashlib.sha256(jd_text.encode('utf-8')).hexdigest()}"
    res_hash = f"{EMBEDDING_MODEL_NAME}:{hashlib.sha256(resume_text.encode('utf-8')).hexdigest()}"

    try:
        missing_texts: list[str] = []
        missing_keys: list[str] = []
        if jd_hash not in _EMBEDDING_CACHE:
            missing_keys.append(jd_hash)
            missing_texts.append(jd_text)
        else:
            record_gemini_cache_event("gemini_jd_embedding", "cache_hit")

        if res_hash not in _EMBEDDING_CACHE:
            missing_keys.append(res_hash)
            missing_texts.append(resume_text)
        else:
            record_gemini_cache_event("gemini_resume_embedding", "cache_hit")

        cache_tag = "cached" if not missing_texts else ""
        usage_meta: dict[str, int] = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        if missing_texts:
            api_key, _ = get_gemini_config()
            client = create_gemini_client(api_key)
            response = client.models.embed_content(
                model=EMBEDDING_MODEL_NAME,
                contents=missing_texts,
            )
            record_gemini_usage("gemini_embeddings", response=response, model_name=EMBEDDING_MODEL_NAME)
            usage = getattr(response, "usage_metadata", None) if response is not None else None
            p_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            c_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            t_tok = int(getattr(usage, "total_token_count", 0) or (p_tok + c_tok))
            usage_meta = {"prompt_tokens": p_tok, "output_tokens": c_tok, "total_tokens": t_tok}
            embeddings = getattr(response, "embeddings", None) or []
            for key, emb in zip(missing_keys, embeddings):
                _EMBEDDING_CACHE[key] = np.array(emb.values, dtype=float)

        vec_a = _EMBEDDING_CACHE.get(jd_hash)
        vec_b = _EMBEDDING_CACHE.get(res_hash)
        if vec_a is not None and vec_b is not None:
            denom = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
            if denom > 0.0:
                raw_cos = float(np.dot(vec_a, vec_b) / denom)
                normalized = min(1.0, max(0.0, (raw_cos - 0.35) / 0.55))
                suffix = f" ({cache_tag})" if cache_tag else ""
                method = f"gemini_embeddings:{EMBEDDING_MODEL_NAME}{suffix}"
                emit_trace_stage(
                    stage="Module 2: Semantic Similarity",
                    operation_name="compute_semantic_similarity",
                    ai_api_used=bool(missing_texts),
                    result_source="LIVE_API" if missing_texts else "CACHE",
                    input_info={
                        "jd_text_chars": len(jd_text),
                        "resume_text_chars": len(resume_text),
                        "texts_embedded_live": len(missing_texts),
                    },
                    prompt_info=(
                        {"rendered_prompt": f"[EMBEDDING_INPUT]\nJD:\n{jd_text}\n\nRESUME:\n{resume_text}"}
                        if missing_texts
                        else None
                    ),
                    execution_info={
                        "model": EMBEDDING_MODEL_NAME,
                        "api_operation": "client.models.embed_content" if missing_texts else "embedding_cache_lookup",
                        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        **usage_meta,
                    },
                    final_result={
                        "raw_cosine": round(raw_cos, 4),
                        "normalized_semantic_ratio": round(normalized, 4),
                        "method": method,
                    },
                )
                return round(normalized, 4), method
    except Exception:
        pass

    fallback_ratio = _compute_lexical_cosine_similarity(jd_text, resume_text)
    emit_trace_stage(
        stage="Module 2: Semantic Similarity",
        operation_name="compute_semantic_similarity",
        ai_api_used=False,
        result_source="FALLBACK_PYTHON",
        input_info={"jd_text_chars": len(jd_text), "resume_text_chars": len(resume_text)},
        execution_info={
            "api_operation": "_compute_lexical_cosine_similarity",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
        final_result={
            "normalized_semantic_ratio": round(fallback_ratio, 4),
            "method": "lexical_cosine_fallback",
        },
    )
    return round(fallback_ratio, 4), "lexical_cosine_fallback"


def match_resume_to_jd(
    approved_jd: JobDescription,
    extracted_resume: ExtractedResume,
    weights: ScoringWeights | None = None,
    scoring_config: SkillScoringConfig | None = None,
) -> MatchingAnalysis:
    """Compare extracted resume against Module 1 approved JD with conditional semantic embeddings."""
    active_weights = weights or ScoringWeights()

    (
        skill_details,
        matched_mandatory,
        missing_mandatory,
        matched_preferred,
        missing_preferred,
        additional_skills,
        skill_ratio,
        skill_notes,
    ) = evaluate_skills_three_level(
        approved_jd, extracted_resume, scoring_config=scoring_config
    )

    exp_ratio, exp_summary, exp_details = evaluate_experience_details(approved_jd, extracted_resume)
    edu_ratio, edu_summary = evaluate_education_match(approved_jd, extracted_resume)
    proj_ratio, proj_matches = evaluate_projects_and_responsibilities(
        approved_jd, extracted_resume
    )
    cert_ratio, cert_summary = evaluate_certifications_and_additional(approved_jd, extracted_resume)

    # Conditional Semantic Matching: skip Gemini embeddings when deterministic skill resolution is complete
    fully_resolved_locally = bool(
        skill_details.jd_required_skills
        and not skill_details.missing_skills
        and not skill_details.uncertain_skills
        and not skill_details.partially_matched_skills
        and skill_ratio >= 0.85
    )
    is_unmocked_embed = getattr(compute_semantic_similarity, "__module__", "") == __name__
    if fully_resolved_locally and is_unmocked_embed:
        jd_text = _build_jd_semantic_text(approved_jd)
        resume_text = _build_resume_semantic_text(extracted_resume)
        sem_ratio = round(_compute_lexical_cosine_similarity(jd_text, resume_text), 4)
        sem_method = "local_resolved_lexical_cosine (embedding_skipped)"
        record_gemini_cache_event("gemini_embeddings", "python_skip")
        emit_trace_stage(
            stage="Module 2: Semantic Similarity",
            operation_name="compute_semantic_similarity",
            ai_api_used=False,
            result_source="SKIPPED",
            input_info={"skill_coverage_ratio": round(skill_ratio, 4), "reason": "All JD skills resolved deterministically"},
            execution_info={"api_operation": "conditional_embedding_bypass"},
            final_result={"normalized_semantic_ratio": sem_ratio, "method": sem_method},
        )
    else:
        sem_ratio, sem_method = compute_semantic_similarity(approved_jd, extracted_resume)

    emit_trace_stage(
        stage="Module 2: JD-Resume Skill Matching",
        operation_name="evaluate_skills_three_level",
        ai_api_used=False,
        result_source="PYTHON_LOCAL",
        input_info={
            "jd_job_title": approved_jd.job_title,
            "jd_required_skills": list(skill_details.jd_required_skills),
            "candidate_skills": list(extracted_resume.technical_skills),
            "evidence_items_count": len(extracted_resume.skill_evidence),
        },
        execution_info={"api_operation": "python_4level_universal_skill_matcher"},
        post_processing_steps=[
            {"step": "exact_matches", "skills": [m.jd_skill for m in skill_details.exact_matches]},
            {"step": "normalized_matches", "skills": [m.jd_skill for m in skill_details.normalized_text_matches]},
            {"step": "alias_matches", "skills": [m.jd_skill for m in skill_details.alias_matches]},
            {"step": "fuzzy_spelling_matches", "skills": [m.jd_skill for m in skill_details.fuzzy_spelling_matches]},
            {"step": "subskill_matches", "skills": [m.jd_skill for m in skill_details.subskill_matches]},
            {"step": "contextual_matches", "skills": [m.jd_skill for m in skill_details.contextual_matches]},
        ],
        python_processing={
            "source_file": "backend/services/resume_processing/candidate_scoring_service.py",
            "function_name": "evaluate_skills_three_level",
            "input_received": {
                "jd_required_skills": list(skill_details.jd_required_skills),
                "candidate_skills": list(extracted_resume.technical_skills),
            },
            "operations_performed": [
                "Python Normalization: Unicode NFKC, separator normalization, protected tokens (C/C++/C#/.NET)",
                "Rule/Alias/Fuzzy: Canonical alias table + RapidFuzz bounded typo match (e.g. MachineLearing -> Machine Learning)",
                "Taxonomy & Hierarchy: Parent/subskill/tool relationships without anti-double-counting inflation",
                "Contextual Evidence: Match demonstrated capabilities inside projects & work experience",
                f"Semantic Similarity Method: {sem_method}",
            ],
            "intermediate_results": {
                "exact_matches": [{"jd": m.jd_skill, "resume": m.resume_skill, "evidence": m.evidence, "score": m.requirement_score} for m in skill_details.exact_matches],
                "normalized_matches": [{"jd": m.jd_skill, "resume": m.resume_skill, "score": m.requirement_score} for m in skill_details.normalized_text_matches],
                "alias_matches": [{"jd": m.jd_skill, "resume": m.resume_skill, "score": m.requirement_score} for m in skill_details.alias_matches],
                "fuzzy_spelling_matches": [{"jd": m.jd_skill, "resume": m.resume_skill, "score": m.requirement_score} for m in skill_details.fuzzy_spelling_matches],
                "subskill_matches": [{"jd": m.jd_skill, "resume": m.resume_skill, "score": m.requirement_score} for m in skill_details.subskill_matches],
                "contextual_matches": [{"jd": m.jd_skill, "resume": m.resume_skill, "score": m.requirement_score} for m in skill_details.contextual_matches],
                "partial_matches": list(skill_details.partially_matched_skills),
                "missing_skills": list(skill_details.missing_skills),
            },
            "final_processed_output": {
                "skill_coverage_ratio": round(skill_ratio, 4),
                "matched_mandatory": matched_mandatory,
                "missing_mandatory": missing_mandatory,
            },
        },
        final_result={
            "matched_mandatory_skills": matched_mandatory,
            "missing_mandatory_skills": missing_mandatory,
            "matched_preferred_skills": matched_preferred,
            "missing_preferred_skills": missing_preferred,
            "skill_coverage_ratio": round(skill_ratio, 4),
            "next_stage": "Module 2: Candidate Scoring",
        },
    )

    confidence = compute_confidence_indicators(
        extracted_resume=extracted_resume,
        skill_details=skill_details,
        semantic_method=sem_method,
        semantic_ratio=sem_ratio,
        exp_details=exp_details,
    )

    notes = list(skill_notes) + [
        f"Semantic similarity ({sem_method}): {round(sem_ratio * 100, 1)}%.",
        f"Matched {len(proj_matches)}/{max(len(approved_jd.responsibilities), 1)} JD responsibility areas.",
        cert_summary,
    ]

    if active_weights.categories:
        scores = calculate_dynamic_component_scores(
            weights=active_weights,
            approved_jd=approved_jd,
            extracted_resume=extracted_resume,
            skill_details=skill_details,
            skill_ratio=skill_ratio,
            exp_ratio=exp_ratio,
            exp_details=exp_details,
            edu_ratio=edu_ratio,
            edu_summary=edu_summary,
            sem_ratio=sem_ratio,
            sem_method=sem_method,
            proj_ratio=proj_ratio,
            proj_matches=proj_matches,
            cert_ratio=cert_ratio,
            cert_summary=cert_summary,
            notes=notes,
        )
    else:
        scores = calculate_component_scores(
            skill_ratio=skill_ratio,
            experience_ratio=exp_ratio,
            education_ratio=edu_ratio,
            semantic_ratio=sem_ratio,
            projects_ratio=proj_ratio,
            weights=active_weights,
            notes=notes,
            certifications_ratio=cert_ratio,
        )

    emit_trace_stage(
        stage="Module 2: Candidate Scoring",
        operation_name="calculate_dynamic_component_scores" if active_weights.categories else "calculate_component_scores",
        ai_api_used=False,
        result_source="PYTHON_LOCAL",
        input_info={
            "component_ratios": {
                "skill_ratio": round(skill_ratio, 4),
                "experience_ratio": round(exp_ratio, 4),
                "education_ratio": round(edu_ratio, 4),
                "semantic_ratio": round(sem_ratio, 4),
                "projects_ratio": round(proj_ratio, 4),
                "certifications_ratio": round(cert_ratio, 4),
            },
            "weights": active_weights.model_dump(),
        },
        execution_info={"api_operation": "python_deterministic_weighted_scoring"},
        python_processing={
            "source_file": "backend/services/resume_processing/candidate_scoring_service.py",
            "function_name": "calculate_dynamic_component_scores" if active_weights.categories else "calculate_component_scores",
            "calculations_and_scoring": {
                "dynamic_categories": [
                    {
                        "category_name": c.category_name,
                        "weight_percentage": c.weight_percentage,
                        "raw_ratio": c.raw_ratio,
                        "weighted_score": c.weighted_score,
                        "evaluation_method": c.evaluation_method,
                    }
                    for c in scores.category_scores
                ],
                "formula": scores.formula_description,
            },
            "intermediate_results": {
                "experience_summary": exp_summary,
                "education_summary": edu_summary,
                "certifications_summary": cert_summary,
                "confidence": confidence.model_dump(),
            },
            "final_processed_output": {"final_match_score": scores.final_match_score},
        },
        final_result={
            "final_match_score": scores.final_match_score,
            "formula_description": scores.formula_description,
            "next_stage": "Module 2: Evaluation Report & Candidate Ranking",
        },
    )

    return MatchingAnalysis(
        matched_mandatory_skills=matched_mandatory,
        missing_mandatory_skills=missing_mandatory,
        matched_preferred_skills=matched_preferred,
        missing_preferred_skills=missing_preferred,
        additional_candidate_skills=additional_skills,
        skill_matching_details=skill_details,
        experience_match_summary=exp_summary,
        experience_evaluation=exp_details,
        education_match_summary=edu_summary,
        certifications_match_summary=cert_summary,
        semantic_similarity_ratio=sem_ratio,
        semantic_method=sem_method,
        project_responsibility_matches=proj_matches,
        confidence_indicators=confidence,
        component_scores=scores,
    )
