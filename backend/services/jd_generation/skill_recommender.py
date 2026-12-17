"""Dedicated service for recommending role-specific skills via Google Gemini."""

import time

from pydantic import ValidationError

from schemas.jd_schema import SkillRecommendationList
from services.jd_generation.jd_generator import (
    JDGeneratorError,
    call_gemini_structured,
    emit_trace_stage,
    trace_ai_context,
)


def build_skill_recommendation_prompt(job_title: str) -> str:
    """Build a focused Gemini prompt to recommend 10-20 specific skills for a job title."""
    return f"""[ROLE & EXPERTISE]
You are a senior technical and enterprise HR recruiter specializing in competency mapping.

[INPUT]
Target Job Title: {job_title}

[TASK]
Recommend between 12 and 18 specific, industry-standard, highly relevant skills required for the target job title "{job_title}".

[CONSTRAINTS]
1. Recommend concrete tools, programming languages, frameworks, libraries, methodologies, platforms, or core domain competencies directly relevant to "{job_title}".
2. Do NOT include unrelated technologies from other professions.
3. Do NOT include vague personality traits (e.g., "Hardworking", "Team Player", "Fast Learner") or overly generic office tools unless truly essential to the role.
4. Do NOT include duplicate skills or near-identical phrasing variants.
5. Keep each skill concise (1 to 4 words).
6. Return ONLY valid JSON matching the requested schema.
"""


def recommend_skills(job_title: str) -> list[str]:
    """Call Gemini to recommend deduplicated, role-specific skills for a job title."""
    started = time.perf_counter()
    prompt = build_skill_recommendation_prompt(job_title)
    with trace_ai_context() as ai_cap:
        parsed_json = call_gemini_structured(
            prompt=prompt,
            response_schema=SkillRecommendationList,
            temperature=0.25,
        )

    try:
        validated = SkillRecommendationList.model_validate(parsed_json)
    except ValidationError as exc:
        raise JDGeneratorError(
            "Skill recommendation response did not match the required schema.",
            status_code=502,
        ) from exc

    # Deduplicate case-insensitively while preserving order and capping at 20 skills.
    unique_skills: list[str] = []
    seen_lower: set[str] = set()
    for skill in validated.recommended_skills:
        cleaned = skill.strip()
        if cleaned and cleaned.lower() not in seen_lower:
            unique_skills.append(cleaned)
            seen_lower.add(cleaned.lower())
        if len(unique_skills) >= 20:
            break

    if not unique_skills:
        raise JDGeneratorError(
            "No valid skills were returned for the provided job title.",
            status_code=502,
        )

    emit_trace_stage(
        stage="Module 1: Skill Recommendation",
        operation_name="recommend_skills",
        ai_api_used=True,
        result_source="LIVE_API",
        input_info={"job_title": job_title, "source": "internal_worker_form"},
        prompt_info={
            "rendered_prompt": prompt,
            "response_schema": "SkillRecommendationList",
            "temperature": 0.25,
        },
        execution_info={
            **ai_cap,
            "api_operation": "client.models.generate_content",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
        output_info={"raw_parsed_json": parsed_json},
        post_processing_steps=[
            {
                "step": "pydantic_validation_and_deduplication",
                "raw_count": len(validated.recommended_skills),
                "final_count": len(unique_skills),
            }
        ],
        final_result={
            "recommended_skills": unique_skills,
            "next_stage": "Module 1: JD Generation (worker selects/adds skills -> generate_job_description)",
        },
    )
    return unique_skills
