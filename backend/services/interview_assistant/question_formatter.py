"""Formatting and normalization utilities for separated Common JD and Candidate-Specific questions."""

import re

from schemas.interview_schema import (
    CandidateQuestionCategory,
    CandidateSpecificDistributionConfig,
    CandidateSpecificQuestion,
    CommonJDQuestion,
    DifficultyLevel,
    GeminiCandidateQuestionsPayload,
    GeminiCommonJDQuestionsPayload,
)
from schemas.resume_schema import ProjectEntry

_CANDIDATE_CATEGORY_ORDER: tuple[CandidateQuestionCategory, ...] = (
    "Resume-Based",
    "Project-Based",
)


def normalize_difficulty(raw_difficulty: str) -> DifficultyLevel:
    """Normalize difficulty string to Easy, Medium, or Hard."""
    low = (raw_difficulty or "").strip().lower()
    if "easy" in low or "basic" in low or "junior" in low:
        return "Easy"
    if "hard" in low or "advanced" in low or "senior" in low or "deep" in low:
        return "Hard"
    return "Medium"


def normalize_candidate_category(
    raw_category: str, *, has_projects: bool
) -> CandidateQuestionCategory:
    """Normalize candidate question categories strictly onto Resume-Based or Project-Based."""
    low = re.sub(r"[^a-z]+", " ", (raw_category or "").lower()).strip()
    if "project" in low:
        return "Project-Based" if has_projects else "Resume-Based"
    return "Resume-Based"


def _match_known_project(
    raw_project: str | None,
    resume_projects: list[ProjectEntry],
) -> str | None:
    """Ensure related_project matches an actual project listed on the candidate's resume."""
    if not resume_projects or not raw_project:
        return None
    cleaned = raw_project.strip()
    if not cleaned or cleaned.lower() in ("none", "null", "n/a", "na", "-"):
        return None
    known = [p.project_name.strip() for p in resume_projects if p.project_name and p.project_name.strip()]
    for kp in known:
        if kp.lower() == cleaned.lower():
            return kp
    for kp in known:
        if kp.lower() in cleaned.lower() or cleaned.lower() in kp.lower():
            return kp
    return None


def _clean_optional_scalar(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(str(value).split()).strip()
    if not cleaned or cleaned.lower() in ("none", "null", "n/a", "na", "-"):
        return None
    return cleaned


def _clean_text_list(items: list[str], *, limit: int) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = " ".join(str(raw or "").split()).strip()
        if not s:
            continue
        key = s.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(s)
        if len(cleaned) >= limit:
            break
    return cleaned


def _question_dedupe_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def format_and_validate_common_jd_questions(
    payload: GeminiCommonJDQuestionsPayload,
    target_questions: int = 12,
) -> tuple[list[CommonJDQuestion], dict[str, int], list[str]]:
    """Normalize, deduplicate, and group Option 1 Common JD-Based interview questions by topic."""
    items: list[CommonJDQuestion] = []
    seen_questions: set[str] = set()
    warnings: list[str] = []

    for raw in payload.questions:
        q_text = " ".join((raw.question or "").split()).strip()
        if len(q_text) < 8:
            continue
        dkey = _question_dedupe_key(q_text)
        if dkey in seen_questions:
            continue
        seen_questions.add(dkey)

        topic = " ".join((raw.topic or "").split()).strip()
        if not topic or topic.lower() in ("none", "null", "n/a"):
            topic = "Role Technical Concepts"

        items.append(
            CommonJDQuestion(
                question_id=len(items) + 1,
                question=q_text,
                topic=topic,
                difficulty=normalize_difficulty(raw.difficulty),
                related_skill=_clean_optional_scalar(raw.related_skill),
                expected_answer_points=_clean_text_list(raw.expected_answer_points, limit=5),
                follow_up_questions=_clean_text_list(raw.follow_up_questions, limit=3),
            )
        )

    # Sort cleanly by topic while preserving original within-topic order, then renumber 1..N
    topic_order: list[str] = []
    for item in items:
        if item.topic not in topic_order:
            topic_order.append(item.topic)
    order_map = {t: idx for idx, t in enumerate(topic_order)}
    items.sort(key=lambda q: order_map.get(q.topic, 999))

    final_items: list[CommonJDQuestion] = []
    topic_counts: dict[str, int] = {}
    for idx, q in enumerate(items, start=1):
        topic_counts[q.topic] = topic_counts.get(q.topic, 0) + 1
        final_items.append(q.model_copy(update={"question_id": idx}))

    if len(final_items) < max(5, target_questions - 4):
        warnings.append(
            f"Generated {len(final_items)} common JD question(s), fewer than the target {target_questions}."
        )

    return final_items, topic_counts, warnings


def format_and_validate_candidate_questions(
    payload: GeminiCandidateQuestionsPayload,
    resume_projects: list[ProjectEntry],
    distribution: CandidateSpecificDistributionConfig,
    *,
    excluded_questions: list[str] | None = None,
) -> tuple[list[CandidateSpecificQuestion], dict[str, int], list[str]]:
    """Normalize, deduplicate (including against Common JD questions), and validate Option 2 questions."""
    has_projects = bool(resume_projects)
    items: list[CandidateSpecificQuestion] = []
    seen_questions: set[str] = set()
    excluded_keys = {
        _question_dedupe_key(q) for q in (excluded_questions or []) if _question_dedupe_key(q)
    }
    warnings: list[str] = []

    for raw in payload.questions:
        q_text = " ".join((raw.question or "").split()).strip()
        if len(q_text) < 8:
            continue
        dkey = _question_dedupe_key(q_text)
        if dkey in seen_questions or dkey in excluded_keys:
            continue
        seen_questions.add(dkey)

        cat = normalize_candidate_category(raw.category, has_projects=has_projects)
        matched_project = (
            _match_known_project(raw.related_project, resume_projects)
            if (has_projects and cat == "Project-Based")
            else None
        )
        if cat == "Project-Based" and matched_project is None:
            if len(resume_projects) == 1 and resume_projects[0].project_name:
                matched_project = resume_projects[0].project_name.strip()
            else:
                cat = "Resume-Based"
                matched_project = None

        items.append(
            CandidateSpecificQuestion(
                question_id=len(items) + 1,
                question=q_text,
                category=cat,
                difficulty=normalize_difficulty(raw.difficulty),
                related_skill=_clean_optional_scalar(raw.related_skill),
                related_project=matched_project if cat == "Project-Based" else None,
                expected_answer_points=_clean_text_list(raw.expected_answer_points, limit=5),
                follow_up_questions=_clean_text_list(raw.follow_up_questions, limit=3),
            )
        )

    order_index = {cat: idx for idx, cat in enumerate(_CANDIDATE_CATEGORY_ORDER)}
    items.sort(key=lambda q: order_index.get(q.category, 99))

    final_items: list[CandidateSpecificQuestion] = []
    counts: dict[str, int] = {cat: 0 for cat in _CANDIDATE_CATEGORY_ORDER}
    for idx, q in enumerate(items, start=1):
        counts[q.category] = counts.get(q.category, 0) + 1
        final_items.append(q.model_copy(update={"question_id": idx}))

    if len(final_items) < max(4, distribution.target_total_questions - 4):
        warnings.append(
            f"Generated {len(final_items)} candidate-specific question(s), fewer than the target "
            f"{distribution.target_total_questions}, due to limited available candidate details."
        )

    return final_items, counts, warnings
