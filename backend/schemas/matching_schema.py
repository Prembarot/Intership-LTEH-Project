"""Pydantic schemas for controlled 4-level universal skill matching and Python scoring."""

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


def normalize_category_name_key(name: str) -> str:
    """Normalize a worker-defined category name for deduplication without altering display name."""
    cleaned = re.sub(r"[^a-z0-9]+", " ", (name or "").strip().lower()).strip()
    words = []
    for w in cleaned.split():
        # Normalize simple plurals (skills -> skill, projects -> project) except short technical terms
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        words.append(w)
    return " ".join(words)

SkillMatchType = Literal[
    "exact",
    "normalized_text",
    "alias",
    "fuzzy_spelling",
    "subskill",
    "contextual",
    "partial_related",
    "uncertain",
]
MatchClassification = Literal[
    "exact_match",
    "alias_match",
    "normalized_text_match",
    "fuzzy_spelling_match",
    "subskill_match",
    "contextual_match",
    "partial_related_match",
    "uncertain_match",
    "no_match",
]
ValidationStatus = Literal["validated", "needs_review", "unverified", "rejected"]
EvidenceClassification = Literal[
    "A_listed",
    "B_demonstrated",
    "C_inferred_context",
    "D_no_evidence",
    "E_insufficient_info",
]
TaxonomyRelationType = Literal[
    "exact",
    "normalized_text",
    "alias",
    "fuzzy_spelling",
    "subskill",
    "related_skill",
    "tool",
    "methodology",
    "certification",
    "contextual",
    "none",
]


class SkillScoringConfig(BaseModel):
    """Configurable requirement-level credits, fuzzy thresholds, and anti-double-counting."""

    exact_credit: float = Field(default=1.0, ge=0.0, le=1.0)
    normalized_text_credit: float = Field(default=1.0, ge=0.0, le=1.0)
    alias_credit: float = Field(default=1.0, ge=0.0, le=1.0)
    fuzzy_spelling_base_credit: float = Field(default=0.85, ge=0.0, le=1.0)
    fuzzy_spelling_max_credit: float = Field(default=0.92, ge=0.0, le=1.0)
    fuzzy_short_threshold: float = Field(default=0.85, ge=0.5, le=1.0)
    fuzzy_long_threshold: float = Field(default=0.86, ge=0.5, le=1.0)
    fuzzy_uncertain_min: float = Field(default=0.78, ge=0.5, le=1.0)
    subskill_strong_min: float = Field(default=0.70, ge=0.0, le=1.0)
    subskill_strong_max: float = Field(default=0.90, ge=0.0, le=1.0)
    subskill_single_tool_cap: float = Field(default=0.55, ge=0.0, le=1.0)
    related_skill_credit: float = Field(default=0.35, ge=0.0, le=1.0)
    certification_only_cap: float = Field(default=0.45, ge=0.0, le=1.0)
    contextual_min: float = Field(default=0.40, ge=0.0, le=1.0)
    contextual_max: float = Field(default=0.70, ge=0.0, le=1.0)
    reused_evidence_discount: float = Field(default=0.35, ge=0.0, le=1.0)
    listed_only_strength: float = Field(default=0.55, ge=0.0, le=1.0)
    single_demo_strength: float = Field(default=0.85, ge=0.0, le=1.0)
    multi_demo_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    partial_framework_credit: float = Field(default=0.35, ge=0.0, le=1.0)


class TaxonomyRelationshipSuggestion(BaseModel):
    """Suggested taxonomy link surfaced when encountering unfamiliar JD terminology."""

    parent_skill: str
    candidate_evidence: str
    suggested_relation: TaxonomyRelationType = "contextual"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    status: Literal["pending_validation"] = "pending_validation"
    reason: str = ""


class DynamicScoringCategory(BaseModel):
    """Single worker-defined scoring category and weight percentage."""

    category_name: str = Field(..., min_length=1)
    weight: float = Field(..., gt=0.0, le=100.0)

    @model_validator(mode="before")
    @classmethod
    def _clean_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            cleaned = dict(data)
            name = cleaned.get("category_name")
            if isinstance(name, str):
                cleaned["category_name"] = " ".join(name.split())
            return cleaned
        return data

    @model_validator(mode="after")
    def _check_non_empty_name(self) -> "DynamicScoringCategory":
        if not self.category_name.strip():
            raise ValueError("Category name cannot be empty.")
        if not re.search(r"[a-zA-Z]{2,}", self.category_name):
            raise ValueError(
                f"Category name '{self.category_name}' must contain a meaningful competency name."
            )
        return self


class ScoringWeights(BaseModel):
    """Dynamic worker-configured scoring weights (minimum 5 categories summing to 100.0%)."""

    categories: list[DynamicScoringCategory] = Field(default_factory=list)
    technical_skills: float = Field(default=40.0, ge=0.0, le=100.0)
    experience: float = Field(default=20.0, ge=0.0, le=100.0)
    education: float = Field(default=10.0, ge=0.0, le=100.0)
    semantic_similarity: float = Field(default=15.0, ge=0.0, le=100.0)
    projects_and_responsibilities: float = Field(default=10.0, ge=0.0, le=100.0)
    certifications_and_additional: float = Field(default=5.0, ge=0.0, le=100.0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_dynamic_and_legacy_inputs(cls, data: Any) -> Any:
        """Accept dynamic categories list/object or legacy weight mappings and enforce validity."""
        if isinstance(data, list):
            data = {"categories": data}
        if not isinstance(data, dict):
            return data

        merged = dict(data)
        if "categories" in merged:
            raw_cats = merged["categories"]
            if not isinstance(raw_cats, list):
                raise ValueError("Scoring categories must be provided as a list.")
            if len(raw_cats) < 5:
                raise ValueError(
                    f"At least 5 scoring categories are required (received {len(raw_cats)})."
                )
            # Zero legacy defaults internally when pure dynamic categories govern scoring
            for k in (
                "technical_skills",
                "experience",
                "education",
                "semantic_similarity",
                "projects_and_responsibilities",
                "certifications_and_additional",
            ):
                merged.setdefault(k, 0.0)
            return merged

        legacy_keys = (
            "technical_skills",
            "experience",
            "education",
            "semantic_similarity",
            "projects_and_responsibilities",
            "certifications_and_additional",
        )
        # If worker passed custom key->weight dict or partial dict, convert/validate cleanly
        if merged and not any(k in merged for k in legacy_keys):
            cats = [
                {"category_name": str(k).strip(), "weight": v}
                for k, v in merged.items()
            ]
            if len(cats) < 5:
                raise ValueError(
                    f"At least 5 scoring categories are required (received {len(cats)})."
                )
            return {
                "categories": cats,
                "technical_skills": 0.0,
                "experience": 0.0,
                "education": 0.0,
                "semantic_similarity": 0.0,
                "projects_and_responsibilities": 0.0,
                "certifications_and_additional": 0.0,
            }

        if any(k in merged for k in legacy_keys) and "certifications_and_additional" not in merged:
            merged["certifications_and_additional"] = 0.0
        return merged

    @model_validator(mode="after")
    def validate_weights_sum(self) -> "ScoringWeights":
        if self.categories:
            if len(self.categories) < 5:
                raise ValueError(
                    f"At least 5 scoring categories are required (got {len(self.categories)})."
                )
            seen: dict[str, str] = {}
            total = 0.0
            for cat in self.categories:
                key = normalize_category_name_key(cat.category_name)
                if key in seen:
                    raise ValueError(
                        f"Duplicate or conflicting scoring category '{cat.category_name}' conflicts with '{seen[key]}'."
                    )
                seen[key] = cat.category_name
                total += cat.weight
            if abs(total - 100.0) > 0.01:
                raise ValueError(
                    f"Scoring weights must sum to 100.0% (currently {total:.2f}%)."
                )
            return self

        total = (
            self.technical_skills
            + self.experience
            + self.education
            + self.semantic_similarity
            + self.projects_and_responsibilities
            + self.certifications_and_additional
        )
        if abs(total - 100.0) > 0.01:
            raise ValueError(
                f"Scoring weights must sum to 100.0 (got {total:.2f})."
            )
        return self

    @classmethod
    def for_job_category(cls, job_title: str, jd_context: str = "") -> "ScoringWeights":
        """Internal programmatic baseline for unit scoring calls when no HTTP weights apply."""
        combined = f"{job_title} {jd_context}".lower()
        if any(k in combined for k in ("safety", "hse", "ehs", "qa", "quality", "audit", "finance", "accountant", "cfa", "nebosh")):
            return cls(
                technical_skills=35.0,
                experience=20.0,
                education=10.0,
                semantic_similarity=15.0,
                projects_and_responsibilities=10.0,
                certifications_and_additional=10.0,
            )
        if any(k in combined for k in ("manager", "lead", "director", "head", "principal", "architect")):
            return cls(
                technical_skills=35.0,
                experience=25.0,
                education=10.0,
                semantic_similarity=15.0,
                projects_and_responsibilities=10.0,
                certifications_and_additional=5.0,
            )
        return cls()


CategoryEvaluationStrategy = Literal[
    "ats_score",
    "skills_coverage",
    "mandatory_skills",
    "preferred_skills",
    "experience_depth",
    "relevant_experience",
    "total_experience",
    "education_credentials",
    "semantic_alignment",
    "projects_execution",
    "certifications_compliance",
    "internships",
    "soft_communication",
    "soft_leadership",
    "problem_solving",
    "research_experience",
    "project_management",
    "domain_knowledge",
    "custom_hybrid_evidence",
    "ambiguous",
]


class CategoryInterpretationSpec(BaseModel):
    """Structured interpretation of one worker-defined scoring category against the JD."""

    category_name: str
    normalized_name: str = ""
    competency_meaning: str = ""
    relevant_jd_requirements: list[str] = Field(default_factory=list)
    resume_evidence_signals: list[str] = Field(default_factory=list)
    evaluation_strategy: CategoryEvaluationStrategy = "custom_hybrid_evidence"
    is_ambiguous: bool = False
    clarification_question: str = ""
    interpretation_source: Literal["python_semantic", "gemini_interpreted", "jd_fallback"] = "python_semantic"


class GeminiCategoryInterpretationList(BaseModel):
    """Structured Gemini response interpreting unfamiliar worker scoring categories."""

    interpretations: list[CategoryInterpretationSpec] = Field(default_factory=list)


class GeminiCustomCategoryEvalItem(BaseModel):
    """Evidence-grounded Gemini assessment for one custom worker category (capped & validated in Python)."""

    category_name: str
    obtained_percentage: float = Field(..., ge=0.0, le=100.0)
    matching_evidence: list[str] = Field(default_factory=list)
    relevant_jd_requirements: list[str] = Field(default_factory=list)
    missing_or_weak_evidence: list[str] = Field(default_factory=list)
    explanation: str = ""
    confidence_level: Literal["High", "Medium", "Low"] = "Medium"


class GeminiCustomCategoryEvalBatch(BaseModel):
    """Batch structured Gemini response evaluating custom worker categories for a single resume."""

    evaluations: list[GeminiCustomCategoryEvalItem] = Field(default_factory=list)


class DynamicCategoryScore(BaseModel):
    """Evaluated score breakdown for a single worker-configured category."""

    category_name: str
    normalized_name: str = ""
    weight_percentage: float = Field(..., ge=0.0, le=100.0)
    raw_ratio: float = Field(..., ge=0.0, le=1.0)
    category_score: float = Field(default=0.0, ge=0.0, le=100.0)
    weighted_score: float = Field(..., ge=0.0, le=100.0)
    max_score: float = Field(default=0.0, ge=0.0, le=100.0)
    evaluation_method: str
    category_interpretation: str = ""
    matching_evidence: list[str] = Field(default_factory=list)
    relevant_jd_requirements: list[str] = Field(default_factory=list)
    missing_or_weak_evidence: list[str] = Field(default_factory=list)
    explanation: str = ""
    confidence_level: Literal["High", "Medium", "Low"] = "Medium"

    @model_validator(mode="after")
    def _populate_derived_fields(self) -> "DynamicCategoryScore":
        if not self.normalized_name:
            self.normalized_name = normalize_category_name_key(self.category_name)
        if self.category_score == 0.0 and self.raw_ratio > 0.0:
            self.category_score = round(self.raw_ratio * 100.0, 2)
        if self.max_score == 0.0 and self.weight_percentage > 0.0:
            self.max_score = self.weight_percentage
        return self


_MATCH_TYPE_TO_CLASSIFICATION: dict[str, MatchClassification] = {
    "exact": "exact_match",
    "normalized_text": "normalized_text_match",
    "alias": "alias_match",
    "fuzzy_spelling": "fuzzy_spelling_match",
    "subskill": "subskill_match",
    "contextual": "contextual_match",
    "partial_related": "partial_related_match",
    "uncertain": "uncertain_match",
}


class SkillMatchItem(BaseModel):
    """Structured skill comparison record linking JD requirement to traceable resume evidence."""

    jd_skill: str
    resume_skill: str
    normalized_jd_skill: str = ""
    normalized_resume_skill: str = ""
    match_type: SkillMatchType
    match_classification: MatchClassification | None = None
    relationship_type: TaxonomyRelationType = "exact"
    evidence_classification: EvidenceClassification = "A_listed"
    validation_status: ValidationStatus = "validated"
    similarity_score: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence: str
    section: str = "Resume"
    supporting_evidence_items: list[str] = Field(default_factory=list)
    evidence_sources: list[str] = Field(default_factory=list)
    explanation: str = ""
    is_mandatory: bool = True
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    requirement_score: float = Field(default=100.0, ge=0.0, le=100.0)
    credit_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    evidence_strength: float = Field(default=1.0, ge=0.0, le=1.0)
    is_partial_match: bool = False
    partial_match_reason: str = ""
    experience_years_evidenced: float | None = Field(default=None, ge=0.0)
    page_reference: int | None = Field(default=None, ge=1)
    shared_evidence_adjusted: bool = False

    @model_validator(mode="after")
    def _ensure_classification(self) -> "SkillMatchItem":
        if self.match_classification is None:
            if self.evidence_classification == "D_no_evidence":
                self.match_classification = "no_match"
            else:
                self.match_classification = _MATCH_TYPE_TO_CLASSIFICATION.get(
                    self.match_type, "uncertain_match"
                )
        return self


class ExperienceEvaluationDetails(BaseModel):
    """Transparent experience comparison with supporting evidence and uncertainty."""

    required_relevant_experience: str = ""
    required_total_experience: str = ""
    identified_relevant_experience_years: float | None = None
    identified_total_experience_years: float | None = None
    full_time_experience_years: float | None = None
    internship_experience_years: float = 0.0
    overlapping_periods_detected: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    experience_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class ConfidenceIndicators(BaseModel):
    """Separate reliability & evidence-completeness indicators (distinct from match score)."""

    extraction_quality_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    skill_matching_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    semantic_matching_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    overall_evidence_completeness: float = Field(default=1.0, ge=0.0, le=1.0)
    requires_manual_hr_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)


class JDInterpretedRequirements(BaseModel):
    """Structured decomposition of compound and categorized JD requirements."""

    mandatory_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    optional_skills: list[str] = Field(default_factory=list)
    subskills_extracted: list[str] = Field(default_factory=list)
    practical_competencies: list[str] = Field(default_factory=list)
    domain_knowledge: list[str] = Field(default_factory=list)
    tools_and_frameworks: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    educational_qualifications: list[str] = Field(default_factory=list)


class SkillMatchingDetails(BaseModel):
    """Comprehensive skill comparison keeping exact, normalized, alias, fuzzy, subskill, contextual, and partial separate."""

    jd_required_skills: list[str] = Field(default_factory=list)
    resume_extracted_skills: list[str] = Field(default_factory=list)
    matched_skills: list[SkillMatchItem] = Field(default_factory=list)
    partially_matched_skills: list[SkillMatchItem] = Field(default_factory=list)
    exact_matches: list[SkillMatchItem] = Field(default_factory=list)
    normalized_text_matches: list[SkillMatchItem] = Field(default_factory=list)
    alias_matches: list[SkillMatchItem] = Field(default_factory=list)
    fuzzy_spelling_matches: list[SkillMatchItem] = Field(default_factory=list)
    subskill_matches: list[SkillMatchItem] = Field(default_factory=list)
    contextual_matches: list[SkillMatchItem] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    uncertain_skills: list[SkillMatchItem] = Field(default_factory=list)
    requirement_evaluations: list[SkillMatchItem] = Field(default_factory=list)
    taxonomy_suggestions: list[TaxonomyRelationshipSuggestion] = Field(default_factory=list)
    interpreted_requirements: JDInterpretedRequirements = Field(
        default_factory=JDInterpretedRequirements
    )
    skill_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    double_counting_adjustments: list[str] = Field(default_factory=list)


class ComponentScoreBreakdown(BaseModel):
    """Normalized Python-calculated component scores and final weighted total."""

    technical_skills_score: float = Field(default=0.0, ge=0.0)
    experience_score: float = Field(default=0.0, ge=0.0)
    education_score: float = Field(default=0.0, ge=0.0)
    semantic_similarity_score: float = Field(default=0.0, ge=0.0)
    projects_and_responsibilities_score: float = Field(default=0.0, ge=0.0)
    certifications_and_additional_score: float = Field(default=0.0, ge=0.0)
    category_scores: list[DynamicCategoryScore] = Field(default_factory=list)
    final_match_score: float = Field(..., ge=0.0, le=100.0)
    weights_used: ScoringWeights
    formula_description: str
    scoring_notes: list[str] = Field(default_factory=list)


class MatchingAnalysis(BaseModel):
    """Structured JD-vs-Resume matching comparison and Python scoring breakdown."""

    matched_mandatory_skills: list[str] = Field(default_factory=list)
    missing_mandatory_skills: list[str] = Field(default_factory=list)
    matched_preferred_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    additional_candidate_skills: list[str] = Field(default_factory=list)
    skill_matching_details: SkillMatchingDetails = Field(
        default_factory=SkillMatchingDetails
    )
    experience_match_summary: str
    experience_evaluation: ExperienceEvaluationDetails = Field(
        default_factory=ExperienceEvaluationDetails
    )
    education_match_summary: str
    certifications_match_summary: str = ""
    semantic_similarity_ratio: float = Field(..., ge=0.0, le=1.0)
    semantic_method: str
    project_responsibility_matches: list[str] = Field(default_factory=list)
    confidence_indicators: ConfidenceIndicators = Field(
        default_factory=ConfidenceIndicators
    )
    component_scores: ComponentScoreBreakdown
