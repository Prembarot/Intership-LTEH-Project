"""Pydantic schemas for Gemini candidate evaluation reports, ranking, and HR shortlisting."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from schemas.matching_schema import (
    ComponentScoreBreakdown,
    ConfidenceIndicators,
    DynamicCategoryScore,
    ExperienceEvaluationDetails,
    MatchingAnalysis,
    SkillMatchItem,
    SkillMatchingDetails,
)
from schemas.resume_schema import ExtractedResume, ExtractionQualityInfo
from schemas.upload_schema import TEMPORARY_STORAGE_NOTICE, JobStatus

AIRecommendation = Literal[
    "Strong Match",
    "Good Match",
    "Moderate Match",
    "Low Match",
    "Lower Match",
]
HRDecisionType = Literal["Shortlist", "Reject", "Keep for Review"]


class EvidenceClaimDistinction(BaseModel):
    """Separates resume facts from AI interpretations and unverified gaps."""

    facts_in_resume: list[str] = Field(default_factory=list)
    ai_interpretations: list[str] = Field(default_factory=list)
    missing_or_unverified: list[str] = Field(default_factory=list)


class GeminiEvaluationNarrative(BaseModel):
    """Structured schema for Gemini's evidence-based candidate evaluation text."""

    technical_skills_analysis: str
    experience_analysis: str
    education_analysis: str
    relevant_projects: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    potential_gaps: list[str] = Field(default_factory=list)
    relevant_resume_evidence: list[str] = Field(default_factory=list)
    evidence_breakdown: EvidenceClaimDistinction
    gemini_evaluation_summary: str


class CandidateEvaluationReport(BaseModel):
    """Complete candidate evaluation report combining Python scores and Gemini analysis."""

    candidate_id: str
    job_id: str
    batch_id: str = ""
    jd_title: str = ""
    filename: str
    candidate_info: dict[str, Any]
    overall_matching_score: float = Field(..., ge=0.0, le=100.0)
    technical_skills_analysis: str
    experience_analysis: str
    education_analysis: str
    relevant_projects: list[str] = Field(default_factory=list)
    matching_skills: list[str] = Field(default_factory=list)
    partially_matched_skills: list[SkillMatchItem] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    missing_mandatory_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    certifications_analysis: str = ""
    experience_evaluation: ExperienceEvaluationDetails = Field(
        default_factory=ExperienceEvaluationDetails
    )
    hr_verification_areas: list[str] = Field(default_factory=list)
    skill_matching_details: SkillMatchingDetails = Field(
        default_factory=SkillMatchingDetails
    )
    extraction_quality: ExtractionQualityInfo = Field(
        default_factory=ExtractionQualityInfo
    )
    confidence_indicators: ConfidenceIndicators = Field(
        default_factory=ConfidenceIndicators
    )
    ai_narrative_generated: bool = False
    narrative_mode: Literal["deterministic_python", "on_demand_gemini", "fallback_python"] = "deterministic_python"
    narrative_fallback_used: bool = False
    evaluation_warnings: list[str] = Field(default_factory=list)
    skill_coverage_summary: str = ""
    strengths: list[str] = Field(default_factory=list)
    potential_gaps: list[str] = Field(default_factory=list)
    relevant_resume_evidence: list[str] = Field(default_factory=list)
    evidence_breakdown: EvidenceClaimDistinction
    gemini_evaluation_summary: str
    ai_recommendation: AIRecommendation
    component_scores: ComponentScoreBreakdown


class HRDecisionRequest(BaseModel):
    """Request body for recording an HR worker's human-in-the-loop candidate decision."""

    decision: HRDecisionType
    override_reason: str = Field(default="", max_length=1000)
    worker_identifier: str | None = Field(default=None, max_length=120)


class HRDecisionRecord(BaseModel):
    """Temporary session record of an HR decision kept separate from AI recommendation."""

    candidate_id: str
    ai_recommendation: AIRecommendation | Literal["Not Evaluated"]
    ai_matching_score: float | None = None
    hr_decision: HRDecisionType
    is_manual_override: bool
    override_reason: str = ""
    decision_timestamp: str
    worker_identifier: str | None = None


class CandidateSummaryItem(BaseModel):
    """Ranked candidate row (for completed resumes) or failed task entry."""

    rank: int | None = None
    candidate_id: str
    job_id: str
    filename: str
    candidate_name: str | None = None
    email: str | None = None
    match_score: float | None = None
    category_scores: list[DynamicCategoryScore] = Field(default_factory=list)
    matching_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    ai_recommendation: AIRecommendation | Literal["Not Evaluated"] | None = None
    processing_status: JobStatus
    hr_decision: HRDecisionRecord | None = None
    error_message: str | None = None


class BatchCandidatesResponse(BaseModel):
    """API response returned by GET /api/v1/resumes/batches/{batch_id}/candidates."""

    success: Literal[True] = True
    temporary_notice: str = TEMPORARY_STORAGE_NOTICE
    batch_id: str
    jd_title: str
    total_candidates: int
    ranked_candidates: list[CandidateSummaryItem] = Field(default_factory=list)
    failed_candidates: list[CandidateSummaryItem] = Field(default_factory=list)
    pending_or_processing: list[CandidateSummaryItem] = Field(default_factory=list)


class CandidateDetailResponse(BaseModel):
    """API response returned by GET /api/v1/resumes/candidates/{candidate_id}."""

    success: Literal[True] = True
    temporary_notice: str = TEMPORARY_STORAGE_NOTICE
    candidate_id: str
    job_id: str
    batch_id: str
    filename: str
    processing_status: JobStatus
    error_message: str | None = None
    extracted_resume: ExtractedResume | None = None
    matching_analysis: MatchingAnalysis | None = None
    hr_decision: HRDecisionRecord | None = None


class CandidateReportResponse(BaseModel):
    """API response returned by GET /api/v1/resumes/candidates/{candidate_id}/report."""

    success: Literal[True] = True
    temporary_notice: str = TEMPORARY_STORAGE_NOTICE
    report: CandidateEvaluationReport
    hr_decision: HRDecisionRecord | None = None


class AuditTrailEntry(BaseModel):
    """Structured audit trail entry for matching evaluations and HR shortlisting decisions."""

    timestamp: str
    event_type: Literal["matching_evaluated", "ai_narrative_requested", "hr_decision"]
    batch_id: str = ""
    candidate_id: str = ""
    actor: str = "system"
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class HRDecisionResponse(BaseModel):
    """API response returned by POST /api/v1/resumes/candidates/{candidate_id}/decision."""

    success: Literal[True] = True
    message: str
    temporary_notice: str = TEMPORARY_STORAGE_NOTICE
    decision: HRDecisionRecord
