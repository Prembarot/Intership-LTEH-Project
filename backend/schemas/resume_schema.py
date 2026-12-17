"""Pydantic schemas for PDF inspection, extraction quality, and structured resume data."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

_UNAVAILABLE_PLACEHOLDERS = frozenset(
    {"", "n/a", "na", "none", "null", "not specified", "not provided", "unknown", "-"}
)


def _normalize_optional_scalar(value: object) -> str | None:
    """Represent missing or placeholder scalar fields consistently as None."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if cleaned.lower() in _UNAVAILABLE_PLACEHOLDERS:
        return None
    return cleaned


class PDFInspectionResult(BaseModel):
    """Result of per-page PDF/Word document inspection."""

    pdf_type: Literal["text_based", "scanned_or_image", "mixed"]
    document_format: Literal["pdf", "docx", "doc"] = "pdf"
    page_count: int = Field(..., ge=1)
    text_pages: list[int] = Field(default_factory=list)
    scanned_pages: list[int] = Field(default_factory=list)
    extracted_text: str = ""
    char_count: int = 0
    extraction_status: Literal["good", "partial", "insufficient", "scanned_fallback"] = "good"
    ocr_or_multimodal_required: bool = False
    is_corrupted_text: bool = False
    extraction_warnings: list[str] = Field(default_factory=list)
    missing_or_uncertain_sections: list[str] = Field(default_factory=list)


class ExtractionQualityInfo(BaseModel):
    """HR-visible extraction quality metadata attached to ExtractedResume & reports."""

    pdf_type: Literal["text_based", "scanned_or_image", "mixed"] = "text_based"
    document_format: Literal["pdf", "docx", "doc"] = "pdf"
    extraction_method: str = "pypdf_text_extraction"
    ocr_or_multimodal_required: bool = False
    extraction_status: str = "good"
    is_empty_extraction: bool = False
    page_count: int = 1
    char_count: int = 0
    extraction_warnings: list[str] = Field(default_factory=list)
    missing_or_uncertain_sections: list[str] = Field(default_factory=list)
    prompt_injection_detected: bool = False
    confidence_score: float = Field(default=1.0, ge=0.0, le=1.0)
    raw_text_preview: str = ""
    raw_text_full: str = ""


class EducationEntry(BaseModel):
    """Structured academic qualification extracted from a resume."""

    degree: str | None = None
    specialization: str | None = None
    institution: str | None = None
    graduation_year: str | None = None
    source_evidence: str | None = None

    @field_validator(
        "degree", "specialization", "institution", "graduation_year", "source_evidence",
        mode="before",
    )
    @classmethod
    def normalize_scalars(cls, value: object) -> str | None:
        return _normalize_optional_scalar(value)


class WorkExperienceEntry(BaseModel):
    """Structured work history entry extracted from a resume."""

    company_name: str | None = None
    job_title: str | None = None
    employment_duration: str | None = None
    duration_years: float | None = Field(default=None, ge=0.0)
    responsibilities: list[str] = Field(default_factory=list)
    source_evidence: str | None = None

    @field_validator(
        "company_name", "job_title", "employment_duration", "source_evidence",
        mode="before",
    )
    @classmethod
    def normalize_scalars(cls, value: object) -> str | None:
        return _normalize_optional_scalar(value)


class ProjectEntry(BaseModel):
    """Structured project entry extracted from a resume."""

    project_name: str | None = None
    description: str | None = None
    technologies_used: list[str] = Field(default_factory=list)
    candidate_contribution: str | None = None
    source_evidence: str | None = None

    @field_validator(
        "project_name", "description", "candidate_contribution", "source_evidence",
        mode="before",
    )
    @classmethod
    def normalize_scalars(cls, value: object) -> str | None:
        return _normalize_optional_scalar(value)


class ExtractedSkillEvidence(BaseModel):
    """Single extracted skill with evidence quote, resume section, usage context, and type."""

    original_skill_name: str
    normalized_skill_name: str = ""
    evidence: str
    section: str = "Technical Skills"
    evidence_type: Literal[
        "Explicit",
        "Listed",
        "Demonstrated",
        "Work Experience",
        "Project",
        "Certification",
        "Contextual",
    ] = "Explicit"
    context_of_usage: str = ""
    validated_in_text: bool = True


class TechnicalSkillsBreakdown(BaseModel):
    """Categorized technical skills found in the candidate resume."""

    programming_languages: list[str] = Field(default_factory=list)
    frameworks: list[str] = Field(default_factory=list)
    libraries: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)


class SourceEvidenceSections(BaseModel):
    """Direct resume quotes preserving source evidence per resume section."""

    education: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    general: list[str] = Field(default_factory=list)


class ExtractedResume(BaseModel):
    """Validated structured resume information extracted via Google Gemini."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    candidate_name: str | None = None
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    education: list[EducationEntry] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    skill_evidence: list[ExtractedSkillEvidence] = Field(default_factory=list)
    technical_skills_breakdown: TechnicalSkillsBreakdown = Field(
        default_factory=TechnicalSkillsBreakdown
    )
    soft_skills: list[str] = Field(default_factory=list)
    work_experience: list[WorkExperienceEntry] = Field(default_factory=list)
    projects: list[ProjectEntry] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    internships: list[str] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    relevant_experience_years: float | None = Field(default=None, ge=0.0)
    total_experience: float | None = Field(default=None, ge=0.0)
    explicitly_stated_experience: str | None = None
    inferred_experience_note: str | None = None
    source_evidence: SourceEvidenceSections = Field(
        default_factory=SourceEvidenceSections
    )
    extraction_mode: Literal[
        "text_pdf",
        "scanned_pdf_gemini",
        "mixed_pdf_gemini",
        "docx_text",
        "doc_text",
    ] = "text_pdf"
    extraction_notes: list[str] = Field(default_factory=list)
    extraction_quality: ExtractionQualityInfo = Field(
        default_factory=ExtractionQualityInfo
    )

    @field_validator(
        "candidate_name",
        "email",
        "phone",
        "location",
        "explicitly_stated_experience",
        "inferred_experience_note",
        mode="before",
    )
    @classmethod
    def normalize_optional_scalars(cls, value: object) -> str | None:
        return _normalize_optional_scalar(value)

    @field_validator(
        "technical_skills",
        "soft_skills",
        "certifications",
        "internships",
        "achievements",
        "extraction_notes",
        mode="before",
    )
    @classmethod
    def coerce_null_list(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if item is not None and str(item).strip()]
        return []

    @field_validator(
        "education",
        "work_experience",
        "projects",
        "skill_evidence",
        mode="before",
    )
    @classmethod
    def coerce_null_object_list(cls, value: object) -> list[object]:
        return list(value) if isinstance(value, list) else []
