"""Pydantic schemas for separated Common JD-Based and Candidate-Specific Interview Question Generation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from schemas.jd_schema import JobDescription

CandidateQuestionCategory = Literal["Resume-Based", "Project-Based"]

DifficultyLevel = Literal["Easy", "Medium", "Hard"]

GenerationStatus = Literal["not_generated", "in_progress", "completed", "failed"]


# =============================================================================
# Option 1: Common JD-Based Interview Questions Schemas
# =============================================================================


class CommonJDQuestion(BaseModel):
    """Single validated JD-based interview question shared across all candidates for that JD."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question_id: int = Field(..., ge=1)
    question: str = Field(..., min_length=5)
    topic: str = Field(..., min_length=2)
    difficulty: DifficultyLevel = "Medium"
    related_skill: str | None = None
    expected_answer_points: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class GeminiCommonJDQuestionItem(BaseModel):
    """Relaxed structured schema for parsing Gemini JD-based question JSON."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    question_id: int = 1
    question: str = ""
    topic: str = "Technical Concepts"
    difficulty: str = "Medium"
    related_skill: str | None = None
    expected_answer_points: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class GeminiCommonJDQuestionsPayload(BaseModel):
    """Structured JSON schema requested from Gemini for Option 1 (Common JD Questions)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    questions: list[GeminiCommonJDQuestionItem] = Field(default_factory=list)


class CommonJDGenerationRequest(BaseModel):
    """Request payload for explicit Option 1 Common JD question generation."""

    model_config = ConfigDict(str_strip_whitespace=True)

    jd_id: str | None = Field(
        default=None,
        description="Deterministic JD version ID (jd_signature).",
    )
    batch_id: str | None = Field(
        default=None,
        description="Optional batch ID to resolve its approved JD.",
    )
    approved_jd: JobDescription | None = Field(
        default=None,
        description="Optional approved JobDescription object if not yet uploaded in a batch.",
    )
    target_questions: int = Field(default=12, ge=5, le=20)
    regenerate: bool = False
    confirm_regenerate: bool = False


class CommonJDSummaryItem(BaseModel):
    """Metadata summary of an approved JD available for Common JD Questions."""

    jd_id: str
    jd_version: str
    job_title: str
    seniority_level: str = ""
    job_type: str = ""
    batch_ids: list[str] = Field(default_factory=list)
    has_common_questions: bool = False
    question_set_id: str | None = None
    total_questions: int = 0
    generation_status: GenerationStatus = "not_generated"
    version: int = 0
    generated_at: str | None = None


class CommonJDListResponse(BaseModel):
    """Response listing available approved JDs and their common question set status."""

    success: Literal[True] = True
    jds: list[CommonJDSummaryItem] = Field(default_factory=list)


class CommonJDQuestionsResponse(BaseModel):
    """API response containing shared JD-based interview questions for a JD version."""

    success: Literal[True] = True
    message: str
    question_set_id: str
    jd_id: str
    jd_version: str
    job_title: str
    generated_at: str
    version: int = Field(default=1, ge=1)
    previous_versions_count: int = Field(default=0, ge=0)
    cached: bool = False
    generation_status: GenerationStatus = "completed"
    total_questions: int = Field(..., ge=1)
    topic_distribution: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    questions: list[CommonJDQuestion]


class CommonJDStatusResponse(BaseModel):
    """Status response for Common JD question availability without calling Gemini."""

    success: Literal[True] = True
    jd_id: str
    jd_version: str
    job_title: str = ""
    status: GenerationStatus
    has_cached_questions: bool = False
    question_set_id: str | None = None
    latest_version: int = Field(default=0, ge=0)
    generated_at: str | None = None
    error_message: str | None = None


# =============================================================================
# Option 2: Candidate-Specific Resume & Project Questions Schemas
# =============================================================================


class CandidateSpecificDistributionConfig(BaseModel):
    """Target percentage distribution for Option 2 (Resume 35% / Project 65%)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    resume_based_pct: int = Field(default=35, ge=0, le=100)
    project_based_pct: int = Field(default=65, ge=0, le=100)
    target_total_questions: int = Field(default=12, ge=5, le=20)

    @model_validator(mode="after")
    def validate_sum(self) -> "CandidateSpecificDistributionConfig":
        total = self.resume_based_pct + self.project_based_pct
        if total != 100:
            raise ValueError(
                f"Candidate question distribution percentages must sum to 100% (got {total}%)."
            )
        return self


class CandidateSpecificQuestion(BaseModel):
    """Single validated candidate-specific interview question (Resume-Based or Project-Based)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question_id: int = Field(..., ge=1)
    question: str = Field(..., min_length=5)
    category: CandidateQuestionCategory
    difficulty: DifficultyLevel = "Medium"
    related_skill: str | None = None
    related_project: str | None = None
    expected_answer_points: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class GeminiCandidateQuestionItem(BaseModel):
    """Relaxed structured schema for parsing Gemini candidate-specific JSON."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    question_id: int = 1
    question: str = ""
    category: str = "Resume-Based"
    difficulty: str = "Medium"
    related_skill: str | None = None
    related_project: str | None = None
    expected_answer_points: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class GeminiCandidateQuestionsPayload(BaseModel):
    """Structured JSON schema requested from Gemini for Option 2 (Candidate-Specific)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    questions: list[GeminiCandidateQuestionItem] = Field(default_factory=list)


class CandidateSpecificGenerationRequest(BaseModel):
    """API request body for explicit HR-triggered candidate-specific question generation."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "candidate_id": "cand_abc123",
                "regenerate": False,
                "confirm_regenerate": False,
            }
        },
    )

    candidate_id: str = Field(..., min_length=1)
    batch_id: str | None = Field(
        default=None,
        description="Optional batch ID to verify candidate-batch association.",
    )
    regenerate: bool = Field(
        default=False,
        description="Set true only when HR explicitly requests a new Gemini generation.",
    )
    confirm_regenerate: bool = Field(
        default=False,
        description="Must be true alongside regenerate=true to confirm an additional Gemini call.",
    )
    distribution: CandidateSpecificDistributionConfig | None = Field(
        default=None,
        description="Optional distribution override; defaults to 35% Resume-Based / 65% Project-Based.",
    )

    @field_validator("candidate_id", mode="before")
    @classmethod
    def clean_candidate_id(cls, value: object) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("candidate_id must be a non-empty string.")
        return value.strip()


class CandidateSpecificQuestionsResponse(BaseModel):
    """API response wrapping generated or cached candidate-specific interview questions."""

    success: Literal[True] = True
    message: str
    question_set_id: str
    candidate_id: str
    candidate_name: str | None = None
    jd_id: str
    jd_version: str
    job_title: str
    generated_at: str
    version: int = Field(default=1, ge=1)
    previous_versions_count: int = Field(default=0, ge=0)
    cached: bool = False
    generation_status: GenerationStatus = "completed"
    total_questions: int = Field(..., ge=1)
    category_distribution: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    questions: list[CandidateSpecificQuestion]


class CandidateSpecificStatusResponse(BaseModel):
    """Status response for candidate-specific question availability without calling Gemini."""

    success: Literal[True] = True
    candidate_id: str
    jd_id: str
    jd_version: str
    status: GenerationStatus
    has_cached_questions: bool = False
    question_set_id: str | None = None
    latest_version: int = Field(default=0, ge=0)
    generated_at: str | None = None
    error_message: str | None = None


# Compatibility aliases preserving previous names if imported directly
InterviewQuestion = CandidateSpecificQuestion
InterviewGenerationRequest = CandidateSpecificGenerationRequest
InterviewQuestionsResponse = CandidateSpecificQuestionsResponse
InterviewGenerationStatusResponse = CandidateSpecificStatusResponse
