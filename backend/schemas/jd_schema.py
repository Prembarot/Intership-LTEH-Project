"""Pydantic schemas for Module 1: AI-Based Job Description Generator."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from schemas.jd_experience import ExperienceRange, validate_experience_pair
from schemas.jd_validators import (
    JOB_TYPE_OPTIONS,
    JobType,
    validate_job_type_option,
    validate_meaningful_title,
    validate_non_empty_str,
    validate_optional_str,
    validate_optional_str_list,
    validate_str_list,
)

__all__ = [
    "JOB_TYPE_OPTIONS",
    "JobType",
    "ExperienceRange",
    "SkillRecommendRequest",
    "SkillRecommendationList",
    "SkillRecommendResponse",
    "JDGenerateRequest",
    "JobDescription",
    "JDResponse",
    "JDEditRequest",
    "JDApproveRequest",
    "JDApproveResponse",
    "ErrorResponse",
]


class SkillRecommendRequest(BaseModel):
    """Input payload for recommending skills based on a job title."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={"example": {"job_title": "Machine Learning Engineer"}},
    )

    job_title: str = Field(
        ...,
        description="Job title used to generate relevant technical and role skills.",
    )

    @field_validator("job_title", mode="before")
    @classmethod
    def validate_job_title(cls, value: object) -> str:
        return validate_meaningful_title(value, "job_title", min_length=2)


class SkillRecommendationList(BaseModel):
    """Internal schema used to structure Gemini skill recommendation output."""

    recommended_skills: list[str] = Field(
        ...,
        description="10 to 20 specific, relevant, non-duplicate skills for the job title.",
    )

    @field_validator("recommended_skills", mode="before")
    @classmethod
    def validate_recommended_skills(cls, value: object) -> list[str]:
        return validate_str_list(
            value, "recommended_skills", allow_empty_list=False, deduplicate=True
        )


class SkillRecommendResponse(BaseModel):
    """API response returned by POST /recommend-skills."""

    success: Literal[True] = True
    message: str
    job_title: str
    recommended_skills: list[str]


class JDGenerateRequest(BaseModel):
    """Input payload sent by the internal worker to generate a Job Description."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "job_title": "Python Backend Developer",
                "skills": ["Python", "FastAPI", "SQL", "REST API"],
                "relevant_experience": {"min_years": 3, "max_years": 5},
                "total_experience": {"min_years": 5, "max_years": 7},
                "job_type": "Full-Time",
                "education_qualifications": [],
            }
        },
    )

    job_title: str = Field(
        ...,
        description="Target job title entered by the internal HR-support worker.",
    )
    skills: list[str] = Field(
        ...,
        description="Selected and manually entered job skills.",
    )
    relevant_experience: ExperienceRange = Field(
        ...,
        description="Role-specific or domain-relevant experience range in years.",
    )
    total_experience: ExperienceRange = Field(
        ...,
        description="Overall professional work experience range in years.",
    )
    job_type: JobType = Field(
        ...,
        description="Employment type (Full-Time, Part-Time, Contract, Internship, Temporary, Freelance).",
    )
    education_qualifications: list[str] | str | None = Field(
        default_factory=list,
        description=(
            "Optional educational qualifications. Leave empty, omit, pass [], or provide "
            "one or more qualifications as a list or comma-separated string."
        ),
    )

    @field_validator("job_title", mode="before")
    @classmethod
    def validate_job_title(cls, value: object) -> str:
        return validate_meaningful_title(value, "job_title", min_length=2)

    @field_validator("skills", mode="before")
    @classmethod
    def validate_skills(cls, value: object) -> list[str]:
        return validate_str_list(
            value, "skills", allow_empty_list=False, deduplicate=True
        )

    @field_validator("job_type", mode="before")
    @classmethod
    def validate_job_type(cls, value: object) -> str:
        return validate_job_type_option(value)

    @field_validator("education_qualifications", mode="before")
    @classmethod
    def validate_education_qualifications(cls, value: object) -> list[str]:
        return validate_optional_str_list(value, "education_qualifications")

    @model_validator(mode="after")
    def validate_experience_consistency(self) -> "JDGenerateRequest":
        validate_experience_pair(self.relevant_experience, self.total_experience)
        return self


class JobDescription(BaseModel):
    """Structured Job Description schema used for generation, editing, and approval."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="ignore",
        json_schema_extra={
            "example": {
                "job_title": "Python Backend Developer",
                "seniority_level": "Mid-Level",
                "job_type": "Full-Time",
                "relevant_experience": "3-5 years",
                "total_experience": "5-7 years",
                "job_overview": (
                    "Full-Time Python Backend Developer responsible for building and maintaining "
                    "Python backend services, FastAPI endpoints, and SQL-backed REST APIs."
                ),
                "job_summary": (
                    "Build and maintain Python backend services and RESTful APIs using FastAPI and SQL."
                ),
                "responsibilities": [
                    "Design, develop, and maintain scalable RESTful APIs using Python and FastAPI.",
                    "Optimize relational SQL queries, schemas, and data access layers.",
                    "Write automated tests and review backend code for reliability and maintainability.",
                ],
                "core_skills": [
                    "Python: Build clean, modular backend application services.",
                    "FastAPI: Implement validated, asynchronous API endpoints.",
                    "SQL: Write efficient relational queries and maintain database schemas.",
                    "REST API: Design and maintain consistent, secure HTTP interfaces.",
                ],
                "technical_skills": ["Python", "FastAPI", "SQL", "REST API"],
                "mandatory_skills": ["Python", "FastAPI", "SQL", "REST API"],
                "experience": "Relevant Experience: 3-5 years; Total Professional Experience: 5-7 years",
                "experience_details": (
                    "Requires 3-5 years of hands-on backend development within 5-7 years of total "
                    "professional experience, demonstrating independent module ownership."
                ),
                "qualifications": [
                    "Bachelor's degree in Computer Science, Information Technology, Software Engineering, or a related discipline."
                ],
                "formatted_jd": (
                    "**Job Title:** Python Backend Developer\n\n"
                    "**Seniority Level:** Mid-Level\n\n"
                    "### Job Overview\n\n"
                    "Full-Time Python Backend Developer responsible for building and maintaining "
                    "Python backend services, FastAPI endpoints, and SQL-backed REST APIs."
                ),
            }
        },
    )

    job_title: str = Field(..., description="Official title for the job role.")
    seniority_level: str = Field(
        default="",
        description="Seniority level determined from relevant experience, total experience, responsibilities, and job role.",
    )
    job_type: str = Field(default="", description="Employment type for the role.")
    relevant_experience: str = Field(
        default="",
        description="Role-specific relevant experience range (e.g., 3-5 years).",
    )
    total_experience: str = Field(
        default="",
        description="Total professional experience range (e.g., 5-7 years).",
    )
    job_overview: str = Field(
        default="",
        description="Concise, role-specific overview of the position.",
    )
    job_summary: str = Field(
        ...,
        description="Short summary explaining primary purpose for downstream screening.",
    )
    responsibilities: list[str] = Field(
        ..., description="Actionable, role-specific key responsibilities."
    )
    core_skills: list[str] = Field(
        default_factory=list,
        description="Selected technical skills formatted as 'Skill: Explanation'.",
    )
    domain_skills: list[str] = Field(
        default_factory=list,
        description="Optional non-overlapping domain skills formatted as 'Skill: Explanation'.",
    )
    technical_skills: list[str] = Field(
        ..., description="Concise technical skills list used for resume screening and matching."
    )
    mandatory_skills: list[str] = Field(
        ..., description="Must-have core skills essential for candidate screening."
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Optional secondary skills from the worker-selected list.",
    )
    experience: str = Field(
        ..., description="Summary of relevant and total experience requirements."
    )
    experience_details: str = Field(
        default="",
        description="Concise explanation of expected experience, independence, and ownership.",
    )
    qualifications: list[str] = Field(
        ...,
        description="Required or primary educational qualifications (user-supplied or dynamically generated for the role).",
    )
    preferred_qualifications: list[str] = Field(
        default_factory=list,
        description="Optional preferred educational qualifications when appropriate for the role.",
    )
    formatted_jd: str = Field(
        default="",
        description="Complete corporate document-style Job Description in Markdown format.",
    )

    @field_validator("job_title", mode="before")
    @classmethod
    def validate_job_title(cls, value: object) -> str:
        return validate_meaningful_title(value, "job_title", min_length=2)

    @field_validator(
        "seniority_level",
        "job_type",
        "relevant_experience",
        "total_experience",
        "job_overview",
        "experience_details",
        "formatted_jd",
        mode="before",
    )
    @classmethod
    def validate_optional_strings(cls, value: object, info: ValidationInfo) -> str:
        return validate_optional_str(value, info.field_name or "field")

    @field_validator("job_summary", "experience", mode="before")
    @classmethod
    def validate_required_strings(cls, value: object, info: ValidationInfo) -> str:
        return validate_non_empty_str(value, info.field_name or "field")

    @field_validator("responsibilities", "qualifications", mode="before")
    @classmethod
    def validate_required_lists(
        cls, value: object, info: ValidationInfo
    ) -> list[str]:
        return validate_str_list(value, info.field_name or "field")

    @field_validator("technical_skills", "mandatory_skills", mode="before")
    @classmethod
    def validate_required_skill_lists(
        cls, value: object, info: ValidationInfo
    ) -> list[str]:
        return validate_str_list(value, info.field_name or "field", deduplicate=True)

    @field_validator(
        "core_skills",
        "domain_skills",
        "preferred_skills",
        "preferred_qualifications",
        mode="before",
    )
    @classmethod
    def validate_optional_lists(
        cls, value: object, info: ValidationInfo
    ) -> list[str]:
        if value is None:
            return []
        return validate_str_list(
            value, info.field_name or "field", allow_empty_list=True, deduplicate=True
        )


class JDResponse(BaseModel):
    """Standard success response for JD generation and editing endpoints."""

    success: Literal[True] = True
    message: str
    data: JobDescription


JDEditRequest = JobDescription
JDApproveRequest = JobDescription


class JDApproveResponse(BaseModel):
    """Standard success response for the JD approval endpoint."""

    success: Literal[True] = True
    message: str
    status: Literal["approved"] = "approved"
    data: JobDescription


class ErrorResponse(BaseModel):
    """Standard error response returned for all API failures."""

    success: Literal[False] = False
    message: str
    error: str
