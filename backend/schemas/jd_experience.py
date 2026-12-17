"""Experience models, consistency validators, and formatting helpers."""

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from schemas.jd_validators import validate_non_negative_years


class ExperienceRange(BaseModel):
    """Minimum and maximum years of experience."""

    min_years: float = Field(..., description="Minimum experience in years (>= 0).")
    max_years: float = Field(
        ..., description="Maximum experience in years (>= min_years)."
    )

    @field_validator("min_years", "max_years", mode="before")
    @classmethod
    def validate_years(cls, value: object, info: ValidationInfo) -> float:
        return validate_non_negative_years(value, info.field_name or "years")

    @model_validator(mode="after")
    def validate_range(self) -> "ExperienceRange":
        if self.min_years > self.max_years:
            raise ValueError("Minimum experience must not exceed maximum experience.")
        return self


def validate_experience_pair(
    relevant: ExperienceRange, total: ExperienceRange
) -> None:
    """Ensure total professional experience is not less than relevant experience."""
    if (
        total.min_years < relevant.min_years
        or total.max_years < relevant.max_years
    ):
        raise ValueError("Total experience cannot be less than relevant experience.")


def format_years(value: float) -> str:
    """Format numeric years cleanly without trailing .0 for whole numbers."""
    return str(int(value)) if value.is_integer() else str(value)


def format_experience_range(exp_range: ExperienceRange) -> str:
    """Format an ExperienceRange object as a readable year range string."""
    min_str = format_years(exp_range.min_years)
    max_str = format_years(exp_range.max_years)
    if min_str == max_str:
        unit = "year" if exp_range.max_years == 1 else "years"
        return f"{min_str} {unit}"
    return f"{min_str}-{max_str} years"
