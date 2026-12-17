"""Common constants and reusable validation helpers for Module 1 schemas."""

import math
import re
from typing import Literal

JOB_TYPE_OPTIONS = (
    "Full-Time",
    "Part-Time",
    "Contract",
    "Internship",
    "Temporary",
    "Freelance",
)

JobType = Literal[
    "Full-Time",
    "Part-Time",
    "Contract",
    "Internship",
    "Temporary",
    "Freelance",
]


def validate_non_empty_str(value: object, field_name: str, min_length: int = 1) -> str:
    """Ensure a value is a non-empty string after stripping outer whitespace."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    cleaned = re.sub(r"\s+", " ", value).strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be empty.")
    if len(cleaned) < min_length:
        raise ValueError(
            f"{field_name} must contain at least {min_length} characters."
        )
    return cleaned


def validate_meaningful_title(
    value: object, field_name: str = "job_title", min_length: int = 2
) -> str:
    """Ensure job titles are non-empty and contain alphanumeric characters."""
    cleaned = validate_non_empty_str(value, field_name, min_length=min_length)
    alnum_chars = re.findall(r"[A-Za-z0-9]", cleaned)
    if len(alnum_chars) < 2:
        raise ValueError(
            f"{field_name} must contain at least 2 alphanumeric characters."
        )
    return cleaned


def validate_str_list(
    value: object,
    field_name: str,
    allow_empty_list: bool = False,
    deduplicate: bool = False,
) -> list[str]:
    """Ensure a value is a list of non-empty strings after stripping whitespace."""
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings.")
    if not allow_empty_list and len(value) == 0:
        raise ValueError(f"{field_name} must contain at least one item.")

    cleaned_items = [
        validate_non_empty_str(item, f"{field_name} item")
        for item in value
    ]
    if not deduplicate:
        return cleaned_items

    unique_items: list[str] = []
    seen_lower: set[str] = set()
    for item in cleaned_items:
        key = item.lower()
        if key not in seen_lower:
            unique_items.append(item)
            seen_lower.add(key)
    return unique_items


def validate_optional_str_list(
    value: object, field_name: str, deduplicate: bool = True
) -> list[str]:
    """Normalize optional string or list inputs into a list of stripped non-empty strings."""
    if value is None:
        return []

    if isinstance(value, str):
        parts = [part.strip() for line in value.splitlines() for part in line.split(",")]
        raw_items = [item for item in parts if item]
    elif isinstance(value, list):
        raw_items = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"{field_name} item must be a string.")
            stripped = item.strip()
            if stripped:
                raw_items.append(stripped)
    else:
        raise ValueError(f"{field_name} must be a list of strings or a string.")

    if not deduplicate:
        return raw_items

    unique: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        key = item.lower()
        if key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


def validate_optional_str(value: object, field_name: str = "field") -> str:
    """Normalize an optional string value (None becomes empty string)."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    return value.strip()


def validate_non_negative_years(value: object, field_name: str) -> float:
    """Ensure an experience value is a finite, non-negative number within realistic bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number in years.")
    years = float(value)
    if math.isnan(years) or math.isinf(years):
        raise ValueError(f"{field_name} must be a finite number.")
    if years < 0:
        raise ValueError(f"{field_name} cannot be negative.")
    if years > 60:
        raise ValueError(f"{field_name} cannot exceed 60 years.")
    return years


def validate_job_type_option(value: object) -> str:
    """Validate that job_type is one of the supported employment types."""
    cleaned = validate_non_empty_str(value, "job_type")
    if cleaned not in JOB_TYPE_OPTIONS:
        allowed = ", ".join(JOB_TYPE_OPTIONS)
        raise ValueError(f"job_type must be one of: {allowed}.")
    return cleaned
