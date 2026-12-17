"""Phase 1 service: Multi-PDF intake validation, duplicate detection, and temp file storage."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from pydantic import ValidationError

from schemas.jd_experience import format_years
from schemas.jd_schema import JobDescription
from schemas.jd_validators import JOB_TYPE_OPTIONS, validate_job_type_option
from schemas.upload_schema import (
    DEFAULT_MAX_FILE_SIZE_MB,
    MAX_BATCH_FILES,
    JDApprovalStatus,
    JDParseResponse,
    JDSourceType,
    RejectedFileInfo,
    UploadedResumeJob,
)
from services.jd_generation.jd_generator import emit_trace_stage, trace_ai_context
from services.jd_generation.jd_parser import format_jd_document, sync_jd_from_document

TEMP_UPLOAD_ROOT = Path(tempfile.gettempdir()) / "lt_recruitment_module2"
PDF_MAGIC_HEADER = b"%PDF-"
ZIP_MAGIC_HEADER = b"PK\x03\x04"
OLE2_MAGIC_HEADER = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
ALLOWED_RESUME_EXTENSIONS = (".pdf", ".docx", ".doc")
_JD_PARSE_CACHE: dict[str, JDParseResponse] = {}


class UploadValidationError(Exception):
    """Domain validation error raised during resume batch upload."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def get_max_file_size_bytes() -> int:
    """Return configurable maximum resume PDF size in bytes (default 10 MB)."""
    raw_mb = (os.getenv("MAX_RESUME_FILE_SIZE_MB") or "").strip()
    if raw_mb:
        try:
            mb_val = float(raw_mb)
            if mb_val > 0:
                return int(mb_val * 1024 * 1024)
        except ValueError:
            pass
    return DEFAULT_MAX_FILE_SIZE_MB * 1024 * 1024


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_filename(filename: str) -> str:
    """Produce a safe filesystem filename preserving supported document extensions (.pdf, .docx, .doc)."""
    base = Path(filename).name.strip() or "resume.pdf"
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not cleaned.lower().endswith(ALLOWED_RESUME_EXTENSIONS):
        cleaned = f"{cleaned}.pdf"
    return cleaned


def _validate_document_binary_signature(raw_name: str, content: bytes) -> tuple[bool, str, str]:
    """Validate uploaded resume/JD binary headers match extension (.pdf, .docx, .doc)."""
    lower = raw_name.lower()
    if lower.endswith(".pdf"):
        if not content.lstrip()[:16].startswith(PDF_MAGIC_HEADER):
            return (
                False,
                f"File '{raw_name}' does not have valid PDF binary content (%PDF- header missing).",
                "INVALID_PDF_CONTENT",
            )
        return True, "", ""
    if lower.endswith(".docx"):
        if content.startswith(OLE2_MAGIC_HEADER):
            return (
                False,
                f"File '{raw_name}' appears to be an encrypted or password-protected DOCX document.",
                "ENCRYPTED_DOCX_CONTENT",
            )
        if not content.startswith(ZIP_MAGIC_HEADER):
            return (
                False,
                f"File '{raw_name}' does not have valid DOCX archive structure.",
                "INVALID_DOCX_CONTENT",
            )
        return True, "", ""
    if lower.endswith(".doc"):
        is_ole2 = content.startswith(OLE2_MAGIC_HEADER)
        is_rtf = content.lstrip()[:8].startswith(b"{\\rtf")
        sample = content[:512]
        printable_ratio = sum(1 for b in sample if 32 <= b <= 126 or b in (9, 10, 13)) / max(len(sample), 1)
        if content.lstrip()[:16].startswith(PDF_MAGIC_HEADER) or content.startswith(ZIP_MAGIC_HEADER):
            return (
                False,
                f"File '{raw_name}' binary signature does not match legacy Word (.doc) format.",
                "INVALID_DOC_CONTENT",
            )
        if not (is_ole2 or is_rtf or printable_ratio >= 0.70):
            return (
                False,
                f"File '{raw_name}' appears corrupted or unreadable as a .doc document.",
                "INVALID_DOC_CONTENT",
            )
        return True, "", ""
    return (
        False,
        f"Invalid file format for '{raw_name}'. Supported formats: PDF (.pdf), Word (.docx, .doc).",
        "UNSUPPORTED_FILE_TYPE",
    )


def reset_jd_parse_cache() -> None:
    """Clear cached JD PDF/JSON parse results (primarily for test isolation)."""
    _JD_PARSE_CACHE.clear()


_JD_KEY_ALIASES: dict[str, str] = {
    "job_title": "job_title",
    "title": "job_title",
    "role": "job_title",
    "role_title": "job_title",
    "position": "job_title",
    "position_title": "job_title",
    "job_role": "job_title",
    "designation": "job_title",
    "seniority_level": "seniority_level",
    "seniority": "seniority_level",
    "level": "seniority_level",
    "career_level": "seniority_level",
    "experience_level": "seniority_level",
    "grade": "seniority_level",
    "job_type": "job_type",
    "employment_type": "job_type",
    "work_type": "job_type",
    "contract_type": "job_type",
    "job_overview": "job_overview",
    "overview": "job_overview",
    "about": "job_overview",
    "role_overview": "job_overview",
    "description": "job_overview",
    "job_description_text": "job_overview",
    "job_summary": "job_summary",
    "summary": "job_summary",
    "role_summary": "job_summary",
    "objective": "job_summary",
    "responsibilities": "responsibilities",
    "key_responsibilities": "responsibilities",
    "duties": "responsibilities",
    "role_responsibilities": "responsibilities",
    "job_responsibilities": "responsibilities",
    "tasks": "responsibilities",
    "technical_skills": "technical_skills",
    "required_skills": "technical_skills",
    "required_technical_skills": "technical_skills",
    "skills": "technical_skills",
    "core_competencies": "technical_skills",
    "key_skills": "technical_skills",
    "mandatory_skills": "mandatory_skills",
    "must_have_skills": "mandatory_skills",
    "preferred_skills": "preferred_skills",
    "nice_to_have": "preferred_skills",
    "nice_to_have_skills": "preferred_skills",
    "good_to_have": "preferred_skills",
    "desirable_skills": "preferred_skills",
    "optional_skills": "preferred_skills",
    "core_skills": "core_skills",
    "core_and_professional_skills": "core_skills",
    "domain_skills": "domain_skills",
    "domain_specific_skills": "domain_skills",
    "experience": "experience",
    "experience_requirements": "experience",
    "required_experience": "experience",
    "relevant_experience": "relevant_experience",
    "relevant_experience_years": "relevant_experience",
    "total_experience": "total_experience",
    "total_professional_experience": "total_experience",
    "overall_experience": "total_experience",
    "experience_details": "experience_details",
    "experience_description": "experience_details",
    "experience_summary": "experience_details",
    "qualifications": "qualifications",
    "education": "qualifications",
    "educational_qualifications": "qualifications",
    "education_qualifications": "qualifications",
    "required_education": "qualifications",
    "academic_qualifications": "qualifications",
    "degree": "qualifications",
    "degrees": "qualifications",
    "preferred_qualifications": "preferred_qualifications",
    "desired_qualifications": "preferred_qualifications",
    "optional_qualifications": "preferred_qualifications",
    "additional_requirements": "additional_requirements",
    "additional_notes": "additional_requirements",
    "other_requirements": "additional_requirements",
    "formatted_jd": "formatted_jd",
}

_JOB_TYPE_MAP: dict[str, str] = {
    "fulltime": "Full-Time",
    "full-time": "Full-Time",
    "full time": "Full-Time",
    "ft": "Full-Time",
    "parttime": "Part-Time",
    "part-time": "Part-Time",
    "part time": "Part-Time",
    "pt": "Part-Time",
    "contract": "Contract",
    "contractor": "Contract",
    "internship": "Internship",
    "intern": "Internship",
    "temporary": "Temporary",
    "temp": "Temporary",
    "freelance": "Freelance",
    "consultant": "Freelance",
}


def _to_snake_key(raw_key: str) -> str:
    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(raw_key).strip())
    step2 = re.sub(r"[\s&/.\-]+", "_", step1).lower()
    return re.sub(r"_+", "_", step2).strip("_")


def _normalize_list_of_strings(value: object, field_name: str) -> list[str]:
    """Convert string, list[str], list[dict], or labeled dicts into clean non-empty strings."""
    if value is None:
        return []
    if isinstance(value, bool):
        raise UploadValidationError(f"Invalid type for '{field_name}': boolean is not allowed.", 422)
    if isinstance(value, str):
        parts = [
            re.sub(r"^[\-\*\u2022\d.)]+\s*", "", p).strip()
            for line in value.splitlines()
            for p in re.split(r"[;\n]", line)
        ]
        # Further split comma-separated flat skill strings when single-line without sentences
        if "\n" not in value and ";" not in value and "," in value and len(value) < 300:
            parts = [p.strip() for p in value.split(",") if p.strip()]
        return [p for p in parts if p]
    if isinstance(value, list):
        out: list[str] = []
        for idx, item in enumerate(value):
            if item is None:
                continue
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    out.append(cleaned)
            elif isinstance(item, dict):
                # Support structured degree/skill/requirement objects cleanly
                if "title" in item and "description" in item:
                    t, d = str(item["title"]).strip(), str(item["description"]).strip()
                    if t or d:
                        out.append(f"{t}: {d}".strip(": "))
                elif "degree" in item:
                    deg = str(item.get("degree") or "").strip()
                    spec = str(item.get("specialization") or item.get("field") or "").strip()
                    inst = str(item.get("institution") or "").strip()
                    text = f"{deg} in {spec}".strip() if deg and spec else (deg or spec)
                    if inst:
                        text = f"{text} ({inst})" if text else inst
                    if text:
                        out.append(text)
                elif "name" in item or "skill" in item:
                    val = str(item.get("name") or item.get("skill") or "").strip()
                    if val:
                        out.append(val)
                else:
                    raise UploadValidationError(
                        f"Unsupported nested object in '{field_name}' at index {idx}.", 422
                    )
            else:
                raise UploadValidationError(
                    f"Invalid item type in '{field_name}' at index {idx}: expected string.", 422
                )
        return out
    if isinstance(value, dict):
        # e.g. {"degree": "B.Tech", "field": "CS"}
        return _normalize_list_of_strings([value], field_name)
    raise UploadValidationError(
        f"Invalid type for '{field_name}': expected list of strings or string.", 422
    )


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    unique: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = item.strip()
        if s and s.lower() not in seen:
            unique.append(s)
            seen.add(s.lower())
    return unique


def _split_comma_skill_entries(items: list[str]) -> list[str]:
    """Split flat comma-separated skill bullets while keeping labeled 'Skill: description' entries intact."""
    expanded: list[str] = []
    for item in items:
        if ":" not in item and "," in item and "(" not in item:
            expanded.extend(part.strip() for part in item.split(",") if part.strip())
        else:
            expanded.append(item)
    return _dedupe_preserve_order(expanded)


def _normalize_prose_value(value: object, field_name: str) -> str:
    """Normalize string or list[str] prose into clean string without blind str(dict)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        items = _normalize_list_of_strings(value, field_name)
        return " ".join(items).strip()
    raise UploadValidationError(
        f"Invalid type for '{field_name}': expected string or list of strings.", 422
    )


def _format_exp_dict(exp_obj: dict[str, Any], field_name: str) -> str:
    """Normalize structured experience dicts like {'minimum': 2, 'maximum': 4, 'unit': 'years'}."""
    norm = {_to_snake_key(k): v for k, v in exp_obj.items()}
    min_raw = norm.get("min_years", norm.get("minimum", norm.get("min", norm.get("from"))))
    max_raw = norm.get("max_years", norm.get("maximum", norm.get("max", norm.get("to"))))
    unit = str(norm.get("unit") or "years").strip() or "years"

    if min_raw is None and max_raw is None:
        # Check {"relevant": ..., "total": ...} or {"text": ...}
        text_val = norm.get("text") or norm.get("summary") or norm.get("range")
        if isinstance(text_val, str) and text_val.strip():
            return text_val.strip()
        raise UploadValidationError(
            f"Invalid '{field_name}' object: provide minimum/maximum years or a range string.", 422
        )

    def _to_num(raw: object, label: str) -> float:
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise UploadValidationError(
                f"Invalid '{field_name}.{label}': must be a numeric year value.", 422
            )
        num = float(raw)
        if num < 0 or num > 60:
            raise UploadValidationError(
                f"Invalid '{field_name}.{label}': experience must be between 0 and 60 years.", 422
            )
        return num

    min_num = _to_num(min_raw if min_raw is not None else max_raw, "minimum")
    max_num = _to_num(max_raw if max_raw is not None else min_raw, "maximum")
    if min_num > max_num:
        raise UploadValidationError(
            f"Invalid '{field_name}' range: minimum ({format_years(min_num)}) cannot exceed maximum ({format_years(max_num)}).",
            422,
        )

    min_s, max_s = format_years(min_num), format_years(max_num)
    if min_s == max_s:
        single_unit = "year" if max_num == 1 else unit
        return f"{min_s} {single_unit}"
    return f"{min_s}-{max_s} {unit}"


def _normalize_single_experience(value: object, field_name: str) -> str:
    """Normalize experience given as string, number, list, or min/max dict."""
    if value is None:
        return ""
    if isinstance(value, bool):
        raise UploadValidationError(f"Invalid '{field_name}': boolean is not allowed.", 422)
    if isinstance(value, (int, float)):
        num = float(value)
        if num < 0 or num > 60:
            raise UploadValidationError(
                f"Invalid '{field_name}': experience must be between 0 and 60 years.", 422
            )
        unit = "year" if num == 1 else "years"
        return f"{format_years(num)} {unit}"
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return _format_exp_dict(value, field_name)
    if isinstance(value, list):
        items = _normalize_list_of_strings(value, field_name)
        return "; ".join(items)
    raise UploadValidationError(f"Invalid type for '{field_name}'.", 422)


def normalize_jd_payload(
    raw_data: dict[str, Any],
    *,
    allow_external_defaults: bool = True,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Normalize heterogeneous external or internal JD JSON into JobDescription schema structure.

    Returns (normalized_jd_dict, additional_notes, normalization_warnings).
    """
    if not raw_data:
        raise UploadValidationError("Uploaded Job Description JSON object is empty.", 422)

    canonical: dict[str, Any] = {}
    warnings: list[str] = []
    additional_notes: list[str] = []

    # 1. Map aliased keys cleanly and detect conflicting duplicates
    for orig_key, val in raw_data.items():
        if orig_key in ("success", "message", "status"):
            continue
        snake = _to_snake_key(orig_key)
        target = _JD_KEY_ALIASES.get(snake)
        if not target:
            continue

        # Handle conflicting duplicate scalar keys (e.g., job_title vs title)
        if target in ("job_title", "job_type", "seniority_level") and target in canonical:
            prev = canonical[target]
            if (
                isinstance(prev, str)
                and isinstance(val, str)
                and prev.strip()
                and val.strip()
                and prev.strip().lower() != val.strip().lower()
            ):
                raise UploadValidationError(
                    f"Conflicting values provided for '{target}': '{prev.strip()}' vs '{val.strip()}'.",
                    422,
                )
        if target not in canonical or canonical[target] in (None, "", []):
            canonical[target] = val

    # 2. Extract nested dicts for skills/experience/education if provided structurally
    raw_skills = canonical.get("technical_skills")
    if isinstance(raw_skills, dict):
        skill_sub = {_to_snake_key(k): v for k, v in raw_skills.items()}
        mand = _normalize_list_of_strings(
            skill_sub.get("mandatory") or skill_sub.get("required") or skill_sub.get("core"),
            "skills.mandatory",
        )
        pref = _normalize_list_of_strings(
            skill_sub.get("preferred") or skill_sub.get("optional") or skill_sub.get("nice_to_have"),
            "skills.preferred",
        )
        tech_extra = _normalize_list_of_strings(
            skill_sub.get("technical") or skill_sub.get("tools") or skill_sub.get("all"),
            "skills.technical",
        )
        canonical["technical_skills"] = _dedupe_preserve_order(mand + tech_extra + pref)
        if mand and not canonical.get("mandatory_skills"):
            canonical["mandatory_skills"] = mand
        if pref and not canonical.get("preferred_skills"):
            canonical["preferred_skills"] = pref

    raw_qual = canonical.get("qualifications")
    if isinstance(raw_qual, dict) and ("degree" not in {_to_snake_key(k) for k in raw_qual}):
        qual_sub = {_to_snake_key(k): v for k, v in raw_qual.items()}
        mand_q = _normalize_list_of_strings(
            qual_sub.get("mandatory") or qual_sub.get("required"), "education.mandatory"
        )
        pref_q = _normalize_list_of_strings(
            qual_sub.get("preferred") or qual_sub.get("optional"), "education.preferred"
        )
        canonical["qualifications"] = mand_q
        if pref_q and not canonical.get("preferred_qualifications"):
            canonical["preferred_qualifications"] = pref_q

    raw_exp = canonical.get("experience")
    if isinstance(raw_exp, dict):
        exp_sub = {_to_snake_key(k): v for k, v in raw_exp.items()}
        if "relevant" in exp_sub or "total" in exp_sub:
            if "relevant" in exp_sub and not canonical.get("relevant_experience"):
                canonical["relevant_experience"] = exp_sub["relevant"]
            if "total" in exp_sub and not canonical.get("total_experience"):
                canonical["total_experience"] = exp_sub["total"]
            canonical.pop("experience", None)

    # 3. Validate & normalize Job Title
    raw_title = canonical.get("job_title")
    if not isinstance(raw_title, str) or not raw_title.strip():
        raise UploadValidationError(
            "Missing or invalid 'job_title': a non-empty job title string is required.", 422
        )
    job_title = re.sub(r"\s+", " ", raw_title).strip()
    if sum(1 for c in job_title if c.isalnum()) < 2:
        raise UploadValidationError(
            "Invalid 'job_title': must contain at least 2 alphanumeric characters.", 422
        )

    # 4. Validate & normalize Job Type
    raw_job_type = canonical.get("job_type")
    if raw_job_type is None or (isinstance(raw_job_type, str) and not raw_job_type.strip()):
        if allow_external_defaults:
            job_type = "Full-Time"
            warnings.append("Employment type omitted; defaulted to 'Full-Time' (editable before confirming).")
        else:
            raise UploadValidationError(
                "Approved Job Description must specify a valid Job Type before screening resumes.", 422
            )
    else:
        if not isinstance(raw_job_type, str):
            raise UploadValidationError("Invalid 'job_type': must be a string.", 422)
        cleaned_jt = _JOB_TYPE_MAP.get(raw_job_type.strip().lower(), raw_job_type.strip())
        try:
            job_type = validate_job_type_option(cleaned_jt)
        except ValueError as exc:
            raise UploadValidationError(str(exc), 422) from exc

    # 5. Normalize Skills
    tech_skills = _split_comma_skill_entries(
        _normalize_list_of_strings(canonical.get("technical_skills"), "technical_skills")
    )
    mand_skills = _split_comma_skill_entries(
        _normalize_list_of_strings(canonical.get("mandatory_skills"), "mandatory_skills")
    )
    pref_skills = _split_comma_skill_entries(
        _normalize_list_of_strings(canonical.get("preferred_skills"), "preferred_skills")
    )
    core_skills = _normalize_list_of_strings(canonical.get("core_skills"), "core_skills")
    domain_skills = _normalize_list_of_strings(canonical.get("domain_skills"), "domain_skills")

    if not tech_skills:
        tech_skills = _dedupe_preserve_order(mand_skills + pref_skills)
    if not tech_skills and (core_skills or domain_skills):
        tech_skills = _dedupe_preserve_order(
            [s.split(":", 1)[0].strip() for s in (core_skills + domain_skills) if s.strip()]
        )
    tech_skills = _dedupe_preserve_order(tech_skills)
    if not tech_skills:
        raise UploadValidationError(
            "Missing required skills: provide at least one skill in 'technical_skills' or 'required_skills'.",
            422,
        )

    mand_skills = _dedupe_preserve_order(mand_skills) or list(tech_skills)
    mand_lower = {s.lower() for s in mand_skills}
    pref_skills = [s for s in _dedupe_preserve_order(pref_skills) if s.lower() not in mand_lower]
    if not core_skills:
        core_skills = list(tech_skills)

    # 6. Normalize Experience
    rel_exp = _normalize_single_experience(canonical.get("relevant_experience"), "relevant_experience")
    tot_exp = _normalize_single_experience(canonical.get("total_experience"), "total_experience")
    exp_str = _normalize_single_experience(canonical.get("experience"), "experience")
    exp_details = _normalize_prose_value(canonical.get("experience_details"), "experience_details")

    if not exp_str:
        parts = []
        if rel_exp:
            parts.append(f"Relevant Experience: {rel_exp}")
        if tot_exp:
            parts.append(f"Total Professional Experience: {tot_exp}")
        if parts:
            exp_str = "; ".join(parts)
        elif allow_external_defaults:
            exp_str = "Not specified"
            warnings.append("Experience range omitted; marked as 'Not specified' (editable before confirming).")
        else:
            raise UploadValidationError(
                "Missing 'experience': provide required experience range or details.", 422
            )
    if not rel_exp and exp_str and exp_str != "Not specified":
        rel_exp = exp_str

    # 7. Normalize Qualifications
    qualifications = _dedupe_preserve_order(
        _normalize_list_of_strings(canonical.get("qualifications"), "qualifications")
    )
    pref_qualifications = _dedupe_preserve_order(
        _normalize_list_of_strings(canonical.get("preferred_qualifications"), "preferred_qualifications")
    )
    if not qualifications:
        if allow_external_defaults:
            qualifications = ["Bachelor's degree or equivalent qualification in a relevant discipline."]
            warnings.append("Educational qualifications omitted; defaulted cleanly (editable before confirming).")
        else:
            raise UploadValidationError(
                "Missing 'qualifications': provide educational qualifications.", 422
            )

    # 8. Normalize Overview, Summary, Responsibilities, and Additional Notes
    seniority = _normalize_prose_value(canonical.get("seniority_level"), "seniority_level") or "Mid-Level"
    overview = _normalize_prose_value(canonical.get("job_overview"), "job_overview")
    summary = _normalize_prose_value(canonical.get("job_summary"), "job_summary")
    if not summary:
        if overview:
            summary = overview.split("\n\n")[0].strip()
        elif allow_external_defaults:
            summary = f"{job_title} role requiring {', '.join(tech_skills[:5])}."
            warnings.append("Job summary omitted; synthesized from job title and required skills.")
        else:
            raise UploadValidationError("Missing 'job_summary' in Job Description.", 422)
    if not overview:
        overview = summary

    responsibilities = _dedupe_preserve_order(
        _normalize_list_of_strings(canonical.get("responsibilities"), "responsibilities")
    )
    if not responsibilities:
        if allow_external_defaults:
            responsibilities = [
                f"Apply {', '.join(tech_skills[:6])} to execute {job_title} deliverables."
            ]
            warnings.append("Responsibilities omitted; synthesized a baseline item from supplied skills.")
        else:
            raise UploadValidationError(
                "Missing 'responsibilities': at least one responsibility is required.", 422
            )

    if "additional_requirements" in canonical:
        additional_notes = _dedupe_preserve_order(
            _normalize_list_of_strings(canonical.get("additional_requirements"), "additional_requirements")
        )

    formatted_jd = _normalize_prose_value(canonical.get("formatted_jd"), "formatted_jd")
    normalized_dict: dict[str, Any] = {
        "job_title": job_title,
        "seniority_level": seniority,
        "job_type": job_type,
        "relevant_experience": rel_exp,
        "total_experience": tot_exp,
        "job_overview": overview,
        "job_summary": summary,
        "responsibilities": responsibilities,
        "core_skills": core_skills,
        "domain_skills": domain_skills,
        "technical_skills": tech_skills,
        "mandatory_skills": mand_skills,
        "preferred_skills": pref_skills,
        "experience": exp_str,
        "experience_details": exp_details,
        "qualifications": qualifications,
        "preferred_qualifications": pref_qualifications,
        "formatted_jd": formatted_jd,
    }
    if not normalized_dict["formatted_jd"]:
        normalized_dict["formatted_jd"] = format_jd_document(normalized_dict)

    return normalized_dict, additional_notes, warnings


def parse_and_normalize_jd(
    jd_input: str | dict[str, Any],
    *,
    source_type: JDSourceType = "manual_json",
    require_approved_status: bool = False,
    allow_external_defaults: bool = True,
    _emit_trace: bool = True,
) -> JDParseResponse:
    """Unified entry point normalizing & validating any internal or external JD JSON."""
    if isinstance(jd_input, str):
        raw_str = jd_input.strip()
        if not raw_str:
            raise UploadValidationError(
                "Job Description JSON content is empty.", status_code=422
            )
        try:
            parsed = json.loads(raw_str)
        except json.JSONDecodeError as exc:
            raise UploadValidationError(
                f"Invalid Job Description JSON syntax (line {exc.lineno}, column {exc.colno}).",
                status_code=422,
            ) from exc
    elif isinstance(jd_input, dict):
        parsed = dict(jd_input)
    else:
        raise UploadValidationError(
            "Invalid Job Description payload type: expected JSON object.", status_code=422
        )

    if not isinstance(parsed, dict):
        raise UploadValidationError(
            "Job Description JSON must be a top-level JSON object ({...}).", status_code=422
        )

    if parsed.get("success") is False:
        raise UploadValidationError(
            "The provided Job Description JSON represents a failed response and cannot be used.",
            status_code=422,
        )

    raw_status = parsed.get("status")
    cleaned_status = str(raw_status).strip().lower() if raw_status is not None else None
    if require_approved_status and cleaned_status is not None:
        if cleaned_status not in ("approved", "confirmed_for_screening"):
            raise UploadValidationError(
                f"Only an approved or confirmed Job Description may enter resume processing (got status '{raw_status}').",
                status_code=422,
            )
    elif cleaned_status in ("draft", "rejected"):
        raise UploadValidationError(
            f"Job Description with status '{raw_status}' cannot be processed.", status_code=422
        )

    # Support /approve-jd, /generate-jd, or external wrapper envelopes
    inner = parsed
    for wrapper_key in ("data", "job_description", "jd", "job"):
        candidate = inner.get(wrapper_key)
        if isinstance(candidate, dict) and candidate:
            inner = candidate
            break

    normalized_dict, additional_notes, warnings = normalize_jd_payload(
        inner, allow_external_defaults=allow_external_defaults
    )

    try:
        validated_jd = JobDescription.model_validate(normalized_dict)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ())) or "jd"
        msg = first.get("msg", "Invalid schema").removeprefix("Value error, ")
        raise UploadValidationError(
            f"Provided Job Description failed validation on '{loc}': {msg}",
            status_code=422,
        ) from exc

    if cleaned_status == "approved" or source_type in ("step2_approved", "sample_jd"):
        jd_status: JDApprovalStatus = "approved"
        requires_confirmation = False
    elif cleaned_status == "confirmed_for_screening":
        jd_status = "confirmed_for_screening"
        requires_confirmation = False
    else:
        jd_status = "external_unapproved"
        requires_confirmation = True

    parsed_response = JDParseResponse(
        message="Job description parsed, normalized, and validated successfully.",
        source_type=source_type,
        jd_status=jd_status,
        requires_confirmation=requires_confirmation,
        cached=False,
        used_gemini=False,
        jd=validated_jd,
        additional_notes=additional_notes,
        normalization_warnings=warnings,
    )
    if _emit_trace:
        emit_trace_stage(
            stage="Module 2: JD Parsing & Normalization",
            operation_name="parse_and_normalize_jd",
            ai_api_used=False,
            result_source="PYTHON_LOCAL",
            input_info={
                "source_type": source_type,
                "require_approved_status": require_approved_status,
                "raw_keys": sorted(str(k) for k in inner.keys())[:25],
            },
            execution_info={"api_operation": "python_jd_schema_normalizer"},
            post_processing_steps=[
                {"step": "normalize_jd_payload", "warnings": warnings},
                {"step": "JobDescription.model_validate", "jd_status": jd_status},
            ],
            final_result={
                "job_title": validated_jd.job_title,
                "jd_status": jd_status,
                "technical_skills_count": len(validated_jd.technical_skills),
                "next_stage": "Module 2: Resume Batch Upload & Validation",
            },
        )
    return parsed_response


def parse_approved_jd_input(jd_input: str | dict[str, Any]) -> JobDescription:
    """Parse, normalize, and validate JD input entering Module 2 resume screening."""
    result = parse_and_normalize_jd(
        jd_input,
        source_type="exported_json",
        require_approved_status=True,
        allow_external_defaults=True,
    )
    return result.jd


def parse_jd_json_file(
    file_bytes: bytes,
    filename: str,
    *,
    source_type: JDSourceType = "manual_json",
) -> JDParseResponse:
    """Validate an uploaded JD .json file and route it through the unified JD normalizer."""
    raw_name = Path((filename or "").strip()).name
    if not raw_name or not raw_name.lower().endswith(".json"):
        raise UploadValidationError(
            f"Unsupported file format for '{raw_name or 'upload'}'. Please upload a .json file.",
            status_code=422,
        )
    if not file_bytes:
        raise UploadValidationError(f"Uploaded JD JSON file '{raw_name}' is empty (0 bytes).", 422)

    max_size = get_max_file_size_bytes()
    if len(file_bytes) > max_size:
        raise UploadValidationError(
            f"Uploaded JD JSON file '{raw_name}' exceeds maximum allowed size.", status_code=413
        )

    try:
        decoded = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise UploadValidationError(
            f"JD JSON file '{raw_name}' is not valid UTF-8 text.", status_code=422
        ) from exc

    return parse_and_normalize_jd(
        decoded,
        source_type=source_type,
        require_approved_status=(source_type == "exported_json"),
        allow_external_defaults=True,
    )


def _try_deterministic_jd_text_parse(text: str) -> dict[str, Any] | None:
    """Extract fields deterministically from structured/Markdown text JDs to save Gemini tokens."""
    if not text or len(text.strip()) < 40:
        return None

    # Check if text contains explicit structured JD headings cleanly parseable without an LLM.
    heading_hits = sum(
        1
        for pat in (
            r"(?im)^(?:#{1,3}\s*)?(?:\*\*)?job\s+title\s*:",
            r"(?im)^(?:#{1,3}\s*)?(?:key\s+)?responsibilities\b",
            r"(?im)^(?:#{1,3}\s*)?(?:required\s+)?(?:technical\s+)?skills\b",
            r"(?im)^(?:#{1,3}\s*)?experience(?:\s+requirements)?\b",
        )
        if re.search(pat, text)
    )
    if heading_hits < 3:
        return None

    # Normalize standard headings into level-3 Markdown headings for sync_jd_from_document
    md_text = re.sub(
        r"(?im)^(?:#{1,3}\s*)?(?:\*\*)?(job overview|key responsibilities|required technical skills|experience requirements|education and qualifications|educational qualifications)(?:\*\*)?\s*:?\s*$",
        lambda m: f"### {m.group(1).title()}",
        text,
    )
    synced = sync_jd_from_document({}, md_text)
    if synced.get("job_title") and (synced.get("technical_skills") or synced.get("core_skills")) and synced.get("responsibilities"):
        return synced
    return None


def _build_jd_pdf_extraction_prompt(jd_text: str) -> str:
    return f"""[ROLE]
You are an enterprise HR data extraction assistant parsing an unstructured Job Description PDF into strict JSON.

[TASK]
Extract ONLY factual information explicitly stated in the Job Description text below into the JobDescription JSON fields:
- `job_title`, `seniority_level`, `job_type`
- `job_overview`, `job_summary`
- `responsibilities` (list of key responsibilities)
- `technical_skills`, `mandatory_skills`, `preferred_skills`, `core_skills`
- `relevant_experience`, `total_experience`, `experience`, `experience_details`
- `qualifications`, `preferred_qualifications`

[RULES]
1. Handle bullet lists, tables, line wraps, and varied section headers cleanly.
2. Never invent company names, salaries, or skills absent from the PDF text.
3. Return ONLY valid JSON matching the requested schema.

[JOB DESCRIPTION PDF TEXT]
\"\"\"
{jd_text}
\"\"\""""


def parse_jd_document_file(
    file_bytes: bytes,
    filename: str,
    *,
    allowed_extensions: tuple[str, ...] = (".pdf", ".docx", ".doc"),
) -> JDParseResponse:
    """Extract, normalize, validate, and cache an externally uploaded JD document (PDF, DOCX, or DOC)."""
    from services.jd_generation.jd_generator import JDGeneratorError, call_gemini_structured
    from services.resume_processing.queue_service import NonRetryableResumeError
    from services.resume_processing.resume_extraction_service import inspect_document

    raw_name = Path((filename or "").strip()).name
    lower_name = raw_name.lower()
    if not raw_name or not lower_name.endswith(allowed_extensions):
        allowed_str = ", ".join(allowed_extensions)
        raise UploadValidationError(
            f"Unsupported file format for '{raw_name or 'upload'}'. Allowed formats: {allowed_str}.",
            status_code=422,
        )
    if not file_bytes:
        raise UploadValidationError(f"Uploaded JD file '{raw_name}' is empty (0 bytes).", 422)

    max_size = get_max_file_size_bytes()
    if len(file_bytes) > max_size:
        raise UploadValidationError(
            f"Uploaded JD document '{raw_name}' exceeds maximum allowed size.", status_code=413
        )

    valid_bin, bin_err, _ = _validate_document_binary_signature(raw_name, file_bytes)
    if not valid_bin:
        raise UploadValidationError(bin_err, status_code=422)

    ext = Path(lower_name).suffix
    src_type: JDSourceType = (
        "manual_docx" if ext == ".docx" else ("manual_doc" if ext == ".doc" else "manual_pdf")
    )
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    cache_key = f"{src_type}:{file_hash}"
    if cache_key in _JD_PARSE_CACHE:
        cached_resp = _JD_PARSE_CACHE[cache_key]
        emit_trace_stage(
            stage="Module 2: JD Document Extraction",
            operation_name="parse_jd_document_file",
            ai_api_used=False,
            result_source="CACHE",
            input_info={"filename": raw_name, "source_type": src_type, "file_hash": file_hash[:16]},
            execution_info={"api_operation": "jd_parse_cache_lookup"},
            final_result={
                "job_title": cached_resp.jd.job_title,
                "used_gemini": cached_resp.used_gemini,
                "cached": True,
                "next_stage": "Module 2: Resume Batch Upload & Validation",
            },
        )
        return cached_resp.model_copy(update={"cached": True})

    # Inspect document safely using temporary file with matching extension
    TEMP_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_path = TEMP_UPLOAD_ROOT / f"jd_tmp_{uuid.uuid4().hex[:10]}{ext}"
    try:
        tmp_path.write_bytes(file_bytes)
        try:
            inspection = inspect_document(tmp_path)
        except NonRetryableResumeError as exc:
            raise UploadValidationError(str(exc), status_code=422) from exc
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    if inspection.pdf_type == "scanned_or_image" or inspection.char_count < 40:
        raise UploadValidationError(
            "Uploaded JD PDF appears to be scanned or has insufficient extractable text. "
            "Please upload a text-based document or convert it using OCR first.",
            status_code=422,
        )

    started = time.perf_counter()
    warnings = list(inspection.extraction_warnings)
    used_gemini = False
    raw_jd_dict = _try_deterministic_jd_text_parse(inspection.extracted_text)
    prompt_sent: str | None = None
    ai_cap: dict[str, Any] = {}

    if raw_jd_dict is None:
        used_gemini = True
        prompt_sent = _build_jd_pdf_extraction_prompt(inspection.extracted_text[:15000])
        try:
            with trace_ai_context() as ai_cap:
                raw_jd_dict = call_gemini_structured(
                    prompt=prompt_sent,
                    response_schema=JobDescription,
                    temperature=0.1,
                )
        except JDGeneratorError as exc:
            raise UploadValidationError(exc.message, status_code=exc.status_code) from exc

    parsed_resp = parse_and_normalize_jd(
        raw_jd_dict,
        source_type=src_type,
        require_approved_status=False,
        allow_external_defaults=True,
        _emit_trace=False,
    )
    combined_warnings = _dedupe_preserve_order(warnings + parsed_resp.normalization_warnings)
    final_resp = parsed_resp.model_copy(
        update={
            "message": f"JD {ext.upper().lstrip('.')} extracted, normalized, and validated. Please review and confirm before screening.",
            "used_gemini": used_gemini,
            "cached": False,
            "normalization_warnings": combined_warnings,
        }
    )
    _JD_PARSE_CACHE[cache_key] = final_resp
    emit_trace_stage(
        stage="Module 2: JD Document Extraction",
        operation_name="parse_jd_document_file",
        ai_api_used=used_gemini,
        result_source="LIVE_API" if used_gemini else "PYTHON_LOCAL",
        input_info={
            "filename": raw_name,
            "document_format": inspection.document_format,
            "char_count": inspection.char_count,
            "source_type": src_type,
        },
        prompt_info=(
            {"rendered_prompt": prompt_sent, "response_schema": "JobDescription", "temperature": 0.1}
            if prompt_sent
            else None
        ),
        execution_info=(
            {**ai_cap, "api_operation": "client.models.generate_content", "duration_ms": round((time.perf_counter() - started) * 1000, 2)}
            if used_gemini
            else {"api_operation": "_try_deterministic_jd_text_parse", "duration_ms": round((time.perf_counter() - started) * 1000, 2)}
        ),
        output_info={"raw_parsed_jd": raw_jd_dict} if used_gemini else None,
        post_processing_steps=[
            {"step": "parse_and_normalize_jd", "warnings": combined_warnings},
        ],
        final_result={
            "job_title": final_resp.jd.job_title,
            "jd_status": final_resp.jd_status,
            "used_gemini": used_gemini,
            "next_stage": "Module 2: Resume Batch Upload & Validation",
        },
    )
    return final_resp


def parse_jd_pdf_file(file_bytes: bytes, filename: str) -> JDParseResponse:
    """Extract, normalize, validate, and cache an externally uploaded Job Description PDF."""
    return parse_jd_document_file(file_bytes, filename, allowed_extensions=(".pdf",))


def revalidate_reviewed_jd(
    jd_payload: dict[str, Any],
    *,
    formatted_jd: str | None = None,
    source_type: JDSourceType = "manual_json",
    confirm: bool = False,
) -> JDParseResponse:
    """Synchronize edited Markdown/fields and re-validate JD before optional screening confirmation."""
    synced = dict(jd_payload)
    if formatted_jd is not None and formatted_jd.strip():
        synced = sync_jd_from_document(synced, formatted_jd.strip())

    # Preserve external/confirmed status accurately during edit vs explicit worker confirmation
    cleaned_input = {k: v for k, v in synced.items() if k != "status"}
    if confirm:
        cleaned_input["status"] = "confirmed_for_screening"

    resp = parse_and_normalize_jd(
        cleaned_input,
        source_type=source_type,
        require_approved_status=False,
        allow_external_defaults=True,
    )
    return resp.model_copy(
        update={
            "message": (
                "JD confirmed and ready for resume processing."
                if confirm
                else "Edited JD validated successfully."
            )
        }
    )


def compute_jd_signature(approved_jd: JobDescription) -> str:
    """Create a deterministic SHA-256 fingerprint for an approved JD."""
    canonical = {
        "job_title": approved_jd.job_title,
        "job_type": approved_jd.job_type,
        "relevant_experience": approved_jd.relevant_experience,
        "total_experience": approved_jd.total_experience,
        "technical_skills": approved_jd.technical_skills,
        "mandatory_skills": approved_jd.mandatory_skills,
        "preferred_skills": approved_jd.preferred_skills,
        "responsibilities": approved_jd.responsibilities,
        "qualifications": approved_jd.qualifications,
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


async def validate_and_stage_batch(
    files: list[UploadFile],
    approved_jd: JobDescription,
    max_file_size_bytes: int | None = None,
) -> tuple[str, list[UploadedResumeJob], list[RejectedFileInfo]]:
    """Validate up to 20 uploaded PDF files independently, keeping valid files when others fail."""
    if not files:
        raise UploadValidationError(
            "At least one PDF resume must be uploaded.", status_code=422
        )

    if len(files) > MAX_BATCH_FILES:
        raise UploadValidationError(
            f"Maximum {MAX_BATCH_FILES} PDF files are allowed per batch (received {len(files)}).",
            status_code=422,
        )

    size_limit = max_file_size_bytes or get_max_file_size_bytes()
    size_limit_mb = round(size_limit / (1024 * 1024), 2)

    batch_id = f"batch_{uuid.uuid4().hex[:12]}"
    batch_dir = TEMP_UPLOAD_ROOT / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    staged_jobs: list[UploadedResumeJob] = []
    rejected_files: list[RejectedFileInfo] = []
    seen_hashes: dict[str, str] = {}
    seen_filenames: set[str] = set()

    try:
        for idx, upload in enumerate(files, start=1):
            raw_name = Path((upload.filename or "").strip()).name
            display_name = raw_name or f"file_{idx}"

            if not raw_name:
                rejected_files.append(
                    RejectedFileInfo(
                        filename=display_name,
                        reason="Uploaded file is missing a filename.",
                        error_code="MISSING_FILENAME",
                    )
                )
                continue

            if not raw_name.lower().endswith(ALLOWED_RESUME_EXTENSIONS):
                rejected_files.append(
                    RejectedFileInfo(
                        filename=raw_name,
                        reason=(
                            f"Invalid file format for '{raw_name}'. "
                            "Only PDF (.pdf) and Word (.docx, .doc) files are accepted."
                        ),
                        error_code="UNSUPPORTED_FILE_TYPE",
                    )
                )
                continue

            lowered_name = raw_name.lower()
            if lowered_name in seen_filenames:
                rejected_files.append(
                    RejectedFileInfo(
                        filename=raw_name,
                        reason=f"Duplicate filename detected in batch: '{raw_name}'.",
                        error_code="DUPLICATE_FILENAME",
                    )
                )
                continue

            content = await upload.read()
            file_size = len(content)
            if file_size == 0:
                rejected_files.append(
                    RejectedFileInfo(
                        filename=raw_name,
                        reason=f"Uploaded file '{raw_name}' is empty (0 bytes).",
                        error_code="EMPTY_FILE",
                    )
                )
                continue

            if file_size > size_limit:
                rejected_files.append(
                    RejectedFileInfo(
                        filename=raw_name,
                        reason=f"File '{raw_name}' exceeds maximum allowed size of {size_limit_mb} MB.",
                        error_code="FILE_TOO_LARGE",
                    )
                )
                continue

            valid_sig, sig_err, sig_code = _validate_document_binary_signature(raw_name, content)
            if not valid_sig:
                rejected_files.append(
                    RejectedFileInfo(
                        filename=raw_name,
                        reason=sig_err,
                        error_code=sig_code,
                    )
                )
                continue

            file_hash = hashlib.sha256(content).hexdigest()
            if file_hash in seen_hashes:
                first_name = seen_hashes[file_hash]
                rejected_files.append(
                    RejectedFileInfo(
                        filename=raw_name,
                        reason=f"Duplicate file content detected: '{raw_name}' is identical to '{first_name}'.",
                        error_code="DUPLICATE_FILE_HASH",
                    )
                )
                continue

            seen_filenames.add(lowered_name)
            seen_hashes[file_hash] = raw_name

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            candidate_id = f"cand_{uuid.uuid4().hex[:12]}"
            safe_name = _sanitize_filename(raw_name)
            temp_path = batch_dir / f"{job_id}_{safe_name}"
            temp_path.write_bytes(content)

            now = _utc_now_iso()
            staged_jobs.append(
                UploadedResumeJob(
                    job_id=job_id,
                    candidate_id=candidate_id,
                    batch_id=batch_id,
                    filename=raw_name,
                    file_size_bytes=file_size,
                    sha256_hash=file_hash,
                    temp_file_path=str(temp_path),
                    status="pending",
                    retry_count=0,
                    error_message=None,
                    created_at=now,
                    updated_at=now,
                )
            )
    except Exception:
        shutil.rmtree(batch_dir, ignore_errors=True)
        raise

    if not staged_jobs:
        shutil.rmtree(batch_dir, ignore_errors=True)
        all_too_large = bool(rejected_files) and all(
            item.error_code == "FILE_TOO_LARGE" for item in rejected_files
        )
        summary_reasons = "; ".join(item.reason for item in rejected_files[:5])
        if len(rejected_files) > 5:
            summary_reasons += f" (+{len(rejected_files) - 5} more file errors)"
        raise UploadValidationError(
            summary_reasons or "No valid PDF resumes found in upload batch.",
            status_code=413 if all_too_large else 422,
        )

    emit_trace_stage(
        stage="Module 2: Batch Resume Upload & Validation",
        operation_name="validate_and_stage_batch",
        ai_api_used=False,
        result_source="PYTHON_LOCAL",
        context_ids={"batch_id": batch_id, "flow_id": batch_id},
        input_info={
            "uploaded_file_count": len(files),
            "jd_title": approved_jd.job_title,
            "max_size_mb": size_limit_mb,
        },
        execution_info={"api_operation": "python_binary_signature_and_sha256_validation"},
        python_processing={
            "source_file": "backend/services/resume_processing/upload_service.py",
            "function_name": "validate_and_stage_batch",
            "validation_rules": [
                f"Batch file count <= {MAX_BATCH_FILES}",
                f"Allowed extensions: {', '.join(ALLOWED_RESUME_EXTENSIONS)}",
                f"File size <= {size_limit_mb} MB and > 0 bytes",
                "Binary header verification (%PDF- / ZIP PK / OLE2)",
                "SHA-256 duplicate content deduplication",
            ],
            "final_processed_output": {
                "accepted_count": len(staged_jobs),
                "rejected_count": len(rejected_files),
            },
        },
        final_result={
            "batch_id": batch_id,
            "accepted_files": [
                {"job_id": j.job_id, "candidate_id": j.candidate_id, "filename": j.filename, "size_bytes": j.file_size_bytes}
                for j in staged_jobs
            ],
            "rejected_files": [r.model_dump() for r in rejected_files],
            "next_stage": "Module 5: Queue & Background Worker -> Resume Extraction",
        },
    )
    return batch_id, staged_jobs, rejected_files


def cleanup_batch_files(batch_id: str) -> None:
    """Remove temporary uploaded PDF files for a batch."""
    batch_dir = TEMP_UPLOAD_ROOT / batch_id
    if batch_dir.exists():
        shutil.rmtree(batch_dir, ignore_errors=True)
