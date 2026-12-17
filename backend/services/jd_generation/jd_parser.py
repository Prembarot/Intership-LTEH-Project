"""Response extraction, JSON parsing, normalization, and Markdown document formatting."""

import json
import re
from typing import Any

from schemas.jd_experience import format_experience_range
from schemas.jd_schema import JDGenerateRequest, JobDescription

ALLOWED_JD_FIELDS = frozenset(JobDescription.model_fields.keys())


class JDParseError(ValueError):
    """Raised when an LLM response is empty, unparseable, or structurally invalid."""


# =============================================================================
# 1. Response Extraction & JSON Parsing
# =============================================================================


def strip_markdown_code_fences(raw_text: str) -> str:
    """Remove surrounding Markdown code fences (e.g., ```json ... ```) if present."""
    cleaned = raw_text.strip()
    fence_match = re.match(
        r"^```(?:json)?\s*\n?(.*?)\n?\s*```$",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def extract_response_text(response: Any) -> str:
    """Validate and extract non-empty text from a Gemini response object."""
    raw_text = getattr(response, "text", None) if response is not None else None
    if not raw_text or not str(raw_text).strip():
        raise JDParseError("Gemini returned an empty response. Please try again.")
    return str(raw_text)


def parse_gemini_json(raw_text: str) -> dict[str, Any]:
    """Parse raw response text (with optional code fences) into a JSON dictionary."""
    cleaned_text = strip_markdown_code_fences(raw_text)
    if not cleaned_text:
        raise JDParseError("Gemini returned an empty response. Please try again.")

    try:
        parsed_json = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        raise JDParseError(
            "Gemini returned invalid JSON output that could not be parsed."
        ) from exc

    if not isinstance(parsed_json, dict):
        raise JDParseError("Gemini returned an unexpected JSON structure.")
    return parsed_json


# =============================================================================
# 2. Field Filtering & Normalization
# =============================================================================


def extract_bullets(block: str) -> list[str]:
    """Extract cleaned bullet lines from a Markdown section block."""
    items: list[str] = []
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if line.startswith(("- ", "* ")):
            cleaned = line[2:].strip()
            if cleaned:
                items.append(cleaned)
    return items


def extract_skill_name(skill_line: str) -> str:
    """Extract concise skill name from 'Skill: Explanation' bullet lines."""
    clean = re.sub(r"^\*\*(.+?)\*\*", r"\1", skill_line).strip()
    if ":" in clean:
        return clean.split(":", 1)[0].strip(" *")
    return clean.strip(" *")


def filter_to_approved_fields(parsed_json: dict[str, Any]) -> dict[str, Any]:
    """Retain only approved JobDescription schema keys, dropping extraneous fields."""
    return {
        key: value
        for key, value in parsed_json.items()
        if key in ALLOWED_JD_FIELDS
    }


def filter_to_supplied_skills(
    candidate_skills: list[str], supplied_skills: list[str]
) -> list[str]:
    """Ensure skill name lists stay grounded in worker-supplied skills."""
    supplied_lookup = {
        s.strip().lower(): s.strip() for s in supplied_skills if s.strip()
    }
    filtered: list[str] = []
    seen: set[str] = set()
    for skill in candidate_skills:
        clean = str(skill).strip()
        key = clean.lower()
        if key in supplied_lookup and key not in seen:
            filtered.append(supplied_lookup[key])
            seen.add(key)
    return filtered


def filter_skill_descriptions_to_supplied(
    skill_lines: list[str], supplied_skills: list[str]
) -> list[str]:
    """Keep only skill description bullets whose skill name matches supplied skills."""
    supplied_lower = {s.strip().lower() for s in supplied_skills if s.strip()}
    kept: list[str] = []
    for line in skill_lines:
        clean = str(line).strip()
        if not clean:
            continue
        name = extract_skill_name(clean).lower()
        if name in supplied_lower or any(
            s in name or name in s for s in supplied_lower
        ):
            kept.append(clean)
    return kept


def normalize_experience_fields(
    parsed_json: dict[str, Any], request: JDGenerateRequest
) -> None:
    """Enforce exact worker-supplied job type and experience ranges."""
    relevant_exp_str = format_experience_range(request.relevant_experience)
    total_exp_str = format_experience_range(request.total_experience)

    parsed_json["job_title"] = request.job_title
    parsed_json["job_type"] = request.job_type
    parsed_json["relevant_experience"] = relevant_exp_str
    parsed_json["total_experience"] = total_exp_str
    parsed_json["experience"] = (
        f"Relevant Experience: {relevant_exp_str}; "
        f"Total Professional Experience: {total_exp_str}"
    )


def normalize_skill_fields(
    parsed_json: dict[str, Any], supplied_skills: list[str]
) -> None:
    """Ground technical, mandatory, preferred, and descriptive skills in worker inputs."""
    parsed_json["technical_skills"] = supplied_skills

    mandatory = filter_to_supplied_skills(
        list(parsed_json.get("mandatory_skills") or []), supplied_skills
    )
    preferred = filter_to_supplied_skills(
        list(parsed_json.get("preferred_skills") or []), supplied_skills
    )
    mandatory_lower = {s.lower() for s in mandatory}
    preferred = [s for s in preferred if s.lower() not in mandatory_lower]

    if not mandatory:
        preferred_lower = {p.lower() for p in preferred}
        mandatory = (
            [s for s in supplied_skills if s.lower() not in preferred_lower]
            or supplied_skills
        )

    parsed_json["mandatory_skills"] = mandatory
    parsed_json["preferred_skills"] = preferred

    core_filtered = filter_skill_descriptions_to_supplied(
        list(parsed_json.get("core_skills") or []), supplied_skills
    )
    domain_filtered = filter_skill_descriptions_to_supplied(
        list(parsed_json.get("domain_skills") or []), supplied_skills
    )
    if not core_filtered and not domain_filtered:
        core_filtered = list(supplied_skills)

    parsed_json["core_skills"] = core_filtered
    parsed_json["domain_skills"] = domain_filtered


def _clean_qualification_items(raw_items: Any) -> list[str]:
    """Normalize and deduplicate qualification entries, removing blank/placeholder text."""
    placeholders = {"none", "n/a", "na", "not specified", "not_specified", "null", "-"}
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items or []:
        text = str(item).strip()
        lowered = text.lower()
        if text and lowered not in placeholders and lowered not in seen:
            cleaned.append(text)
            seen.add(lowered)
    return cleaned


def normalize_qualification_fields(
    parsed_json: dict[str, Any],
    supplied_qualifications: list[str],
    job_title: str = "",
) -> None:
    """Preserve worker-supplied qualifications or normalize AI-generated role qualifications."""
    cleaned_supplied = _clean_qualification_items(supplied_qualifications)

    if cleaned_supplied:
        parsed_json["qualifications"] = cleaned_supplied
        parsed_json["preferred_qualifications"] = []
        return

    ai_quals = _clean_qualification_items(parsed_json.get("qualifications"))
    ai_pref_quals = _clean_qualification_items(
        parsed_json.get("preferred_qualifications")
    )
    quals_lower = {q.lower() for q in ai_quals}
    ai_pref_quals = [p for p in ai_pref_quals if p.lower() not in quals_lower]

    if not ai_quals and ai_pref_quals:
        ai_quals = ai_pref_quals
        ai_pref_quals = []
    elif not ai_quals:
        fallback_target = job_title.strip() or "this role"
        ai_quals = [
            f"Bachelor's degree in a discipline relevant to {fallback_target}."
        ]

    parsed_json["qualifications"] = ai_quals
    parsed_json["preferred_qualifications"] = ai_pref_quals


def reconcile_generated_jd(
    parsed_json: dict[str, Any], request: JDGenerateRequest
) -> dict[str, Any]:
    """Enforce exact worker inputs, validate completeness, and render document."""
    cleaned = filter_to_approved_fields(parsed_json)
    normalize_experience_fields(cleaned, request)

    supplied_skills: list[str] = []
    seen_skills: set[str] = set()
    for s in request.skills:
        item = s.strip()
        if item and item.lower() not in seen_skills:
            supplied_skills.append(item)
            seen_skills.add(item.lower())
    normalize_skill_fields(cleaned, supplied_skills)
    normalize_qualification_fields(
        cleaned, request.education_qualifications, job_title=request.job_title
    )

    summary = str(cleaned.get("job_summary") or "").strip()
    overview = str(cleaned.get("job_overview") or "").strip()
    if not summary and overview:
        summary = overview.split("\n\n")[0].strip()
    if not summary:
        raise JDParseError(
            "Gemini returned an incomplete job description missing a job summary. Please try again."
        )
    cleaned["job_summary"] = summary
    if not overview:
        cleaned["job_overview"] = summary

    raw_responsibilities = cleaned.get("responsibilities") or []
    cleaned_responsibilities = [
        str(item).strip()
        for item in raw_responsibilities
        if isinstance(item, str) and str(item).strip()
    ]
    if not cleaned_responsibilities:
        raise JDParseError(
            "Gemini returned an incomplete job description missing key responsibilities. Please try again."
        )
    cleaned["responsibilities"] = cleaned_responsibilities

    cleaned["formatted_jd"] = format_jd_document(cleaned)
    return cleaned


# =============================================================================
# 3. Document Formatting & Markdown Synchronization
# =============================================================================


def format_skills_section(core_skills: list[str], domain_skills: list[str]) -> str:
    """Render Required Technical Skills Markdown section without empty subsections."""
    blocks = ["### Required Technical Skills"]
    if core_skills and domain_skills:
        blocks.append(
            "**Core Skills**\n\n" + "\n".join(f"- {item}" for item in core_skills)
        )
        blocks.append(
            "**Domain Skills**\n\n" + "\n".join(f"- {item}" for item in domain_skills)
        )
    else:
        combined = core_skills or domain_skills
        blocks.append("\n".join(f"- {item}" for item in combined))
    return "\n\n".join(blocks)


def format_experience_section(data: dict[str, Any]) -> str:
    """Render Experience Requirements Markdown section."""
    rel_exp = str(data.get("relevant_experience", "")).strip()
    tot_exp = str(data.get("total_experience", "")).strip()
    job_type = str(data.get("job_type", "")).strip()
    exp_summary = str(data.get("experience", "")).strip()
    exp_details = str(data.get("experience_details", "")).strip()

    bullets: list[str] = []
    if rel_exp:
        bullets.append(f"- Relevant Experience: {rel_exp}")
    if tot_exp:
        bullets.append(f"- Total Professional Experience: {tot_exp}")
    if job_type:
        bullets.append(f"- Employment Type: {job_type}")
    if not bullets and exp_summary:
        bullets.append(f"- Experience: {exp_summary}")

    parts = ["### Experience Requirements"]
    if bullets:
        parts.append("\n".join(bullets))
    if exp_details:
        parts.append(exp_details)

    return "\n\n".join(parts) if len(parts) > 1 else ""


def format_education_section(
    qualifications: list[str], preferred_qualifications: list[str]
) -> str:
    """Render Education and Qualifications Markdown section when entries exist."""
    if not qualifications and not preferred_qualifications:
        return ""

    blocks = ["### Education and Qualifications"]
    if qualifications and preferred_qualifications:
        blocks.append(
            "**Mandatory Qualifications**\n\n"
            + "\n".join(f"- {item}" for item in qualifications)
        )
        blocks.append(
            "**Preferred Qualifications**\n\n"
            + "\n".join(f"- {item}" for item in preferred_qualifications)
        )
    elif qualifications:
        blocks.append("\n".join(f"- {item}" for item in qualifications))
    else:
        blocks.append(
            "**Preferred Qualifications**\n\n"
            + "\n".join(f"- {item}" for item in preferred_qualifications)
        )
    return "\n\n".join(blocks)


def format_jd_document(jd: JobDescription | dict[str, Any]) -> str:
    """Render a structured JobDescription into a concise corporate Markdown document."""
    data = jd.model_dump() if isinstance(jd, JobDescription) else dict(jd)

    job_title = str(data.get("job_title", "")).strip()
    seniority = str(data.get("seniority_level", "")).strip() or "Mid-Level"
    overview = (
        str(data.get("job_overview", "")).strip()
        or str(data.get("job_summary", "")).strip()
    )
    responsibilities = [
        str(x).strip()
        for x in (data.get("responsibilities") or [])
        if str(x).strip()
    ]

    core_skills = [
        str(x).strip() for x in (data.get("core_skills") or []) if str(x).strip()
    ]
    domain_skills = [
        str(x).strip() for x in (data.get("domain_skills") or []) if str(x).strip()
    ]
    if not core_skills and not domain_skills:
        core_skills = [
            str(x).strip()
            for x in (data.get("technical_skills") or [])
            if str(x).strip()
        ]

    sections = [
        f"**Job Title:** {job_title}",
        f"**Seniority Level:** {seniority}",
    ]
    if overview:
        sections.append(f"### Job Overview\n\n{overview}")
    if responsibilities:
        sections.append(
            "### Key Responsibilities\n\n"
            + "\n".join(f"- {item}" for item in responsibilities)
        )
    if core_skills or domain_skills:
        sections.append(format_skills_section(core_skills, domain_skills))

    experience_section = format_experience_section(data)
    if experience_section:
        sections.append(experience_section)

    qualifications = [
        str(x).strip() for x in (data.get("qualifications") or []) if str(x).strip()
    ]
    pref_qualifications = [
        str(x).strip()
        for x in (data.get("preferred_qualifications") or [])
        if str(x).strip()
    ]
    education_section = format_education_section(qualifications, pref_qualifications)
    if education_section:
        sections.append(education_section)

    rendered = "\n\n".join(section for section in sections if section.strip())
    return re.sub(r"\n{3,}", "\n\n", rendered).strip()


def split_markdown_sections(text: str) -> dict[str, str]:
    """Parse Markdown level-3 headings into a lowercase heading-to-body map."""
    pattern = re.compile(r"^###\s+([^\n]+)\n", flags=re.MULTILINE)
    matches = list(pattern.finditer(text))
    sections_map: dict[str, str] = {}
    for idx, match in enumerate(matches):
        heading = match.group(1).strip()
        if heading.lower().startswith("job title:"):
            continue
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections_map[heading.lower()] = text[start:end].strip()
    return sections_map


def sync_skills_section(updated: dict[str, Any], tech_block: str) -> None:
    """Update structured skill fields from the Required Technical Skills Markdown block."""
    core_match = re.search(
        r"\*\*(?:Core & Professional Skills|Core Skills)\*\*(.*?)(?=\*\*(?:Domain-Specific Skills|Domain Skills)\*\*|$)",
        tech_block,
        flags=re.DOTALL,
    )
    domain_match = re.search(
        r"\*\*(?:Domain-Specific Skills|Domain Skills)\*\*(.*)$",
        tech_block,
        flags=re.DOTALL,
    )
    core_list = extract_bullets(core_match.group(1)) if core_match else []
    domain_list = extract_bullets(domain_match.group(1)) if domain_match else []
    if not core_list and not domain_list:
        core_list = extract_bullets(tech_block)

    if not core_list and not domain_list:
        return

    updated["core_skills"] = core_list
    updated["domain_skills"] = domain_list
    combined = core_list + domain_list

    extracted_names: list[str] = []
    seen: set[str] = set()
    for line in combined:
        name = extract_skill_name(line)
        if name and name.lower() not in seen:
            extracted_names.append(name)
            seen.add(name.lower())
    if extracted_names:
        updated["technical_skills"] = extracted_names


def sync_experience_section(updated: dict[str, Any], exp_block: str) -> None:
    """Update structured experience fields from the Experience Requirements Markdown block."""
    non_bullet_lines: list[str] = []
    for raw in exp_block.splitlines():
        stripped = raw.strip()
        lower = stripped.lower()
        if lower.startswith("- relevant experience:"):
            updated["relevant_experience"] = stripped.split(":", 1)[1].strip()
        elif lower.startswith("- total professional experience:"):
            updated["total_experience"] = stripped.split(":", 1)[1].strip()
        elif lower.startswith("- employment type:"):
            job_type = stripped.split(":", 1)[1].strip()
            if job_type:
                updated["job_type"] = job_type
        elif not stripped.startswith(("- ", "* ")):
            non_bullet_lines.append(raw)

    details_text = "\n".join(non_bullet_lines).strip()
    if details_text:
        updated["experience_details"] = details_text

    rel = updated.get("relevant_experience", "")
    tot = updated.get("total_experience", "")
    if rel or tot:
        updated["experience"] = (
            f"Relevant Experience: {rel}; Total Professional Experience: {tot}".strip(
                "; "
            )
        )
    elif details_text:
        updated["experience"] = details_text.splitlines()[0].strip()


def sync_education_section(updated: dict[str, Any], edu_block: str) -> None:
    """Update qualification lists from the Education and Qualifications Markdown block."""
    mand_match = re.search(
        r"\*\*Mandatory Qualifications\*\*(.*?)(?=\*\*Preferred Qualifications\*\*|$)",
        edu_block,
        flags=re.DOTALL,
    )
    pref_match = re.search(
        r"\*\*Preferred Qualifications\*\*(.*)$",
        edu_block,
        flags=re.DOTALL,
    )
    if mand_match or pref_match:
        mand_bullets = extract_bullets(mand_match.group(1)) if mand_match else []
        pref_bullets = extract_bullets(pref_match.group(1)) if pref_match else []
        if mand_bullets:
            updated["qualifications"] = mand_bullets
        updated["preferred_qualifications"] = pref_bullets
    else:
        bullets = extract_bullets(edu_block)
        if bullets:
            updated["qualifications"] = bullets


def sync_jd_from_document(jd_data: dict[str, Any], document_text: str) -> dict[str, Any]:
    """Synchronize structured JD fields from a worker-edited Markdown document without calling Gemini."""
    updated = filter_to_approved_fields(jd_data)
    text = document_text.strip()
    updated["formatted_jd"] = text
    if not text:
        return updated

    title_match = re.search(
        r"^(?:###\s*)?(?:\*\*)?Job Title:(?:\*\*)?\s*(.+)$",
        text,
        flags=re.MULTILINE,
    )
    if title_match and title_match.group(1).strip():
        updated["job_title"] = title_match.group(1).strip()

    seniority_match = re.search(
        r"^(?:\*\*)?Seniority Level:(?:\*\*)?\s*(.+)$",
        text,
        flags=re.MULTILINE,
    )
    if seniority_match and seniority_match.group(1).strip():
        updated["seniority_level"] = seniority_match.group(1).strip()

    sections_map = split_markdown_sections(text)

    if sections_map.get("job overview"):
        overview_text = sections_map["job overview"]
        updated["job_overview"] = overview_text
        first_para = overview_text.split("\n\n")[0].strip()
        if first_para:
            updated["job_summary"] = first_para

    if "key responsibilities" in sections_map:
        bullets = extract_bullets(sections_map["key responsibilities"])
        if bullets:
            updated["responsibilities"] = bullets

    if "required technical skills" in sections_map:
        sync_skills_section(updated, sections_map["required technical skills"])

    if "experience requirements" in sections_map:
        sync_experience_section(updated, sections_map["experience requirements"])

    edu_key = (
        "education and qualifications"
        if "education and qualifications" in sections_map
        else "educational qualifications"
        if "educational qualifications" in sections_map
        else None
    )
    if edu_key:
        sync_education_section(updated, sections_map[edu_key])

    return updated
