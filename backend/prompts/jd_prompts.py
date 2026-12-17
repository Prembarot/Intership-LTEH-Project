"""Gemini prompt templates, constraints, and builders for Job Description generation."""

from schemas.jd_experience import ExperienceRange, format_experience_range
from schemas.jd_schema import JDGenerateRequest

PROMPT_ROLE_EXPERTISE = (
    "[ROLE & EXPERTISE]\n"
    "You are an enterprise HR recruitment specialist writing a concise, accurate, "
    "recruitment-ready Job Description based STRICTLY on the worker's supplied inputs. "
    "Accuracy and relevance matter far more than length."
)

PROMPT_APPROVED_BOUNDARIES = """[APPROVED OUTPUT BOUNDARIES]
Include ONLY the approved sections grounded in the worker's inputs:
- Job Title and Seniority Level
- Job Overview (and concise Job Summary)
- Key Responsibilities
- Required Technical Skills
- Experience Requirements (with Employment Type)
- Education and Qualifications (always included: use refined worker-provided qualifications when supplied, or dynamically inferred role-relevant qualifications when omitted)

Rules:
- NEVER add extra unrequested sections, geographic assumptions, separate interpersonal/soft-skill headings, or unrequested benefit/outcome sections.
- NEVER introduce unselected technologies, tools, cloud platforms, or frameworks.
- NEVER invent company-specific policies, projects, clients, certifications, or filler text.
- NEVER generate empty sections or placeholder values."""


def get_experience_bracket_guidance(
    relevant_exp: ExperienceRange, total_exp: ExperienceRange
) -> str:
    """Calibrate seniority and responsibility depth using relevant and total experience."""
    relevant_mid = (relevant_exp.min_years + relevant_exp.max_years) / 2.0
    total_mid = (total_exp.min_years + total_exp.max_years) / 2.0
    weighted_years = (0.7 * relevant_mid) + (0.3 * total_mid)

    if weighted_years <= 2.0:
        bracket = "Entry-Level / Junior-Level (0-2 years)"
        focus = "Focus on implementation, testing, debugging, and executing tasks within defined scope."
    elif weighted_years <= 5.5:
        bracket = "Mid-Level (2-5 years)"
        focus = "Focus on independent development, optimization, troubleshooting, and team collaboration."
    elif weighted_years <= 9.0:
        bracket = "Senior-Level (6-9 years)"
        focus = "Focus on complex technical problem-solving, design ownership, quality reviews, and mentoring where relevant."
    elif weighted_years <= 13.0:
        bracket = "Lead-Level (9-13 years)"
        focus = "Focus on technical ownership, delivery coordination, and design decisions justified by the role."
    else:
        bracket = "Senior / Lead / Principal-Level (13+ years)"
        focus = "Focus on architecture, scalability, technical standards, and high-complexity engineering work."

    return (
        f"Experience Calibration: {bracket}\n"
        f"- Responsibility Scope: {focus}\n"
        "- Seniority Rule: Determine `seniority_level` (Entry-Level, Junior-Level, Mid-Level, Senior-Level, Lead-Level, or Executive-Level) "
        "from relevant experience, total experience, and role complexity together—never from the job title alone, and never exaggerate authority."
    )


def build_education_rules_block(qualifications: list[str]) -> tuple[str, str]:
    """Return formatted education context and generation instructions for Gemini."""
    if qualifications:
        context = ", ".join(qualifications)
        rule = (
            "- Case 1 — Worker provided qualifications:\n"
            "- Preserve the exact qualifications supplied by the worker above in `qualifications`.\n"
            "- Do NOT replace them with AI-generated degrees, do NOT invent extra educational requirements, and do NOT add unrelated degrees or certifications.\n"
            "- Keep `preferred_qualifications` as `[]` unless the supplied input explicitly separates preferred qualifications."
        )
        return context, rule

    context = "None provided (automatically determine role-specific qualifications)"
    rule = (
        "- Case 2 — Worker left Education and Qualifications empty:\n"
        "- Automatically generate realistic, role-specific educational qualifications in `qualifications` based on ALL of:\n"
        "  1. Job Title\n"
        "  2. Determined Seniority Level\n"
        "  3. Selected Technical Skills\n"
        "  4. Generated Key Responsibilities\n"
        "  5. Nature and functional domain of the role (e.g., Software Engineering vs AI/Data Science vs HR/Management/Operations)\n"
        "- Tailor academic disciplines specifically to the role's actual domain and seniority—NEVER reuse the same generic boilerplate across different jobs.\n"
        "- Match degree level realistically: do NOT unnecessarily require a Master's degree (use Bachelor's degrees for standard engineering/implementation roles, and allow 'Bachelor's or Master's degree...' only where quantitative/research/senior scope genuinely warrants it).\n"
        "- Allow multiple relevant qualification items when genuinely helpful (and use `preferred_qualifications` only when appropriate).\n"
        "- Avoid overly restrictive single-degree demands and NEVER invent mandatory certifications.\n"
        "- NEVER leave `qualifications` empty (`[]`), null, or placeholder text."
    )
    return context, rule


def prepare_prompt_inputs(request: JDGenerateRequest) -> dict[str, str]:
    """Normalize and prepare worker-supplied inputs for prompt construction."""
    education_context, education_rule = build_education_rules_block(
        request.education_qualifications
    )
    return {
        "job_title": request.job_title,
        "skills": ", ".join(request.skills),
        "relevant_exp": format_experience_range(request.relevant_experience),
        "total_exp": format_experience_range(request.total_experience),
        "job_type": request.job_type,
        "education_context": education_context,
        "education_rule": education_rule,
    }


def build_grounding_rules_block(inputs: dict[str, str]) -> str:
    """Build strict input-grounding rules for title, skills, experience, and job type."""
    return f"""[STRICT INPUT-GROUNDING & SKILLS RULES]
1. Use the EXACT Job Title "{inputs['job_title']}". Do not rename, upgrade, or alter it.
2. Treat [{inputs['skills']}] as the authoritative and complete list of technical skills:
   - Include ALL of [{inputs['skills']}] accurately in `technical_skills` and `core_skills` (with brief, role-relevant explanations).
   - Do NOT introduce any unselected technologies, frameworks, libraries, cloud platforms, containers, or tools.
   - Do NOT assume knowledge of one technology implies another, and do NOT invent unstated expertise levels.
   - Leave `domain_skills` as `[]` unless separating the supplied skills into two non-overlapping groups genuinely adds clarity without duplicating any skill.
   - Populate `mandatory_skills` from [{inputs['skills']}] and keep `preferred_skills` as `[]` unless a subset of [{inputs['skills']}] is clearly secondary for the role.
3. Preserve the EXACT experience ranges (`relevant_experience`: "{inputs['relevant_exp']}", `total_experience`: "{inputs['total_exp']}"). Never modify, exaggerate, or confuse relevant experience with total professional experience.
4. Use the EXACT `job_type` ("{inputs['job_type']}"). Do not assume permanent status for Contract, do not describe Internship as an experienced full-time role, and do not invent shifts, schedules, or benefits."""


def build_overview_and_output_block(inputs: dict[str, str]) -> str:
    """Build instructions for Job Overview, Key Responsibilities, and JSON schema fields."""
    return f"""[JOB OVERVIEW & RESPONSIBILITIES RULES]
- `job_overview`: Write 1 to 2 concise, specific paragraphs explaining what the candidate will actually do, the primary purpose of the role, how [{inputs['skills']}] apply to the work, the scope aligned with {inputs['relevant_exp']} relevant / {inputs['total_exp']} total experience, and the {inputs['job_type']} employment type.
  - AVOID generic filler openings like "We are seeking a skilled and driven professional to join our dynamic organization."
  - Do NOT repeat the same points across paragraphs.
- `job_summary`: Write a crisp 1-2 sentence summary aligned with `job_overview` for downstream screening.
- `responsibilities`: Write 5 to 7 concrete, actionable, non-repetitive responsibilities directly grounded in "{inputs['job_title']}", [{inputs['skills']}], and the experience level.
  - Avoid management, leadership, architecture, or strategic duties unless clearly justified by the role and experience.
  - Do NOT invent specific company projects, products, systems, clients, or business domains.

[OUTPUT STRUCTURE]
Return JSON matching ONLY these approved schema fields:
- `job_title`: "{inputs['job_title']}"
- `seniority_level`: appropriate level (Entry-Level, Junior-Level, Mid-Level, Senior-Level, Lead-Level, or Executive-Level)
- `job_type`: "{inputs['job_type']}"
- `relevant_experience`: "{inputs['relevant_exp']}"
- `total_experience`: "{inputs['total_exp']}"
- `job_overview`, `job_summary`
- `responsibilities`
- `core_skills` (formatted `"Skill: Brief role-relevant explanation."` using ONLY supplied skills), `domain_skills` (`[]` unless clearly non-overlapping), `technical_skills`, `mandatory_skills`, `preferred_skills`
- `experience`, `experience_details` (1 concise paragraph consistent with the supplied ranges)
- `qualifications` (always a non-empty list: preserved worker qualifications if supplied, or domain- and seniority-tailored qualifications inferred from Job Title, Seniority Level, Skills, Responsibilities, and role nature if left empty), `preferred_qualifications` (`[]` unless clearly appropriate)"""


def build_quality_check_block(inputs: dict[str, str]) -> str:
    """Build the internal quality verification checklist for Gemini."""
    return f"""[FINAL QUALITY-CONTROL CHECK]
Before returning JSON, internally verify every item:
1. Does the JD use the exact supplied Job Title "{inputs['job_title']}"?
2. Is `seniority_level` reasonable for {inputs['relevant_exp']} relevant / {inputs['total_exp']} total experience and the role?
3. Are all selected skills [{inputs['skills']}] represented accurately with ZERO unselected technologies introduced?
4. Are `relevant_experience` ("{inputs['relevant_exp']}"), `total_experience` ("{inputs['total_exp']}"), and `job_type` ("{inputs['job_type']}") exact?
5. Are responsibilities directly relevant, concise, and free of generic filler or repetition?
6. Are `qualifications` cleanly populated (preserving worker input verbatim when provided, or specifically tailored to Job Title, Seniority Level, Skills, Responsibilities, and role nature when left empty) with NO invented mandatory certifications and NO empty arrays?
7. Does the JSON contain ONLY the approved fields with no empty sections or invented claims?
Return ONLY valid JSON."""


def build_jd_prompt(request: JDGenerateRequest) -> str:
    """Build a strictly input-grounded, role-accurate corporate HR prompt for Google Gemini."""
    inputs = prepare_prompt_inputs(request)
    experience_guidance = get_experience_bracket_guidance(
        request.relevant_experience, request.total_experience
    )

    return "\n\n".join(
        [
            PROMPT_ROLE_EXPERTISE,
            (
                "[AUTHORITATIVE WORKER INPUTS — PRIMARY SOURCE OF TRUTH]\n"
                f"- Job Title: {inputs['job_title']}\n"
                f"- Selected Technical Skills: {inputs['skills']}\n"
                f"- Relevant Experience: {inputs['relevant_exp']}\n"
                f"- Total Professional Experience: {inputs['total_exp']}\n"
                f"- Job Type: {inputs['job_type']}\n"
                f"- Education Qualifications: {inputs['education_context']}"
            ),
            (
                "[TASK INSTRUCTIONS]\n"
                "Generate a structured, accurate, role-specific Job Description grounded strictly in the inputs above. "
                f"Every selected skill in [{inputs['skills']}] must be meaningfully reflected across `technical_skills`, "
                "`core_skills`, and relevant `responsibilities`."
            ),
            build_grounding_rules_block(inputs),
            f"[ROLE & SENIORITY CALIBRATION RULES]\n{experience_guidance}",
            f"[EDUCATION & QUALIFICATIONS RULES]\n{inputs['education_rule']}",
            PROMPT_APPROVED_BOUNDARIES,
            build_overview_and_output_block(inputs),
            build_quality_check_block(inputs),
        ]
    )
