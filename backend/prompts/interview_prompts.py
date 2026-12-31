"""Dedicated prompts for separated Common JD-Based and Candidate-Specific Interview Questions."""

from schemas.interview_schema import CandidateSpecificDistributionConfig
from schemas.jd_schema import JobDescription
from schemas.resume_schema import ExtractedResume


def build_common_jd_question_prompt(
    approved_jd: JobDescription,
    target_questions: int = 12,
) -> str:
    """Build Option 1 prompt using ONLY the approved JD (zero candidate resume/project info)."""
    skills_combined = list(
        dict.fromkeys(
            list(approved_jd.mandatory_skills)
            + list(approved_jd.technical_skills)
            + list(approved_jd.preferred_skills)
        )
    )
    return f"""
You are a Senior Technical Interview Architect designing a reusable, standardized interview question bank for an Approved Job Description.

PRIMARY GOAL (OPTION 1 — COMMON JD-BASED QUESTIONS):
Generate approximately {target_questions} standardized interview questions (within 10–15) based STRICTLY on the Approved Job Description below.
These questions will be asked to EVERY shortlisted candidate for this Job Description.

CRITICAL RULES:
- Use ONLY the Job Description requirements below.
- DO NOT reference any candidate resume, candidate experience, or candidate projects.
- Cover ONLY topics, programming languages, frameworks, libraries, ML/DL/GenAI/LLM/RAG concepts, SQL/databases, APIs/backend, domain concepts, and responsibilities explicitly present in or directly essential to this JD.
- Group each question under a clear technical or role-related 'topic' derived from the JD (for example: "Programming Languages", "Machine Learning", "Deep Learning", "Generative AI & LLMs", "SQL & Databases", "APIs & Backend Development", "Job Responsibilities & Architecture", or domain-specific topics matching the JD).
- Include a balanced mix of 'Easy', 'Medium', and 'Hard' difficulty questions matching the role's seniority ({approved_jd.seniority_level or 'Mid-Level'}) and experience range ({approved_jd.experience}).
- Write clean, direct HR-ready interview questions without meta-explanations.
- Avoid duplicates or repetitive questions.
- Return VALID JSON ONLY matching the requested schema.

=== APPROVED JOB DESCRIPTION ===
Job Title: {approved_jd.job_title}
Seniority Level: {approved_jd.seniority_level or 'Not specified'}
Job Type: {approved_jd.job_type or 'Not specified'}
Experience Requirements: {approved_jd.experience}
Job Overview: {approved_jd.job_overview or approved_jd.job_summary}
Mandatory Skills: {', '.join(approved_jd.mandatory_skills) or 'None'}
Preferred Skills: {', '.join(approved_jd.preferred_skills) or 'None'}
All Required Technical Skills: {', '.join(skills_combined) or 'None'}
Key Responsibilities:
{chr(10).join(f'- {r}' for r in approved_jd.responsibilities)}
Qualifications: {'; '.join(approved_jd.qualifications) or 'Not specified'}

OUTPUT REQUIREMENTS PER QUESTION:
- question_id: sequential integer starting at 1
- question: clear, practical interview question grounded in the JD (no meta-commentary)
- topic: clear technical or role topic label relevant to the JD
- difficulty: strictly one of ["Easy", "Medium", "Hard"]
- related_skill: specific JD skill tested by this question (or null if general role responsibility)
- expected_answer_points: 2–4 concise strong answer indicators
- follow_up_questions: 1–2 concise practical follow-up questions
""".strip()


def build_candidate_specific_question_prompt(
    extracted_resume: ExtractedResume,
    distribution: CandidateSpecificDistributionConfig,
    *,
    excluded_common_questions: list[str] | None = None,
) -> str:
    """Build Option 2 prompt using ONLY the candidate's resume and projects (no generic JD questions)."""
    has_projects = bool(extracted_resume.projects)
    total = distribution.target_total_questions
    if has_projects:
        resume_target = max(1, round(total * distribution.resume_based_pct / 100.0))
        project_target = max(1, round(total * distribution.project_based_pct / 100.0))
    else:
        resume_target = total
        project_target = 0

    if extracted_resume.projects:
        project_lines = []
        for idx, proj in enumerate(extracted_resume.projects, start=1):
            techs = ", ".join(proj.technologies_used) if proj.technologies_used else "Not specified"
            contrib = proj.candidate_contribution or "Not explicitly stated"
            desc = proj.description or "No detailed description provided"
            project_lines.append(
                f"{idx}. Project Title: {proj.project_name or 'Untitled Project'}\n"
                f"   Description: {desc}\n"
                f"   Technologies Used: {techs}\n"
                f"   Candidate Contribution: {contrib}"
            )
        projects_block = "\n".join(project_lines)
    else:
        projects_block = "NONE LISTED — Candidate resume contains no projects."

    if extracted_resume.work_experience:
        work_lines = []
        for w in extracted_resume.work_experience:
            duties = "; ".join(w.responsibilities[:6]) if w.responsibilities else "No duties listed"
            dur = w.employment_duration or (f"{w.duration_years} yrs" if w.duration_years is not None else "duration unspecified")
            work_lines.append(f"- {w.job_title or 'Role'} at {w.company_name or 'Organization'} ({dur}): {duties}")
        work_block = "\n".join(work_lines)
    else:
        work_block = "No formal work experience entries extracted."

    edu_lines = [
        " ".join(p for p in (e.degree, e.specialization, e.institution, e.graduation_year) if p)
        for e in extracted_resume.education
    ]
    edu_block = "; ".join(edu_lines) if edu_lines else "Not specified"

    project_priority_rule = (
        f"- Project-Based Questions ({distribution.project_based_pct}%, approx {project_target} questions) — HIGHEST PRIORITY:\n"
        "  * Cover ALL relevant projects listed below proportionally rather than focusing on only one.\n"
        "  * Probe project objective, architecture, candidate's individual contribution, algorithms/models/tools chosen, dataset/preprocessing, technical challenges, evaluation results, limitations, future improvements, and deployment.\n"
        "  * Set 'related_project' to the exact project title from Candidate Projects."
        if has_projects
        else "- CRITICAL NO-PROJECT GUARDRAIL: Candidate has NO projects listed.\n"
        "  * DO NOT invent projects or output any 'Project-Based' questions.\n"
        "  * Set 'related_project' to null for every question and output ONLY 'Resume-Based' questions grounded in actual skills, work experience, internships, certifications, or achievements."
    )

    exclusion_block = ""
    if excluded_common_questions:
        listed = "\n".join(f"- {q}" for q in excluded_common_questions[:15])
        exclusion_block = (
            "\nALREADY COVERED BY COMMON JD QUESTIONS (DO NOT REPEAT OR PARAPHRASE THESE):\n"
            f"{listed}\n"
        )

    return f"""
You are a Senior Technical Interview Architect preparing personalized, candidate-specific interview questions using ONLY this candidate's resume and projects.

PRIMARY GOAL (OPTION 2 — CANDIDATE-SPECIFIC RESUME & PROJECT QUESTIONS):
Generate approximately {total} personalized questions (within 10–15) specifically verifying THIS candidate's actual skills, work history, and projects.

TARGET CATEGORY DISTRIBUTION:
- Project-Based: {project_target} questions ({distribution.project_based_pct}% — HIGHEST PRIORITY when projects exist)
- Resume-Based: {resume_target} questions ({distribution.resume_based_pct}% — probing claimed skills, frameworks, experience, internships, certifications, achievements)

CRITICAL ISOLATION & GROUNDING RULES:
{project_priority_rule}
- STRICTLY use ONLY two categories: ["Project-Based", "Resume-Based"].
- DO NOT generate generic JD-Based questions or problem-solving questions already belonging to Common JD Questions.
- NEVER fabricate skills, tools, employers, metrics, or projects not present in the resume context below.
- Do not assume production depth merely because a skill is listed; ask questions that verify genuine hands-on implementation.
- Write clear, practical, HR-ready interview questions without meta-explanations.
- Return VALID JSON ONLY matching the requested schema.
{exclusion_block}
=== CANDIDATE RESUME & PROJECT CONTEXT ===
Candidate Name: {extracted_resume.candidate_name or 'Candidate'}
Total Experience (Years): {extracted_resume.total_experience if extracted_resume.total_experience is not None else 'Not specified'}
Relevant Experience (Years): {extracted_resume.relevant_experience_years if extracted_resume.relevant_experience_years is not None else 'Not specified'}
Technical Skills: {', '.join(extracted_resume.technical_skills) or 'None listed'}
Certifications: {', '.join(extracted_resume.certifications) or 'None listed'}
Internships: {'; '.join(extracted_resume.internships) or 'None listed'}
Achievements: {'; '.join(extracted_resume.achievements) or 'None listed'}
Education: {edu_block}

Work Experience:
{work_block}

Candidate Projects (HIGHEST PRIORITY):
{projects_block}

OUTPUT REQUIREMENTS PER QUESTION:
- question_id: sequential integer starting at 1
- question: clear, personalized interview question grounded in the candidate's resume or project
- category: MUST be strictly one of ["Resume-Based", "Project-Based"]
- difficulty: MUST be strictly one of ["Easy", "Medium", "Hard"]
- related_skill: specific skill or technology from the candidate's resume/project (or null if N/A)
- related_project: exact project title from Candidate Projects ONLY when category is "Project-Based", otherwise null
- expected_answer_points: 2–4 concise strong answer indicators
- follow_up_questions: 1–2 concise practical follow-up questions
""".strip()
