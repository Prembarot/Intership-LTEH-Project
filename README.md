# L&T Energy Hydrocarbon — AI-Powered Recruitment Assistant

An internal HR-support recruitment workflow platform built with **FastAPI**, **Google Gemini API (`google-genai`)**, **Python**, and **Streamlit**.  
It guides HR-support specialists through an end-to-end continuous workflow:

`01. Dashboard → 02. Job Description Generation → 03. Resume Upload → 04. Processing Dashboard → 05. Candidate Ranking → 06. Candidate Evaluation → 07. HR Shortlisting & Optional Interview Assistant`

> **Temporary Session Storage Notice:** By design for this phase, batches, uploaded temporary resumes, queue states, evaluation reports, HR decisions, and generated interview questions are stored in memory and OS temporary directories (no database configured). Data resets when the FastAPI server restarts.

---

## Project Folder Structure

```text
Intership LTEH Project/
├── backend/
│   ├── controllers/
│   │   ├── __init__.py
│   │   ├── candidate_controller.py          # Ranking, candidate details, evaluation reports & metrics
│   │   ├── interview_controller.py          # Module 3 optional interview question generation endpoints
│   │   ├── jd_controller.py                 # Module 1 JD generation, edit, approval, skill endpoints
│   │   ├── shortlist_controller.py          # Human-in-the-loop HR decision endpoint
│   │   └── upload_controller.py             # Module 2 batch upload (PDF/DOCX/DOC), JD ingestion & retry
│   ├── debug/                               # Optional temporary AI execution trace & debug module
│   │   ├── __init__.py
│   │   ├── ai_execution_trace.py
│   │   └── streamlit_monitor.py
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── candidate_evaluation_prompt.py
│   │   ├── interview_prompts.py
│   │   ├── jd_prompts.py
│   │   └── resume_extraction_prompt.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── interview_schema.py
│   │   ├── jd_experience.py
│   │   ├── jd_schema.py
│   │   ├── jd_validators.py
│   │   ├── matching_schema.py
│   │   ├── report_schema.py
│   │   ├── resume_schema.py
│   │   └── upload_schema.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── interview_assistant/             # Optional Module 3 Interview Question Generator
│   │   │   ├── __init__.py
│   │   │   ├── interview_question_generator.py
│   │   │   ├── interview_validators.py
│   │   │   └── question_formatter.py
│   │   ├── jd_generation/                   # Module 1 JD Generation Engine
│   │   │   ├── __init__.py
│   │   │   ├── jd_generator.py              # Gemini orchestration, retry/timeout, circuit breaker, trace hooks
│   │   │   ├── jd_parser.py                 # JSON parsing, normalization, Markdown sync/render
│   │   │   └── skill_recommender.py         # Job-title skill recommendations
│   │   └── resume_processing/               # Module 2 Resume Screening & Scoring Engine
│   │       ├── __init__.py
│   │       ├── candidate_scoring_service.py # Normalization, fuzzy, taxonomy & dynamic category scoring
│   │       ├── evaluation_report_service.py # Evidence-grounded evaluation reports + fallback
│   │       ├── jd_matching_service.py       # Hybrid matching + Gemini embedding / lexical fallback
│   │       ├── queue_service.py             # In-process async queue, concurrency & retries
│   │       ├── resume_extraction_service.py # PDF/DOCX/DOC inspection + evidence-grounded Gemini extraction
│   │       ├── resume_processing_service.py # Per-resume pipeline orchestration
│   │       ├── shortlisting_service.py      # HR decisions & manual override state
│   │       └── upload_service.py            # Binary signature validation, JD PDF/JSON parsing & SHA-256 checks
│   ├── tests/
│   │   ├── jd_generation/
│   │   │   └── test_module1_regression.py
│   │   ├── test_ai_execution_trace.py
│   │   ├── test_enterprise_guardrails.py
│   │   ├── test_hybrid_matching_benchmark.py
│   │   ├── test_interview_assistant.py
│   │   ├── test_module2_resumes.py
│   │   └── test_skill_normalization_and_ui.py
│   ├── workers/
│   │   ├── __init__.py
│   │   └── resume_processing_worker.py
│   ├── main.py                              # FastAPI entrypoint & centralized exception handlers
│   ├── requirements.txt
│   ├── .env.example
│   └── .gitignore
├── interview_assistant_ui.py                # Optional Interview Assistant UI component for Step 07
├── streamlit_app.py                         # Unified continuous single-page HR workflow UI
├── streamlit_test_ui.py                     # Standalone Module 1 testing UI
├── streamlit_upload_test_ui.py              # Standalone Module 2 testing UI
├── tests/
│   └── __init__.py
└── README.md
```

---

## Key Capabilities

### Module 1 — AI-Based Job Description Generator
- **Smart Skill Recommendations (`POST /recommend-skills`):** Recommends role-specific skills from a job title, combinable with manual skill entry.
- **Input-Grounded JD Generation (`POST /generate-jd`):** Validates job title, deduplicated skills, relevant & total experience ranges, employment type, and optional educational qualifications (auto-suggested by Gemini when omitted).
- **Review, Edit & Approve (`PUT /job-description`, `POST /approve-jd`):** Renders a clean corporate Markdown JD with bidirectional sync and strict approval validation before passing to Module 2.

### Module 2 — Resume Intake, Dynamic Scoring, Matching & HR Shortlisting
- **Flexible JD Intake (`POST /api/v1/resumes/jd/parse-document`, `/jd/parse-pdf`, `/jd/parse-json`, `/jd/validate`):** Supports Module 1 approved JDs, built-in samples, or manually uploaded JD PDF/DOCX/JSON files with normalization and review before processing.
- **Resilient Batch Upload (`POST /api/v1/resumes/upload`):** Accepts up to **20 resumes** (`.pdf`, `.docx`, `.doc`) per batch, verifies binary file signatures, file sizes (`MAX_RESUME_FILE_SIZE_MB`), and SHA-256 duplicates per file without letting one invalid file block valid resumes.
- **Worker-Configurable Dynamic Hybrid Scoring Categories:** Requires at least 5 custom categories with positive weights summing to `100%`. Supports standard criteria, `ATS Score`, competency cues (`Leadership`, `Communication Skills`, `Problem Solving`, `Research Experience`, `Project Management`), JD-domain criteria, and cached Gemini hybrid evaluation for custom qualitative criteria.
- **In-Process Async Queue & Retries (`POST /api/v1/resumes/batches/{batch_id}/retry`):** Isolated per-resume workers with bounded concurrency (`RESUME_QUEUE_CONCURRENCY`), retryable vs. permanent error classification, per-job timeouts, and terminal statuses (`completed`, `needs_review`, `extraction_failed`, `failed`).
- **Multi-Format Document Extraction:** Inspects PDFs page-by-page (`text_based`, `scanned_or_image`, `mixed`) and parses DOCX/DOC resumes, detecting encrypted/corrupted/empty files while preventing fabricated candidate fields.
- **Universal Normalization, Fuzzy & Taxonomy Matching:**
  - **Normalization:** Unicode `NFKC`, tabs/newlines/unusual spaces, separators (`-`, `_`, `.`), joined/split terms (`MachineLearning`, `Auto CAD`), and protected tokens (`C`, `C++`, `C#`, `.NET`, `ASP.NET`, `Node.js`, `CI/CD`).
  - **Matching Layers:** `exact` → `normalized_text` → `alias` → `subskill` (extensible cross-department taxonomy) → validated `fuzzy_spelling` (`MachineLearing`, `Pythn`) → `contextual` → `partial_related` / `uncertain` / `no_match`.
  - **Experience & Project Grounding:** Evaluates title-independent meaning-based relevance across work duties and deduplicates repeated project entries.
- **Deterministic Weighted Scoring & On-Demand Evaluation Reports:** Computes `Final Score = sum(Category Score * Weight / 100)` across worker-defined categories and generates evidence-grounded reports with JSON export.
- **Human-in-the-Loop Shortlisting (`POST /api/v1/resumes/candidates/{candidate_id}/decision`):** Keeps HR decisions (`Shortlist`, `Reject`, `Keep for Review`) independent of advisory AI recommendations.

### Module 3 (Optional) — AI-Powered Interview Assistant
- **Strict Cost Control (Explicit Trigger Only):** Zero automatic Gemini calls during scoring, shortlisting, page loads, refreshes, or opening candidate profiles. Gemini is invoked only when HR explicitly clicks **Generate Interview Questions** (or confirms **Regenerate Questions**).
- **Shortlisted Candidates Only & Duplicate Protection:** Enforces `hr_decision == "Shortlist"`, prevents concurrent duplicate calls (`409 Conflict`), and serves cached results on repeat opens (`GET /interview/questions/{candidate_id}`).
- **Project-Prioritized Question Generation:** Balances questions across **Project-Based (35%, highest priority across multiple listed projects)**, **JD-Based (30%)**, **Resume-Based (25%)**, and **Problem-Solving / Scenario-Based (10%)**, with a no-project guardrail preventing fabricated project questions.
- **HR-Friendly Question Cards:** Displays clean cards grouped by the 4 categories with Question Number, Difficulty Level, optional `Related Skill`, optional `Related Project` (Project-Based only), `Expected Answer Points`, and `Follow-up Questions`—without internal AI telemetry or raw JSON dumps.

---

## Setup Instructions

### 1. Create and Activate Virtual Environment (Fresh Setup)

From the project root:

```powershell
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt streamlit pillow pytest
```

*(If `backend\venv` already exists locally, you can skip creating it.)*

### 2. Configure Environment Variables

Copy `backend/.env.example` to `backend/.env` and set your Gemini API key:

```powershell
Copy-Item backend\.env.example backend\.env
```

Edit `backend/.env`:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

# Optional temporary AI execution tracing (keep false unless debugging locally)
AI_EXECUTION_TRACE_ENABLED=false
AI_TRACE_CAPTURE_FULL_PROMPTS=true
AI_TRACE_REDACT_PII=true
```

---

## Running the Application

Open **two terminals** at the project root:

### Terminal 1 — Start FastAPI Backend
```powershell
cd backend
.\venv\Scripts\uvicorn.exe main:app --reload
```
- **API Base URL:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

### Terminal 2 — Start Unified Streamlit Workflow UI
```powershell
.\backend\venv\Scripts\streamlit.exe run streamlit_app.py
```
- **Streamlit UI:** `http://localhost:8501`

---

## Running Automated Tests

Run the full test suite (all Gemini calls are mocked in automated tests):

```powershell
.\backend\venv\Scripts\pytest.exe backend/tests -v
```

---

## Key API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health check |
| `POST` | `/recommend-skills` | AI skill recommendations for a job title |
| `POST` | `/generate-jd` | Generate structured Job Description |
| `PUT` | `/job-description` | Validate & sync worker-edited JD |
| `POST` | `/approve-jd` | Approve JD for resume screening |
| `POST` | `/api/v1/resumes/jd/parse-document` | Parse uploaded JD document (PDF/DOCX/DOC) |
| `POST` | `/api/v1/resumes/jd/parse-pdf` | Parse uploaded JD PDF |
| `POST` | `/api/v1/resumes/jd/parse-json` | Parse & normalize external JD JSON |
| `POST` | `/api/v1/resumes/jd/validate` | Validate edited/external JD before screening |
| `POST` | `/api/v1/resumes/upload` | Upload up to 20 resumes (`.pdf`, `.docx`, `.doc`) & enqueue jobs |
| `GET` | `/api/v1/resumes/batches` | List session batches |
| `GET` | `/api/v1/resumes/batches/{batch_id}/status` | Poll per-resume queue status |
| `POST` | `/api/v1/resumes/batches/{batch_id}/retry` | Retry failed or needs-review jobs |
| `GET` | `/api/v1/resumes/batches/{batch_id}/candidates` | Ranked, failed, and pending candidates |
| `GET` | `/api/v1/resumes/candidates/{candidate_id}` | Extracted resume & matching analysis |
| `GET` | `/api/v1/resumes/candidates/{candidate_id}/report` | Full evaluation report |
| `POST` | `/api/v1/resumes/candidates/{candidate_id}/report/ai-explanation` | On-demand Gemini evaluation narrative |
| `POST` | `/api/v1/resumes/candidates/{candidate_id}/decision` | Record HR shortlisting decision |
| `GET` | `/api/v1/resumes/audit-trail` | Retrieve session audit events |
| `GET` | `/api/v1/resumes/metrics/ai-usage` | Gemini token, cache & circuit-breaker metrics |
| `POST` | `/interview/generate-questions` | Explicitly generate (or return cached) interview questions |
| `GET` | `/interview/questions/{candidate_id}` | Retrieve cached interview questions (0 Gemini calls) |
| `GET` | `/interview/status/{candidate_id}` | Check interview question generation/cache status |
| `GET` | `/api/v1/resumes/audit-trail` | Retrieve session audit events |
| `GET` | `/api/v1/resumes/metrics/ai-usage` | Gemini token, cache & circuit-breaker metrics |
| `POST` | `/interview/generate-questions` | Explicitly generate (or return cached) interview questions |
| `GET` | `/interview/questions/{candidate_id}` | Retrieve cached interview questions (0 Gemini calls) |
| `GET` | `/interview/status/{candidate_id}` | Check interview question generation/cache status |