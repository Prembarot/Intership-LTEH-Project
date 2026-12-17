# L&T Energy Hydrocarbon — AI-Powered Recruitment Assistant

An internal HR-support recruitment workflow platform built with **FastAPI**, **Google Gemini API (`google-genai`)**, **Python**, and **Streamlit**.  
It guides HR-support specialists through an end-to-end continuous workflow:

`01. Dashboard → 02. Job Description Generation → 03. Resume Upload → 04. Processing Dashboard → 05. Candidate Ranking → 06. Candidate Evaluation → 07. HR Shortlisting`

> **Temporary Session Storage Notice:** By design for this phase, batches, uploaded temporary PDFs, queue states, evaluation reports, and HR decisions are stored in memory and OS temporary directories (no database configured). Data resets when the FastAPI server restarts.

---

## Project Folder Structure

```text
Intership LTEH Project/
├── backend/
│   ├── controllers/
│   │   ├── __init__.py
│   │   ├── candidate_controller.py     # Candidate ranking, details, and report endpoints
│   │   ├── jd_controller.py            # Module 1 JD generation, edit, approval, skill endpoints
│   │   ├── shortlist_controller.py     # Human-in-the-loop HR decision endpoint
│   │   └── upload_controller.py        # Module 2 batch PDF upload, status, and retry endpoints
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── candidate_evaluation_prompt.py
│   │   ├── jd_prompts.py
│   │   └── resume_extraction_prompt.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   ├── jd_experience.py
│   │   ├── jd_schema.py
│   │   ├── jd_validators.py
│   │   ├── matching_schema.py
│   │   ├── report_schema.py
│   │   ├── resume_schema.py
│   │   └── upload_schema.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── jd_generation/
│   │   │   ├── __init__.py
│   │   │   ├── jd_generator.py         # Gemini orchestration, retry/timeout, structured logging
│   │   │   ├── jd_parser.py            # JSON parsing, normalization, Markdown sync/render
│   │   │   └── skill_recommender.py    # Job-title skill recommendations
│   │   └── resume_processing/
│   │       ├── __init__.py
│   │       ├── candidate_scoring_service.py   # Universal normalization, fuzzy, taxonomy & scoring
│   │       ├── evaluation_report_service.py   # Evidence-grounded evaluation reports + fallback
│   │       ├── jd_matching_service.py         # Hybrid matching + Gemini embedding / lexical fallback
│   │       ├── queue_service.py               # In-process async queue, concurrency & retries
│   │       ├── resume_extraction_service.py   # Text/scanned/mixed PDF inspection + Gemini extraction
│   │       ├── resume_processing_service.py   # Per-resume pipeline orchestration
│   │       ├── shortlisting_service.py        # HR decisions & manual override state
│   │       └── upload_service.py              # PDF signature, size, and SHA-256 duplicate checks
│   ├── workers/
│   │   ├── __init__.py
│   │   └── resume_processing_worker.py
│   ├── tests/
│   │   ├── jd_generation/
│   │   │   └── test_module1_regression.py
│   │   ├── test_module2_resumes.py
│   │   └── test_skill_normalization_and_ui.py
│   ├── main.py                         # FastAPI entrypoint & centralized exception handlers
│   ├── requirements.txt
│   ├── .env.example
│   └── .gitignore
├── streamlit_app.py                    # Unified continuous single-page HR workflow UI
├── streamlit_test_ui.py                # Standalone Module 1 testing UI
├── streamlit_upload_test_ui.py         # Standalone Module 2 testing UI
├── tests/
│   └── __init__.py
└── README.md
```

---

## Key Capabilities

### Module 1 — AI-Based Job Description Generator
- **Smart Skill Recommendations (`POST /recommend-skills`):** Recommends 10–20 role-specific skills from a job title, combinable with manual skill entry.
- **Input-Grounded JD Generation (`POST /generate-jd`):** Validates job title, deduplicated skills, relevant & total experience ranges, employment type, and optional qualifications (auto-suggested by Gemini when omitted).
- **Review, Edit & Approve (`PUT /job-description`, `POST /approve-jd`):** Renders a clean corporate Markdown JD with bidirectional sync and strict approval validation before passing to Module 2.

### Module 2 — Resume Intake, Universal Matching & HR Shortlisting
- **Resilient Batch Upload (`POST /api/v1/resumes/upload`):** Accepts up to **20 PDFs** per batch, verifies `%PDF-` binary signatures, size limits (`MAX_RESUME_FILE_SIZE_MB`), and SHA-256 duplicates per file without letting one invalid file block valid resumes.
- **In-Process Async Queue & Retries (`POST /api/v1/resumes/batches/{batch_id}/retry`):** Isolated per-resume workers with bounded concurrency (`RESUME_QUEUE_CONCURRENCY`), retryable vs. permanent error classification, per-job timeouts, and terminal statuses (`completed`, `needs_review`, `extraction_failed`, `failed`).
- **Multi-Format PDF & Resume Extraction:** Inspects PDFs page-by-page (`text_based`, `scanned_or_image`, `mixed`), detects encrypted/corrupted/0-page PDFs, and runs evidence-grounded extraction across all resume sections without fabricating missing fields.
- **Universal Normalization, Fuzzy & Taxonomy Matching:**
  - **Normalization:** Unicode `NFKC`, tabs/newlines/unusual spaces, separators (`-`, `_`, `.`), joined/split words (`MachineLearning`, `Auto CAD`), and protected technical identifiers (`C`, `C++`, `C#`, `.NET`, `ASP.NET`, `Node.js`, `CI/CD`).
  - **Matching Layers:** `exact_match` → `normalized_text_match` → `alias_match` → `subskill_match` (cross-department extensible taxonomy) → validated `fuzzy_spelling_match` (`MachineLearing`, `Pythn`) → `contextual_match` → `uncertain_match` / `no_match`.
  - **False-Positive & Anti-Double-Counting Guards:** Blocks distinct technologies (`Java != JavaScript`, `C != C++`, `SQL != NoSQL`, `TensorFlow != PyTorch`), single-tool over-credit (`AutoCAD` alone vs. `Mechanical Design`), and duplicate child-skill scoring.
- **Deterministic Python Scoring & Evaluation Reports:** Computes weighted numeric scores in Python (`Technical Skills 35%`, `Experience 25%`, `Education 10%`, `Semantic Similarity 20%`, `Projects & Responsibilities 10%`), falling back gracefully if Gemini narrative generation is unavailable.
- **Human-in-the-Loop Shortlisting (`POST /api/v1/resumes/candidates/{candidate_id}/decision`):** Keeps HR decisions (`Shortlist`, `Reject`, `Keep for Review`) separate from advisory AI recommendations.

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
| `POST` | `/api/v1/resumes/upload` | Upload up to 20 PDF resumes & enqueue jobs |
| `GET` | `/api/v1/resumes/batches` | List session batches |
| `GET` | `/api/v1/resumes/batches/{batch_id}/status` | Poll per-resume queue status |
| `POST` | `/api/v1/resumes/batches/{batch_id}/retry` | Retry failed or needs-review jobs |
| `GET` | `/api/v1/resumes/batches/{batch_id}/candidates` | Ranked, failed, and pending candidates |
| `GET` | `/api/v1/resumes/candidates/{candidate_id}` | Extracted resume & matching analysis |
| `GET` | `/api/v1/resumes/candidates/{candidate_id}/report` | Full evaluation report |
| `POST` | `/api/v1/resumes/candidates/{candidate_id}/decision` | Record HR shortlisting decision |