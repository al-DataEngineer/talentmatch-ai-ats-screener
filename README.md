<div align="center">

# TALENTMATCH AI

**Semantic ATS Screener, Live Job Market Benchmarker & Explainable Skill-Gap Engine**

<p>
  <img src="https://img.shields.io/badge/Python-3.11+-0F172A?style=for-the-badge&logo=python&logoColor=38BDF8" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-0.110+-0F172A?style=for-the-badge&logo=fastapi&logoColor=2DD4BF" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Scikit--Learn-TF--IDF-0F172A?style=for-the-badge&logo=scikit-learn&logoColor=F97316" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/SQLite-ATS_Warehouse-0F172A?style=for-the-badge&logo=sqlite&logoColor=38BDF8" alt="SQLite" />
  <img src="https://img.shields.io/badge/Tailwind_CSS-Studio_UI-0F172A?style=for-the-badge&logo=tailwind-css&logoColor=38BDF8" alt="Tailwind CSS" />
</p>

[Architecture](#system-architecture) · [Scoring Rubric](#explainable-scoring-methodology) · [API Reference](#api-reference) · [Quickstart](#quickstart)

</div>

---

## Executive Overview

**TalentMatch AI** is an end-to-end Applicant Tracking System (ATS) screening engine and market-readiness analyzer built for technical recruiting teams and data/AI engineering candidates.

Conventional ATS filters rely on brittle, opaque keyword matching that penalizes qualified candidates and offers zero diagnostic feedback. TalentMatch AI replaces black-box filtering with a **deterministic, explainable NLP pipeline** that:

- **Ingests Live Market Demand:** Pulls real-time technical job postings from the **Arbeitnow Public Job Board API** (with automatic **RemoteOK API** fallback) and normalizes descriptions into a structured local dataset and SQLite warehouse.
- **Parses Production Resumes:** Extracts text directly from candidate `.pdf` resumes via `pypdf` and evaluates both raw text and uploaded documents through a FastAPI microservice.
- **Quantifies Fit with Transparent Math:** Combines **35-skill taxonomy coverage**, **TF-IDF (1,2)-gram cosine similarity**, and **experience calibration** into a calibrated 0–100 compatibility score with actionable skill-gap diagnostics.

---

## System Architecture

```mermaid
flowchart LR
    A[Arbeitnow / RemoteOK API] -->|HTML Cleanup & Normalization| B[(raw/real_job_postings.csv)]
    B --> C[src/matcher_engine.py]
    D[Candidate PDF / Raw Text] -->|pypdf Extractor| C
    C -->|35-Skill Taxonomy + TF-IDF Cosine| E[Weighted Scoring Rubric]
    E -->|Persist Benchmark| F[(processed/talentmatch_ats.db)]
    E -->|Serve JSON & Diagnostics| G[src/api.py - FastAPI]
    F --> G
    G --> H[frontend/index.html - Screening Studio]
```

### Core Components

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| **Ingestion & NLP Engine** | [`src/matcher_engine.py`](src/matcher_engine.py) | Fetches live job postings, extracts PDF text, runs TF-IDF vectorization and skill-gap extraction, persists benchmarks to SQLite, and renders publication-grade market charts. |
| **REST API & Validation** | [`src/api.py`](src/api.py) | Exposes FastAPI endpoints with Pydantic schema validation, multipart PDF upload handling, CORS middleware, and interactive Swagger documentation at `/docs`. |
| **Screening Studio UI** | [`frontend/index.html`](frontend/index.html) | Single-page dark glassmorphic interface displaying live market KPIs, interactive PDF/JD screening, matched/missing skill chips, and ranked benchmark tables. |
| **Data Warehouse** | `data/processed/talentmatch_ats.db` | SQLite analytical store (`real_job_matches` table) backing instant dashboard queries and historical role comparisons. |

---

## Explainable Scoring Methodology

Every candidate-to-role evaluation produces a deterministic **ATS Compatibility Score** on a `0.00 – 100.00` scale using three weighted signals:

$$\text{ATS Score} = 0.55 \cdot S_{\text{skills}} + 0.30 \cdot S_{\text{semantic}} + 0.15 \cdot S_{\text{experience}}$$

| Signal | Weight | Computation | Purpose |
| :--- | :---: | :--- | :--- |
| **Hard-Skill Coverage** | **55%** | $\frac{\lvert \text{JD Skills} \cap \text{CV Skills} \rvert}{\lvert \text{JD Skills} \rvert} \times 100$ across a 35-skill Data/AI/Engineering taxonomy | Measures exact technical stack alignment and isolates missing competencies. |
| **Semantic Context** | **30%** | $\min(\text{CosineSimilarity}(\text{TF-IDF}_{1,2}(\text{JD}), \text{TF-IDF}_{1,2}(\text{CV})) \times 185,\ 100)$ | Captures domain context, phrasing, and unigram/bigram overlap beyond exact skill tags. |
| **Experience Calibration** | **15%** | $\min\left(\frac{\text{Years of Experience}}{3.0} \times 100,\ 100\right)$ | Normalizes tenure against a 3-year benchmark ceiling to prevent over-weighting seniority. |

### Hiring Verdict Tiers

| Score Range | Verdict Code | Operational Recommendation |
| :--- | :--- | :--- |
| **75.0 – 100.0** | `STRONG_SHORTLIST` | Top priority for hiring manager review and technical interview. |
| **55.0 – 74.9** | `POTENTIAL_FIT` | Passes initial screening; probe identified `missing_skills` during technical assessment. |
| **0.0 – 54.9** | `KEEP_IN_POOL` | Does not currently meet core role requirements; retain in talent pipeline. |

---

## Live Market Benchmark

Running the standalone engine (`python src/matcher_engine.py`) benchmarks a candidate profile against live Data, AI, Python, and Software Engineering roles, persisting ranked matches to SQLite and exporting high-DPI analytical visualizations to `assets/`.

<div align="center">
  <img src="assets/01_real_job_market_benchmark.png" alt="TalentMatch AI Live Job Market Compatibility Benchmark" width="92%" />
</div>

---

## API Reference

The FastAPI service runs on `http://127.0.0.1:8000` with auto-generated OpenAPI / Swagger documentation at `/docs`.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive Screening Studio web interface. |
| `GET` | `/api/v1/live-jobs` | Returns total live jobs fetched, benchmarked role count, mean ATS score, and ranked matches from SQLite. |
| `POST` | `/api/v1/screen-text` | Evaluates raw `job_description`, `resume_text`, and `years_experience` JSON payloads. |
| `POST` | `/api/v1/screen-pdf` | Parses an uploaded `.pdf` resume (`multipart/form-data`) and returns full ATS scoring and skill-gap diagnostics. |

### Example Request (`POST /api/v1/screen-text`)

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/screen-text" \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Seeking a Data Scientist proficient in Python, SQL, PostgreSQL, Pandas, Scikit-Learn, FastAPI, Docker, and RAG/LLM pipelines.",
    "resume_text": "Data Scientist & AI Engineer experienced in Python, SQL, PostgreSQL, Pandas, Scikit-Learn, FastAPI, Git, LangChain, and RAG systems.",
    "years_experience": 2.0
  }'
```

---

## Quickstart

### 1. Clone & Environment Setup

```bash
git clone https://github.com/al-DataEngineer/talentmatch-ai-ats-screener.git
cd talentmatch-ai-ats-screener

python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the Live Job Market Benchmark

Fetches active tech postings, populates `data/processed/talentmatch_ats.db`, and generates the benchmark visualization in `assets/`:

```bash
python src/matcher_engine.py
```

### 3. Launch the FastAPI Studio

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for the Screening Studio or `http://127.0.0.1:8000/docs` for the Swagger API console.

---

## Repository Structure

```text
talentmatch-ai-ats-screener/
├── assets/
│   ├── 01_candidate_ats_ranking.png
│   └── 01_real_job_market_benchmark.png
├── data/
│   ├── processed/
│   │   └── talentmatch_ats.db
│   └── raw/
│       └── real_job_postings.csv
├── frontend/
│   └── index.html
├── src/
│   ├── api.py
│   └── matcher_engine.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

<div align="center">
  <sub>Engineered by <b>Ahmad Alimin</b> · Built with Python, FastAPI, Scikit-Learn &amp; SQLite</sub>
</div>
