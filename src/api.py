import io
import sys
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd
from pypdf import PdfReader
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.matcher_engine import evaluate_candidate_against_job

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "talentmatch_ats.db"
CSV_PATH = BASE_DIR / "data" / "raw" / "real_job_postings.csv"
HTML_PATH = BASE_DIR / "frontend" / "index.html"

app = FastAPI(
    title="TalentMatch AI — Semantic ATS Screener & HR Analytics API",
    description="Real-World Job Market Benchmark, PDF Resume Parser, and Explainable Skill-Gap Analyzer",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ScreenTextRequest(BaseModel):
    job_description: str = Field(..., min_length=20)
    resume_text: str = Field(..., min_length=20)
    years_experience: float = Field(1.5, ge=0, le=40)


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    if HTML_PATH.exists() and HTML_PATH.stat().st_size > 0:
        return HTML_PATH.read_text(encoding="utf-8")
    return HTMLResponse("<h1>Error: frontend/index.html belum diisi.</h1>", status_code=500)


@app.get("/api/v1/live-jobs")
def get_live_jobs():
    try:
        if DB_PATH.exists():
            conn = sqlite3.connect(DB_PATH)
            df_rank = pd.read_sql("SELECT * FROM real_job_matches", conn)
            conn.close()
        else:
            df_rank = pd.DataFrame()

        total_raw = 0
        if CSV_PATH.exists():
            total_raw = len(pd.read_csv(CSV_PATH))

        return {
            "total_live_jobs_fetched": total_raw,
            "benchmarked_roles": len(df_rank),
            "avg_ats_score": round(float(df_rank["ats_score"].mean()), 2) if not df_rank.empty else 0.0,
            "top_matches": df_rank.to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/v1/screen-text")
def screen_resume_text(payload: ScreenTextRequest):
    return evaluate_candidate_against_job(
        jd_text=payload.job_description,
        resume_text=payload.resume_text,
        years_exp=payload.years_experience
    )


@app.post("/api/v1/screen-pdf")
async def screen_resume_pdf(
    job_description: str = Form(...),
    years_experience: float = Form(1.5),
    resume_pdf: UploadFile = File(...)
):
    if not resume_pdf.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File harus berformat PDF (.pdf).")

    content = await resume_pdf.read()
    reader = PdfReader(io.BytesIO(content))
    extracted_text = "\n".join([page.extract_text() or "" for page in reader.pages]).strip()

    if len(extracted_text) < 30:
        raise HTTPException(status_code=400, detail="Teks di dalam PDF tidak terbaca (pastikan PDF berbasis teks, bukan hasil scan gambar).")

    result = evaluate_candidate_against_job(
        jd_text=job_description,
        resume_text=extracted_text,
        years_exp=years_experience
    )
    result["filename"] = resume_pdf.filename
    result["extracted_chars"] = len(extracted_text)
    return result