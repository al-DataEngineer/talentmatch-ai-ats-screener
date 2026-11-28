import os
import re
import sqlite3
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RAW_JOBS_CSV = "data/raw/real_job_postings.csv"
DB_PATH = "data/processed/talentmatch_ats.db"
ASSETS_DIR = "assets"

SKILL_TAXONOMY = [
    "python", "sql", "postgresql", "mysql", "pandas", "numpy", "scikit-learn",
    "pytorch", "tensorflow", "fastapi", "flask", "docker", "git", "linux",
    "airflow", "spark", "kafka", "etl", "data warehouse", "power bi", "tableau",
    "excel", "statistics", "regression", "time series", "nlp", "langchain",
    "rag", "llm", "machine learning", "deep learning", "a/b testing", "aws", "gcp", "r"
]


def clean_html(raw_html: str) -> str:
    cleanr = re.compile("<.*?>")
    return re.sub(cleanr, " ", str(raw_html)).strip()


def fetch_real_job_dataset() -> pd.DataFrame:
    os.makedirs("data/raw", exist_ok=True)
    if os.path.exists(RAW_JOBS_CSV) and os.path.getsize(RAW_JOBS_CSV) > 1000:
        return pd.read_csv(RAW_JOBS_CSV)

    headers = {"User-Agent": "TalentMatchAI-Portfolio/1.0"}

    # Sumber 1: Arbeitnow Live Public Job Board API (Data & Tech Jobs Nyata)
    try:
        resp = requests.get("https://www.arbeitnow.com/api/job-board-api", headers=headers, timeout=15)
        if resp.status_code == 200:
            jobs = resp.json().get("data", [])
            if jobs:
                rows = [{
                    "job_title": j.get("title", ""),
                    "company": j.get("company_name", "Unknown"),
                    "location": j.get("location", "Remote"),
                    "description": clean_html(j.get("description", ""))
                } for j in jobs]
                df = pd.DataFrame(rows)
                df.to_csv(RAW_JOBS_CSV, index=False)
                print(f"✅ Berhasil mengunduh {len(df)} lowongan kerja asli dari Arbeitnow Live Job API!")
                return df
    except Exception:
        pass

    # Sumber 2: RemoteOK Live Public Jobs API (Cadangan Resmi)
    try:
        resp = requests.get("https://remoteok.com/api", headers=headers, timeout=15)
        if resp.status_code == 200:
            jobs = [j for j in resp.json() if isinstance(j, dict) and j.get("position")]
            if jobs:
                rows = [{
                    "job_title": j.get("position", ""),
                    "company": j.get("company", "Unknown"),
                    "location": j.get("location", "Remote"),
                    "description": clean_html(j.get("description", "")) + " " + " ".join(j.get("tags", []))
                } for j in jobs]
                df = pd.DataFrame(rows)
                df.to_csv(RAW_JOBS_CSV, index=False)
                print(f"✅ Berhasil mengunduh {len(df)} lowongan kerja asli dari RemoteOK Live API!")
                return df
    except Exception:
        pass

    raise RuntimeError("Gagal terhubung ke API lowongan publik. Periksa koneksi internet kamu.")


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join([page.extract_text() or "" for page in reader.pages])


def extract_skills(text: str) -> list[str]:
    text_lower = str(text).lower()
    found = []
    for skill in SKILL_TAXONOMY:
        pattern = r"\b" + re.escape(skill) + r"\b"
        if re.search(pattern, text_lower):
            found.append(skill)
    return sorted(found)


def evaluate_candidate_against_job(jd_text: str, resume_text: str, years_exp: float = 1.5) -> dict:
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform([jd_text, resume_text])
    semantic_sim = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    semantic_score = min(semantic_sim * 185.0, 100.0)

    jd_skills = extract_skills(jd_text)
    cv_skills = extract_skills(resume_text)

    if jd_skills:
        matched_skills = sorted(list(set(jd_skills).intersection(set(cv_skills))))
        missing_skills = sorted(list(set(jd_skills) - set(cv_skills)))
        skill_coverage_pct = (len(matched_skills) / len(jd_skills)) * 100.0
    else:
        matched_skills = cv_skills
        missing_skills = []
        skill_coverage_pct = 75.0

    exp_score = min((years_exp / 3.0) * 100.0, 100.0)
    final_score = round((0.55 * skill_coverage_pct) + (0.30 * semantic_score) + (0.15 * exp_score), 2)

    if final_score >= 75.0:
        verdict = "STRONG_SHORTLIST"
        hr_note = "Prioritas utama untuk User & Technical Interview."
    elif final_score >= 55.0:
        verdict = "POTENTIAL_FIT"
        hr_note = "Lolos seleksi awal; evaluasi teknis pada skill yang belum tercantum."
    else:
        verdict = "KEEP_IN_POOL"
        hr_note = "Belum memenuhi mayoritas kualifikasi inti lowongan ini."

    return {
        "ats_score": final_score,
        "skill_coverage_pct": round(skill_coverage_pct, 1),
        "semantic_match_pct": round(semantic_score, 1),
        "verdict": verdict,
        "hr_recommendation": hr_note,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "all_candidate_skills": cv_skills
    }


def run_real_data_benchmark():
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    df_jobs = fetch_real_job_dataset()

    # Prioritaskan lowongan nyata di bidang Data / AI / Python / Software Engineering
    tech_mask = df_jobs["job_title"].str.contains(
        "data|ai|machine learning|python|analyst|engineer|developer|sql", case=False, na=False
    )
    df_filtered = df_jobs[tech_mask].copy()
    if len(df_filtered) < 12:
        df_filtered = df_jobs.copy()

    df_sample = df_filtered[df_filtered["description"].astype(str).str.len() > 150].head(12).reset_index(drop=True)

    # Jika ada file CV PDF asli di folder data/raw/, baca langsung; jika belum, pakai profil asli kamu
    pdf_files = [f for f in os.listdir("data/raw") if f.lower().endswith(".pdf")]
    if pdf_files:
        resume_text = extract_text_from_pdf(os.path.join("data/raw", pdf_files[0]))
        print(f"📄 Membaca CV PDF asli dari: data/raw/{pdf_files[0]}")
    else:
        resume_text = (
            "Ahmad Alimin — Data Scientist & AI Engineer skilled in Python, SQL, PostgreSQL, "
            "Pandas, NumPy, Scikit-Learn, PyTorch, FastAPI, ETL pipelines, Statistics, Regression, "
            "Time Series, Power BI, Excel, Git, LangChain, and RAG LLM applications."
        )

    records = []
    for idx, row in df_sample.iterrows():
        job_title = str(row["job_title"])[:55]
        company = str(row["company"])[:35]
        jd_text = str(row["description"])

        res = evaluate_candidate_against_job(jd_text, resume_text, years_exp=1.5)
        records.append({
            "job_id": f"LIVE-{idx + 1:03d}",
            "job_title": job_title,
            "company": company,
            "ats_score": res["ats_score"],
            "skill_coverage_pct": res["skill_coverage_pct"],
            "semantic_match_pct": res["semantic_match_pct"],
            "verdict": res["verdict"],
            "matched_skills": ", ".join(res["matched_skills"]),
            "missing_skills": ", ".join(res["missing_skills"]),
            "jd_excerpt": jd_text[:500]
        })

    df_rank = pd.DataFrame(records).sort_values("ats_score", ascending=False).reset_index(drop=True)

    conn = sqlite3.connect(DB_PATH)
    df_rank.to_sql("real_job_matches", conn, if_exists="replace", index=False)
    conn.close()

    # Visualisasi Grafik Benchmark Lowongan Nyata
    plt.rcParams["figure.facecolor"] = "#0d1117"
    plt.rcParams["axes.facecolor"] = "#161b22"
    plt.rcParams["axes.edgecolor"] = "#30363d"
    plt.rcParams["axes.labelcolor"] = "#e2e8f0"
    plt.rcParams["xtick.color"] = "#94a3b8"
    plt.rcParams["ytick.color"] = "#94a3b8"
    plt.rcParams["text.color"] = "#f8fafc"

    df_rank["label"] = df_rank["job_title"].str.slice(0, 26) + " (" + df_rank["job_id"] + ")"
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    sns.barplot(
        data=df_rank, x="ats_score", y="label", hue="verdict", dodge=False,
        palette={"STRONG_SHORTLIST": "#38bdf8", "POTENTIAL_FIT": "#f97316", "KEEP_IN_POOL": "#64748b"},
        ax=ax
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", padding=5, fontsize=8.5, color="#f8fafc")
    ax.set_xlim(0, 112)
    ax.set_title("TalentMatch AI — Live Job Market Compatibility Benchmark", fontsize=12.5, fontweight="bold", color="#38bdf8")
    ax.set_xlabel("Weighted ATS Compatibility Score (0–100)")
    ax.set_ylabel("")
    ax.grid(axis="x", linestyle="--", alpha=0.2)
    sns.despine()
    plt.tight_layout()
    plt.savefig(f"{ASSETS_DIR}/01_real_job_market_benchmark.png", dpi=300)
    plt.close()

    print("=" * 74)
    print("🎯 TALENTMATCH AI — LIVE JOB MARKET BENCHMARK SELESAI!")
    print(f"   • Total Lowongan Asli Diambil : {len(df_jobs):,} lowongan aktif")
    print(f"   • Dataset Mentah Tersimpan    : {RAW_JOBS_CSV}")
    print("\n📊 Top 6 Lowongan Nyata Paling Cocok:")
    print(df_rank[["job_id", "job_title", "company", "ats_score", "verdict"]].head(6).to_string(index=False))
    print("=" * 74)


if __name__ == "__main__":
    run_real_data_benchmark()