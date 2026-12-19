"""Flask application for comparing PDF resumes with a job description."""
import logging
import os
import threading
from pathlib import Path

from flask import Flask, render_template, request
import torch
from werkzeug.utils import secure_filename

from ner_core import (
    extract_entities,
    get_embedder,
    group_entities,
    load_model,
    pdf_to_text,
    rank_resumes,
    redact,
    skills_from_entities,
    skills_from_labeled_text,
    skills_from_text_matches,
    split_skills,
)


APP_DIR = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cpu":
    torch.set_num_threads(1)
MAX_UPLOAD_SIZE = 50 * 1024 * 1024
ALLOWED_EXTENSIONS = {".pdf"}
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

_MODEL = None
_EMBEDDER = None
_MODEL_LOCK = threading.Lock()
_EMBEDDER_LOCK = threading.Lock()


def _get_model():
    global _MODEL
    if _MODEL is None:
        with _MODEL_LOCK:
            if _MODEL is None:
                _MODEL = load_model(
                    str(APP_DIR / "ner_model.pt"),
                    str(APP_DIR / "vocab.pkl"),
                    DEVICE,
                )
    return _MODEL


def _get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        with _EMBEDDER_LOCK:
            if _EMBEDDER is None:
                _EMBEDDER = get_embedder()
    return _EMBEDDER


def _unique(values):
    return list(dict.fromkeys(values))


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.get("/healthz")
def health_check():
    return "ok", 200, {"Content-Type": "text/plain; charset=utf-8"}


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/analyze")
def analyze():
    jd_text = request.form.get("jd_text", "").strip()
    manual = request.form.get("manual_skills", "").strip()
    only_manual = request.form.get("only_manual") == "on"
    mask_pii = request.form.get("mask_pii") == "on"
    try:
        threshold = float(request.form.get("threshold", "0.65"))
    except ValueError:
        threshold = 0.65
    if not 0.40 <= threshold <= 0.95:
        threshold = 0.65

    files = [file for file in request.files.getlist("resumes") if file.filename]
    errors = []
    if not files:
        errors.append("Upload at least one PDF resume.")
    if not jd_text and not manual:
        errors.append("Paste a job description or enter required skills.")
    if only_manual and not manual:
        errors.append("Manual-only mode is on, but the manual skills list is empty.")
    for file in files:
        safe_name = secure_filename(file.filename)
        if Path(safe_name).suffix.casefold() not in ALLOWED_EXTENSIONS:
            errors.append("Only PDF resumes are supported.")
            break
    if errors:
        return render_template("index.html", errors=errors), 400

    try:
        model, vocab = _get_model()
        jd_entities = extract_entities(jd_text, model, vocab, DEVICE) if jd_text else []
        detected = _unique(
            skills_from_entities(jd_entities) + skills_from_labeled_text(jd_text)
        )
        manual_skills = split_skills(manual.replace("\n", ",")) if manual else []
        jd_skills = manual_skills if only_manual else _unique(detected + manual_skills)
        if not jd_skills:
            return render_template(
                "index.html",
                errors=[
                    "No job skills were detected. Add comma-separated role skills "
                    "or a labeled Required Skills section to the job description."
                ],
                jd_text=jd_text,
                manual_skills=manual,
            ), 400
    except Exception:
        logger.exception("Could not load the model or extract job skills.")
        return render_template(
            "index.html",
            errors=["Could not analyze job skills. Check the deployment logs and model files."],
            jd_text=jd_text,
            manual_skills=manual,
        ), 500

    resume_skills = {}
    resume_info = {}
    resume_text_lengths = {}
    for file in files:
        filename = secure_filename(file.filename) or "resume.pdf"
        try:
            text = pdf_to_text(file)
            resume_text_lengths[filename] = len(text.strip())
            entities = extract_entities(text, model, vocab, DEVICE)
            skills = (
                skills_from_entities(entities)
                + skills_from_labeled_text(text)
                + skills_from_text_matches(text, jd_skills)
            )
            resume_skills[filename] = _unique(skills)
            grouped = group_entities(entities)
            resume_info[filename] = redact(grouped) if mask_pii else grouped
        except Exception as error:
            logger.exception("Could not process an uploaded PDF.")
            errors.append(f"Could not process {filename}: {error}")

    if not resume_skills:
        errors.append("No uploaded resume could be read.")
        return render_template(
            "index.html",
            errors=errors,
            jd_text=jd_text,
            manual_skills=manual,
        ), 400

    if not any(resume_skills.values()):
        return render_template(
            "index.html",
            errors=errors,
            warnings=[
                "No candidate skills were identified, so ranking was skipped. "
                "Check whether the PDFs contain readable text and a recognizable "
                "skills section."
            ],
            jd_text=jd_text,
            manual_skills=manual,
            jd_skills=jd_skills,
            diagnostics=[
                {
                    "filename": name,
                    "text_characters": resume_text_lengths.get(name, 0),
                    "message": (
                        "No readable text was extracted."
                        if resume_text_lengths.get(name, 0) == 0
                        else "Text was recovered, but no skills were identified."
                    ),
                }
                for name in resume_skills
            ],
        ), 200

    try:
        ranked = rank_resumes(resume_skills, jd_skills, threshold, _get_embedder())
    except Exception:
        logger.exception("Could not compare resume skills.")
        return render_template(
            "index.html",
            errors=["Could not compare skills. Check the deployment logs and available memory."],
            jd_text=jd_text,
            manual_skills=manual,
            jd_skills=jd_skills,
        ), 500

    for row in ranked:
        row["match_percent"] = round(100 * row["score"], 1)
        row["resume_info"] = resume_info.get(row["candidate"], {})
        row["text_characters"] = resume_text_lengths.get(row["candidate"], 0)

    return render_template(
        "index.html",
        jd_text=jd_text,
        manual_skills=manual,
        jd_skills=jd_skills,
        ranked=ranked,
        errors=errors,
        threshold=threshold,
        mask_pii=mask_pii,
        only_manual=only_manual,
        candidate_count=len(ranked),
        top_alignment=f"{ranked[0]['score']:.0%}" if ranked else "—",
    )


@app.errorhandler(413)
def upload_too_large(_error):
    return render_template(
        "index.html",
        errors=["The total upload exceeds the 50 MB limit. Upload fewer or smaller PDFs."],
    ), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port)
