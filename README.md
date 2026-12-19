# SkillLens

SkillLens extracts skills from PDF resumes and compares them with job requirements. It uses a BiLSTM NER model, local OCR for scanned pages, and sentence embeddings for skill matching. The web application is Flask-based.

## Run locally

Requirements: Python 3.13 and Node.js/npm.

```powershell
python -m pip install -r requirements.txt
npm run dev
```

Open http://localhost:5000. The first comparison downloads the sentence-transformer model (`all-MiniLM-L6-v2`, approximately 90 MB). Scanned PDF pages are OCR-processed locally using RapidOCR. Uploads are processed in memory and limited to 50 MB total.

## Deploy on Render

The repository includes `render.yaml` for a Render web service using the `1c-2g` plan (1 CPU, 2 GB RAM).

1. Sign in to Render with GitHub.
2. Choose **New + > Blueprint** and select this repository.
3. Review the `skilllens` service and its paid compute plan and deploy it.
4. Open the Render URL when the deployment finishes.

Render currently lists the `1c-2g` web-service plan at $25/month. The free plan has 512 MB RAM; a local end-to-end inference run used about 597 MB, so the free plan is not suitable for this full model stack. Render services use an ephemeral filesystem; uploaded resumes are processed in memory and aren't intentionally saved by the app. Sentence-transformer weights download on the first comparison.

## Runtime files

- `app.py` - Flask application and upload/matching routes
- `templates/index.html` and `static/` - responsive, accessible web interface
- `ner_core.py` - PDF/OCR processing, NER inference, and skill matching
- `ner_model.pt` and `vocab.pkl` - trained model and vocabulary required for inference
- `requirements.txt` - pinned Python runtime dependencies
- `render.yaml` - Render deployment configuration

Training notebooks, local virtual environments, generated test files, and the local `Accountant/` resume collection are excluded from Git. The app does not use `vocab.json`.

## Privacy and responsible use

Resume contents are processed in memory and are not intentionally written to disk by the application. When hosted, uploaded documents are sent to the hosting provider for processing; use only resumes you have permission to process. Avoid public deployment with real personal data unless you have appropriate consent, retention controls, and security review. Match scores are decision-support signals, not hiring decisions; humans must review candidate materials.
