# SkillLens

SkillLens extracts skills from PDF resumes and compares them with the requirements in a job description. It uses a BiLSTM NER model, local OCR for scanned pages, and sentence embeddings for skill matching.

## Run locally

Requirements: Python 3.13 and Node.js/npm.

```powershell
python -m pip install -r requirements.txt
npm run dev
```

Open http://localhost:8501. The first run downloads the sentence-transformer model (`all-MiniLM-L6-v2`, approximately 90 MB). Scanned PDF pages are OCR-processed locally using RapidOCR.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from this repository's `main` branch.
3. Set the app entry point to `app.py`.
4. Deploy. Cloud installs the pinned packages from `requirements.txt`; the model artifacts are included in the repository.

The app listens on Streamlit's configured port in hosted deployments. `.streamlit/config.toml` sets the upload limit, theme, and telemetry preference.

## Runtime files

- `app.py` - Streamlit application
- `ner_core.py` - PDF/OCR processing, NER inference, and skill matching
- `ner_model.pt` and `vocab.pkl` - trained model and vocabulary required for inference
- `requirements.txt` - pinned Python runtime dependencies
- `.streamlit/config.toml` - Streamlit deployment configuration

Training notebooks, local virtual environments, generated test files, and the local `Accountant/` resume collection are excluded from Git. The model's existing encoder vocabulary file `vocab.json` is not used by the app.

## Privacy and responsible use

Resume contents are processed in memory and are not intentionally written to disk by the application. When hosted, uploaded documents are sent to the hosting provider for processing; use only resumes you have permission to process. Avoid public deployment with real personal data unless you have appropriate consent, retention controls, and security review. Match scores are decision-support signals, not hiring decisions; humans must review candidate materials.
