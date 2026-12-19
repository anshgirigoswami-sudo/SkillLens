import io
import unittest
from unittest.mock import patch

import app as flask_app


class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        flask_app.app.config.update(TESTING=True)
        self.client = flask_app.app.test_client()

    def test_homepage_renders_upload_form(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"SkillLens", response.data)
        self.assertIn(b'name="resumes"', response.data)

    def test_health_endpoint_is_ready_for_render(self):
        response = self.client.get("/healthz")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_data(as_text=True), "ok")

    def test_analysis_rejects_missing_resumes_and_job_skills(self):
        response = self.client.post("/analyze", data={})

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Upload at least one PDF resume", response.data)
        self.assertIn(b"Paste a job description or enter required skills", response.data)

    @patch.object(flask_app, "_get_embedder", return_value=object())
    @patch.object(
        flask_app,
        "rank_resumes",
        return_value=[{
            "candidate": "accountant_resume.pdf",
            "score": 0.5,
            "matched": [("Accounts Payable", "Accounts Payable", 1.0)],
            "missing": ["QuickBooks"],
            "n_skills": 1,
        }],
    )
    @patch.object(flask_app, "pdf_to_text", return_value="Accounts Payable")
    @patch.object(flask_app, "extract_entities", return_value=[])
    @patch.object(flask_app, "_get_model", return_value=(object(), {}))
    def test_analysis_renders_ranked_candidate(
        self, _model, _entities, _pdf_text, _rank, _embedder
    ):
        response = self.client.post(
            "/analyze",
            data={
                "jd_text": "## Required Skills\n- Accounts Payable\n- QuickBooks",
                "threshold": "0.65",
                "mask_pii": "on",
                "resumes": (io.BytesIO(b"%PDF-test"), "accountant_resume.pdf"),
            },
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"accountant_resume.pdf", response.data)
        self.assertIn(b"50.0%", response.data)
        self.assertIn(b"Accounts Payable", response.data)
        self.assertIn(b"QuickBooks", response.data)


if __name__ == "__main__":
    unittest.main()
