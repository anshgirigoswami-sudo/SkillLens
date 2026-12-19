import unittest

from ner_core import _needs_ocr, skills_from_labeled_text, skills_from_text_matches


class SkillsFromLabeledTextTests(unittest.TestCase):
    def test_extracts_skills_from_full_job_description(self):
        text = (
            "Job title: Backend Engineer\n"
            "Build and maintain reliable web services.\n"
            "Required skills: Django, REST APIs, PostgreSQL, Docker\n"
        )

        self.assertEqual(
            skills_from_labeled_text(text),
            ["Django", "REST APIs", "PostgreSQL", "Docker"],
        )

    def test_extracts_only_bullets_under_required_skills_heading(self):
        text = (
            "## Required Skills\n"
            "- General Ledger Accounting\n"
            "- Microsoft Excel\n"
            "## Preferred Skills\n"
            "- SAP\n"
            "## Soft Skills\n"
            "- Attention to Detail\n"
        )

        self.assertEqual(
            skills_from_labeled_text(text),
            ["General Ledger Accounting", "Microsoft Excel"],
        )

    def test_extracts_required_skills_from_accountant_job_description(self):
        text = (
            "Job Title: Accountant\n\n"
            "We are looking for an accountant to maintain accurate financial records.\n\n"
            "## Required Skills\n"
            "- Financial Accounting\n"
            "- Bookkeeping\n"
            "- General Ledger Accounting\n"
            "- Accounts Payable\n"
            "- Accounts Receivable\n"
            "- Bank Reconciliation\n"
            "- Account Reconciliation\n"
            "- Journal Entries\n"
            "- Financial Reporting\n"
            "- Microsoft Excel\n"
            "- QuickBooks\n"
            "## Preferred Skills\n"
            "- CPA\n"
        )

        self.assertEqual(
            skills_from_labeled_text(text),
            [
                "Financial Accounting",
                "Bookkeeping",
                "General Ledger Accounting",
                "Accounts Payable",
                "Accounts Receivable",
                "Bank Reconciliation",
                "Account Reconciliation",
                "Journal Entries",
                "Financial Reporting",
                "Microsoft Excel",
                "QuickBooks",
            ],
        )

    def test_extracts_resume_skill_bullets_and_stops_at_experience(self):
        text = (
            "Technical Skills\n"
            "- Microsoft Excel\n"
            "- QuickBooks\n"
            "Experience\n"
            "- Prepared monthly financial reports\n"
        )

        self.assertEqual(
            skills_from_labeled_text(text),
            ["Microsoft Excel", "QuickBooks"],
        )

    def test_extracts_unbulleted_lines_under_common_resume_headings(self):
        text = (
            "SKILLS & ABILITIES\n"
            "Accounts Payable | QuickBooks | Microsoft Excel\n"
            "Payroll processing\n"
            "PROFESSIONAL EXPERIENCE\n"
            "Managed vendor invoices\n"
        )

        self.assertEqual(
            skills_from_labeled_text(text),
            ["Accounts Payable", "QuickBooks", "Microsoft Excel", "Payroll processing"],
        )

    def test_ignores_skills_mentioned_only_in_prose(self):
        self.assertEqual(
            skills_from_labeled_text("We need a Python developer who knows SQL."),
            [],
        )

    def test_matches_whole_required_skill_phrases_in_resume_text(self):
        self.assertEqual(
            skills_from_text_matches(
                "Processed Accounts Payable with QuickBooks and Excel. Migrated from NoSQL.",
                ["Accounts Payable", "QuickBooks or Sage 50", "SQL"],
            ),
            ["Accounts Payable", "QuickBooks or Sage 50"],
        )

    def test_matches_common_accounting_variants_and_ocr_line_breaks(self):
        self.assertEqual(
            skills_from_text_matches(
                "Handled payables and receivables.\n"
                "Created journal entry records and used Quick Books and MS Excel.",
                [
                    "Accounts Payable",
                    "Accounts Receivable",
                    "Journal Entries",
                    "QuickBooks",
                    "Microsoft Excel",
                ],
            ),
            [
                "Accounts Payable",
                "Accounts Receivable",
                "Journal Entries",
                "QuickBooks",
                "Microsoft Excel",
            ],
        )

    def test_retries_ocr_for_missing_or_low_quality_embedded_text(self):
        self.assertTrue(_needs_ocr(""))
        self.assertTrue(_needs_ocr("OCR"))
        self.assertTrue(_needs_ocr("\x00" * 50))
        self.assertFalse(_needs_ocr("Accountant Skills: Excel, Payroll, Bookkeeping"))


if __name__ == "__main__":
    unittest.main()
