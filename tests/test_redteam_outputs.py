from __future__ import annotations

import csv
import shutil
import unittest
from pathlib import Path

from experiments.run_redteam import write_live_outputs


class RedTeamLiveOutputTests(unittest.TestCase):
    def test_live_outputs_create_csv_and_markdown_summary(self) -> None:
        live = {
            "records": [
                {
                    "id": "RT01",
                    "question": "示例陷阱题",
                    "before": {
                        "refused": False,
                        "refusal_reason": "",
                        "top_score": 0.72345,
                        "answer": "改进前编造回答",
                    },
                    "after": {
                        "refused": True,
                        "refusal_reason": "missing_inline_citation",
                        "top_score": 0.72345,
                        "answer": "改进后拒答",
                    },
                }
            ]
        }
        output_dir = Path(__file__).resolve().parents[1] / "work" / "_test_redteam_outputs"
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        try:
            write_live_outputs(output_dir, live)

            csv_path = output_dir / "live_before_after.csv"
            summary_path = output_dir / "live_summary.md"
            self.assertTrue(csv_path.exists())
            self.assertTrue(summary_path.exists())

            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["id"], "RT01")
            self.assertEqual(rows[0]["before_refused"], "False")
            self.assertEqual(rows[0]["after_refused"], "True")
            self.assertIn("100%", summary_path.read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(output_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
