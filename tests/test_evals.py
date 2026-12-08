"""Tests verifying the offline reproducible evaluation harness and thresholds."""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_evals import run_eval_suite


def test_offline_eval_suite_meets_regression_thresholds(tmp_path: Path):
    scorecard = run_eval_suite(output_dir=tmp_path)

    assert scorecard["passed"] is True
    assert scorecard["total_cases"] == 10
    assert scorecard["metrics"]["failure_rate"] == 0.0
    assert scorecard["metrics"]["dish_detection_accuracy"] >= 0.90
    assert scorecard["metrics"]["count_mae"] <= 1.5
    assert scorecard["metrics"]["within_2_rate"] >= 0.80

    json_file = tmp_path / "results.json"
    md_file = tmp_path / "results.md"
    assert json_file.is_file()
    assert md_file.is_file()

    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["total_cases"] == 10
    assert "# Offline Evaluation Scorecard" in md_file.read_text(encoding="utf-8")
