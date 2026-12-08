"""
Reproducible offline evaluation runner.

Evaluates PetriDishDetector, PreprocessingPipeline, and ClassicalColonyCounter
across deterministic golden cases and writes JSON + Markdown scorecards to
evals/results.json and evals/results.md.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.counter import ClassicalColonyCounter  # noqa: E402
from core.detector import PetriDishDetector  # noqa: E402
from core.preprocessing import PreprocessingPipeline  # noqa: E402
from evals.golden_cases import build_golden_cases  # noqa: E402


def run_eval_suite(
    output_dir: Path | None = None,
    max_mae: float = 1.5,
    min_within_2_rate: float = 0.80,
    max_failure_rate: float = 0.0,
) -> dict[str, Any]:
    """Execute the deterministic golden suite and return structured scorecard."""
    out_dir = output_dir or (REPO_ROOT / "evals")
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = PetriDishDetector(padding_ratio=0.02)
    pipeline = PreprocessingPipeline()
    counter = ClassicalColonyCounter()
    cases = build_golden_cases()

    per_case: list[dict[str, Any]] = []
    errors = 0

    for case in cases:
        t0 = time.perf_counter()
        try:
            dish_res = detector.detect(case.image)
            prep_res = pipeline.process_image(case.image)
            count_res = counter.count(case.image, draw_boxes=False)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            pred_count = int(count_res["total_count"])
            abs_err = abs(pred_count - case.expected_count)

            if case.expected_dish_detected:
                dish_ok = bool(dish_res["detected"])
                if dish_ok and case.expected_center is not None:
                    dx = dish_res["center"][0] - case.expected_center[0]
                    dy = dish_res["center"][1] - case.expected_center[1]
                    center_err_px = round(math.hypot(dx, dy), 2)
                else:
                    center_err_px = None
            else:
                dish_ok = (not dish_res["detected"]) or float(dish_res["confidence"]) < 0.85
                center_err_px = None

            prep_ok = prep_res["metadata"]["status"] == "success" and prep_res["processed"] is not None

            per_case.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "description": case.description,
                    "expected_dish_detected": case.expected_dish_detected,
                    "actual_dish_detected": bool(dish_res["detected"]),
                    "dish_method": dish_res["method"],
                    "dish_confidence": round(float(dish_res["confidence"]), 4),
                    "dish_check_passed": dish_ok,
                    "center_error_px": center_err_px,
                    "preprocessing_ok": prep_ok,
                    "expected_count": case.expected_count,
                    "predicted_count": pred_count,
                    "abs_error": abs_err,
                    "within_1": abs_err <= 1,
                    "within_2": abs_err <= 2,
                    "exact_match": abs_err == 0,
                    "latency_ms": round(elapsed_ms, 2),
                    "error": None,
                }
            )
        except Exception as exc:
            errors += 1
            per_case.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "description": case.description,
                    "expected_dish_detected": case.expected_dish_detected,
                    "actual_dish_detected": False,
                    "dish_method": "error",
                    "dish_confidence": 0.0,
                    "dish_check_passed": False,
                    "center_error_px": None,
                    "preprocessing_ok": False,
                    "expected_count": case.expected_count,
                    "predicted_count": 0,
                    "abs_error": case.expected_count,
                    "within_1": False,
                    "within_2": False,
                    "exact_match": False,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "error": str(exc),
                }
            )

    n = len(per_case)
    valid_cases = [r for r in per_case if r["error"] is None]
    dish_cases = [r for r in per_case if r["expected_dish_detected"]]

    mae = sum(r["abs_error"] for r in per_case) / max(n, 1)
    rmse = math.sqrt(sum(r["abs_error"] ** 2 for r in per_case) / max(n, 1))
    exact_rate = sum(1 for r in per_case if r["exact_match"]) / max(n, 1)
    within_1_rate = sum(1 for r in per_case if r["within_1"]) / max(n, 1)
    within_2_rate = sum(1 for r in per_case if r["within_2"]) / max(n, 1)
    dish_acc = sum(1 for r in per_case if r["dish_check_passed"]) / max(n, 1)
    prep_rate = sum(1 for r in per_case if r["preprocessing_ok"]) / max(n, 1)
    failure_rate = errors / max(n, 1)
    avg_latency_ms = sum(r["latency_ms"] for r in valid_cases) / max(len(valid_cases), 1)

    empty_cases = [r for r in per_case if r["expected_count"] == 0]
    false_positive_rate = (
        sum(1 for r in empty_cases if r["predicted_count"] > 0) / max(len(empty_cases), 1)
    )

    gate_passed = (
        mae <= max_mae
        and within_2_rate >= min_within_2_rate
        and failure_rate <= max_failure_rate
    )

    scorecard = {
        "suite": "bacterial-colony-counter-offline-evals",
        "version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_cases": n,
        "dish_cases": len(dish_cases),
        "metrics": {
            "count_mae": round(mae, 4),
            "count_rmse": round(rmse, 4),
            "exact_match_rate": round(exact_rate, 4),
            "within_1_rate": round(within_1_rate, 4),
            "within_2_rate": round(within_2_rate, 4),
            "dish_detection_accuracy": round(dish_acc, 4),
            "preprocessing_success_rate": round(prep_rate, 4),
            "negative_false_positive_rate": round(false_positive_rate, 4),
            "failure_rate": round(failure_rate, 4),
            "mean_latency_ms": round(avg_latency_ms, 2),
        },
        "thresholds": {
            "max_mae": max_mae,
            "min_within_2_rate": min_within_2_rate,
            "max_failure_rate": max_failure_rate,
        },
        "passed": gate_passed,
        "cases": per_case,
    }

    (out_dir / "results.json").write_text(
        json.dumps(scorecard, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "results.md").write_text(_format_markdown(scorecard), encoding="utf-8")
    return scorecard


def _format_markdown(scorecard: dict[str, Any]) -> str:
    m = scorecard["metrics"]
    lines = [
        "# Offline Evaluation Scorecard",
        "",
        f"- **Generated:** `{scorecard['generated_at']}`",
        f"- **Status:** {'PASS' if scorecard['passed'] else 'FAIL'}",
        f"- **Cases:** {scorecard['total_cases']}",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Count MAE | {m['count_mae']:.4f} |",
        f"| Count RMSE | {m['count_rmse']:.4f} |",
        f"| Exact Match Rate | {m['exact_match_rate'] * 100:.1f}% |",
        f"| Within +/-1 Colony Rate | {m['within_1_rate'] * 100:.1f}% |",
        f"| Within +/-2 Colonies Rate | {m['within_2_rate'] * 100:.1f}% |",
        f"| Dish Detection Accuracy | {m['dish_detection_accuracy'] * 100:.1f}% |",
        f"| Preprocessing Success Rate | {m['preprocessing_success_rate'] * 100:.1f}% |",
        f"| Negative False Positive Rate | {m['negative_false_positive_rate'] * 100:.1f}% |",
        f"| Runtime Failure Rate | {m['failure_rate'] * 100:.1f}% |",
        f"| Mean Pipeline Latency | {m['mean_latency_ms']:.2f} ms |",
        "",
        "## Per-Case Breakdown",
        "",
        "| Case ID | Category | Dish Method | Expected | Predicted | Abs Error | Latency (ms) | Status |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for c in scorecard["cases"]:
        status = "PASS" if (c["error"] is None and c["dish_check_passed"] and c["within_2"]) else "WARN"
        lines.append(
            f"| `{c['case_id']}` | {c['category']} | `{c['dish_method']}` | "
            f"{c['expected_count']} | {c['predicted_count']} | {c['abs_error']} | "
            f"{c['latency_ms']:.2f} | {status} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run deterministic offline CFU eval suite.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "evals",
        help="Directory to write results.json and results.md",
    )
    parser.add_argument("--max-mae", type=float, default=1.5, help="Maximum allowed count MAE")
    parser.add_argument(
        "--min-within-2",
        type=float,
        default=0.80,
        help="Minimum fraction of cases within +/-2 colonies",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if scorecard thresholds are not met",
    )
    args = parser.parse_args()

    scorecard = run_eval_suite(
        output_dir=args.output_dir,
        max_mae=args.max_mae,
        min_within_2_rate=args.min_within_2,
    )
    print(json.dumps(scorecard["metrics"], indent=2))
    if args.strict and not scorecard["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
