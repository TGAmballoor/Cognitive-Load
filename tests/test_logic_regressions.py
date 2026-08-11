from __future__ import annotations

import sys
import unittest
import csv
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from cognitive_load_formula import (  # noqa: E402
    build_session_cognitive_load,
    calculate_question_feature_rates,
)
from facial_expression_aggregator import SecondEmotionAggregator  # noqa: E402
from main import normalize_java_source  # noqa: E402


class LogicRegressionTests(unittest.TestCase):
    def test_synthetic_calibration_artifact_has_500_ready_rows(self) -> None:
        dataset_path = Path(__file__).resolve().parents[1] / "data" / "synthetic_cognitive_load_500.csv"
        self.assertTrue(dataset_path.exists())
        with dataset_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 500)
        self.assertTrue(all(row["predicted_cognitive_load"] not in ("", "None") for row in rows))
        self.assertTrue(all(row["predicted_formula_status"] in {"ok", "low_data_quality"} for row in rows))

    def test_java_public_class_is_normalized_for_main_runner(self) -> None:
        source = "public class NumberClassifier { NumberClassifier() {} }"
        normalized = normalize_java_source(source)
        self.assertIn("public class Main", normalized)
        self.assertNotIn("NumberClassifier", normalized)

    def test_java_main_source_is_unchanged(self) -> None:
        source = "public class Main { public static void main(String[] args) {} }"
        self.assertEqual(normalize_java_source(source), source)

    def test_negative_duration_and_counts_are_clamped(self) -> None:
        rates = calculate_question_feature_rates(
            {
                "duration_seconds": -10,
                "total_blink_events": -1,
                "total_cursor_distance_px": -20,
            }
        )
        self.assertEqual(rates["duration_seconds"], 0.0)
        self.assertEqual(rates["blink_rate_per_min"], 0.0)
        self.assertEqual(rates["cursor_distance_rate_px_per_sec"], 0.0)

    def test_session_deduplication_is_deterministic_for_input_order(self) -> None:
        first = {
            "participant_id": "P1",
            "question_id": "Q1",
            "task_number": 1,
            "cognitive_load": 10,
            "formula_status": "ok",
            "formula_version": "V1",
            "normalization_version": "N1",
            "duration_seconds": 10,
        }
        replacement = {**first, "cognitive_load": 90, "duration_seconds": 20}
        forward = build_session_cognitive_load([first, replacement])
        reverse = build_session_cognitive_load([replacement, first])
        self.assertEqual(forward["mean_cognitive_load"], reverse["mean_cognitive_load"])

    def test_plurality_is_not_reported_as_clear_majority(self) -> None:
        aggregator = SecondEmotionAggregator(elapsed_second=1)
        for emotion in ("happy", "happy", "sad", "neutral"):
            aggregator.add_result(
                {"face_detected": True, "emotion": emotion, "model_confidence": 0.9}
            )
        result = aggregator.finalize()
        self.assertNotEqual(result["tie_break_reason"], "clear_majority")


if __name__ == "__main__":
    unittest.main()
