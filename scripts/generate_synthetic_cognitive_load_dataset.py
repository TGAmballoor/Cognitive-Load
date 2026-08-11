"""Generate a deterministic synthetic calibration set for the V1.0 load formula.

This is a calibration and regression fixture, not a substitute for real labelled
human sessions.  The generator creates question-level aggregates in the same
shape as the production formula and writes a frozen profile from the training
split only.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from cognitive_load_formula import (  # noqa: E402
    FORMULA_VERSION,
    build_normalization_profile,
    build_question_component_score,
)

SEED = 20260812
ROW_COUNT = 500
TRAIN_COUNT = 400
PROFILE_VERSION = "V1.0-synthetic-20260812"
GENERATED_AT = "2026-08-12T00:00:00+00:00"


def bounded(value: float, low: float, high: float) -> float:
    return round(max(low, min(high, value)), 6)


def noise(rng: random.Random, scale: float) -> float:
    return rng.gauss(0.0, scale)


def make_row(index: int, rng: random.Random) -> dict[str, object]:
    participant = f"SYN-{index // 5 + 1:03d}"
    task_number = index % 5 + 1
    difficulty = (task_number + (index // 5) % 3) % 3
    difficulty_name = ("Easy", "Medium", "Hard")[difficulty]
    latent = bounded(0.18 + 0.62 * rng.random() + 0.07 * difficulty + noise(rng, 0.035), 0.05, 0.95)
    duration = bounded(55 + 80 * latent + 12 * difficulty + noise(rng, 9), 45, 210)
    minutes = duration / 60.0

    # Each modality is generated from the same latent demand with independent
    # noise, which models imperfect sensors and human variation.
    eye_load = bounded(latent + noise(rng, 0.07), 0.04, 0.97)
    facial_load = bounded(latent + noise(rng, 0.10), 0.03, 0.98)
    keyboard_load = bounded(latent + noise(rng, 0.08), 0.03, 0.98)
    mouse_load = bounded(latent + noise(rng, 0.09), 0.03, 0.98)
    ai_load = bounded(latent + noise(rng, 0.10), 0.03, 0.98)
    nasa_load = bounded(latent + noise(rng, 0.06), 0.04, 0.96)

    total_eye_samples = int(round(duration * 5))
    eye_valid_ratio = bounded(0.96 - 0.10 * eye_load + noise(rng, 0.015), 0.72, 0.99)
    face_ratio = bounded(0.97 - 0.08 * facial_load + noise(rng, 0.012), 0.78, 0.995)
    behavior_available = bounded(0.985 - 0.035 * latent + noise(rng, 0.008), 0.88, 1.0)

    mean_ear = bounded(0.34 - 0.10 * eye_load + noise(rng, 0.012), 0.18, 0.38)
    mean_perclos = bounded(0.08 + 0.28 * eye_load + noise(rng, 0.025), 0.02, 0.55)
    blink_count = max(1, int(round((18 + 25 * eye_load + noise(rng, 3)) * minutes)))
    blink_latency = bounded(135 + 240 * eye_load + noise(rng, 25), 90, 500)
    saccades = max(1, int(round((22 + 34 * eye_load + noise(rng, 4)) * minutes)))
    gaze_changes = max(1, int(round((18 + 40 * eye_load + noise(rng, 5)) * minutes)))

    emotion_changes = max(1, int(round((2 + 10 * facial_load + noise(rng, 1.4)) * minutes)))
    emotion_transitions = max(1, int(round((1.5 + 7 * facial_load + noise(rng, 1.0)) * minutes)))
    negative = bounded(0.03 + 0.25 * facial_load + noise(rng, 0.025), 0.01, 0.45)
    non_neutral = bounded(0.12 + 0.45 * facial_load + noise(rng, 0.04), negative, 0.75)
    neutral = bounded(1.0 - non_neutral, 0.2, 0.9)

    keypresses = max(1, int(round((1.5 + 3.5 * (1 - keyboard_load) + noise(rng, 0.5)) * duration)))
    backspace_rate = bounded(0.015 + 0.18 * keyboard_load + noise(rng, 0.018), 0.0, 0.35)
    pause_count = max(1, int(round((0.4 + 4.0 * keyboard_load + noise(rng, 0.5)) * minutes)))
    mean_pause = bounded(0.45 + 1.9 * keyboard_load + noise(rng, 0.18), 0.2, 3.0)
    max_pause = bounded(mean_pause + 0.8 + 2.2 * keyboard_load + abs(noise(rng, 0.35)), mean_pause, 8.0)

    mouse_moves = max(1, int(round((30 + 105 * mouse_load + noise(rng, 8)) * minutes)))
    cursor_distance = bounded(150 + 720 * mouse_load + noise(rng, 45), 40, 1100)
    scroll_count = max(0, int(round((0.5 + 7 * mouse_load + noise(rng, 1.1)) * minutes)))
    mouse_active = bounded(0.93 - 0.30 * mouse_load + noise(rng, 0.025), 0.35, 0.98)

    prompts = max(0, int(round((0.2 + 3.0 * ai_load + noise(rng, 0.5)) * minutes / 2.0)))
    prompt_avg = bounded(4 + 24 * ai_load + noise(rng, 2.5), 2, 45)
    prompt_max = bounded(prompt_avg + 5 + 18 * ai_load + abs(noise(rng, 3)), prompt_avg, 80)
    prompt_seconds = bounded(min(duration * 0.8, prompts * (2 + 5 * ai_load + noise(rng, 0.5))), 0, duration * 0.8)

    nasa_values = [bounded(1 + 9 * nasa_load + noise(rng, 0.45), 1, 10) for _ in range(6)]
    nasa_score = round(sum(nasa_values) / 6.0, 6)
    target = round(100 * (0.25 * eye_load + 0.10 * facial_load + 0.15 * keyboard_load + 0.10 * mouse_load + 0.15 * ai_load + 0.25 * nasa_load), 4)

    return {
        "participant_id": participant,
        "question_id": f"SYN-Q{index + 1:04d}",
        "task_number": task_number,
        "question_difficulty": difficulty_name,
        "calibration_split": "train" if index < TRAIN_COUNT else "holdout",
        "latent_cognitive_load": round(latent * 100, 4),
        "synthetic_reference_load": target,
        "duration_seconds": duration,
        "seconds_recorded": duration,
        "camera_available_ratio": bounded(0.98 - 0.04 * eye_load + noise(rng, 0.008), 0.85, 1.0),
        "behavior_available_ratio": behavior_available,
        "total_eye_samples": total_eye_samples,
        "valid_eye_metric_samples": int(round(total_eye_samples * eye_valid_ratio)),
        "face_detected_ratio": face_ratio,
        "total_facial_samples": int(round(duration * 5)),
        "mean_tracking_confidence": bounded(0.96 - 0.10 * latent + noise(rng, 0.012), 0.76, 0.99),
        "mean_ear": mean_ear,
        "mean_perclos": mean_perclos,
        "total_blink_events": blink_count,
        "mean_blink_latency_ms": blink_latency,
        "total_saccades": saccades,
        "total_gaze_changes": gaze_changes,
        "total_emotion_changes": emotion_changes,
        "dominant_emotion_transition_count": emotion_transitions,
        "neutral_ratio": neutral,
        "angry_ratio": round(negative * 0.30, 6),
        "disgust_ratio": round(negative * 0.12, 6),
        "fearful_ratio": round(negative * 0.25, 6),
        "sad_ratio": round(negative * 0.33, 6),
        "total_keypresses": keypresses,
        "backspace_rate": backspace_rate,
        "thinking_pause_count": pause_count,
        "mean_thinking_pause_seconds": mean_pause,
        "max_thinking_pause_seconds": max_pause,
        "total_mouse_moves": mouse_moves,
        "total_cursor_distance_px": round(cursor_distance * duration, 4),
        "total_scroll_count": scroll_count,
        "mouse_active_ratio": mouse_active,
        "total_prompts": prompts,
        "average_prompt_length_words": prompt_avg,
        "max_prompt_length_words": prompt_max,
        "prompt_sent_seconds": prompt_seconds,
        "mental_demand": round(nasa_values[0], 4),
        "physical_demand": round(nasa_values[1], 4),
        "temporal_demand": round(nasa_values[2], 4),
        "performance": round(nasa_values[3], 4),
        "effort": round(nasa_values[4], 4),
        "frustration": round(nasa_values[5], 4),
        "nasa_tlx_score": nasa_score,
        "received_at": f"2026-08-12T00:{index // 60:02d}:{index % 60:02d}+00:00",
    }


def metrics(predictions: list[float], targets: list[float]) -> dict[str, float]:
    errors = [p - t for p, t in zip(predictions, targets)]
    mae = sum(abs(e) for e in errors) / len(errors)
    rmse = math.sqrt(sum(e * e for e in errors) / len(errors))
    mean_p = sum(predictions) / len(predictions)
    mean_t = sum(targets) / len(targets)
    covariance = sum((p - mean_p) * (t - mean_t) for p, t in zip(predictions, targets))
    denom = math.sqrt(sum((p - mean_p) ** 2 for p in predictions) * sum((t - mean_t) ** 2 for t in targets))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "pearson_r": round(covariance / denom, 4) if denom else 0.0}


def main() -> None:
    rng = random.Random(SEED)
    rows = [make_row(i, rng) for i in range(ROW_COUNT)]
    train = rows[:TRAIN_COUNT]
    holdout = rows[TRAIN_COUNT:]
    profile = build_normalization_profile(train, version=PROFILE_VERSION)
    # Keep generated artifacts byte-for-byte reproducible for regression tests.
    profile["created_at"] = GENERATED_AT
    unavailable = [
        name for name, stats in profile["features"].items()
        if not stats.get("available") and name != "prompt_active_ratio"
    ]
    if unavailable:
        raise RuntimeError(f"Synthetic profile is incomplete: {unavailable}")

    scored = [build_question_component_score(row, profile) for row in rows]
    ready = [row for row in scored if row["cognitive_load"] is not None]
    holdout_scored = [row for row in scored[TRAIN_COUNT:] if row["cognitive_load"] is not None]
    if len(ready) != ROW_COUNT or len(holdout_scored) != len(holdout):
        raise RuntimeError(f"Formula readiness failed: {len(ready)}/{ROW_COUNT} total, {len(holdout_scored)}/{len(holdout)} holdout")

    for raw, derived in zip(rows, scored):
        raw.update({f"predicted_{key}": value for key, value in derived.items() if key in {
            "eye_score", "facial_score", "keyboard_score", "mouse_score", "ai_interaction_score",
            "nasa_component", "data_quality_score", "cognitive_load", "formula_status",
            "formula_version", "normalization_version",
        }})

    output_dir = ROOT / "data"
    output_dir.mkdir(exist_ok=True)
    csv_path = output_dir / "synthetic_cognitive_load_500.csv"
    profile_path = output_dir / "normalization_profile_v1.json"
    validation_path = output_dir / "synthetic_model_validation.json"

    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")

    holdout_predictions = [float(row["cognitive_load"]) for row in holdout_scored]
    holdout_targets = [float(row["synthetic_reference_load"]) for row in holdout]
    validation = {
        "dataset": csv_path.name,
        "rows": ROW_COUNT,
        "train_rows": TRAIN_COUNT,
        "holdout_rows": len(holdout),
        "seed": SEED,
        "formula_version": FORMULA_VERSION,
        "normalization_version": PROFILE_VERSION,
        "formula_ready_rows": len(ready),
        "holdout_metrics_against_synthetic_reference": metrics(holdout_predictions, holdout_targets),
        "limitations": [
            "All observations are synthetic and generated from assumptions, not human labels.",
            "Metrics measure internal recovery of the generator's reference signal, not clinical or psychological validity.",
            "Replace the profile and validate against real labelled sessions before production decisions.",
        ],
        "generated_at": GENERATED_AT,
    }
    validation_path.write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "profile": str(profile_path), "validation": validation_path.name, **validation}, indent=2))


if __name__ == "__main__":
    main()
