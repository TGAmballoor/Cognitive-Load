from __future__ import annotations

import csv
import json
import logging
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

FORMULA_VERSION = "V1.0"
DEFAULT_NORMALIZATION_VERSION = "V1.0"

# Static V1.0 Top-Level Component Weights
TOP_LEVEL_WEIGHTS = {
    "eye": 0.25,
    "facial": 0.10,
    "keyboard": 0.15,
    "mouse": 0.10,
    "ai_interaction": 0.15,
    "nasa": 0.25,
}

# Internal subfeature weights
EYE_INTERNAL_WEIGHTS = {
    "ear_load": 0.25,
    "perclos_load": 0.20,
    "blink_load": 0.15,
    "blink_latency_load": 0.15,
    "saccade_load": 0.15,
    "gaze_load": 0.10,
}

FACIAL_INTERNAL_WEIGHTS = {
    "emotion_change_rate": 0.40,
    "emotion_transition_rate": 0.30,
    "non_neutral_ratio": 0.20,
    "negative_affect_ratio": 0.10,
}

KEYBOARD_INTERNAL_WEIGHTS = {
    "backspace_rate": 0.35,
    "thinking_pause_rate": 0.30,
    "mean_thinking_pause": 0.20,
    "max_thinking_pause": 0.15,
}

MOUSE_INTERNAL_WEIGHTS = {
    "scroll_rate": 0.30,
    "cursor_distance_rate": 0.25,
    "mouse_move_rate": 0.20,
    "mouse_inactivity": 0.25,
}

AI_INTERNAL_WEIGHTS = {
    "prompt_rate": 0.30,
    "reprompt_rate": 0.25,
    "average_prompt_length": 0.20,
    "max_prompt_length": 0.15,
    "prompt_active_ratio": 0.10,
}

QUESTION_LEVEL_COMPONENT_FIELDS = (
    "participant_id",
    "question_id",
    "task_number",
    "question_difficulty",
    "duration_seconds",

    # Rates & Diagnostics
    "blink_rate_per_min",
    "saccade_rate_per_min",
    "gaze_change_rate_per_min",
    "emotion_change_rate_per_min",
    "emotion_transition_rate_per_min",
    "thinking_pause_rate_per_min",
    "mouse_move_rate_per_min",
    "cursor_distance_rate_px_per_sec",
    "scroll_rate_per_min",
    "prompt_rate_per_min",
    "reprompt_rate_per_min",
    "prompt_active_ratio",
    "non_neutral_ratio",
    "negative_affect_ratio",

    # Component Scores (0.0 to 1.0)
    "eye_score",
    "facial_score",
    "keyboard_score",
    "mouse_score",
    "ai_interaction_score",
    "nasa_tlx_score",
    "nasa_component",

    # Component Contributions (sum to cognitive_load)
    "eye_contribution",
    "facial_contribution",
    "keyboard_contribution",
    "mouse_contribution",
    "ai_contribution",
    "nasa_contribution",

    # Data Quality & Final Cognitive Load
    "data_quality_score",
    "cognitive_load",

    # Versioning & Status
    "formula_version",
    "normalization_version",
    "formula_status",
    "received_at",
)

SESSION_COGNITIVE_LOAD_FIELDS = (
    "participant_id",
    "session_id",
    "questions_completed",
    "total_session_duration_seconds",

    "mean_eye_score",
    "mean_facial_score",
    "mean_keyboard_score",
    "mean_mouse_score",
    "mean_ai_interaction_score",
    "mean_nasa_component",

    "mean_cognitive_load",
    "duration_weighted_cognitive_load",

    "min_cognitive_load",
    "max_cognitive_load",
    "cognitive_load_std",

    "highest_load_question",
    "lowest_load_question",

    "mean_data_quality_score",

    "formula_version",
    "normalization_version",
    "received_at",
)


def safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def clip(val: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    return max(min_val, min(max_val, val))


def normalize_feature_r(val: float | None, p05: Any, p95: Any) -> float | None:
    """Range normalization R(x) = clip((x - P05) / (P95 - P05), 0, 1). Return None if P95 <= P05 or inputs missing/invalid."""
    if val is None:
        return None
    p05_f = safe_float(p05)
    p95_f = safe_float(p95)
    if p05_f is None or p95_f is None:
        return None
    if math.isclose(p95_f, p05_f, abs_tol=1e-12) or p95_f <= p05_f:
        return None
    return clip((val - p05_f) / (p95_f - p05_f), 0.0, 1.0)


def normalize_feature_d(val: float | None, median_ref: Any, p95_abs_dev: Any) -> float | None:
    """Deviation normalization D(x) = clip(abs(x - MEDIAN_REF) / P95_ABS_DEV, 0, 1). Return None if P95_ABS_DEV <= 0 or inputs missing/invalid."""
    if val is None:
        return None
    med_f = safe_float(median_ref)
    dev_f = safe_float(p95_abs_dev)
    if med_f is None or dev_f is None:
        return None
    if math.isclose(dev_f, 0.0, abs_tol=1e-12) or dev_f <= 0:
        return None
    return clip(abs(val - med_f) / dev_f, 0.0, 1.0)


def validate_normalization_profile(profile: dict[str, Any] | None) -> dict[str, Any]:
    """
    Validate normalization profile structure and statistics.
    Returns structured info indicating validity and available/invalid feature details.
    """
    if not profile or not isinstance(profile, dict):
        return {"valid": False, "reason": "profile_missing_or_invalid_type"}
    version = profile.get("version")
    features = profile.get("features")
    if not version or not isinstance(features, dict):
        return {"valid": False, "reason": "version_or_features_missing"}

    valid_features: list[str] = []
    invalid_features: list[str] = []

    for feat, feat_stats in features.items():
        if isinstance(feat_stats, dict) and feat_stats.get("available", True) is not False:
            p05 = safe_float(feat_stats.get("p05"))
            p95 = safe_float(feat_stats.get("p95"))
            med = safe_float(feat_stats.get("median"))
            dev = safe_float(feat_stats.get("p95_absolute_deviation"))
            if (p05 is not None and p95 is not None and p95 > p05) or (med is not None and dev is not None and dev > 0):
                valid_features.append(feat)
                continue
        invalid_features.append(feat)

    return {
        "valid": len(valid_features) > 0,
        "version": version,
        "valid_features": valid_features,
        "invalid_features": invalid_features,
    }


def _get_feature_stats(profile_features: dict[str, Any], feat_name: str) -> dict[str, Any] | None:
    if not isinstance(profile_features, dict):
        return None
    stat = profile_features.get(feat_name)
    if isinstance(stat, dict) and stat.get("available", True) is not False:
        return stat
    return None


def _percentile(data: list[float], p: float) -> float:
    """Calculate p-th percentile (0.0 <= p <= 1.0) of a non-empty numeric list using linear interpolation."""
    if not data:
        return 0.0
    sorted_data = sorted(data)
    if len(sorted_data) == 1:
        return sorted_data[0]
    idx = (len(sorted_data) - 1) * p
    lower = int(idx)
    upper = math.ceil(idx)
    fraction = idx - lower
    return sorted_data[lower] + fraction * (sorted_data[upper] - sorted_data[lower])


def calculate_question_feature_rates(row: dict[str, Any]) -> dict[str, Any]:
    """Calculate duration-normalized feature rates and affect ratios for a Question-Level record."""
    duration_seconds = max(0.0, safe_float(row.get("duration_seconds") or row.get("seconds_recorded"), 0.0) or 0.0)
    duration_minutes = max(duration_seconds, 1e-6) / 60.0

    # Event counts
    total_blink_events = max(0.0, safe_float(row.get("total_blink_events"), 0.0) or 0.0)
    total_saccades = max(0.0, safe_float(row.get("total_saccades"), 0.0) or 0.0)
    total_gaze_changes = max(0.0, safe_float(row.get("total_gaze_changes"), 0.0) or 0.0)

    total_emotion_changes = max(0.0, safe_float(row.get("total_emotion_changes"), 0.0) or 0.0)
    dominant_emotion_transition_count = max(0.0, safe_float(row.get("dominant_emotion_transition_count"), 0.0) or 0.0)

    thinking_pause_count = max(0.0, safe_float(row.get("thinking_pause_count"), 0.0) or 0.0)

    total_mouse_moves = max(0.0, safe_float(row.get("total_mouse_moves"), 0.0) or 0.0)
    total_cursor_distance_px = max(0.0, safe_float(row.get("total_cursor_distance_px"), 0.0) or 0.0)
    total_scroll_count = max(0.0, safe_float(row.get("total_scroll_count"), 0.0) or 0.0)

    total_prompts = max(0.0, safe_float(row.get("total_prompts"), 0.0) or 0.0)
    prompt_sent_seconds = max(0.0, safe_float(row.get("prompt_sent_seconds") or row.get("prompt_active_seconds"), 0.0) or 0.0)

    # Ratios
    neutral_ratio = safe_float(row.get("neutral_ratio"), 1.0) or 0.0
    angry_ratio = safe_float(row.get("angry_ratio"), 0.0) or 0.0
    disgust_ratio = safe_float(row.get("disgust_ratio"), 0.0) or 0.0
    fearful_ratio = safe_float(row.get("fearful_ratio"), 0.0) or 0.0
    sad_ratio = safe_float(row.get("sad_ratio"), 0.0) or 0.0

    # Rates
    blink_rate_per_min = total_blink_events / duration_minutes
    saccade_rate_per_min = total_saccades / duration_minutes
    gaze_change_rate_per_min = total_gaze_changes / duration_minutes

    emotion_change_rate_per_min = total_emotion_changes / duration_minutes
    emotion_transition_rate_per_min = dominant_emotion_transition_count / duration_minutes

    thinking_pause_rate_per_min = thinking_pause_count / duration_minutes

    mouse_move_rate_per_min = total_mouse_moves / duration_minutes
    cursor_distance_rate_px_per_sec = total_cursor_distance_px / max(duration_seconds, 1e-6)
    scroll_rate_per_min = total_scroll_count / duration_minutes

    prompt_rate_per_min = total_prompts / duration_minutes
    reprompt_rate_per_min = max(total_prompts - 1.0, 0.0) / duration_minutes
    prompt_sent_ratio = clip(prompt_sent_seconds / max(duration_seconds, 1e-6), 0.0, 1.0)

    non_neutral_ratio = clip(1.0 - neutral_ratio, 0.0, 1.0)
    negative_affect_ratio = clip(angry_ratio + disgust_ratio + fearful_ratio + sad_ratio, 0.0, 1.0)

    return {
        "duration_seconds": duration_seconds,
        "duration_minutes": duration_minutes,
        "blink_rate_per_min": blink_rate_per_min,
        "saccade_rate_per_min": saccade_rate_per_min,
        "gaze_change_rate_per_min": gaze_change_rate_per_min,
        "emotion_change_rate_per_min": emotion_change_rate_per_min,
        "emotion_transition_rate_per_min": emotion_transition_rate_per_min,
        "thinking_pause_rate_per_min": thinking_pause_rate_per_min,
        "mouse_move_rate_per_min": mouse_move_rate_per_min,
        "cursor_distance_rate_px_per_sec": cursor_distance_rate_px_per_sec,
        "scroll_rate_per_min": scroll_rate_per_min,
        "prompt_rate_per_min": prompt_rate_per_min,
        "reprompt_rate_per_min": reprompt_rate_per_min,
        "prompt_sent_ratio": prompt_sent_ratio,
        "prompt_active_ratio": None,  # Genuine prompt active ratio is marked unavailable per Option 2
        "non_neutral_ratio": non_neutral_ratio,
        "negative_affect_ratio": negative_affect_ratio,
    }


def calculate_data_quality_score(row: dict[str, Any]) -> float:
    """
    Calculate data quality score Q (0 to 100). Independent from cognitive load score.
    Q = 0.30*camera_available_ratio + 0.20*behavior_available_ratio + 0.20*mean_tracking_confidence
        + 0.20*face_detected_ratio + 0.10*valid_eye_ratio
    """
    camera_available_ratio = clip(safe_float(row.get("camera_available_ratio"), 0.0) or 0.0)
    behavior_available_ratio = clip(safe_float(row.get("behavior_available_ratio"), 0.0) or 0.0)
    mean_tracking_confidence = clip(safe_float(row.get("mean_tracking_confidence"), 0.0) or 0.0)
    face_detected_ratio = clip(safe_float(row.get("face_detected_ratio"), 0.0) or 0.0)

    total_eye_samples = safe_float(row.get("total_eye_samples"), 0.0) or 0.0
    valid_eye_metric_samples = safe_float(row.get("valid_eye_metric_samples"), 0.0) or 0.0

    if total_eye_samples > 0:
        valid_eye_ratio = clip(valid_eye_metric_samples / total_eye_samples, 0.0, 1.0)
    else:
        valid_eye_ratio = 0.0

    q = (
        0.30 * camera_available_ratio
        + 0.20 * behavior_available_ratio
        + 0.20 * mean_tracking_confidence
        + 0.20 * face_detected_ratio
        + 0.10 * valid_eye_ratio
    )
    return round(100.0 * clip(q, 0.0, 1.0), 2)


def calculate_nasa_component(nasa_tlx_score: float | None) -> tuple[float | None, float]:
    """
    Convert 1-10 adapted raw NASA-TLX score to 0-1 NASA component score N.
    N = clip((nasa_tlx_score - 1) / 9, 0, 1).
    Returns (nasa_component, coverage_ratio).
    """
    if nasa_tlx_score is None:
        return None, 0.0
    score = safe_float(nasa_tlx_score)
    if score is None:
        return None, 0.0
    n = clip((score - 1.0) / 9.0, 0.0, 1.0)
    return n, 1.0


def calculate_eye_score(rates: dict[str, Any], raw_row: dict[str, Any], profile_features: dict[str, Any]) -> tuple[float | None, float]:
    """Calculate Eye component score E (0.0 to 1.0) and coverage ratio."""
    total_eye_samples = safe_float(raw_row.get("total_eye_samples"))
    valid_eye_metric_samples = safe_float(raw_row.get("valid_eye_metric_samples"))
    if total_eye_samples is None or total_eye_samples <= 0 or valid_eye_metric_samples is None or valid_eye_metric_samples <= 0:
        return None, 0.0

    subfeatures: list[tuple[str, float, float | None]] = []

    # 1. EAR load = 1 - R(mean_ear)
    mean_ear = safe_float(raw_row.get("mean_ear"))
    ear_prof = _get_feature_stats(profile_features, "mean_ear")
    r_ear = normalize_feature_r(mean_ear, ear_prof.get("p05") if ear_prof else None, ear_prof.get("p95") if ear_prof else None)
    ear_load = (1.0 - r_ear) if r_ear is not None else None
    subfeatures.append(("ear_load", EYE_INTERNAL_WEIGHTS["ear_load"], ear_load))

    # 2. PERCLOS load = R(mean_perclos)
    mean_perclos = safe_float(raw_row.get("mean_perclos"))
    perclos_prof = _get_feature_stats(profile_features, "mean_perclos")
    perclos_load = normalize_feature_r(mean_perclos, perclos_prof.get("p05") if perclos_prof else None, perclos_prof.get("p95") if perclos_prof else None)
    subfeatures.append(("perclos_load", EYE_INTERNAL_WEIGHTS["perclos_load"], perclos_load))

    # 3. Blink load = D(blink_rate_per_min)
    blink_rate = rates.get("blink_rate_per_min")
    blink_prof = _get_feature_stats(profile_features, "blink_rate_per_min")
    blink_load = normalize_feature_d(blink_rate, blink_prof.get("median") if blink_prof else None, blink_prof.get("p95_absolute_deviation") if blink_prof else None)
    subfeatures.append(("blink_load", EYE_INTERNAL_WEIGHTS["blink_load"], blink_load))

    # 4. Blink latency load = R(mean_blink_latency_ms)
    # Special rule: If total_blink_events == 0, mean_blink_latency_ms is unavailable
    total_blink_events = safe_float(raw_row.get("total_blink_events"), 0.0) or 0.0
    if total_blink_events == 0:
        blink_latency_load = None
    else:
        mean_blink_latency = safe_float(raw_row.get("mean_blink_latency_ms"))
        latency_prof = _get_feature_stats(profile_features, "mean_blink_latency_ms")
        blink_latency_load = normalize_feature_r(mean_blink_latency, latency_prof.get("p05") if latency_prof else None, latency_prof.get("p95") if latency_prof else None)
    subfeatures.append(("blink_latency_load", EYE_INTERNAL_WEIGHTS["blink_latency_load"], blink_latency_load))

    # 5. Saccade load = D(saccade_rate_per_min)
    saccade_rate = rates.get("saccade_rate_per_min")
    saccade_prof = _get_feature_stats(profile_features, "saccade_rate_per_min")
    saccade_load = normalize_feature_d(saccade_rate, saccade_prof.get("median") if saccade_prof else None, saccade_prof.get("p95_absolute_deviation") if saccade_prof else None)
    subfeatures.append(("saccade_load", EYE_INTERNAL_WEIGHTS["saccade_load"], saccade_load))

    # 6. Gaze load = D(gaze_change_rate_per_min)
    gaze_rate = rates.get("gaze_change_rate_per_min")
    gaze_prof = _get_feature_stats(profile_features, "gaze_change_rate_per_min")
    gaze_load = normalize_feature_d(gaze_rate, gaze_prof.get("median") if gaze_prof else None, gaze_prof.get("p95_absolute_deviation") if gaze_prof else None)
    subfeatures.append(("gaze_load", EYE_INTERNAL_WEIGHTS["gaze_load"], gaze_load))

    valid_weight = sum(w for _, w, val in subfeatures if val is not None)
    total_weight = sum(w for _, w, _ in subfeatures)
    coverage = valid_weight / total_weight if total_weight > 0 else 0.0

    if coverage < 0.70:
        return None, coverage

    weighted_val = sum(w * val for _, w, val in subfeatures if val is not None)
    return clip(weighted_val / valid_weight, 0.0, 1.0), coverage


def calculate_facial_score(rates: dict[str, Any], raw_row: dict[str, Any], profile_features: dict[str, Any]) -> tuple[float | None, float]:
    """Calculate Facial component score F (0.0 to 1.0) and coverage ratio."""
    total_facial_samples = safe_float(raw_row.get("total_facial_samples"))
    face_detected_ratio = safe_float(raw_row.get("face_detected_ratio"))
    if total_facial_samples is None or total_facial_samples <= 0 or face_detected_ratio is None or face_detected_ratio <= 0:
        return None, 0.0

    subfeatures: list[tuple[str, float, float | None]] = []

    # 1. R(emotion_change_rate_per_min)
    v1 = rates.get("emotion_change_rate_per_min")
    p1 = _get_feature_stats(profile_features, "emotion_change_rate_per_min")
    l1 = normalize_feature_r(v1, p1.get("p05") if p1 else None, p1.get("p95") if p1 else None)
    subfeatures.append(("emotion_change_rate", FACIAL_INTERNAL_WEIGHTS["emotion_change_rate"], l1))

    # 2. R(emotion_transition_rate_per_min)
    v2 = rates.get("emotion_transition_rate_per_min")
    p2 = _get_feature_stats(profile_features, "emotion_transition_rate_per_min")
    l2 = normalize_feature_r(v2, p2.get("p05") if p2 else None, p2.get("p95") if p2 else None)
    subfeatures.append(("emotion_transition_rate", FACIAL_INTERNAL_WEIGHTS["emotion_transition_rate"], l2))

    # 3. R(non_neutral_ratio)
    v3 = rates.get("non_neutral_ratio")
    p3 = _get_feature_stats(profile_features, "non_neutral_ratio")
    l3 = normalize_feature_r(v3, p3.get("p05") if p3 else None, p3.get("p95") if p3 else None)
    subfeatures.append(("non_neutral_ratio", FACIAL_INTERNAL_WEIGHTS["non_neutral_ratio"], l3))

    # 4. R(negative_affect_ratio)
    v4 = rates.get("negative_affect_ratio")
    p4 = _get_feature_stats(profile_features, "negative_affect_ratio")
    l4 = normalize_feature_r(v4, p4.get("p05") if p4 else None, p4.get("p95") if p4 else None)
    subfeatures.append(("negative_affect_ratio", FACIAL_INTERNAL_WEIGHTS["negative_affect_ratio"], l4))

    valid_weight = sum(w for _, w, val in subfeatures if val is not None)
    total_weight = sum(w for _, w, _ in subfeatures)
    coverage = valid_weight / total_weight if total_weight > 0 else 0.0

    if coverage < 0.70:
        return None, coverage

    weighted_val = sum(w * val for _, w, val in subfeatures if val is not None)
    return clip(weighted_val / valid_weight, 0.0, 1.0), coverage


def calculate_keyboard_score(rates: dict[str, Any], raw_row: dict[str, Any], profile_features: dict[str, Any]) -> tuple[float | None, float]:
    """Calculate Keyboard component score K (0.0 to 1.0) and coverage ratio."""
    behavior_avail = safe_float(raw_row.get("behavior_available_ratio"))
    has_kbd_data = any(raw_row.get(k) is not None for k in ("total_keypresses", "backspace_rate", "thinking_pause_count", "mean_thinking_pause_seconds", "max_thinking_pause_seconds"))

    # Explicit availability takes precedence over zero-filled aggregate fields.
    # A production Question-Level row can legitimately contain numeric zeros even
    # when behavior tracking was unavailable, so behavior_available_ratio == 0
    # must force the component to unavailable.  Only legacy rows that do not have
    # behavior_available_ratio may fall back to checking whether feature fields exist.
    if behavior_avail is not None:
        if behavior_avail <= 0:
            return None, 0.0
    elif not has_kbd_data:
        return None, 0.0

    subfeatures: list[tuple[str, float, float | None]] = []

    # 1. R(backspace_rate)
    v1 = safe_float(raw_row.get("backspace_rate"))
    p1 = _get_feature_stats(profile_features, "backspace_rate")
    l1 = normalize_feature_r(v1, p1.get("p05") if p1 else None, p1.get("p95") if p1 else None)
    subfeatures.append(("backspace_rate", KEYBOARD_INTERNAL_WEIGHTS["backspace_rate"], l1))

    # 2. R(thinking_pause_rate_per_min)
    v2 = rates.get("thinking_pause_rate_per_min")
    p2 = _get_feature_stats(profile_features, "thinking_pause_rate_per_min")
    l2 = normalize_feature_r(v2, p2.get("p05") if p2 else None, p2.get("p95") if p2 else None)
    subfeatures.append(("thinking_pause_rate", KEYBOARD_INTERNAL_WEIGHTS["thinking_pause_rate"], l2))

    # 3. R(mean_thinking_pause_seconds)
    v3 = safe_float(raw_row.get("mean_thinking_pause_seconds"))
    p3 = _get_feature_stats(profile_features, "mean_thinking_pause_seconds")
    l3 = normalize_feature_r(v3, p3.get("p05") if p3 else None, p3.get("p95") if p3 else None)
    subfeatures.append(("mean_thinking_pause", KEYBOARD_INTERNAL_WEIGHTS["mean_thinking_pause"], l3))

    # 4. R(max_thinking_pause_seconds)
    v4 = safe_float(raw_row.get("max_thinking_pause_seconds"))
    p4 = _get_feature_stats(profile_features, "max_thinking_pause_seconds")
    l4 = normalize_feature_r(v4, p4.get("p05") if p4 else None, p4.get("p95") if p4 else None)
    subfeatures.append(("max_thinking_pause", KEYBOARD_INTERNAL_WEIGHTS["max_thinking_pause"], l4))

    valid_weight = sum(w for _, w, val in subfeatures if val is not None)
    total_weight = sum(w for _, w, _ in subfeatures)
    coverage = valid_weight / total_weight if total_weight > 0 else 0.0

    if coverage < 0.70:
        return None, coverage

    weighted_val = sum(w * val for _, w, val in subfeatures if val is not None)
    return clip(weighted_val / valid_weight, 0.0, 1.0), coverage


def calculate_mouse_score(rates: dict[str, Any], raw_row: dict[str, Any], profile_features: dict[str, Any]) -> tuple[float | None, float]:
    """Calculate Mouse component score M (0.0 to 1.0) and coverage ratio."""
    behavior_avail = safe_float(raw_row.get("behavior_available_ratio"))
    raw_mouse_active = safe_float(raw_row.get("mouse_active_ratio"))
    has_mouse_data = any(raw_row.get(k) is not None for k in ("total_mouse_moves", "total_cursor_distance_px", "total_scroll_count", "mouse_active_ratio"))

    # Explicit behavior availability has priority.  In particular, do not allow
    # an unavailable mouse stream represented by mouse_active_ratio == 0 to become
    # mouse_inactivity == 1.  Legacy rows without behavior_available_ratio may
    # still fall back to presence of actual mouse fields.
    if behavior_avail is not None:
        if behavior_avail <= 0:
            return None, 0.0
    elif not has_mouse_data:
        return None, 0.0

    if raw_mouse_active is None:
        return None, 0.0

    subfeatures: list[tuple[str, float, float | None]] = []

    # 1. R(scroll_rate_per_min)
    v1 = rates.get("scroll_rate_per_min")
    p1 = _get_feature_stats(profile_features, "scroll_rate_per_min")
    l1 = normalize_feature_r(v1, p1.get("p05") if p1 else None, p1.get("p95") if p1 else None)
    subfeatures.append(("scroll_rate", MOUSE_INTERNAL_WEIGHTS["scroll_rate"], l1))

    # 2. R(cursor_distance_rate_px_per_sec)
    v2 = rates.get("cursor_distance_rate_px_per_sec")
    p2 = _get_feature_stats(profile_features, "cursor_distance_rate_px_per_sec")
    l2 = normalize_feature_r(v2, p2.get("p05") if p2 else None, p2.get("p95") if p2 else None)
    subfeatures.append(("cursor_distance_rate", MOUSE_INTERNAL_WEIGHTS["cursor_distance_rate"], l2))

    # 3. R(mouse_move_rate_per_min)
    v3 = rates.get("mouse_move_rate_per_min")
    p3 = _get_feature_stats(profile_features, "mouse_move_rate_per_min")
    l3 = normalize_feature_r(v3, p3.get("p05") if p3 else None, p3.get("p95") if p3 else None)
    subfeatures.append(("mouse_move_rate", MOUSE_INTERNAL_WEIGHTS["mouse_move_rate"], l3))

    # 4. MOUSE_INACTIVITY = clip(1 - mouse_active_ratio, 0, 1) only calculated when raw_mouse_active is valid
    l4 = clip(1.0 - raw_mouse_active, 0.0, 1.0)
    subfeatures.append(("mouse_inactivity", MOUSE_INTERNAL_WEIGHTS["mouse_inactivity"], l4))

    valid_weight = sum(w for _, w, val in subfeatures if val is not None)
    total_weight = sum(w for _, w, _ in subfeatures)
    coverage = valid_weight / total_weight if total_weight > 0 else 0.0

    if coverage < 0.70:
        return None, coverage

    weighted_val = sum(w * val for _, w, val in subfeatures if val is not None)
    return clip(weighted_val / valid_weight, 0.0, 1.0), coverage


def calculate_ai_interaction_score(rates: dict[str, Any], raw_row: dict[str, Any], profile_features: dict[str, Any]) -> tuple[float | None, float]:
    """Calculate AI Interaction component score A (0.0 to 1.0) and coverage ratio."""
    behavior_avail = safe_float(raw_row.get("behavior_available_ratio"))
    has_ai_data = any(raw_row.get(k) is not None for k in ("total_prompts", "average_prompt_length_words", "max_prompt_length_words"))

    # Explicit availability takes precedence over zero-filled prompt fields.
    # total_prompts == 0 is a valid measurement only when behavior tracking was
    # actually available.  Legacy rows without behavior_available_ratio may use
    # field presence as a fallback.
    if behavior_avail is not None:
        if behavior_avail <= 0:
            return None, 0.0
    elif not has_ai_data:
        return None, 0.0

    subfeatures: list[tuple[str, float, float | None]] = []

    # 1. R(prompt_rate_per_min)
    v1 = rates.get("prompt_rate_per_min")
    p1 = _get_feature_stats(profile_features, "prompt_rate_per_min")
    l1 = normalize_feature_r(v1, p1.get("p05") if p1 else None, p1.get("p95") if p1 else None)
    subfeatures.append(("prompt_rate", AI_INTERNAL_WEIGHTS["prompt_rate"], l1))

    # 2. R(reprompt_rate_per_min)
    v2 = rates.get("reprompt_rate_per_min")
    p2 = _get_feature_stats(profile_features, "reprompt_rate_per_min")
    l2 = normalize_feature_r(v2, p2.get("p05") if p2 else None, p2.get("p95") if p2 else None)
    subfeatures.append(("reprompt_rate", AI_INTERNAL_WEIGHTS["reprompt_rate"], l2))

    # 3. R(average_prompt_length_words)
    v3 = safe_float(raw_row.get("average_prompt_length_words"))
    p3 = _get_feature_stats(profile_features, "average_prompt_length_words")
    l3 = normalize_feature_r(v3, p3.get("p05") if p3 else None, p3.get("p95") if p3 else None)
    subfeatures.append(("average_prompt_length", AI_INTERNAL_WEIGHTS["average_prompt_length"], l3))

    # 4. R(max_prompt_length_words)
    v4 = safe_float(raw_row.get("max_prompt_length_words"))
    p4 = _get_feature_stats(profile_features, "max_prompt_length_words")
    l4 = normalize_feature_r(v4, p4.get("p05") if p4 else None, p4.get("p95") if p4 else None)
    subfeatures.append(("max_prompt_length", AI_INTERNAL_WEIGHTS["max_prompt_length"], l4))

    # 5. R(prompt_active_ratio) - Marked None per Option 2 (prompt_active_seconds vs prompt_sent_seconds)
    l5 = None
    subfeatures.append(("prompt_active_ratio", AI_INTERNAL_WEIGHTS["prompt_active_ratio"], l5))

    valid_weight = sum(w for _, w, val in subfeatures if val is not None)
    total_weight = sum(w for _, w, _ in subfeatures)
    coverage = valid_weight / total_weight if total_weight > 0 else 0.0

    if coverage < 0.70:
        return None, coverage

    weighted_val = sum(w * val for _, w, val in subfeatures if val is not None)
    return clip(weighted_val / valid_weight, 0.0, 1.0), coverage


def build_normalization_profile(raw_question_rows: list[dict[str, Any]], version: str = "V1.0") -> dict[str, Any]:
    """
    Build a frozen normalization profile from a reference dataset of question-level feature rows.
    Calculates P05, P95, median, and 95th percentile of absolute deviation for relevant features.
    Does NOT produce invented default fallback statistics when features are empty or non-informative.
    """
    if not raw_question_rows:
        raise ValueError("Cannot build normalization profile from empty question rows list")

    extracted_data: dict[str, list[float]] = {
        "mean_ear": [],
        "mean_perclos": [],
        "blink_rate_per_min": [],
        "mean_blink_latency_ms": [],
        "saccade_rate_per_min": [],
        "gaze_change_rate_per_min": [],
        "emotion_change_rate_per_min": [],
        "emotion_transition_rate_per_min": [],
        "non_neutral_ratio": [],
        "negative_affect_ratio": [],
        "backspace_rate": [],
        "thinking_pause_rate_per_min": [],
        "mean_thinking_pause_seconds": [],
        "max_thinking_pause_seconds": [],
        "scroll_rate_per_min": [],
        "cursor_distance_rate_px_per_sec": [],
        "mouse_move_rate_per_min": [],
        "prompt_rate_per_min": [],
        "reprompt_rate_per_min": [],
        "average_prompt_length_words": [],
        "max_prompt_length_words": [],
        "prompt_active_ratio": [],
    }

    for row in raw_question_rows:
        rates = calculate_question_feature_rates(row)

        total_eye_samples = safe_float(row.get("total_eye_samples"))
        valid_eye_samples = safe_float(row.get("valid_eye_metric_samples"))
        eye_valid = (total_eye_samples is not None and total_eye_samples > 0) and (valid_eye_samples is not None and valid_eye_samples > 0)

        total_facial_samples = safe_float(row.get("total_facial_samples"))
        face_detected_ratio = safe_float(row.get("face_detected_ratio"))
        facial_valid = (total_facial_samples is not None and total_facial_samples > 0) and (face_detected_ratio is not None and face_detected_ratio > 0)

        behavior_avail = safe_float(row.get("behavior_available_ratio"))
        has_kbd = any(row.get(k) is not None for k in ("total_keypresses", "backspace_rate", "thinking_pause_count", "mean_thinking_pause_seconds", "max_thinking_pause_seconds"))

        raw_mouse_active = safe_float(row.get("mouse_active_ratio"))
        has_mouse = any(row.get(k) is not None for k in ("total_mouse_moves", "total_cursor_distance_px", "total_scroll_count", "mouse_active_ratio"))

        has_ai = any(row.get(k) is not None for k in ("total_prompts", "average_prompt_length_words", "max_prompt_length_words"))

        # Explicit availability wins over zero-filled aggregate columns.  This is
        # essential because build_question_tracking_summary() emits numeric zeros
        # even when no behavior seconds were available.  Only legacy rows that do
        # not contain behavior_available_ratio use field-presence fallback logic.
        if behavior_avail is not None:
            behavior_valid = behavior_avail > 0
            kbd_valid = behavior_valid
            mouse_valid = behavior_valid and raw_mouse_active is not None
            ai_valid = behavior_valid
        else:
            kbd_valid = has_kbd
            mouse_valid = has_mouse and raw_mouse_active is not None
            ai_valid = has_ai

        # Eye features (only include when Eye tracking was valid)
        if eye_valid:
            for key in ("mean_ear", "mean_perclos"):
                val = safe_float(row.get(key))
                if val is not None:
                    extracted_data[key].append(val)
            for key in ("blink_rate_per_min", "saccade_rate_per_min", "gaze_change_rate_per_min"):
                val = safe_float(rates.get(key))
                if val is not None:
                    extracted_data[key].append(val)
            # mean_blink_latency_ms only when blinks occurred
            total_blinks = safe_float(row.get("total_blink_events"), 0.0) or 0.0
            if total_blinks > 0:
                val = safe_float(row.get("mean_blink_latency_ms"))
                if val is not None:
                    extracted_data["mean_blink_latency_ms"].append(val)

        # Facial features (only include when Facial tracking was valid)
        if facial_valid:
            for key in ("emotion_change_rate_per_min", "emotion_transition_rate_per_min", "non_neutral_ratio", "negative_affect_ratio"):
                val = safe_float(rates.get(key))
                if val is not None:
                    extracted_data[key].append(val)

        # Keyboard features (only include when Keyboard tracking was valid)
        if kbd_valid:
            for key in ("backspace_rate", "mean_thinking_pause_seconds", "max_thinking_pause_seconds"):
                val = safe_float(row.get(key))
                if val is not None:
                    extracted_data[key].append(val)
            val = safe_float(rates.get("thinking_pause_rate_per_min"))
            if val is not None:
                extracted_data["thinking_pause_rate_per_min"].append(val)

        # Mouse features (only include when Mouse tracking was valid)
        if mouse_valid:
            for key in ("scroll_rate_per_min", "cursor_distance_rate_px_per_sec", "mouse_move_rate_per_min"):
                val = safe_float(rates.get(key))
                if val is not None:
                    extracted_data[key].append(val)

        # AI features (only include when Prompt tracking was valid)
        if ai_valid:
            for key in ("average_prompt_length_words", "max_prompt_length_words"):
                val = safe_float(row.get(key))
                if val is not None:
                    extracted_data[key].append(val)
            for key in ("prompt_rate_per_min", "reprompt_rate_per_min"):
                val = safe_float(rates.get(key))
                if val is not None:
                    extracted_data[key].append(val)

    features_profile: dict[str, dict[str, Any]] = {}
    for feat, values in extracted_data.items():
        if not values or len(values) < 2:
            features_profile[feat] = {"available": False, "reason": "insufficient_reference_data"}
            continue
        p05 = _percentile(values, 0.05)
        p95 = _percentile(values, 0.95)
        med = _percentile(values, 0.50)
        abs_devs = [abs(x - med) for x in values]
        p95_abs_dev = _percentile(abs_devs, 0.95)

        if math.isclose(p95, p05, abs_tol=1e-12) or p95 <= p05:
            features_profile[feat] = {"available": False, "reason": "no_variation_in_reference_data"}
            continue

        features_profile[feat] = {
            "available": True,
            "p05": round(p05, 6),
            "p95": round(p95, 6),
            "median": round(med, 6),
            "p95_absolute_deviation": round(p95_abs_dev, 6),
        }

    return {
        "version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sample_count": len(raw_question_rows),
        "features": features_profile,
    }


def load_normalization_profile(profile_path_or_dict: str | Path | dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Load a normalization profile from path or dict. Returns None if missing/invalid."""
    if isinstance(profile_path_or_dict, dict):
        return profile_path_or_dict

    path = Path(profile_path_or_dict) if profile_path_or_dict else Path(__file__).resolve().parent.parent / "data" / "normalization_profile_v1.json"
    if not path.exists():
        return None

    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
        if isinstance(data, dict) and "features" in data:
            return data
    except Exception as exc:
        logger.warning(f"Failed to load normalization profile from {path}: {exc}")

    return None


def build_question_component_score(
    question_row: dict[str, Any],
    profile: dict[str, Any] | None = None,
    data_quality_threshold: float = 50.0,
) -> dict[str, Any]:
    """
    Build a Question-Level derived component score record for formula V1.0.
    Conforms to QUESTION_LEVEL_COMPONENT_FIELDS schema.
    """
    participant_id = str(question_row.get("participant_id", ""))
    question_id = str(question_row.get("question_id", ""))
    task_number = safe_int(question_row.get("task_number"), 1)
    question_difficulty = str(question_row.get("question_difficulty", "Medium"))
    duration_seconds = safe_float(question_row.get("duration_seconds") or question_row.get("seconds_recorded"), 0.0) or 0.0

    rates = calculate_question_feature_rates(question_row)
    data_quality_score = calculate_data_quality_score(question_row)

    # Raw NASA score check
    nasa_tlx_score = safe_float(question_row.get("nasa_tlx_score"))
    if nasa_tlx_score is None:
        md = safe_float(question_row.get("mental_demand"))
        pd = safe_float(question_row.get("physical_demand"))
        td = safe_float(question_row.get("temporal_demand"))
        perf = safe_float(question_row.get("performance"))
        eff = safe_float(question_row.get("effort"))
        frust = safe_float(question_row.get("frustration"))
        if all(val is not None for val in (md, pd, td, perf, eff, frust)):
            nasa_tlx_score = round((md + pd + td + perf + eff + frust) / 6.0, 6)

    nasa_component, _ = calculate_nasa_component(nasa_tlx_score)

    received_at = str(question_row.get("received_at") or datetime.now(timezone.utc).isoformat())

    if profile is None or "features" not in profile:
        return {
            "participant_id": participant_id,
            "question_id": question_id,
            "task_number": task_number,
            "question_difficulty": question_difficulty,
            "duration_seconds": duration_seconds,

            "blink_rate_per_min": round(rates["blink_rate_per_min"], 4),
            "saccade_rate_per_min": round(rates["saccade_rate_per_min"], 4),
            "gaze_change_rate_per_min": round(rates["gaze_change_rate_per_min"], 4),
            "emotion_change_rate_per_min": round(rates["emotion_change_rate_per_min"], 4),
            "emotion_transition_rate_per_min": round(rates["emotion_transition_rate_per_min"], 4),
            "thinking_pause_rate_per_min": round(rates["thinking_pause_rate_per_min"], 4),
            "mouse_move_rate_per_min": round(rates["mouse_move_rate_per_min"], 4),
            "cursor_distance_rate_px_per_sec": round(rates["cursor_distance_rate_px_per_sec"], 4),
            "scroll_rate_per_min": round(rates["scroll_rate_per_min"], 4),
            "prompt_rate_per_min": round(rates["prompt_rate_per_min"], 4),
            "reprompt_rate_per_min": round(rates["reprompt_rate_per_min"], 4) if rates.get("reprompt_rate_per_min") is not None else None,
            "prompt_active_ratio": round(rates["prompt_active_ratio"], 4) if rates.get("prompt_active_ratio") is not None else None,
            "non_neutral_ratio": round(rates["non_neutral_ratio"], 4) if rates.get("non_neutral_ratio") is not None else None,
            "negative_affect_ratio": round(rates["negative_affect_ratio"], 4),

            "eye_score": None,
            "facial_score": None,
            "keyboard_score": None,
            "mouse_score": None,
            "ai_interaction_score": None,
            "nasa_tlx_score": round(nasa_tlx_score, 4) if nasa_tlx_score is not None else None,
            "nasa_component": round(nasa_component, 4) if nasa_component is not None else None,

            "eye_contribution": None,
            "facial_contribution": None,
            "keyboard_contribution": None,
            "mouse_contribution": None,
            "ai_contribution": None,
            "nasa_contribution": None,

            "data_quality_score": data_quality_score,
            "cognitive_load": None,

            "formula_version": FORMULA_VERSION,
            "normalization_version": "missing",
            "formula_status": "normalization_profile_missing",
            "received_at": received_at,
        }

    norm_version = str(profile.get("version", DEFAULT_NORMALIZATION_VERSION))
    p_feats = profile.get("features", {})

    eye_score, _ = calculate_eye_score(rates, question_row, p_feats)
    facial_score, _ = calculate_facial_score(rates, question_row, p_feats)
    keyboard_score, _ = calculate_keyboard_score(rates, question_row, p_feats)
    mouse_score, _ = calculate_mouse_score(rates, question_row, p_feats)
    ai_score, _ = calculate_ai_interaction_score(rates, question_row, p_feats)

    # Check top-level 6 component availability
    all_components = (eye_score, facial_score, keyboard_score, mouse_score, ai_score, nasa_component)

    if any(c is None for c in all_components):
        cognitive_load = None
        formula_status = "insufficient_component_data"

        eye_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["eye"] * eye_score, 4) if eye_score is not None else None
        facial_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["facial"] * facial_score, 4) if facial_score is not None else None
        keyboard_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["keyboard"] * keyboard_score, 4) if keyboard_score is not None else None
        mouse_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["mouse"] * mouse_score, 4) if mouse_score is not None else None
        ai_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["ai_interaction"] * ai_score, 4) if ai_score is not None else None
        nasa_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["nasa"] * nasa_component, 4) if nasa_component is not None else None
    else:
        # V1.0 Multimodal Cognitive Load formula
        # CL = 100 * (0.25*E + 0.10*F + 0.15*K + 0.10*M + 0.15*A + 0.25*N)
        cl_raw = 100.0 * (
            TOP_LEVEL_WEIGHTS["eye"] * eye_score
            + TOP_LEVEL_WEIGHTS["facial"] * facial_score
            + TOP_LEVEL_WEIGHTS["keyboard"] * keyboard_score
            + TOP_LEVEL_WEIGHTS["mouse"] * mouse_score
            + TOP_LEVEL_WEIGHTS["ai_interaction"] * ai_score
            + TOP_LEVEL_WEIGHTS["nasa"] * nasa_component
        )
        cognitive_load = round(clip(cl_raw, 0.0, 100.0), 2)

        eye_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["eye"] * eye_score, 4)
        facial_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["facial"] * facial_score, 4)
        keyboard_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["keyboard"] * keyboard_score, 4)
        mouse_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["mouse"] * mouse_score, 4)
        ai_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["ai_interaction"] * ai_score, 4)
        nasa_contrib = round(100.0 * TOP_LEVEL_WEIGHTS["nasa"] * nasa_component, 4)

        if data_quality_score < data_quality_threshold:
            formula_status = "low_data_quality"
        else:
            formula_status = "ok"

    return {
        "participant_id": participant_id,
        "question_id": question_id,
        "task_number": task_number,
        "question_difficulty": question_difficulty,
        "duration_seconds": duration_seconds,

        "blink_rate_per_min": round(rates["blink_rate_per_min"], 4),
        "saccade_rate_per_min": round(rates["saccade_rate_per_min"], 4),
        "gaze_change_rate_per_min": round(rates["gaze_change_rate_per_min"], 4),
        "emotion_change_rate_per_min": round(rates["emotion_change_rate_per_min"], 4),
        "emotion_transition_rate_per_min": round(rates["emotion_transition_rate_per_min"], 4),
        "thinking_pause_rate_per_min": round(rates["thinking_pause_rate_per_min"], 4),
        "mouse_move_rate_per_min": round(rates["mouse_move_rate_per_min"], 4),
        "cursor_distance_rate_px_per_sec": round(rates["cursor_distance_rate_px_per_sec"], 4),
        "scroll_rate_per_min": round(rates["scroll_rate_per_min"], 4),
        "prompt_rate_per_min": round(rates["prompt_rate_per_min"], 4),
        "reprompt_rate_per_min": round(rates["reprompt_rate_per_min"], 4) if rates["reprompt_rate_per_min"] is not None else None,
        "prompt_active_ratio": round(rates["prompt_active_ratio"], 4) if rates.get("prompt_active_ratio") is not None else None,
        "non_neutral_ratio": round(rates["non_neutral_ratio"], 4) if rates["non_neutral_ratio"] is not None else None,
        "negative_affect_ratio": round(rates["negative_affect_ratio"], 4) if rates["negative_affect_ratio"] is not None else None,

        "eye_score": round(eye_score, 4) if eye_score is not None else None,
        "facial_score": round(facial_score, 4) if facial_score is not None else None,
        "keyboard_score": round(keyboard_score, 4) if keyboard_score is not None else None,
        "mouse_score": round(mouse_score, 4) if mouse_score is not None else None,
        "ai_interaction_score": round(ai_score, 4) if ai_score is not None else None,
        "nasa_tlx_score": round(nasa_tlx_score, 4) if nasa_tlx_score is not None else None,
        "nasa_component": round(nasa_component, 4) if nasa_component is not None else None,

        "eye_contribution": eye_contrib,
        "facial_contribution": facial_contrib,
        "keyboard_contribution": keyboard_contrib,
        "mouse_contribution": mouse_contrib,
        "ai_contribution": ai_contrib,
        "nasa_contribution": nasa_contrib,

        "data_quality_score": data_quality_score,
        "cognitive_load": cognitive_load,

        "formula_version": FORMULA_VERSION,
        "normalization_version": norm_version,
        "formula_status": formula_status,
        "received_at": received_at,
    }


def build_session_cognitive_load(
    question_score_rows: list[dict[str, Any]],
    participant_id: str | None = None,
    session_id: str | None = None,
    target_formula_version: str | None = None,
    target_normalization_version: str | None = None,
) -> dict[str, Any] | None:
    """
    Aggregate finalized Question-Level component score rows into a Session Cognitive Load record.
    Filters question_score_rows by target formula_version and normalization_version to ensure version isolation.
    Conforms to SESSION_COGNITIVE_LOAD_FIELDS schema.
    """
    candidates = [
        r for r in question_score_rows
        if r.get("cognitive_load") is not None
        and str(r.get("formula_status", "")) in ("ok", "low_data_quality")
    ]

    if not candidates:
        return None

    if target_formula_version is not None:
        candidates = [r for r in candidates if str(r.get("formula_version", "")) == target_formula_version]
    if target_normalization_version is not None:
        candidates = [r for r in candidates if str(r.get("normalization_version", "")) == target_normalization_version]

    if not candidates:
        return None

    # Deduplicate by raw question identity to avoid counting multiple historical scores of the same question
    by_q_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in candidates:
        pid = str(r.get("participant_id", ""))
        qid = str(r.get("question_id", ""))
        tnum = safe_int(r.get("task_number"), 1)
        key = (pid, qid, tnum)
        current = by_q_key.get(key)
        if current is None:
            by_q_key[key] = r
            continue
        # Prefer the newest persisted record. If older callers provide no
        # timestamp/id, use a stable serialized tie-breaker instead of input
        # order so rebuilds are deterministic.
        current_key = (
            str(current.get("received_at", "")),
            safe_int(current.get("id"), 0),
            json.dumps(current, sort_keys=True, default=str),
        )
        candidate_key = (
            str(r.get("received_at", "")),
            safe_int(r.get("id"), 0),
            json.dumps(r, sort_keys=True, default=str),
        )
        if candidate_key > current_key:
            by_q_key[key] = r

    valid_rows = list(by_q_key.values())
    if not valid_rows:
        return None

    if not participant_id:
        participant_id = str(valid_rows[0].get("participant_id", "UNKNOWN"))

    if not session_id:
        session_id = participant_id

    # Sort deterministically by task_number then question_id
    valid_rows.sort(key=lambda r: (safe_int(r.get("task_number"), 0), str(r.get("question_id", ""))))

    questions_completed = len(valid_rows)
    durations = [safe_float(r.get("duration_seconds"), 0.0) or 0.0 for r in valid_rows]
    total_session_duration_seconds = sum(durations)

    eye_scores = [safe_float(r.get("eye_score")) for r in valid_rows if r.get("eye_score") is not None]
    facial_scores = [safe_float(r.get("facial_score")) for r in valid_rows if r.get("facial_score") is not None]
    keyboard_scores = [safe_float(r.get("keyboard_score")) for r in valid_rows if r.get("keyboard_score") is not None]
    mouse_scores = [safe_float(r.get("mouse_score")) for r in valid_rows if r.get("mouse_score") is not None]
    ai_scores = [safe_float(r.get("ai_interaction_score")) for r in valid_rows if r.get("ai_interaction_score") is not None]
    nasa_comps = [safe_float(r.get("nasa_component")) for r in valid_rows if r.get("nasa_component") is not None]
    quality_scores = [safe_float(r.get("data_quality_score")) for r in valid_rows if r.get("data_quality_score") is not None]

    cognitive_loads = [safe_float(r["cognitive_load"]) for r in valid_rows]

    mean_eye_score = round(sum(eye_scores) / len(eye_scores), 4) if eye_scores else None
    mean_facial_score = round(sum(facial_scores) / len(facial_scores), 4) if facial_scores else None
    mean_keyboard_score = round(sum(keyboard_scores) / len(keyboard_scores), 4) if keyboard_scores else None
    mean_mouse_score = round(sum(mouse_scores) / len(mouse_scores), 4) if mouse_scores else None
    mean_ai_interaction_score = round(sum(ai_scores) / len(ai_scores), 4) if ai_scores else None
    mean_nasa_component = round(sum(nasa_comps) / len(nasa_comps), 4) if nasa_comps else None
    mean_data_quality_score = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    mean_cognitive_load = round(sum(cognitive_loads) / questions_completed, 2)

    if total_session_duration_seconds > 0:
        duration_weighted_cl = round(
            sum(cl * dur for cl, dur in zip(cognitive_loads, durations)) / total_session_duration_seconds,
            2,
        )
    else:
        duration_weighted_cl = mean_cognitive_load

    min_cl = min(cognitive_loads)
    max_cl = max(cognitive_loads)

    # Population standard deviation across completed questions in session
    if questions_completed > 1:
        cognitive_load_std = round(statistics.pstdev(cognitive_loads), 2)
    else:
        cognitive_load_std = 0.0

    # Deterministic highest and lowest load questions
    max_rows = [r for r in valid_rows if safe_float(r.get("cognitive_load")) == max_cl]
    min_rows = [r for r in valid_rows if safe_float(r.get("cognitive_load")) == min_cl]

    highest_load_question = str(max_rows[0].get("question_id", ""))
    lowest_load_question = str(min_rows[0].get("question_id", ""))

    formula_version = str(valid_rows[0].get("formula_version", FORMULA_VERSION))
    norm_version = str(valid_rows[0].get("normalization_version", DEFAULT_NORMALIZATION_VERSION))
    received_at = datetime.now(timezone.utc).isoformat()

    return {
        "participant_id": participant_id,
        "session_id": session_id,
        "questions_completed": questions_completed,
        "total_session_duration_seconds": round(total_session_duration_seconds, 2),

        "mean_eye_score": mean_eye_score,
        "mean_facial_score": mean_facial_score,
        "mean_keyboard_score": mean_keyboard_score,
        "mean_mouse_score": mean_mouse_score,
        "mean_ai_interaction_score": mean_ai_interaction_score,
        "mean_nasa_component": mean_nasa_component,

        "mean_cognitive_load": mean_cognitive_load,
        "duration_weighted_cognitive_load": duration_weighted_cl,

        "min_cognitive_load": round(min_cl, 2),
        "max_cognitive_load": round(max_cl, 2),
        "cognitive_load_std": cognitive_load_std,

        "highest_load_question": highest_load_question,
        "lowest_load_question": lowest_load_question,

        "mean_data_quality_score": mean_data_quality_score,

        "formula_version": formula_version,
        "normalization_version": norm_version,
        "received_at": received_at,
    }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--build-profile", "-b"):
        if len(sys.argv) < 3:
            print("Usage: python backend/cognitive_load_formula.py --build-profile <reference_csv> [output_profile_json]")
            sys.exit(1)
        ref_csv = Path(sys.argv[2])
        out_json = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(__file__).resolve().parent.parent / "data" / "normalization_profile_v1.json"

        if not ref_csv.exists():
            print(f"Error: Reference CSV file not found: {ref_csv}")
            sys.exit(1)

        with open(ref_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        profile = build_normalization_profile(rows)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        print(f"Successfully generated normalization profile at {out_json} (Sample count: {len(rows)})")
