from __future__ import annotations

import asyncio
import base64
import csv
import hmac
import io
import os
import secrets
import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ElementTree
from html.parser import HTMLParser
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
try:
    from groq import Groq
except ImportError:  # Allows local startup and tests when Groq is not configured.
    Groq = None  # type: ignore[assignment]
from pydantic import BaseModel, ConfigDict, Field

from storage import create_storage
from eye_tracking import eye_tracking_analyzer
from facial_expression_service import facial_expression_service
from cognitive_load_formula import (
    FORMULA_VERSION,
    QUESTION_LEVEL_COMPONENT_FIELDS,
    SESSION_COGNITIVE_LOAD_FIELDS,
    build_question_component_score,
    build_session_cognitive_load,
    load_normalization_profile,
)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
logger = logging.getLogger(__name__)

NORMALIZATION_PROFILE = load_normalization_profile()
if NORMALIZATION_PROFILE is None:
    logger.info("NORMALIZATION PROFILE NOT YET CALIBRATED. Derived formula status will report 'normalization_profile_missing'.")


def load_participant_token_secret() -> str:
    configured = os.getenv("PARTICIPANT_TOKEN_SECRET", "").strip()
    if configured and configured != "replace-with-a-long-random-secret":
        return configured
    secret_path = PROJECT_ROOT / "data" / ".participant_token_secret"
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    if secret_path.exists():
        stored = secret_path.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_urlsafe(48)
    secret_path.write_text(generated, encoding="utf-8")
    return generated

load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(PROJECT_ROOT / ".env.local", override=True)

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
storage = create_storage(DATABASE_URL)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "500"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m").strip()
PAIZA_API_BASE_URL = os.getenv("PAIZA_API_BASE_URL", "https://api.paiza.io").rstrip("/")
SUPPORTED_COMPILER_LANGUAGES = {"java": "java", "python": "python3"}
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
HOST_USERNAME = os.getenv("HOST_USERNAME", "").strip()
HOST_PASSWORD = os.getenv("HOST_PASSWORD", "")
DASHBOARD_USERNAME = os.getenv("DASHBOARD_USERNAME", "").strip()
DASHBOARD_PASSWORD = os.getenv("DASHBOARD_PASSWORD", "")
TOKEN_TTL_MINUTES = int(os.getenv("TOKEN_TTL_MINUTES", "60"))
ASSESSMENT_LIMIT_SECONDS = 60 * 60
AUTH_TOKENS: dict[str, tuple[str, datetime]] = {}
AUTH_LOCK = threading.Lock()
LOGIN_FAILURES: dict[str, list[float]] = {}
LOGIN_FAILURE_WINDOW_SECONDS = 300
LOGIN_FAILURE_LIMIT = 10
PARTICIPANT_TOKEN_SECRET = load_participant_token_secret()
SESSION_STATE: dict[str, dict[str, Any]] = {}
SESSION_LOCK = threading.Lock()
COMPILER_MAX_CONCURRENT_RUNS = 4
COMPILER_SEMAPHORE = asyncio.Semaphore(COMPILER_MAX_CONCURRENT_RUNS)
TRACKING_COMPONENT_ORDER = {
    "eye_tracking": 1,
    "mouse_tracking": 2,
    "keyboard_tracking": 3,
    "facial_expression": 4,
    "camera_tracking": 5,
    "behavior_tracking": 6,
    "multimodal_tracking": 7,
    "question_tracking": 8,
    "prompt_tracking": 9,
}
EYE_TRACKING_STORAGE_FIELDS = (
    "face_detected",
    "direction",
    "saccade",
    "blinked",
    "blink_count",
    "blink_latency_ms",
    "ear",
    "perclos",
    "fatigue",
    "head_pitch",
    "head_yaw",
    "tracking_confidence",
)
FACIAL_EXPRESSION_STORAGE_FIELDS = (
    "elapsed_second",
    "emotion",
    "confidence",
    "average_model_confidence",
    "valid_frames",
    "total_frames",
    "expected_frames",
    "record_reason",
    "previous_emotion",
    "segment_start_second",
    "segment_end_second",
    "previous_segment_start_second",
    "previous_segment_end_second",
    "emotion_changed",
    "tie_break_reason",
    "result_status",
)
FACIAL_EXPRESSION_TABLE_FIELDS = (
    "participant_id", "question_id", "task_number", "elapsed_second",
    "emotion", "confidence", "average_model_confidence", "valid_frames",
    "total_frames", "expected_frames", "record_reason", "previous_emotion",
    "segment_start_second", "segment_end_second",
    "previous_segment_start_second", "previous_segment_end_second",
    "emotion_changed", "tie_break_reason", "result_status",
    "captured_at", "received_at",
)


MULTIMODAL_SECOND_EXPORT_FIELDS = (
    "participant_id", "question_id", "task_number", "elapsed_second",
    "camera_available", "behavior_available",
    "first_frame_id", "last_frame_id", "frame_count", "paired_frame_count",
    "first_captured_at", "last_captured_at",

    # Eye
    "eye_sample_count", "eye_face_detected_ratio",
    "mean_ear", "min_ear", "max_ear",
    "mean_perclos", "max_perclos",
    "dominant_gaze", "gaze_change_count", "saccade_count",
    "blink_events", "blink_count_end", "mean_blink_latency_ms",
    "mean_head_pitch", "mean_head_yaw",
    "dominant_fatigue", "mean_tracking_confidence",

    # Facial expression
    "facial_sample_count", "facial_face_detected_ratio",
    "dominant_emotion", "mean_emotion_confidence",
    "emotion_change_count",
    "angry_ratio", "disgust_ratio", "fearful_ratio",
    "happy_ratio", "neutral_ratio", "sad_ratio", "surprised_ratio",

    # Keyboard
    "keypress_count", "backspace_count",
    "typing_active", "thinking_pause_seconds",

    # Mouse
    "mouse_move_count", "cursor_distance_px",
    "scroll_up_count", "scroll_down_count", "scroll_count",
    "mouse_active",

    # Prompt
    "prompt_sent", "prompt_length_words",
    "prompt_count_so_far", "time_since_last_prompt_seconds",
    "prompt_sentiment",

    "received_at",
)


QUESTION_LEVEL_EXPORT_FIELDS = (
    "participant_id", "question_id", "task_number", "question_difficulty",
    "seconds_recorded", "duration_seconds",
    "camera_available_ratio", "behavior_available_ratio",

    # Eye
    "total_eye_samples", "valid_eye_metric_samples", "mean_ear", "min_ear",
    "mean_perclos", "max_perclos", "dominant_gaze",
    "total_gaze_changes", "total_saccades",
    # Question-specific blink count comes from summed blink_events.
    # blink_count_end is cumulative in the Eye analyzer and remains only
    # in the second-level/debug dataset.
    "total_blink_events",
    "mean_blink_latency_ms", "mean_head_pitch", "mean_head_yaw",
    "dominant_fatigue", "mean_tracking_confidence",

    # Facial expression
    "total_facial_samples", "face_detected_ratio",
    "dominant_emotion", "mean_emotion_confidence",
    # total_emotion_changes = changes between sampled frames inside seconds.
    # dominant_emotion_transition_count = changes in second-level dominant
    # expression across the question (for example neutral -> sad).
    "total_emotion_changes", "dominant_emotion_transition_count",
    "angry_ratio", "disgust_ratio", "fearful_ratio",
    "happy_ratio", "neutral_ratio", "sad_ratio", "surprised_ratio",

    # Keyboard
    "total_keypresses", "total_backspaces", "backspace_rate",
    "typing_active_seconds", "typing_active_ratio",
    "thinking_pause_count", "mean_thinking_pause_seconds",
    "max_thinking_pause_seconds",

    # Mouse
    "total_mouse_moves", "total_cursor_distance_px",
    "total_scroll_up", "total_scroll_down", "total_scroll_count",
    "mouse_active_seconds", "mouse_active_ratio",

    # Prompt
    "total_prompts", "prompt_sent_seconds",
    "average_prompt_length_words", "max_prompt_length_words",
    "time_to_first_prompt_seconds",
    "average_time_between_prompts_seconds",
    "positive_prompt_count", "neutral_prompt_count",
    "negative_prompt_count",

    # NASA-TLX Ground Truth
    "mental_demand", "physical_demand", "temporal_demand",
    "performance", "effort", "frustration",
    "nasa_tlx_score",
    "received_at",
)

QUESTION_DIFFICULTY_MAP = {
    "C1-MAIN": "Easy",
    "C1-SUB1": "Easy",
    "L1-MAIN": "Easy",
    "L1-SUB1": "Easy",
    "A3-MAIN": "Medium",
    "A3-SUB1": "Medium",
}

QUESTION_TASK_MAP = {
    "C1-MAIN": 1,
    "C1-SUB1": 1,
    "L1-MAIN": 2,
    "L1-SUB1": 2,
    "A3-MAIN": 3,
    "A3-SUB1": 3,
}

QUESTION_CONTEXT = {
    "C1-MAIN": {
        "category": "Coding & Programming",
        "difficulty": "Easy",
        "title": "Generate a Java or Python number-checking program",
        "text": "Write a prompt to generate a Java or Python program that checks whether a number is positive, negative, or zero.",
    },
    "C1-SUB1": {
        "category": "Coding & Programming",
        "difficulty": "Easy",
        "title": "Explain and test the conditions",
        "text": "Explain how the generated program handles the positive, negative, and zero conditions. Provide one test input and expected output for each condition.",
    },
    "L1-MAIN": {
        "category": "Logical Reasoning",
        "difficulty": "Easy",
        "title": "Determine the seating order",
        "text": "Four friends—A, B, C, and D—sit in a row. A sits at one end, B sits immediately to the right of C, and D is not adjacent to A. Determine the final seating order.",
    },
    "L1-SUB1": {
        "category": "Logical Reasoning",
        "difficulty": "Easy",
        "title": "Explain the elimination process",
        "text": "Show how each condition eliminates invalid seating arrangements. State whether the information produces one unique order or multiple valid orders.",
    },
    "A3-MAIN": {
        "category": "Quantitative Aptitude",
        "difficulty": "Medium",
        "title": "Calculate total travel time and average speed",
        "text": "A train travels 240 km. It covers the first half at 60 km/h and the second half at 80 km/h, with a 20-minute stop in between. Determine the total travel time and average speed.",
    },
    "A3-SUB1": {
        "category": "Quantitative Aptitude",
        "difficulty": "Medium",
        "title": "Separate travel and stoppage time",
        "text": "Calculate the moving time for each half separately, then explain how including the 20-minute stop changes the overall average speed.",
    },
}

# Versioned hardcoded catalog used by the assessment and chat context.
QUESTION_CONTEXT.update({
    "C1-MAIN": {"category": "Coding & Programming", "difficulty": "Easy", "answer_mode": "code", "title": "Build a number classifier", "text": "Write a Java or Python program that reads a number and reports whether it is positive, negative, or zero."},
    "C1-SUB1": {"category": "Coding & Programming", "difficulty": "Easy", "answer_mode": "code", "title": "Test and explain the classifier", "text": "Explain the condition order and provide one test input and expected output for positive, negative, and zero values."},
    "L1-MAIN": {"category": "Technical Systems", "difficulty": "Easy", "answer_mode": "technical", "title": "Design an idempotent REST endpoint", "text": "Explain how you would design a payment or order endpoint so a client retry does not create a duplicate operation."},
    "L1-SUB1": {"category": "Technical Systems", "difficulty": "Easy", "answer_mode": "technical", "title": "Diagnose a duplicate-request incident", "text": "A client timed out and retried a request, producing two records. Identify likely failure points and propose a safe fix."},
    "A3-MAIN": {"category": "Technical Systems", "difficulty": "Medium", "answer_mode": "technical", "title": "Investigate a slow database query", "text": "A query scans millions of rows and times out. Describe how you would use indexes and an execution plan to find and fix the bottleneck."},
    "A3-SUB1": {"category": "Technical Systems", "difficulty": "Medium", "answer_mode": "technical", "title": "Compare pagination strategies", "text": "Explain the trade-offs between offset pagination and cursor pagination for a large table, including consistency and performance."},
})


def calculate_nasa_tlx_score(
    mental_demand: float | int,
    physical_demand: float | int,
    temporal_demand: float | int,
    performance: float | int,
    effort: float | int,
    frustration: float | int,
) -> float:
    """Calculate raw adapted NASA-TLX score as the unweighted mean of 6 dimensions (1-10 scale)."""
    dimensions = [
        ("mental_demand", mental_demand),
        ("physical_demand", physical_demand),
        ("temporal_demand", temporal_demand),
        ("performance", performance),
        ("effort", effort),
        ("frustration", frustration),
    ]
    for name, val in dimensions:
        try:
            v = float(val)
            if not (1.0 <= v <= 10.0):
                raise ValueError(f"{name} must be between 1 and 10, got {val}")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for {name}: {val!r}") from exc

    score = (
        float(mental_demand)
        + float(physical_demand)
        + float(temporal_demand)
        + float(performance)
        + float(effort)
        + float(frustration)
    ) / 6.0

    return round(score, 6)


FACE_PROFILE_LOCK = threading.Lock()
FACE_PROFILE_CACHE: dict[str, set[str]] = {}
bearer_scheme = HTTPBearer(auto_error=False)
FRONTEND_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "http://127.0.0.1:5500,http://localhost:5500,http://127.0.0.1:8002,http://localhost:8002",
    ).split(",")
    if origin.strip()
]

app = FastAPI(title="CogniTrack AI Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def unified_tracking_record(component_type: str, record_kind: str, record: dict[str, Any]) -> dict[str, Any]:
    return {
        "component_sequence": TRACKING_COMPONENT_ORDER[component_type],
        "component_type": component_type,
        "record_kind": record_kind,
        **record,
    }


def append_tracking(component_type: str, record_kind: str, record: dict[str, Any]) -> None:
    unified = {
        **unified_tracking_record(component_type, record_kind, record),
    }
    storage.append("tracking_data", list(unified), unified)


def upsert_tracking(
    component_type: str,
    record_kind: str,
    record: dict[str, Any],
    conflict_fields: tuple[str, ...] = ("component_type", "record_kind", "participant_id", "question_id"),
) -> None:
    unified = {
        **unified_tracking_record(component_type, record_kind, record),
    }
    storage.upsert(
        "tracking_data", list(unified), unified,
        conflict_fields,
    )


def merge_multimodal_second(
    participant_id: str,
    question_id: str,
    task_number: int,
    elapsed_second: int,
    component: dict[str, Any],
    component_kind: str,
) -> None:
    """Merge legacy camera/behavior submissions into the canonical second row."""
    existing = next(
        (
            row for row in storage.list_records("tracking_data", 50_000)
            if row.get("component_type") == "multimodal_tracking"
            and row.get("record_kind") == "second"
            and str(row.get("participant_id", "")) == participant_id
            and str(row.get("question_id", "")) == question_id
            and tracking_int(row.get("task_number")) == task_number
            and tracking_int(row.get("elapsed_second")) == elapsed_second
        ),
        {},
    )
    identity = {
        "participant_id": participant_id,
        "question_id": question_id,
        "task_number": task_number,
        "elapsed_second": elapsed_second,
        "camera_available": tracking_bool(existing.get("camera_available", False)),
        "behavior_available": tracking_bool(existing.get("behavior_available", False)),
    }
    merged = {
        key: value for key, value in existing.items()
        if key not in {"id", "component_sequence", "component_type", "record_kind"}
    }
    merged.update(identity)
    merged.update({key: value for key, value in component.items() if key not in {"participant_id", "question_id", "task_number", "elapsed_second"}})
    merged[f"{component_kind}_available"] = True
    upsert_tracking(
        "multimodal_tracking",
        "second",
        merged,
        conflict_fields=("component_type", "record_kind", "participant_id", "question_id", "task_number", "elapsed_second"),
    )


def tracking_float(
    value: Any,
    default: float = 0.0,
) -> float:
    """Safely normalize a stored tracking value to float."""
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def tracking_int(
    value: Any,
    default: int = 0,
) -> int:
    """Safely normalize a stored tracking value to int."""
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def tracking_bool(value: Any) -> bool:
    """Safely normalize bool-like tracking values."""
    if isinstance(value, bool):
        return value

    if isinstance(value, (int, float)):
        return bool(value)

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def tracking_mean(values: list[float]) -> float:
    if not values:
        return 0.0

    return round(
        sum(values) / len(values),
        6,
    )


def tracking_weighted_mean(
    rows: list[dict[str, Any]],
    value_field: str,
    weight_field: str,
) -> float:
    weighted_total = 0.0
    total_weight = 0.0

    for row in rows:
        weight = tracking_float(
            row.get(weight_field)
        )
        value = tracking_float(
            row.get(value_field)
        )

        if weight <= 0:
            continue

        weighted_total += value * weight
        total_weight += weight

    if total_weight <= 0:
        return 0.0

    return round(
        weighted_total / total_weight,
        6,
    )


def tracking_dominant(
    values: list[Any],
    default: str = "unknown",
) -> str:
    counts: dict[str, int] = {}

    for value in values:
        normalized = str(
            value or ""
        ).strip().lower()

        if normalized in {
            "",
            "unknown",
            "none",
        }:
            continue

        counts[normalized] = (
            counts.get(normalized, 0) + 1
        )

    if not counts:
        return default

    return max(
        counts,
        key=counts.get,
    )


def build_question_tracking_summary(
    participant_id: str,
    question_id: str,
    task_number: int,
) -> dict[str, Any] | None:
    """Aggregate all multimodal second rows into one question-level feature row."""

    # ---------------------------------------------------------
    # ALL SECOND-LEVEL MULTIMODAL ROWS FOR THIS QUESTION
    # ---------------------------------------------------------
    rows = [
        row
        for row in storage.list_records(
            "tracking_data",
            50_000,
        )
        if (
            row.get("component_type") == "multimodal_tracking"
            and row.get("record_kind") == "second"
            and str(row.get("participant_id", "")) == participant_id
            and str(row.get("question_id", "")) == question_id
            and tracking_int(row.get("task_number")) == task_number
        )
    ]

    if not rows:
        return None

    rows.sort(
        key=lambda row: tracking_int(
            row.get("elapsed_second")
        )
    )

    # ---------------------------------------------------------
    # COMMON
    # ---------------------------------------------------------
    elapsed_seconds = [
        tracking_int(
            row.get("elapsed_second")
        )
        for row in rows
    ]

    seconds_recorded = len(rows)

    # Elapsed seconds are one-based and question-relative. Use the observed
    # span so duplicate/retried rows cannot inflate the duration while gaps do
    # not collapse the actual elapsed interval.
    duration_seconds = (
        max(elapsed_seconds) - min(elapsed_seconds) + 1
        if elapsed_seconds
        else 0
    )

    camera_seconds = sum(
        tracking_bool(
            row.get("camera_available")
        )
        for row in rows
    )

    behavior_seconds = sum(
        tracking_bool(
            row.get("behavior_available")
        )
        for row in rows
    )

    # ---------------------------------------------------------
    # EYE
    # ---------------------------------------------------------
    eye_rows = [
        row
        for row in rows
        if tracking_int(
            row.get("eye_sample_count")
        ) > 0
    ]

    valid_eye_rows = []
    for row in eye_rows:
        sample_cnt = tracking_float(row.get("eye_sample_count"))
        detected_ratio = tracking_float(row.get("eye_face_detected_ratio"))
        valid_cnt = sample_cnt * detected_ratio
        if valid_cnt > 0:
            valid_row = dict(row)
            valid_row["valid_eye_sample_count"] = valid_cnt
            valid_eye_rows.append(valid_row)

    total_eye_samples = sum(
        tracking_int(
            row.get("eye_sample_count")
        )
        for row in eye_rows
    )

    total_blink_events = sum(
        tracking_int(
            row.get("blink_events")
        )
        for row in eye_rows
    )

    total_saccades = sum(
        tracking_int(
            row.get("saccade_count")
        )
        for row in eye_rows
    )

    total_gaze_changes = sum(
        tracking_int(
            row.get("gaze_change_count")
        )
        for row in eye_rows
    )

    min_ear_values = [
        tracking_float(row.get("min_ear"))
        for row in valid_eye_rows
        if tracking_float(row.get("min_ear")) > 0
    ]

    max_perclos_values = [
        tracking_float(
            row.get("max_perclos")
        )
        for row in (valid_eye_rows if valid_eye_rows else eye_rows)
    ]

    # ---------------------------------------------------------
    # FACIAL
    # ---------------------------------------------------------
    facial_rows = [
        row
        for row in rows
        if tracking_int(
            row.get("facial_sample_count")
        ) > 0
    ]

    total_facial_samples = sum(
        tracking_int(
            row.get("facial_sample_count")
        )
        for row in facial_rows
    )

    total_emotion_changes = sum(
        tracking_int(
            row.get("emotion_change_count")
        )
        for row in facial_rows
    )

    emotion_names = [
        "angry",
        "disgust",
        "fearful",
        "happy",
        "neutral",
        "sad",
        "surprised",
    ]

    valid_facial_rows = []
    for row in facial_rows:
        sample_cnt = tracking_float(row.get("facial_sample_count"))
        detected_ratio = tracking_float(row.get("facial_face_detected_ratio"))
        valid_cnt = sample_cnt * detected_ratio
        if valid_cnt > 0:
            valid_row = dict(row)
            valid_row["valid_facial_sample_count"] = valid_cnt
            valid_facial_rows.append(valid_row)

    # Count transitions between the dominant facial expression of consecutive
    # valid facial seconds. Missing/no-face seconds are skipped rather than
    # creating artificial expression changes.
    dominant_emotion_transition_count = 0
    previous_dominant_emotion: str | None = None

    for row in facial_rows:
        current_dominant_emotion = str(
            row.get("dominant_emotion") or ""
        ).strip().lower()

        if current_dominant_emotion not in emotion_names:
            continue

        if (
            previous_dominant_emotion is not None
            and current_dominant_emotion != previous_dominant_emotion
        ):
            dominant_emotion_transition_count += 1

        previous_dominant_emotion = current_dominant_emotion

    emotion_totals = {
        emotion: 0.0
        for emotion in emotion_names
    }

    for row in facial_rows:
        sample_count = tracking_float(
            row.get("facial_sample_count")
        )

        detected_ratio = tracking_float(
            row.get("facial_face_detected_ratio")
        )

        valid_weight = (
            sample_count * detected_ratio
        )

        for emotion in emotion_names:
            ratio = tracking_float(
                row.get(f"{emotion}_ratio")
            )

            emotion_totals[emotion] += (
                valid_weight * ratio
            )

    if any(
        value > 0
        for value in emotion_totals.values()
    ):
        dominant_emotion = max(
            emotion_totals,
            key=emotion_totals.get,
        )
    else:
        dominant_emotion = "unknown"

    emotion_total_count = sum(
        emotion_totals.values()
    )

    def question_emotion_ratio(
        emotion: str,
    ) -> float:
        if emotion_total_count <= 0:
            return 0.0

        return round(
            emotion_totals[emotion]
            / emotion_total_count,
            6,
        )

    # ---------------------------------------------------------
    # KEYBOARD
    # ---------------------------------------------------------
    total_keypresses = sum(
        tracking_int(
            row.get("keypress_count")
        )
        for row in rows
    )

    total_backspaces = sum(
        tracking_int(
            row.get("backspace_count")
        )
        for row in rows
    )

    typing_active_seconds = sum(
        tracking_bool(
            row.get("typing_active")
        )
        for row in rows
    )

    thinking_pauses = [
        tracking_float(
            row.get("thinking_pause_seconds")
        )
        for row in rows
        if tracking_float(
            row.get("thinking_pause_seconds")
        ) > 0
    ]

    # ---------------------------------------------------------
    # MOUSE
    # ---------------------------------------------------------
    total_mouse_moves = sum(
        tracking_int(
            row.get("mouse_move_count")
        )
        for row in rows
    )

    total_cursor_distance = round(
        sum(
            tracking_float(
                row.get("cursor_distance_px")
            )
            for row in rows
        ),
        2,
    )

    total_scroll_up = sum(
        tracking_int(
            row.get("scroll_up_count")
        )
        for row in rows
    )

    total_scroll_down = sum(
        tracking_int(
            row.get("scroll_down_count")
        )
        for row in rows
    )

    mouse_active_seconds = sum(
        tracking_bool(
            row.get("mouse_active")
        )
        for row in rows
    )

    # ---------------------------------------------------------
    # PROMPT
    # ---------------------------------------------------------
    prompt_rows = [
        row
        for row in rows
        if tracking_bool(
            row.get("prompt_sent")
        )
    ]

    total_prompts = max(
        (
            tracking_int(
                row.get("prompt_count_so_far")
            )
            for row in rows
        ),
        default=0,
    )

    prompt_lengths = [
        tracking_int(
            row.get("prompt_length_words")
        )
        for row in prompt_rows
        if tracking_int(
            row.get("prompt_length_words")
        ) > 0
    ]

    prompt_intervals = [
        tracking_float(
            row.get("time_since_last_prompt_seconds")
        )
        for row in prompt_rows
        if tracking_float(
            row.get("time_since_last_prompt_seconds")
        ) > 0
    ]

    positive_prompts = sum(
        str(
            row.get("prompt_sentiment", "")
        ).strip().lower() == "positive"
        for row in prompt_rows
    )

    neutral_prompts = sum(
        str(
            row.get("prompt_sentiment", "")
        ).strip().lower() == "neutral"
        for row in prompt_rows
    )

    negative_prompts = sum(
        str(
            row.get("prompt_sentiment", "")
        ).strip().lower() == "negative"
        for row in prompt_rows
    )

    time_to_first_prompt = (
        min(
            tracking_int(
                row.get("elapsed_second")
            )
            for row in prompt_rows
        )
        if prompt_rows
        else 0
    )

    # Look up saved NASA-TLX ratings and difficulty metadata
    existing_ratings = [
        r for r in storage.list_records("question_ratings", 1000)
        if str(r.get("participant_id", "")) == participant_id and str(r.get("question_id", "")) == question_id
    ]
    mental_demand: Any = None
    physical_demand: Any = None
    temporal_demand: Any = None
    performance: Any = None
    effort: Any = None
    frustration: Any = None
    nasa_tlx_score: Any = None
    workload_rating: Any = None

    if existing_ratings:
        r = existing_ratings[0]
        workload_rating = r.get("rating", r.get("nasa_tlx_score", ""))
        mental_demand = tracking_float(r["mental_demand"]) if r.get("mental_demand") is not None and r.get("mental_demand") != "" else None
        physical_demand = tracking_float(r["physical_demand"]) if r.get("physical_demand") is not None and r.get("physical_demand") != "" else None
        temporal_demand = tracking_float(r["temporal_demand"]) if r.get("temporal_demand") is not None and r.get("temporal_demand") != "" else None
        performance = tracking_float(r["performance"]) if r.get("performance") is not None and r.get("performance") != "" else None
        effort = tracking_float(r["effort"]) if r.get("effort") is not None and r.get("effort") != "" else None
        frustration = tracking_float(r["frustration"]) if r.get("frustration") is not None and r.get("frustration") != "" else None

        if all(val is not None for val in (mental_demand, physical_demand, temporal_demand, performance, effort, frustration)):
            nasa_tlx_score = calculate_nasa_tlx_score(
                mental_demand, physical_demand, temporal_demand, performance, effort, frustration
            )
        elif r.get("nasa_tlx_score") is not None and r.get("nasa_tlx_score") != "":
            nasa_tlx_score = tracking_float(r["nasa_tlx_score"])

    if nasa_tlx_score is None:
        existing_summaries = [
            s for s in storage.list_records("tracking_data", 50_000)
            if s.get("component_type") == "question_tracking"
            and s.get("record_kind") == "summary"
            and str(s.get("participant_id", "")) == participant_id
            and str(s.get("question_id", "")) == question_id
        ]
        if existing_summaries:
            s = existing_summaries[0]
            workload_rating = s.get("workload_rating", workload_rating)
            mental_demand = tracking_float(s["mental_demand"]) if s.get("mental_demand") is not None and s.get("mental_demand") != "" else mental_demand
            physical_demand = tracking_float(s["physical_demand"]) if s.get("physical_demand") is not None and s.get("physical_demand") != "" else physical_demand
            temporal_demand = tracking_float(s["temporal_demand"]) if s.get("temporal_demand") is not None and s.get("temporal_demand") != "" else temporal_demand
            performance = tracking_float(s["performance"]) if s.get("performance") is not None and s.get("performance") != "" else performance
            effort = tracking_float(s["effort"]) if s.get("effort") is not None and s.get("effort") != "" else effort
            frustration = tracking_float(s["frustration"]) if s.get("frustration") is not None and s.get("frustration") != "" else frustration
            if s.get("nasa_tlx_score") is not None and s.get("nasa_tlx_score") != "":
                nasa_tlx_score = tracking_float(s["nasa_tlx_score"])

    question_difficulty = QUESTION_DIFFICULTY_MAP.get(question_id, "Medium")

    valid_eye_metric_samples = sum(
        tracking_float(row.get("valid_eye_sample_count"))
        for row in valid_eye_rows
    )

    # ---------------------------------------------------------
    # FINAL QUESTION-LEVEL ROW
    # ---------------------------------------------------------
    return {
        "participant_id": participant_id,
        "question_id": question_id,
        "task_number": task_number,
        "question_difficulty": question_difficulty,

        "seconds_recorded": seconds_recorded,
        "duration_seconds": duration_seconds,
        "camera_available_ratio": round(
            camera_seconds / seconds_recorded,
            6,
        ),
        "behavior_available_ratio": round(
            behavior_seconds / seconds_recorded,
            6,
        ),

        # Eye
        "total_eye_samples": total_eye_samples,
        "valid_eye_metric_samples": valid_eye_metric_samples,
        "mean_ear": tracking_weighted_mean(
            valid_eye_rows if valid_eye_rows else eye_rows,
            "mean_ear",
            "valid_eye_sample_count" if valid_eye_rows else "eye_sample_count",
        ),
        "min_ear": (
            round(min(min_ear_values), 6)
            if min_ear_values
            else 0.0
        ),
        "mean_perclos": tracking_weighted_mean(
            valid_eye_rows if valid_eye_rows else eye_rows,
            "mean_perclos",
            "valid_eye_sample_count" if valid_eye_rows else "eye_sample_count",
        ),
        "max_perclos": (
            round(max(max_perclos_values), 6)
            if max_perclos_values
            else 0.0
        ),
        "dominant_gaze": tracking_dominant([
            row.get("dominant_gaze")
            for row in eye_rows
        ]),
        "total_gaze_changes": total_gaze_changes,
        "total_saccades": total_saccades,
        "total_blink_events": total_blink_events,
        "mean_blink_latency_ms": tracking_weighted_mean(
            eye_rows,
            "mean_blink_latency_ms",
            "blink_events",
        ),
        "mean_head_pitch": tracking_weighted_mean(
            valid_eye_rows if valid_eye_rows else eye_rows,
            "mean_head_pitch",
            "valid_eye_sample_count" if valid_eye_rows else "eye_sample_count",
        ),
        "mean_head_yaw": tracking_weighted_mean(
            valid_eye_rows if valid_eye_rows else eye_rows,
            "mean_head_yaw",
            "valid_eye_sample_count" if valid_eye_rows else "eye_sample_count",
        ),
        "dominant_fatigue": tracking_dominant([
            row.get("dominant_fatigue")
            for row in eye_rows
        ]),
        "mean_tracking_confidence": tracking_weighted_mean(
            valid_eye_rows if valid_eye_rows else eye_rows,
            "mean_tracking_confidence",
            "valid_eye_sample_count" if valid_eye_rows else "eye_sample_count",
        ),

        # Facial
        "total_facial_samples": total_facial_samples,
        "face_detected_ratio": tracking_weighted_mean(
            facial_rows,
            "facial_face_detected_ratio",
            "facial_sample_count",
        ),
        "dominant_emotion": dominant_emotion,
        "mean_emotion_confidence": tracking_weighted_mean(
            valid_facial_rows if valid_facial_rows else facial_rows,
            "mean_emotion_confidence",
            "valid_facial_sample_count" if valid_facial_rows else "facial_sample_count",
        ),
        "total_emotion_changes": total_emotion_changes,
        "dominant_emotion_transition_count": (
            dominant_emotion_transition_count
        ),
        "angry_ratio": question_emotion_ratio("angry"),
        "disgust_ratio": question_emotion_ratio("disgust"),
        "fearful_ratio": question_emotion_ratio("fearful"),
        "happy_ratio": question_emotion_ratio("happy"),
        "neutral_ratio": question_emotion_ratio("neutral"),
        "sad_ratio": question_emotion_ratio("sad"),
        "surprised_ratio": question_emotion_ratio("surprised"),

        # Keyboard
        "total_keypresses": total_keypresses,
        "total_backspaces": total_backspaces,
        "backspace_rate": (
            round(
                total_backspaces / total_keypresses,
                6,
            )
            if total_keypresses
            else 0.0
        ),
        "typing_active_seconds": typing_active_seconds,
        "typing_active_ratio": round(
            typing_active_seconds / seconds_recorded,
            6,
        ),
        "thinking_pause_count": len(thinking_pauses),
        "mean_thinking_pause_seconds": tracking_mean(
            thinking_pauses
        ),
        "max_thinking_pause_seconds": (
            round(max(thinking_pauses), 6)
            if thinking_pauses
            else 0.0
        ),

        # Mouse
        "total_mouse_moves": total_mouse_moves,
        "total_cursor_distance_px": total_cursor_distance,
        "total_scroll_up": total_scroll_up,
        "total_scroll_down": total_scroll_down,
        "total_scroll_count": (
            total_scroll_up + total_scroll_down
        ),
        "mouse_active_seconds": mouse_active_seconds,
        "mouse_active_ratio": round(
            mouse_active_seconds / seconds_recorded,
            6,
        ),

        # Prompt
        "total_prompts": total_prompts,
        "prompt_sent_seconds": len(prompt_rows),
        "average_prompt_length_words": tracking_mean(
            prompt_lengths
        ),
        "max_prompt_length_words": max(
            prompt_lengths,
            default=0,
        ),
        "time_to_first_prompt_seconds": time_to_first_prompt,
        "average_time_between_prompts_seconds": tracking_mean(
            prompt_intervals
        ),
        "positive_prompt_count": positive_prompts,
        "neutral_prompt_count": neutral_prompts,
        "negative_prompt_count": negative_prompts,

        # NASA-TLX Ground Truth
        "mental_demand": mental_demand,
        "physical_demand": physical_demand,
        "temporal_demand": temporal_demand,
        "performance": performance,
        "effort": effort,
        "frustration": frustration,
        "nasa_tlx_score": nasa_tlx_score,

        "received_at": utc_now(),
    }


def update_derived_cognitive_load_records(
    participant_id: str,
    question_id: str,
    task_number: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Build and persist derived Question-Level component score and Session-Level cognitive load records."""
    raw_summaries = [
        s for s in storage.list_records("tracking_data", 50_000)
        if s.get("component_type") == "question_tracking"
        and s.get("record_kind") == "summary"
        and str(s.get("participant_id", "")) == participant_id
        and str(s.get("question_id", "")) == question_id
    ]
    if not raw_summaries:
        return None, None

    raw_summary = raw_summaries[0]
    derived_record = build_question_component_score(
        question_row=raw_summary,
        profile=NORMALIZATION_PROFILE,
    )
    storage.upsert(
        "question_level_component_scores",
        QUESTION_LEVEL_COMPONENT_FIELDS,
        derived_record,
        conflict_fields=("participant_id", "question_id", "task_number", "formula_version", "normalization_version"),
    )

    all_participant_component_scores = [
        r for r in storage.list_records("question_level_component_scores", 50_000)
        if str(r.get("participant_id", "")) == participant_id
    ]

    target_formula_version = derived_record.get("formula_version")
    target_normalization_version = derived_record.get("normalization_version")

    session_record = build_session_cognitive_load(
        question_score_rows=all_participant_component_scores,
        participant_id=participant_id,
        target_formula_version=target_formula_version,
        target_normalization_version=target_normalization_version,
    )
    if session_record:
        storage.upsert(
            "session_cognitive_load",
            SESSION_COGNITIVE_LOAD_FIELDS,
            session_record,
            conflict_fields=("participant_id", "formula_version", "normalization_version"),
        )

    return derived_record, session_record


def rebuild_all_derived_cognitive_load_records() -> tuple[int, int]:
    """Rebuild all question-level component scores and session cognitive load records from raw question summaries."""
    question_summaries = [
        s for s in storage.list_records("tracking_data", 100_000)
        if s.get("component_type") == "question_tracking"
        and s.get("record_kind") == "summary"
    ]
    q_count = 0
    participants = set()
    for summary in question_summaries:
        pid = str(summary.get("participant_id", ""))
        qid = str(summary.get("question_id", ""))
        if pid and qid:
            derived_record = build_question_component_score(
                question_row=summary,
                profile=NORMALIZATION_PROFILE,
            )
            storage.upsert(
                "question_level_component_scores",
                QUESTION_LEVEL_COMPONENT_FIELDS,
                derived_record,
                conflict_fields=("participant_id", "question_id", "task_number", "formula_version", "normalization_version"),
            )
            q_count += 1
            participants.add(pid)

    s_count = 0
    for pid in participants:
        all_participant_component_scores = [
            r for r in storage.list_records("question_level_component_scores", 50_000)
            if str(r.get("participant_id", "")) == pid
        ]

        # Group by unique (formula_version, normalization_version) to avoid mixing versions
        versions: set[tuple[str, str]] = {
            (str(r.get("formula_version", "")), str(r.get("normalization_version", "")))
            for r in all_participant_component_scores
            if r.get("formula_version") and r.get("normalization_version")
        }

        for f_ver, n_ver in versions:
            session_record = build_session_cognitive_load(
                question_score_rows=all_participant_component_scores,
                participant_id=pid,
                target_formula_version=f_ver,
                target_normalization_version=n_ver,
            )
            if session_record:
                storage.upsert(
                    "session_cognitive_load",
                    SESSION_COGNITIVE_LOAD_FIELDS,
                    session_record,
                    conflict_fields=("participant_id", "formula_version", "normalization_version"),
                )
                s_count += 1

    return q_count, s_count


def persist_question_tracking_summaries(participant_id: str | None = None) -> int:
    """Materialize one Question-Level Feature row for each saved question."""
    rows = [
        row
        for row in storage.list_records("tracking_data", 100_000)
        if row.get("component_type") == "multimodal_tracking"
        and row.get("record_kind") == "second"
        and (participant_id is None or str(row.get("participant_id", "")) == participant_id)
    ]
    question_keys = {
        (
            str(row.get("participant_id", "")),
            str(row.get("question_id", "")),
            tracking_int(row.get("task_number")),
        )
        for row in rows
        if row.get("participant_id") and row.get("question_id")
    }
    saved = 0
    for saved_participant, question_id, task_number in question_keys:
        summary = build_question_tracking_summary(
            participant_id=saved_participant,
            question_id=question_id,
            task_number=task_number,
        )
        if summary:
            upsert_tracking("question_tracking", "summary", summary)
            update_derived_cognitive_load_records(
                participant_id=saved_participant,
                question_id=question_id,
                task_number=task_number,
            )
            saved += 1
    return saved


def persist_facial_events(
    participant_id: str,
    question_id: str,
    task_number: int,
    captured_at: str,
    events: list[dict[str, Any]],
) -> int:
    """Persist sparse, aggregated facial-expression events."""

    saved = 0
    for event in events:
        record = {
            "participant_id": participant_id,
            "question_id": str(event.get("question_id") or question_id),
            "task_number": int(event.get("task_number") or task_number),
            "captured_at": captured_at,
            "received_at": utc_now(),
        }
        for field in FACIAL_EXPRESSION_STORAGE_FIELDS:
            record[field] = event.get(field, "")
        append_tracking("facial_expression", "event", record)
        storage.upsert(
            "facial_expression",
            FACIAL_EXPRESSION_TABLE_FIELDS,
            record,
            ("participant_id", "question_id", "task_number", "elapsed_second", "captured_at"),
        )
        saved += 1
    return saved


def backfill_facial_expression_table() -> int:
    """Copy unified facial rows into the dedicated PostgreSQL table."""
    storage.ensure_table("facial_expression", FACIAL_EXPRESSION_TABLE_FIELDS)
    saved = 0
    for row in storage.list_records("tracking_data", 100_000):
        if row.get("component_type") != "facial_expression":
            continue
        storage.upsert(
            "facial_expression",
            FACIAL_EXPRESSION_TABLE_FIELDS,
            row,
            ("participant_id", "question_id", "task_number", "elapsed_second", "captured_at"),
        )
        saved += 1
    return saved


def persist_face_profiles(participant_id: str, signatures: Any, captured_at: str) -> int:
    """Store up to five anonymized face signatures for one participant."""
    if not isinstance(signatures, list):
        return 0
    with FACE_PROFILE_LOCK:
        known = FACE_PROFILE_CACHE.get(participant_id)
        if known is None:
            known = {
                str(row.get("face_signature"))
                for row in storage.list_records("face_profiles", 20)
                if row.get("participant_id") == participant_id and row.get("face_signature")
            }
            FACE_PROFILE_CACHE[participant_id] = known
        for signature in signatures:
            signature = str(signature).strip()
            if not signature or signature in known or len(known) >= 5:
                continue
            sample_number = len(known) + 1
            storage.upsert(
                "face_profiles",
                ["participant_id", "sample_number", "face_signature", "captured_at"],
                {
                    "participant_id": participant_id,
                    "sample_number": sample_number,
                    "face_signature": signature,
                    "captured_at": captured_at,
                },
                ("participant_id", "sample_number"),
            )
            known.add(signature)
    return len(known)


if not all((ADMIN_USERNAME, ADMIN_PASSWORD, HOST_USERNAME, HOST_PASSWORD)):
    raise RuntimeError(
        "ADMIN_USERNAME, ADMIN_PASSWORD, HOST_USERNAME, and HOST_PASSWORD must be set in .env"
    )


def password_digest(password: str) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=b"cognitrack-role-auth-v1", n=2**14, r=8, p=1)


def analyze_prompt_sentiment(message: str) -> str:
    """Return a deterministic sentiment label for participant prompts.

    Prompts are short and domain-specific, so phrase matching is more useful
    than relying on an external sentiment service. The score is intentionally
    conservative: questions without an emotional signal remain Neutral.
    """
    normalized = re.sub(r"[^a-z0-9']+", " ", str(message).lower()).strip()
    words = normalized.split()
    positive = {
        "good", "great", "excellent", "helpful", "easy", "clear", "thanks", "thank",
        "love", "happy", "correct", "works", "working", "solved", "confident", "appreciate",
    }
    negative = {
        "bad", "wrong", "difficult", "hard", "confused", "confusing", "unclear", "stuck",
        "hate", "angry", "frustrated", "frustrating", "fail", "failing", "error", "problem",
        "issue", "unsure", "lost", "cannot", "can't",
    }
    positive_phrases = {
        "thank you": 2, "very helpful": 2, "makes sense": 2, "works well": 2,
        "i understand": 1, "i got it": 1,
    }
    negative_phrases = {
        "do not understand": 2, "don't understand": 2, "not clear": 2,
        "not working": 2, "doesn't work": 2, "cannot solve": 2, "can't solve": 2,
        "i am confused": 2, "i'm confused": 2, "no idea": 2, "need help": 1,
    }
    score = sum(word in positive for word in words) - sum(word in negative for word in words)
    score += sum(weight for phrase, weight in positive_phrases.items() if phrase in normalized)
    score -= sum(weight for phrase, weight in negative_phrases.items() if phrase in normalized)
    return "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"


ADMIN_PASSWORD_DIGEST = password_digest(ADMIN_PASSWORD)
HOST_PASSWORD_DIGEST = password_digest(HOST_PASSWORD)
DASHBOARD_PASSWORD_DIGEST = password_digest(DASHBOARD_PASSWORD)
ADMIN_PASSWORD = ""
HOST_PASSWORD = ""


class FlexibleModel(BaseModel):
    model_config = ConfigDict(extra="allow")


class Participant(FlexibleModel):
    participant_id: str = ""
    full_name: str = Field(min_length=1, max_length=200)
    age_group: str
    domain: str
    ai_familiarity: str


class QuestionStart(FlexibleModel):
    participant_id: str
    topic_id: str = ""
    question_id: str
    question_number: int = Field(default=1, ge=1)
    subquestion_number: int = Field(default=1, ge=1, le=3)
    question_part: str = "Main Question"
    llm: str
    trial_number: int = Field(default=1, ge=1)
    started_at: str


class ChatMessage(FlexibleModel):
    role: str
    content: str = Field(max_length=20_000)


class ChatRequest(FlexibleModel):
    participant_id: str
    topic_id: str = ""
    question_id: str
    task_name: str = ""
    question_number: int = Field(default=1, ge=1)
    subquestion_number: int = Field(default=1, ge=1, le=3)
    question_part: str = "Main Question"
    trial_number: int = Field(default=1, ge=1)
    provider: str = "Groq"
    elapsed_second: int = Field(default=1, ge=1)
    message: str = Field(min_length=1, max_length=20_000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)
    programming_language: str = Field(default="", max_length=20)
    code_draft: str = Field(default="", max_length=30_000)


class AnswerSubmission(FlexibleModel):
    participant_id: str
    topic_id: str = ""
    question_id: str
    question_number: int
    subquestion_number: int = Field(default=1, ge=1, le=3)
    question_part: str = "Main Question"
    llm: str
    trial_number: int = Field(default=1, ge=1)
    answer: str = Field(max_length=20_000)
    paas_rating: int | None = None
    started_at: str
    submitted_at: str
    duration_seconds: int
    chat_history: list[dict[str, Any]] = Field(default_factory=list, max_length=50)
    interaction_summary: dict[str, Any] = Field(default_factory=dict, max_length=100)


class CodeRunRequest(BaseModel):
    language: str = Field(default="java", max_length=20)
    source_code: str = Field(min_length=1, max_length=30_000)
    stdin: str = Field(default="", max_length=10_000)


class AssessmentStart(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    assessment_started_at: str
    camera_permission: str = Field(default="granted", max_length=30)
    calibration_status: str = Field(default="started", max_length=30)


class GeneratedQuestionSet(BaseModel):
    questions: list[dict[str, Any]] = Field(min_length=3, max_length=3)
    generated_by: str = "Groq"


class PerQuestionWorkloadRatingRequest(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(min_length=1, max_length=100)
    task_number: int = Field(default=1, ge=1)
    mental_demand: float = Field(..., ge=1, le=10)
    physical_demand: float = Field(..., ge=1, le=10)
    temporal_demand: float = Field(..., ge=1, le=10)
    performance: float = Field(..., ge=1, le=10)
    effort: float = Field(..., ge=1, le=10)
    frustration: float = Field(..., ge=1, le=10)


class SessionCompletion(FlexibleModel):
    participant: Participant
    session_started_at: str
    session_ended_at: str
    ended_early: bool
    answers: list[dict[str, Any]] = Field(default_factory=list, max_length=20)
    interaction_summary: dict[str, Any] = Field(default_factory=dict, max_length=100)


class VisionFrame(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(default="", max_length=100)
    task_number: int = Field(default=1, ge=1)

    # Shared camera-frame synchronization fields.
    # They are optional for now so the existing frontend continues working
    # while we migrate the tracking pipeline step by step.
    frame_id: int | None = Field(default=None, ge=1)
    elapsed_ms: int | None = Field(default=None, ge=0)
    elapsed_second: int | None = Field(default=None, ge=1)

    captured_at: str
    image: str = Field(min_length=100, max_length=2_000_000)

    calibration_point: int | None = Field(default=None, ge=0, le=15)
    calibration_target_x: float | None = Field(default=None, ge=0, le=1)
    calibration_target_y: float | None = Field(default=None, ge=0, le=1)

    persist: bool = True


class FacialExpressionFrame(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(min_length=1, max_length=100)
    task_number: int = Field(default=1, ge=1)

    # These fields will eventually be identical to the values
    # sent to eye tracking for the same webcam frame.
    frame_id: int = Field(ge=1)
    elapsed_ms: int = Field(ge=0)
    elapsed_second: int = Field(ge=1)

    captured_at: str
    image: str = Field(min_length=100, max_length=2_000_000)

class CameraSecondSummary(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(min_length=1, max_length=100)
    task_number: int = Field(ge=1)
    elapsed_second: int = Field(ge=1)

    first_frame_id: int = Field(ge=1)
    last_frame_id: int = Field(ge=1)
    frame_count: int = Field(ge=1)
    paired_frame_count: int = Field(default=0, ge=0)

    first_captured_at: str
    last_captured_at: str

    # Eye features aggregated from the synchronized frame results.
    eye_sample_count: int = Field(default=0, ge=0)
    eye_face_detected_ratio: float = Field(default=0.0, ge=0, le=1)
    mean_ear: float = 0.0
    min_ear: float = 0.0
    max_ear: float = 0.0
    mean_perclos: float = 0.0
    max_perclos: float = 0.0
    dominant_gaze: str = Field(default="unknown", max_length=50)
    gaze_change_count: int = Field(default=0, ge=0)
    saccade_count: int = Field(default=0, ge=0)
    blink_events: int = Field(default=0, ge=0)
    blink_count_end: int = Field(default=0, ge=0)
    mean_blink_latency_ms: float = 0.0
    mean_head_pitch: float = 0.0
    mean_head_yaw: float = 0.0
    dominant_fatigue: str = Field(default="unknown", max_length=50)
    mean_tracking_confidence: float = 0.0

    # Facial-expression features aggregated from the synchronized frames.
    facial_sample_count: int = Field(default=0, ge=0)
    facial_face_detected_ratio: float = Field(default=0.0, ge=0, le=1)
    dominant_emotion: str = Field(default="unknown", max_length=50)
    mean_emotion_confidence: float = 0.0
    emotion_change_count: int = Field(default=0, ge=0)
    angry_ratio: float = Field(default=0.0, ge=0, le=1)
    disgust_ratio: float = Field(default=0.0, ge=0, le=1)
    fearful_ratio: float = Field(default=0.0, ge=0, le=1)
    happy_ratio: float = Field(default=0.0, ge=0, le=1)
    neutral_ratio: float = Field(default=0.0, ge=0, le=1)
    sad_ratio: float = Field(default=0.0, ge=0, le=1)
    surprised_ratio: float = Field(default=0.0, ge=0, le=1)


class BehaviorSecondSummary(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(min_length=1, max_length=100)
    task_number: int = Field(ge=1)
    elapsed_second: int = Field(ge=1)
    captured_at: str

    # Keyboard features aggregated within this elapsed second.
    keypress_count: int = Field(default=0, ge=0)
    backspace_count: int = Field(default=0, ge=0)
    typing_active: bool = False
    thinking_pause_seconds: float = Field(default=0.0, ge=0)

    # Mouse features aggregated within this elapsed second.
    mouse_move_count: int = Field(default=0, ge=0)
    cursor_distance_px: float = Field(default=0.0, ge=0)
    scroll_up_count: int = Field(default=0, ge=0)
    scroll_down_count: int = Field(default=0, ge=0)
    scroll_count: int = Field(default=0, ge=0)
    mouse_active: bool = False

    # Prompt features aligned to the same elapsed second.
    prompt_sent: bool = False
    prompt_length_words: int = Field(default=0, ge=0)
    prompt_count_so_far: int = Field(default=0, ge=0)
    time_since_last_prompt_seconds: float = Field(default=0.0, ge=0)
    prompt_sentiment: str = Field(default="none", max_length=20)


class MultimodalSecondSummary(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(min_length=1, max_length=100)
    task_number: int = Field(ge=1)
    elapsed_second: int = Field(ge=1)

    # Normally both summaries are present. Optional fields preserve a second
    # even if one tracking component temporarily fails.
    camera: CameraSecondSummary | None = None
    behavior: BehaviorSecondSummary | None = None


class KeyboardMeasurement(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(min_length=1, max_length=100)
    question_category: str = Field(default="", max_length=100)
    backspace_count: int = Field(default=0, ge=0)
    backspace_time_seconds: float = Field(default=0, ge=0)
    thinking_pause_seconds: int = Field(default=0, ge=0)
    is_final: bool = False


class MouseCursorMeasurement(BaseModel):
    participant_id: str = Field(min_length=1, max_length=100)
    question_id: str = Field(min_length=1, max_length=100)
    question_category: str = Field(default="", max_length=100)
    scroll_up_count: int = Field(default=0, ge=0)
    scroll_down_count: int = Field(default=0, ge=0)
    scroll_timestep_count: int = Field(default=0, ge=0)
    scroll_event_timestamps: list[Any] = Field(default_factory=list, max_length=1000)
    mouse_move_count: int = Field(default=0, ge=0)
    cursor_distance_px: int = Field(default=0, ge=0)


class RoleLogin(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def groq_client() -> Any:
    if Groq is None:
        raise HTTPException(
            status_code=503,
            detail="Groq support is unavailable. Install backend requirements before using this provider.",
        )
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GROQ_API_KEY is missing. Copy .env.example to .env and add your key.",
        )
    return Groq(api_key=GROQ_API_KEY)


def json_request(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise HTTPException(status_code=502, detail=f"Language model provider rejected the request: {detail[:300]}") from exc
    except urllib.error.URLError as exc:
        raise HTTPException(status_code=502, detail=f"Could not connect to the language model provider: {exc.reason}") from exc


class DuckDuckGoResultsParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self.current: dict[str, str] | None = None
        self.capture: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag == "a" and "result__a" in classes and len(self.results) < 5:
            href = attributes.get("href") or ""
            parsed = urllib.parse.urlparse(href)
            target = urllib.parse.parse_qs(parsed.query).get("uddg", [href])[0]
            self.current = {"title": "", "url": target, "snippet": ""}
            self.capture = "title"
        elif self.current is not None and "result__snippet" in classes:
            self.capture = "snippet"

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self.current is not None and self.capture == "title":
            self.capture = None
        elif self.current is not None and self.capture == "snippet" and tag in {"a", "div", "span"}:
            if self.current["title"] and self.current["url"]:
                self.results.append(self.current)
            self.current = None
            self.capture = None

    def handle_data(self, data: str) -> None:
        if self.current is not None and self.capture:
            self.current[self.capture] += data.strip() + " "


def web_search(query: str) -> list[dict[str, str]]:
    bing_url = "https://www.bing.com/search?" + urllib.parse.urlencode({"q": query, "format": "rss"})
    bing_request = urllib.request.Request(bing_url, headers={"User-Agent": "Mozilla/5.0 CogniTrack/1.0"})
    try:
        with urllib.request.urlopen(bing_request, timeout=12) as response:
            root = ElementTree.fromstring(response.read())
        results = []
        for item in root.findall("./channel/item")[:4]:
            title = (item.findtext("title") or "").strip()
            url = (item.findtext("link") or "").strip()
            snippet = re.sub(r"<[^>]+>", " ", item.findtext("description") or "")
            if title and url:
                results.append({"title": title, "url": url, "snippet": " ".join(snippet.split())})
        if results:
            return results
    except (ElementTree.ParseError, urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        pass

    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 CogniTrack/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=12) as response:
            parser = DuckDuckGoResultsParser()
            parser.feed(response.read().decode("utf-8", errors="replace"))
            return parser.results[:4]
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return []


def messages_with_web_context(messages: list[dict[str, str]], results: list[dict[str, str]]) -> list[dict[str, str]]:
    if not results:
        return messages
    sources = "\n".join(
        f"[{index}] {item['title'].strip()}\nURL: {item['url']}\nSummary: {item['snippet'].strip()}"
        for index, item in enumerate(results, 1)
    )
    instruction = {
        "role": "system",
        "content": (
            "Use the following live web-search results when relevant. Cite factual web claims inline "
            "with [1], [2], etc., and finish with a Sources section containing the corresponding URLs. "
            "Do not claim you opened pages beyond these results.\n\n" + sources
        ),
    }
    return [messages[0], instruction, *messages[1:]] if messages and messages[0]["role"] == "system" else [instruction, *messages]


def stream_llm(provider: str, messages: list[dict[str, str]]):
    normalized = provider.strip().lower()
    if normalized == "groq":
        completion = groq_client().chat.completions.create(
            model=GROQ_MODEL, messages=messages, temperature=0.3, max_tokens=1200, stream=True
        )
        for part in completion:
            content = part.choices[0].delta.content
            if content:
                yield content
        return
    if normalized == "ollama":
        request = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/chat",
            data=json.dumps({
                "model": OLLAMA_MODEL, "messages": messages, "stream": True,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {
                    "temperature": 0.3,
                    "num_predict": OLLAMA_NUM_PREDICT,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                for line in response:
                    if not line.strip():
                        continue
                    item = json.loads(line.decode("utf-8"))
                    content = item.get("message", {}).get("content", "")
                    if content:
                        yield content
        except urllib.error.URLError as exc:
            raise HTTPException(status_code=502, detail=f"Could not connect to Ollama: {exc.reason}") from exc
        return
    if normalized == "chatgpt":
        if not OPENAI_API_KEY:
            raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured.")
        request = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=json.dumps({
                "model": OPENAI_MODEL, "messages": messages, "temperature": 0.3,
                "max_tokens": 1200, "stream": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {OPENAI_API_KEY}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            for line in response:
                decoded = line.decode("utf-8").strip()
                if not decoded.startswith("data: ") or decoded == "data: [DONE]":
                    continue
                item = json.loads(decoded[6:])
                content = item.get("choices", [{}])[0].get("delta", {}).get("content", "")
                if content:
                    yield content
        return
    raise HTTPException(status_code=400, detail="Provider must be ChatGPT, Ollama, or Groq.")


def request_llm(provider: str, messages: list[dict[str, str]]) -> tuple[str, str, str]:
    normalized = provider.strip().lower()
    if normalized == "chatgpt":
        if not OPENAI_API_KEY:
            raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured.")
        result = json_request(
            "https://api.openai.com/v1/chat/completions",
            {"model": OPENAI_MODEL, "messages": messages, "temperature": 0.3, "max_tokens": 1200},
            {"Authorization": f"Bearer {OPENAI_API_KEY}"},
        )
        return result["choices"][0]["message"]["content"], "ChatGPT", OPENAI_MODEL
    if normalized == "ollama":
        if not OLLAMA_BASE_URL or not OLLAMA_MODEL:
            raise HTTPException(status_code=503, detail="OLLAMA_BASE_URL and OLLAMA_MODEL must be configured.")
        result = json_request(
            f"{OLLAMA_BASE_URL}/api/chat",
            {
                "model": OLLAMA_MODEL,
                "messages": messages,
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {
                    "temperature": 0.3,
                    "num_predict": OLLAMA_NUM_PREDICT,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            },
        )
        try:
            return result["message"]["content"], "Ollama", OLLAMA_MODEL
        except (KeyError, TypeError) as exc:
            raise HTTPException(status_code=502, detail="Ollama returned an invalid chat response.") from exc
    if normalized == "groq":
        completion = groq_client().chat.completions.create(model=GROQ_MODEL, messages=messages, temperature=0.3, max_tokens=1200)
        return completion.choices[0].message.content or "", "Groq", GROQ_MODEL
    raise HTTPException(status_code=400, detail="Provider must be ChatGPT, Ollama, or Groq.")


QUESTION_GENERATION_SPECS = (
    ("C1", "Coding & Programming", "Easy"),
    ("L1", "Logical Reasoning", "Easy"),
    ("A3", "Quantitative Aptitude", "Medium"),
)


def _parse_json_object(content: str) -> dict[str, Any]:
    cleaned = str(content or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
    except (TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=502, detail="Groq returned invalid question JSON.") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=502, detail="Groq returned an invalid question object.")
    return parsed


def _normalize_generated_questions(content: str) -> list[dict[str, Any]]:
    payload = _parse_json_object(content)
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list) or len(raw_questions) != len(QUESTION_GENERATION_SPECS):
        raise HTTPException(status_code=502, detail="Groq must return exactly three assessment questions.")

    normalized: list[dict[str, Any]] = []
    for index, (topic_id, category, default_difficulty) in enumerate(QUESTION_GENERATION_SPECS):
        raw_question = raw_questions[index]
        if not isinstance(raw_question, dict):
            raise HTTPException(status_code=502, detail="Groq returned an invalid assessment question.")
        topic = str(raw_question.get("topic") or "").strip()
        raw_subquestions = raw_question.get("subquestions")
        if not topic or len(topic) > 160 or not isinstance(raw_subquestions, list) or len(raw_subquestions) != 2:
            raise HTTPException(status_code=502, detail="Each Groq question needs a topic and two subquestions.")

        subquestions: list[dict[str, str]] = []
        for sub_index, raw_subquestion in enumerate(raw_subquestions):
            if not isinstance(raw_subquestion, dict):
                raise HTTPException(status_code=502, detail="Groq returned an invalid subquestion.")
            title = str(raw_subquestion.get("title") or "").strip()
            text = str(raw_subquestion.get("text") or "").strip()
            if not title or not text or len(title) > 180 or len(text) > 1200:
                raise HTTPException(status_code=502, detail="Groq returned incomplete assessment text.")
            subquestions.append({
                "id": f"{topic_id}-{'MAIN' if sub_index == 0 else 'SUB1'}",
                "difficulty": default_difficulty,
                "expectedTime": "7–10 minutes" if default_difficulty == "Medium" else "3–5 minutes",
                "title": title,
                "text": text,
            })

        normalized.append({
            "id": topic_id,
            "topic": topic,
            "category": category,
            "subquestions": subquestions,
        })
    return normalized


def generate_groq_questions(participant: Participant) -> list[dict[str, Any]]:
    system_message = (
        "You generate assessment questions, not answers. Return only valid JSON with a top-level questions array "
        "containing exactly three objects in this order: coding and programming, logical reasoning, quantitative "
        "aptitude. Each object must have topic and exactly two subquestions. Each subquestion must have title and "
        "text. Make the main question solvable without external sources and make the second question a related "
        "reasoning, testing, or explanation task. Do not include solutions, answer keys, code, markdown, or extra keys."
    )
    user_message = (
        f"Create a balanced assessment for participant profile: age group={participant.age_group}; "
        f"domain={participant.domain}; AI familiarity={participant.ai_familiarity}. "
        "Use clear, unambiguous wording and ensure the two subquestions in each topic are related but distinct."
    )
    try:
        completion = groq_client().chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=2400,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content or ""
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Groq question generation failed")
        raise HTTPException(status_code=502, detail="Groq could not generate the assessment questions.") from exc
    return _normalize_generated_questions(content)


def authenticate_role(payload: RoleLogin, role: str) -> dict[str, Any]:
    if role == "admin":
        expected_username = ADMIN_USERNAME
        expected_password = ADMIN_PASSWORD_DIGEST
    elif role == "host":
        expected_username = HOST_USERNAME
        expected_password = HOST_PASSWORD_DIGEST
    else:
        expected_username = DASHBOARD_USERNAME
        expected_password = DASHBOARD_PASSWORD_DIGEST
    username_ok = secrets.compare_digest(payload.username, expected_username)
    password_ok = secrets.compare_digest(password_digest(payload.password), expected_password)
    if not (username_ok and password_ok):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=TOKEN_TTL_MINUTES)
    AUTH_TOKENS[token] = (role, expires_at)
    return {
        "success": True,
        "role": role,
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at.isoformat(),
    }


def prune_expired_auth_tokens() -> None:
    now = datetime.now(timezone.utc)
    with AUTH_LOCK:
        expired = [token for token, (_, expires_at) in AUTH_TOKENS.items() if now >= expires_at]
        for token in expired:
            AUTH_TOKENS.pop(token, None)


def login_key(request: Request, username: str) -> str:
    client_host = request.client.host if request.client else "unknown"
    return f"{client_host}:{username.strip().lower()}"


def login_is_rate_limited(key: str) -> bool:
    now = time.monotonic()
    with AUTH_LOCK:
        attempts = [timestamp for timestamp in LOGIN_FAILURES.get(key, []) if now - timestamp < LOGIN_FAILURE_WINDOW_SECONDS]
        LOGIN_FAILURES[key] = attempts
        return len(attempts) >= LOGIN_FAILURE_LIMIT


def record_login_failure(key: str) -> None:
    now = time.monotonic()
    with AUTH_LOCK:
        attempts = [timestamp for timestamp in LOGIN_FAILURES.get(key, []) if now - timestamp < LOGIN_FAILURE_WINDOW_SECONDS]
        attempts.append(now)
        LOGIN_FAILURES[key] = attempts


def clear_login_failures(key: str) -> None:
    with AUTH_LOCK:
        LOGIN_FAILURES.pop(key, None)


def authenticated_role(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    prune_expired_auth_tokens()
    if credentials is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    token_data = AUTH_TOKENS.get(credentials.credentials)
    if token_data is None:
        raise HTTPException(status_code=401, detail="Invalid access token")
    role, expires_at = token_data
    if datetime.now(timezone.utc) >= expires_at:
        AUTH_TOKENS.pop(credentials.credentials, None)
        raise HTTPException(status_code=401, detail="Access token expired")
    return role


def create_participant_token(participant_id: str, expires_at: datetime) -> str:
    payload = json.dumps(
        {"participant_id": participant_id, "exp": int(expires_at.timestamp())},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    encoded = base64.urlsafe_b64encode(payload).rstrip(b"=")
    signature = hmac.new(PARTICIPANT_TOKEN_SECRET.encode("utf-8"), encoded, hashlib.sha256).digest()
    encoded_signature = base64.urlsafe_b64encode(signature).rstrip(b"=")
    return f"{encoded.decode()}.{encoded_signature.decode()}"


def authenticated_participant(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Participant session token required")
    try:
        encoded, encoded_signature = credentials.credentials.split(".", 1)
        expected_signature = hmac.new(
            PARTICIPANT_TOKEN_SECRET.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256
        ).digest()
        supplied_signature = base64.urlsafe_b64decode(encoded_signature + "=" * (-len(encoded_signature) % 4))
        if not hmac.compare_digest(expected_signature, supplied_signature):
            raise ValueError("signature mismatch")
        payload_bytes = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        payload = json.loads(payload_bytes.decode("utf-8"))
        participant_id = str(payload["participant_id"])
        expires_at = datetime.fromtimestamp(int(payload["exp"]), timezone.utc)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(status_code=401, detail="Invalid participant session token")
    if datetime.now(timezone.utc) >= expires_at:
        raise HTTPException(status_code=401, detail="Participant session token expired")
    return participant_id


def _latest_assessment_started_at(participant_id: str) -> str | None:
    records = [
        row for row in storage.list_records("assessment_starts", 50_000)
        if str(row.get("participant_id", "")) == participant_id
    ]
    if not records:
        return None
    return str(records[0].get("assessment_started_at") or "") or None


def _validate_question_identity(question_id: str, task_number: int) -> None:
    expected_task = QUESTION_TASK_MAP.get(question_id)
    if expected_task is None or expected_task != task_number:
        raise HTTPException(status_code=422, detail="Unknown question or task mapping")


def _question_context(question_id: str, participant_id: str | None = None) -> dict[str, str]:
    if participant_id:
        session = SESSION_STATE.get(participant_id, {})
        generated_questions = session.get("generated_questions", [])
        if not generated_questions:
            generated_records = [
                row for row in storage.list_records("assessment_questions", 1000)
                if str(row.get("participant_id", "")) == participant_id
            ]
            if generated_records:
                try:
                    generated_questions = json.loads(str(generated_records[0].get("questions_json") or "[]"))
                except json.JSONDecodeError:
                    generated_questions = []
        for question in generated_questions:
            for subquestion in question.get("subquestions", []):
                if subquestion.get("id") == question_id:
                    return {
                        "category": str(question.get("category") or "").strip(),
                        "difficulty": str(subquestion.get("difficulty") or question.get("difficulty") or "Easy").strip(),
                        "answer_mode": str(
                            subquestion.get("answer_mode")
                            or question.get("answer_mode")
                            or ("code" if "coding" in str(question.get("category") or "").lower() else "technical")
                        ).strip(),
                        "title": str(subquestion.get("title") or "").strip(),
                        "text": str(subquestion.get("text") or "").strip(),
                    }
    context = QUESTION_CONTEXT.get(question_id)
    if context is None:
        raise HTTPException(status_code=422, detail="Unknown assessment question")
    return context


def _question_was_started(participant_id: str, question_id: str) -> bool:
    return any(
        str(row.get("participant_id", "")) == participant_id
        and str(row.get("question_id", "")) == question_id
        for row in storage.list_records("question_starts", 50_000)
    )


def _require_started_question(participant_id: str, question_id: str, task_number: int) -> None:
    _validate_question_identity(question_id, task_number)
    if not _question_was_started(participant_id, question_id):
        raise HTTPException(status_code=409, detail="Question must be started before recording data")


def _require_tracking_question(participant_id: str, question_id: str, task_number: int) -> None:
    """Reject stale tracking after an assessment has begun; preserve legacy calibration calls."""
    with SESSION_LOCK:
        assessment_started = bool(SESSION_STATE.get(participant_id, {}).get("assessment_started_at"))
    if assessment_started:
        _require_started_question(participant_id, question_id, task_number)


def active_participant(
    participant_id: str = Depends(authenticated_participant),
) -> str:
    """Require a valid token whose participant session has not ended."""
    with SESSION_LOCK:
        session = SESSION_STATE.get(participant_id)
        if session is None:
            if not storage.participant_exists(participant_id):
                raise HTTPException(status_code=401, detail="Invalid participant session token")
            completed = any(
                row.get("participant_id") == participant_id and row.get("event") == "completed"
                for row in storage.list_records("sessions", 50_000)
            )
            session = {
                "started_at": "",
                "status": "completed" if completed else "active",
                "assessment_started_at": _latest_assessment_started_at(participant_id),
            }
            SESSION_STATE[participant_id] = session
        assessment_started_at = session.get("assessment_started_at")
        if session.get("status") == "active" and assessment_started_at:
            try:
                started = datetime.fromisoformat(str(assessment_started_at).replace("Z", "+00:00"))
                if started.tzinfo is None:
                    started = started.replace(tzinfo=timezone.utc)
                if datetime.now(timezone.utc) >= started + timedelta(seconds=ASSESSMENT_LIMIT_SECONDS):
                    session["status"] = "expired"
            except (TypeError, ValueError):
                session["status"] = "expired"
        if session.get("status") != "active":
            detail = (
                "Participant session has ended"
                if session.get("status") == "completed"
                else "Participant assessment session is no longer active"
            )
            raise HTTPException(status_code=409, detail=detail)
    return participant_id


@app.post("/api/auth/admin/login")
def admin_login(payload: RoleLogin, request: Request) -> dict[str, Any]:
    key = login_key(request, payload.username)
    if login_is_rate_limited(key):
        raise HTTPException(status_code=429, detail="Too many failed login attempts. Try again later.")
    try:
        result = authenticate_role(payload, "admin")
    except HTTPException:
        record_login_failure(key)
        raise
    clear_login_failures(key)
    return result


@app.post("/api/auth/host/login")
def host_login(payload: RoleLogin, request: Request) -> dict[str, Any]:
    key = login_key(request, payload.username)
    if login_is_rate_limited(key):
        raise HTTPException(status_code=429, detail="Too many failed login attempts. Try again later.")
    try:
        result = authenticate_role(payload, "host")
    except HTTPException:
        record_login_failure(key)
        raise
    clear_login_failures(key)
    return result


@app.post("/api/auth/dashboard/login")
def dashboard_login(payload: RoleLogin, request: Request) -> dict[str, Any]:
    key = login_key(request, payload.username)
    if login_is_rate_limited(key):
        raise HTTPException(status_code=429, detail="Too many failed login attempts. Try again later.")
    try:
        result = authenticate_role(payload, "dashboard")
    except HTTPException:
        record_login_failure(key)
        raise
    clear_login_failures(key)
    return result


@app.get("/api/auth/me")
def auth_me(role: str = Depends(authenticated_role)) -> dict[str, Any]:
    return {"success": True, "role": role}


@app.post("/api/auth/logout")
def auth_logout(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    _role: str = Depends(authenticated_role),
) -> dict[str, Any]:
    AUTH_TOKENS.pop(credentials.credentials, None)
    return {"success": True}


@app.get("/", include_in_schema=False)
def frontend_index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/app.js", include_in_schema=False)
def frontend_javascript() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/styles.css", include_in_schema=False)
def frontend_styles() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/keyboard_tracker.js", include_in_schema=False)
def keyboard_tracker_javascript() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "keyboard_tracker.js", media_type="application/javascript", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/mouse_tracker.js", include_in_schema=False)
def mouse_tracker_javascript() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "mouse_tracker.js", media_type="application/javascript", headers={"Cache-Control": "no-store, no-cache, must-revalidate"})


@app.get("/assets/brain.glb", include_in_schema=False)
def brain_model_asset() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "assets" / "brain.glb", media_type="model/gltf-binary", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/health")
def health() -> dict[str, Any]:
    try:
        database_connected = storage.health_check()
    except Exception:
        database_connected = False
    return {
        "status": "ok" if database_connected else "degraded",
        "cognitive_load_formula": {
            "formula_version": "V1.0",
            "normalization_version": str((NORMALIZATION_PROFILE or {}).get("version", "missing")),
            "ready": NORMALIZATION_PROFILE is not None,
            "weights": {"eye": 0.25, "facial": 0.10, "keyboard": 0.15, "mouse": 0.10, "ai_interaction": 0.15, "nasa": 0.25},
            "description": "CL = 100 * (0.25E + 0.10F + 0.15K + 0.10M + 0.15A + 0.25N); score is valid only when the normalization profile and required components are available.",
        },
        "llm_providers": {
            "chatgpt_configured": bool(OPENAI_API_KEY),
            "ollama_configured": bool(OLLAMA_BASE_URL and OLLAMA_MODEL),
            "groq_configured": bool(GROQ_API_KEY),
        },
        "storage": storage.backend,
        "database_connected": database_connected,
        "timestamp": utc_now(),
    }


@app.post("/api/sessions/start")
def start_session(participant: Participant) -> dict[str, Any]:
    if not participant.participant_id:
        participant = participant.model_copy(update={"participant_id": storage.next_participant_id()})
    if storage.participant_exists(participant.participant_id):
        raise HTTPException(status_code=409, detail="Participant ID already exists")
    received_at = utc_now()
    storage.append(
        "participants.csv",
        [
            "participant_id",
            "full_name",
            "age_group",
            "domain",
            "ai_familiarity",
            "received_at",
        ],
        {**participant.model_dump(), "received_at": received_at},
    )
    storage.append(
        "sessions.csv",
        [
            "participant_id",
            "event",
            "session_started_at",
            "session_ended_at",
            "ended_early",
            "overall_paas_rating",
            "answer_count",
            "duration_seconds",
            "interaction_summary",
            "received_at",
        ],
        {
            "participant_id": participant.participant_id,
            "event": "started",
            "session_started_at": received_at,
            "duration_seconds": 0,
            "received_at": received_at,
        },
    )
    with SESSION_LOCK:
        SESSION_STATE[participant.participant_id] = {
            "started_at": received_at,
            "status": "active",
        }
    expires_at = datetime.now(timezone.utc) + timedelta(minutes=TOKEN_TTL_MINUTES)
    token = create_participant_token(participant.participant_id, expires_at)
    return {
        "success": True,
        "participant_id": participant.participant_id,
        "participant_session_token": token,
        "expires_at": expires_at.isoformat(),
    }


@app.post("/api/sessions/assessment-start")
def start_assessment(
    payload: AssessmentStart,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the requested assessment")
    with SESSION_LOCK:
        existing_session = SESSION_STATE.get(authenticated_id, {})
        if existing_session.get("assessment_started_at"):
            raise HTTPException(status_code=409, detail="Assessment has already started")
    server_assessment_started_at = utc_now()
    storage.append(
        "assessment_starts.csv",
        [
            "participant_id",
            "assessment_started_at",
            "camera_permission",
            "calibration_status",
            "received_at",
        ],
        {
            **payload.model_dump(),
            "assessment_started_at": server_assessment_started_at,
            "received_at": server_assessment_started_at,
        },
    )
    with SESSION_LOCK:
        session = SESSION_STATE.setdefault(authenticated_id, {"started_at": "", "status": "active"})
        session["assessment_started_at"] = server_assessment_started_at
    return {"success": True, "assessment_started_at": server_assessment_started_at}


@app.post("/api/questions/generate", response_model=GeneratedQuestionSet)
def generate_questions(
    payload: Participant,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match question generation request")
    questions = generate_groq_questions(payload)
    generated_at = utc_now()
    storage.append(
        "assessment_questions.csv",
        ["participant_id", "questions_json", "generated_by", "generated_at"],
        {
            "participant_id": authenticated_id,
            "questions_json": questions,
            "generated_by": "Groq",
            "generated_at": generated_at,
        },
    )
    with SESSION_LOCK:
        session = SESSION_STATE.setdefault(authenticated_id, {"started_at": "", "status": "active"})
        session["generated_questions"] = questions
    return {"questions": questions, "generated_by": "Groq"}


@app.post("/api/questions/start")
def start_question(
    payload: QuestionStart,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the requested question")
    with SESSION_LOCK:
        session = SESSION_STATE.get(authenticated_id, {})
        if not session.get("assessment_started_at"):
            raise HTTPException(status_code=409, detail="Assessment must be started before a question")
    _validate_question_identity(payload.question_id, payload.question_number)
    storage.append(
        "question_starts.csv",
        [
            "participant_id",
            "topic_id",
            "question_id",
            "task_name",
            "question_number",
            "subquestion_number",
            "question_part",
            "llm",
            "trial_number",
            "started_at",
            "received_at",
        ],
        {**payload.model_dump(), "received_at": utc_now()},
    )
    return {"success": True, "question_id": payload.question_id}


@app.post("/api/eye-tracking/frame")
def analyze_eye_tracking(
    payload: VisionFrame,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    """Persist pupil and eye metrics."""
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the requested record")
    if payload.question_id:
        _require_tracking_question(authenticated_id, payload.question_id, payload.task_number)
    try:
        metrics = eye_tracking_analyzer.analyze_eye_frame(
            payload.participant_id, payload.image, payload.calibration_point,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Eye-tracking dependencies are not installed") from exc
    record = {
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
        "task_number": payload.task_number,
        "captured_at": payload.captured_at,
        "received_at": utc_now(),
    }
    # Keep live metrics in the response, but persist only the factors exposed
    # by the Admin Eye Tracking table. Raw pupil coordinates, calibration
    # state, and internal analyzer counters are not stored.
    for field in EYE_TRACKING_STORAGE_FIELDS:
        record[field] = metrics.get(field, "")
    # Preserve compatibility with older calibration clients without allowing
    # the current frontend to persist calibration data.
    if payload.calibration_point is not None:
        record["pupils_detected"] = metrics.get("pupils_detected", "")
        record["calibration_point"] = payload.calibration_point
        record["calibration_target_x"] = payload.calibration_target_x if payload.calibration_target_x is not None else ""
        record["calibration_target_y"] = payload.calibration_target_y if payload.calibration_target_y is not None else ""
    # Frame-level Eye metrics are returned to the browser. The synchronized
    # assessment pipeline sends persist=False so raw Eye frames are not stored;
    # they are aggregated with Facial results into one camera row per second.
    # persist=True remains available for older/calibration clients.
    if payload.persist or metrics.get("blinked"):
        append_tracking("eye_tracking", "sample", record)

    return {"success": True, "metrics": metrics}


@app.post("/api/facial-expression/frame")
def analyze_facial_expression(
    payload: FacialExpressionFrame,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    """Process one selected frame and persist completed aggregate events."""

    if payload.participant_id != authenticated_id:
        raise HTTPException(
            status_code=403,
            detail="Participant token does not match the requested record",
        )
    _require_tracking_question(authenticated_id, payload.question_id, payload.task_number)

    try:
        result = facial_expression_service.process_frame(
            participant_id=payload.participant_id,
            question_id=payload.question_id,
            task_number=payload.task_number,

            frame_id=payload.frame_id,
            elapsed_ms=payload.elapsed_ms,
            elapsed_second=payload.elapsed_second,

            image_data_url=payload.image,
        )
        saved_events = persist_facial_events(
            participant_id=payload.participant_id,
            question_id=payload.question_id,
            task_number=payload.task_number,
            captured_at=payload.captured_at,
            events=result.get("storage_events", []),
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (ImportError, OSError, RuntimeError):
        return {
            "success": True,
            "participant_id": payload.participant_id,
            "question_id": payload.question_id,
            "frame_id": payload.frame_id,
            "elapsed_ms": payload.elapsed_ms,
            "elapsed_second": payload.elapsed_second,
            "captured_at": payload.captured_at,
            "frame_result": {
                "face_detected": False,
                "emotion": "unknown",
                "model_confidence": 0.0,
                "scores": {},
                "inference_ms": 0.0,
                "processing_ms": 0.0,
                "reason": "Facial-expression model is unavailable or disabled",
            },
            "completed_second": None,
            "saved_events": 0,
        }

    return {
    "success": True,

    "participant_id":
        payload.participant_id,

    "question_id":
        payload.question_id,

    "frame_id":
        payload.frame_id,

    "elapsed_ms":
        payload.elapsed_ms,

    "elapsed_second":
        payload.elapsed_second,

    "captured_at":
        payload.captured_at,

    "frame_result":
        result.get(
            "frame_result",
            {},
        ),

    "completed_second": result.get("completed_second"),

    "saved_events": saved_events,
     }


@app.post("/api/camera-tracking/second")
def save_camera_second_summary(
    payload: CameraSecondSummary,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    """Persist one synchronized Eye + Facial summary row per elapsed second."""

    if payload.participant_id != authenticated_id:
        raise HTTPException(
            status_code=403,
            detail="Participant token does not match the requested record",
        )
    _require_tracking_question(authenticated_id, payload.question_id, payload.task_number)

    record = {
        **payload.model_dump(),
        "received_at": utc_now(),
    }

    append_tracking(
        "camera_tracking",
        "second",
        record,
    )
    merge_multimodal_second(
        payload.participant_id,
        payload.question_id,
        payload.task_number,
        payload.elapsed_second,
        payload.model_dump(),
        "camera",
    )

    return {
        "success": True,
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
        "elapsed_second": payload.elapsed_second,
        "frame_count": payload.frame_count,
    }


@app.post("/api/behavior-tracking/second")
def save_behavior_second_summary(
    payload: BehaviorSecondSummary,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    """Persist one keyboard + mouse + prompt summary row per elapsed second."""

    if payload.participant_id != authenticated_id:
        raise HTTPException(
            status_code=403,
            detail="Participant token does not match the requested record",
        )
    _require_tracking_question(authenticated_id, payload.question_id, payload.task_number)

    record = {
        **payload.model_dump(),
        "received_at": utc_now(),
    }

    append_tracking(
        "behavior_tracking",
        "second",
        record,
    )
    merge_multimodal_second(
        payload.participant_id,
        payload.question_id,
        payload.task_number,
        payload.elapsed_second,
        payload.model_dump(),
        "behavior",
    )

    return {
        "success": True,
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
        "elapsed_second": payload.elapsed_second,
    }


@app.post("/api/multimodal-tracking/second")
def save_multimodal_second_summary(
    payload: MultimodalSecondSummary,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    """Persist one final multimodal row for an elapsed second."""

    if payload.participant_id != authenticated_id:
        raise HTTPException(
            status_code=403,
            detail="Participant token does not match the requested record",
        )
    _require_tracking_question(authenticated_id, payload.question_id, payload.task_number)

    if payload.camera is None and payload.behavior is None:
        raise HTTPException(
            status_code=400,
            detail="At least one second-level tracking summary is required",
        )

    if payload.camera is not None:
        camera = payload.camera
        if (
            camera.participant_id != payload.participant_id
            or camera.question_id != payload.question_id
            or camera.task_number != payload.task_number
            or camera.elapsed_second != payload.elapsed_second
        ):
            raise HTTPException(
                status_code=400,
                detail="Camera summary does not match the multimodal second key",
            )

    if payload.behavior is not None:
        behavior = payload.behavior
        if (
            behavior.participant_id != payload.participant_id
            or behavior.question_id != payload.question_id
            or behavior.task_number != payload.task_number
            or behavior.elapsed_second != payload.elapsed_second
        ):
            raise HTTPException(
                status_code=400,
                detail="Behavior summary does not match the multimodal second key",
            )

    # Each modality may arrive at a different time. Merge each supplied
    # component into the same canonical row so a late component cannot erase
    # the component that arrived first.
    if payload.camera is not None:
        merge_multimodal_second(
            payload.participant_id,
            payload.question_id,
            payload.task_number,
            payload.elapsed_second,
            payload.camera.model_dump(),
            "camera",
        )
    if payload.behavior is not None:
        merge_multimodal_second(
            payload.participant_id,
            payload.question_id,
            payload.task_number,
            payload.elapsed_second,
            payload.behavior.model_dump(),
            "behavior",
        )

    return {
        "success": True,
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
        "elapsed_second": payload.elapsed_second,
        "camera_available": payload.camera is not None,
        "behavior_available": payload.behavior is not None,
    }


@app.put("/api/keyboard")
def save_keyboard_measurement(
    payload: KeyboardMeasurement,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the requested record")
    _require_tracking_question(authenticated_id, payload.question_id, 1)
    record = payload.model_dump()
    # Remove the legacy high-volume cursor coordinate payload even if an old
    # browser sends it as an extra field.
    record.pop("cursor_samples", None)
    upsert_tracking(
        "keyboard_tracking", "summary",
        record,
    )
    return {
        "success": True,
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
    }


@app.put("/api/mouse")
def save_mouse_cursor_measurement(
    payload: MouseCursorMeasurement,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the requested record")
    _require_tracking_question(authenticated_id, payload.question_id, 1)
    record = payload.model_dump()
    upsert_tracking(
        "mouse_tracking", "summary",
        record,
    )
    return {
        "success": True,
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
    }


@app.get("/api/dashboard/overview")
def dashboard_overview(role: str = Depends(authenticated_role)) -> dict[str, Any]:
    participants = storage.list_records("participants", 2000)
    answers = storage.list_records("answers", 5000)
    sessions = storage.list_records("sessions", 5000)
    chats = storage.list_records("chat_logs", 5000)
    tracking = storage.list_records("tracking_data", 20_000)
    keyboard = [row for row in tracking if row.get("component_type") == "keyboard_tracking"]
    eye = [row for row in tracking if row.get("component_type") == "eye_tracking"]
    facial_expression = [row for row in tracking if row.get("component_type") == "facial_expression"]
    mouse_cursor = [row for row in tracking if row.get("component_type") == "mouse_tracking"]
    multimodal_seconds = [
        row for row in tracking
        if (
            row.get("component_type") == "multimodal_tracking"
            and row.get("record_kind") == "second"
        )
    ]
    question_summaries = [
        row for row in tracking
        if (
            row.get("component_type") == "question_tracking"
            and row.get("record_kind") == "summary"
        )
    ]
    participant_map = {row.get("participant_id"): row for row in participants}
    answer_counts: dict[str, int] = {}
    answer_duration_totals: dict[str, float] = {}
    paas_totals: dict[str, float] = {}
    llm_usage: dict[str, int] = {}
    for answer in answers:
        participant_id = str(answer.get("participant_id", ""))
        answer_counts[participant_id] = answer_counts.get(participant_id, 0) + 1
        try:
            answer_duration_totals[participant_id] = answer_duration_totals.get(participant_id, 0) + float(answer.get("duration_seconds", 0) or 0)
            paas_totals[participant_id] = paas_totals.get(participant_id, 0) + float(answer.get("paas_rating", 0) or 0)
        except (TypeError, ValueError):
            pass
        llm = str(answer.get("llm", "Unknown") or "Unknown")
        llm_usage[llm] = llm_usage.get(llm, 0) + 1

    completed_session_by_participant: dict[str, dict[str, Any]] = {}
    for session in sessions:
        if session.get("event") == "completed":
            completed_session_by_participant[str(session.get("participant_id", ""))] = session

    def elapsed_seconds(start_value: Any, end_value: Any) -> int:
        try:
            start = datetime.fromisoformat(str(start_value).replace("Z", "+00:00"))
            end = datetime.fromisoformat(str(end_value).replace("Z", "+00:00"))
            return max(0, int((end - start).total_seconds()))
        except (TypeError, ValueError):
            return 0

    live = []
    for participant in participants:
        participant_id = str(participant.get("participant_id", ""))
        completed_session = completed_session_by_participant.get(participant_id, {})
        live.append({
            "participant_id": participant_id,
            "full_name": participant.get("full_name", "Unknown participant"),
            "domain": participant.get("domain", ""),
            "status": "completed" if completed_session else "not started",
            "progress_percent": 100.0 if completed_session else 0.0,
            "answers_submitted": answer_counts.get(participant_id, 0),
            "alerts": [],
            "agent_reports": [],
        })

    stored_results = []
    for participant in participants:
        participant_id = str(participant.get("participant_id", ""))
        count = answer_counts.get(participant_id, 0)
        completed_session = completed_session_by_participant.get(participant_id, {})
        session_start = completed_session.get("session_started_at") or participant.get("received_at", "")
        session_end = completed_session.get("session_ended_at", "")
        session_status = "ended" if completed_session else "not started"
        stored_duration = completed_session.get("duration_seconds")
        time_spent_seconds = (
            int(stored_duration)
            if stored_duration not in (None, "")
            else elapsed_seconds(session_start, session_end)
            if session_end
            else 0
        )
        stored_results.append({
            "participant_id": participant_id,
            "full_name": participant.get("full_name", "Unknown participant"),
            "age_group": participant.get("age_group", ""),
            "domain": participant.get("domain", ""),
            "ai_familiarity": participant.get("ai_familiarity", ""),
            "session_status": session_status,
            "progress_percent": 100.0 if completed_session else 0.0,
            "answers_submitted": count,
            "time_spent_seconds": time_spent_seconds,
            "time_spent_minutes": round(time_spent_seconds / 60, 1),
        })
    return {
        "success": True,
        "role": role,
        "tracking_scope": ["eye", "facial", "mouse", "keyboard", "prompting"],
        "summary": {
            "total_participants": len(participants),
            "answers_submitted": len(answers),
            "sessions_recorded": len(sessions),
            "completed_sessions": len(completed_session_by_participant),
            "chat_messages": len(chats),
            "keyboard_records": len(keyboard),
            "eye_tracking_records": len(eye),
            "facial_expression_records": len(facial_expression),
            "mouse_cursor_records": len(mouse_cursor),
            "multimodal_second_rows": len(multimodal_seconds),
            "question_summary_rows": len(question_summaries),
        },
        "participants": live if role == "admin" else [
            {
                "participant_id": item.get("participant_id", ""),
                "question_id": item.get("question_id", ""),
                "status": item.get("status", ""),
                "progress_percent": item.get("progress_percent", 0),
                "session_duration_seconds": item.get("session_duration_seconds", 0),
            }
            for item in live
        ],
        "stored_results": stored_results if role in {"admin", "dashboard"} else [],
        "analytics": {
            "llm_usage": llm_usage,
            "component_totals": {
                "Eye tracking": len(eye),
                "Facial expression": len(facial_expression),
                "Mouse & cursor tracking": len(mouse_cursor),
                "Keyboard tracking": len(keyboard),
                "Multimodal seconds": len(multimodal_seconds),
                "Question summaries": len(question_summaries),
            },
        } if role in {"admin", "dashboard"} else {},
    }


@app.get("/api/dashboard/participant/{participant_id}")
def dashboard_participant_detail(
    participant_id: str,
    role: str = Depends(authenticated_role),
) -> dict[str, Any]:
    if role not in {"admin", "dashboard"}:
        raise HTTPException(status_code=403, detail="Dashboard access required")

    participant = next(
        (
            row
            for row in storage.list_records("participants", 50_000)
            if str(row.get("participant_id", "")) == participant_id
        ),
        None,
    )
    if participant is None:
        raise HTTPException(status_code=404, detail="Participant not found")

    sessions = [
        row for row in storage.list_records("sessions", 50_000)
        if str(row.get("participant_id", "")) == participant_id
    ]
    answers = [
        row for row in storage.list_records("answers", 50_000)
        if str(row.get("participant_id", "")) == participant_id
    ]
    tracking = [
        row for row in storage.list_records("tracking_data", 100_000)
        if str(row.get("participant_id", "")) == participant_id
    ]
    nasa_tlx = [
        row for row in storage.list_records("nasa_tlx", 100)
        if str(row.get("participant_id", "")) == participant_id
    ]
    question_ratings = [
        row for row in storage.list_records("question_ratings", 100)
        if str(row.get("participant_id", "")) == participant_id
    ]
    component_counts: dict[str, int] = {}
    for row in tracking:
        component = str(row.get("component_type", "unknown") or "unknown")
        component_counts[component] = component_counts.get(component, 0) + 1

    return {
        "success": True,
        "participant": participant,
        "sessions": sessions,
        "answers": answers,
        "nasa_tlx": nasa_tlx,
        "question_ratings": question_ratings,
        "tracking_summary": component_counts,
    }


def build_dataset_validation_report() -> dict[str, Any]:
    """Validate the final second-level and question-level ML datasets."""

    participants = storage.list_records(
        "participants",
        50_000,
    )

    tracking_rows = storage.list_records(
        "tracking_data",
        100_000,
    )

    second_rows = [
        row
        for row in tracking_rows
        if (
            row.get("component_type") == "multimodal_tracking"
            and row.get("record_kind") == "second"
        )
    ]

    question_rows = [
        row
        for row in tracking_rows
        if (
            row.get("component_type") == "question_tracking"
            and row.get("record_kind") == "summary"
        )
    ]

    # Duplicate second key:
    # participant_id + question_id + elapsed_second.
    second_key_counts: dict[tuple[str, str, int], int] = {}

    for row in second_rows:
        key = (
            str(row.get("participant_id") or ""),
            str(row.get("question_id") or ""),
            tracking_int(row.get("elapsed_second")),
        )
        second_key_counts[key] = second_key_counts.get(key, 0) + 1

    duplicate_second_rows = sum(
        count - 1
        for count in second_key_counts.values()
        if count > 1
    )

    # One question-level row per participant + question.
    question_key_counts: dict[tuple[str, str], int] = {}

    for row in question_rows:
        key = (
            str(row.get("participant_id") or ""),
            str(row.get("question_id") or ""),
        )
        question_key_counts[key] = question_key_counts.get(key, 0) + 1

    duplicate_question_rows = sum(
        count - 1
        for count in question_key_counts.values()
        if count > 1
    )

    all_final_rows = second_rows + question_rows

    missing_participant_ids = sum(
        not str(row.get("participant_id") or "").strip()
        for row in all_final_rows
    )

    missing_question_ids = sum(
        not str(row.get("question_id") or "").strip()
        for row in all_final_rows
    )

    invalid_elapsed_seconds = sum(
        tracking_int(row.get("elapsed_second")) < 1
        for row in second_rows
    )

    second_ratio_fields = (
        "eye_face_detected_ratio",
        "facial_face_detected_ratio",
        "angry_ratio",
        "disgust_ratio",
        "fearful_ratio",
        "happy_ratio",
        "neutral_ratio",
        "sad_ratio",
        "surprised_ratio",
    )

    question_ratio_fields = (
        "camera_available_ratio",
        "behavior_available_ratio",
        "face_detected_ratio",
        "angry_ratio",
        "disgust_ratio",
        "fearful_ratio",
        "happy_ratio",
        "neutral_ratio",
        "sad_ratio",
        "surprised_ratio",
        "backspace_rate",
        "typing_active_ratio",
        "mouse_active_ratio",
    )

    invalid_ratios = 0

    for row in second_rows:
        for field in second_ratio_fields:
            value = tracking_float(row.get(field))
            if value < 0.0 or value > 1.0:
                invalid_ratios += 1

    for row in question_rows:
        for field in question_ratio_fields:
            value = tracking_float(row.get(field))
            if value < 0.0 or value > 1.0:
                invalid_ratios += 1

    # The seven facial class ratios should sum to ~1 whenever
    # at least one valid facial-expression result exists.
    emotion_ratio_fields = (
        "angry_ratio",
        "disgust_ratio",
        "fearful_ratio",
        "happy_ratio",
        "neutral_ratio",
        "sad_ratio",
        "surprised_ratio",
    )

    invalid_emotion_ratio_sums = 0

    for row in second_rows + question_rows:
        ratios = [
            tracking_float(row.get(field))
            for field in emotion_ratio_fields
        ]
        ratio_sum = sum(ratios)

        if ratio_sum > 0 and abs(ratio_sum - 1.0) > 0.05:
            invalid_emotion_ratio_sums += 1

    nonnegative_second_fields = (
        "frame_count", "paired_frame_count",
        "eye_sample_count", "gaze_change_count",
        "saccade_count", "blink_events", "blink_count_end",
        "mean_blink_latency_ms",
        "facial_sample_count", "emotion_change_count",
        "keypress_count", "backspace_count",
        "thinking_pause_seconds",
        "mouse_move_count", "cursor_distance_px",
        "scroll_up_count", "scroll_down_count", "scroll_count",
        "prompt_length_words", "prompt_count_so_far",
        "time_since_last_prompt_seconds",
    )

    nonnegative_question_fields = (
        "seconds_recorded", "duration_seconds",
        "total_eye_samples", "total_gaze_changes",
        "total_saccades", "total_blink_events",
        "mean_blink_latency_ms",
        "total_facial_samples", "total_emotion_changes",
        "dominant_emotion_transition_count",
        "total_keypresses", "total_backspaces",
        "typing_active_seconds", "thinking_pause_count",
        "mean_thinking_pause_seconds", "max_thinking_pause_seconds",
        "total_mouse_moves", "total_cursor_distance_px",
        "total_scroll_up", "total_scroll_down", "total_scroll_count",
        "mouse_active_seconds",
        "total_prompts", "prompt_sent_seconds",
        "average_prompt_length_words", "max_prompt_length_words",
        "time_to_first_prompt_seconds",
        "average_time_between_prompts_seconds",
        "positive_prompt_count", "neutral_prompt_count",
        "negative_prompt_count",
    )

    negative_feature_values = 0

    for row in second_rows:
        for field in nonnegative_second_fields:
            if tracking_float(row.get(field)) < 0:
                negative_feature_values += 1

    for row in question_rows:
        for field in nonnegative_question_fields:
            if tracking_float(row.get(field)) < 0:
                negative_feature_values += 1

    # Prompt consistency:
    # no prompt -> sentiment must be none/blank;
    # prompt -> non-empty length and valid sentiment.
    invalid_prompt_rows = 0

    for row in second_rows:
        prompt_sent = tracking_bool(
            row.get("prompt_sent")
        )

        prompt_length = tracking_int(
            row.get("prompt_length_words")
        )

        sentiment = str(
            row.get("prompt_sentiment") or "none"
        ).strip().lower()

        if prompt_sent:
            if (
                prompt_length < 1
                or sentiment not in {
                    "positive",
                    "neutral",
                    "negative",
                }
            ):
                invalid_prompt_rows += 1
        elif sentiment not in {"", "none"}:
            invalid_prompt_rows += 1

    invalid_workload_ratings = 0
    invalid_cognitive_loads = 0

    nasa_fields = (
        "mental_demand",
        "physical_demand",
        "temporal_demand",
        "performance",
        "effort",
        "frustration",
    )

    for row in question_rows:
        has_nasa = all(row.get(f) not in (None, "") for f in nasa_fields)
        if has_nasa:
            try:
                vals = [tracking_float(row.get(f)) for f in nasa_fields]
                if any(not (1.0 <= v <= 10.0) for v in vals):
                    invalid_workload_ratings += 1
                else:
                    expected_score = round(sum(vals) / 6.0, 6)
                    cog_val = row.get("cognitive_load")
                    if cog_val not in (None, ""):
                        try:
                            cog_num = tracking_float(cog_val)
                            if abs(cog_num - expected_score) > 1e-5:
                                invalid_cognitive_loads += 1
                        except (ValueError, TypeError):
                            invalid_cognitive_loads += 1
            except (ValueError, TypeError):
                invalid_workload_ratings += 1

    camera_missing_seconds = sum(
        not tracking_bool(row.get("camera_available"))
        for row in second_rows
    )

    behavior_missing_seconds = sum(
        not tracking_bool(row.get("behavior_available"))
        for row in second_rows
    )

    critical_error_count = sum((
        duplicate_second_rows,
        duplicate_question_rows,
        missing_participant_ids,
        missing_question_ids,
        invalid_elapsed_seconds,
        invalid_ratios,
        invalid_emotion_ratio_sums,
        negative_feature_values,
        invalid_prompt_rows,
        invalid_workload_ratings,
        invalid_cognitive_loads,
    ))

    return {
        "status": "PASS" if critical_error_count == 0 else "FAIL",
        "participants": len(participants),
        "second_level_rows": len(second_rows),
        "question_level_rows": len(question_rows),

        "duplicate_second_rows": duplicate_second_rows,
        "duplicate_question_rows": duplicate_question_rows,
        "missing_participant_ids": missing_participant_ids,
        "missing_question_ids": missing_question_ids,
        "invalid_elapsed_seconds": invalid_elapsed_seconds,
        "invalid_ratios": invalid_ratios,
        "invalid_emotion_ratio_sums": invalid_emotion_ratio_sums,
        "negative_feature_values": negative_feature_values,
        "invalid_prompt_rows": invalid_prompt_rows,
        "invalid_workload_ratings": invalid_workload_ratings,
        "invalid_cognitive_loads": invalid_cognitive_loads,

        # Availability is useful as a warning but does not fail validation.
        "camera_missing_seconds": camera_missing_seconds,
        "behavior_missing_seconds": behavior_missing_seconds,

        "critical_error_count": critical_error_count,
    }


@app.get("/api/admin/validation")
def admin_dataset_validation(
    role: str = Depends(authenticated_role),
) -> dict[str, Any]:
    if role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Administrator access required",
        )

    return {
        "success": True,
        "validation": build_dataset_validation_report(),
    }


def build_prompt_tracking_summary() -> list[dict[str, Any]]:
    participants = {
        str(row.get("participant_id")): str(row.get("full_name") or row.get("participant_id") or "Unknown")
        for row in storage.list_records("participants", 50_000)
    }
    rows = [
        row for row in storage.list_records("chat_logs", 50_000)
        if str(row.get("role", "")).lower() == "user"
    ]
    assistants = {
        str(row.get("prompt_id")): row
        for row in storage.list_records("chat_logs", 50_000)
        if str(row.get("role", "")).lower() == "assistant" and row.get("prompt_id")
    }
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (str(row.get("participant_id", "")), str(row.get("task_name") or row.get("question_id") or "Unknown task"))
        grouped.setdefault(key, []).append(row)

    summary = []
    for (participant_id, task_name), prompts in grouped.items():
        prompts.sort(key=lambda row: str(row.get("prompt_timestamp") or row.get("timestamp") or ""))
        # Recalculate from the stored prompt text so older rows created by the
        # previous tiny exact-word scorer are corrected in the Admin view.
        sentiments = [analyze_prompt_sentiment(str(row.get("message") or "")) for row in prompts]
        sentiment_counts = {label: sentiments.count(label) for label in ("Positive", "Neutral", "Negative")}
        lengths = [len(str(row.get("message") or "").split()) for row in prompts]
        successful = sum(1 for row in prompts if row.get("prompt_id") and str(row.get("prompt_id")) in assistants)
        summary.append({
            "participant_name": participants.get(participant_id, participant_id or "Unknown"),
            "task_name": task_name,
            "total_prompt_attempt": len(prompts),
            "successful_attempt_number": successful,
            "sentiment_progress": f"Positive {sentiment_counts['Positive']} | Neutral {sentiment_counts['Neutral']} | Negative {sentiment_counts['Negative']}",
            "average_prompt_length_words": round(sum(lengths) / len(lengths), 1) if lengths else 0,
            "final_prompt": str(prompts[-1].get("message") or ""),
        })
    return summary


PROMPT_TRACKING_FIELDS = (
    "participant_name",
    "task_name",
    "total_prompt_attempt",
    "successful_attempt_number",
    "sentiment_progress",
    "average_prompt_length_words",
    "final_prompt",
)


def persist_prompt_tracking_summaries() -> list[dict[str, Any]]:
    """Materialize prompt summaries in PostgreSQL for Admin and CSV use."""
    summaries = build_prompt_tracking_summary()
    for summary in summaries:
        unified = unified_tracking_record("prompt_tracking", "summary", summary)
        storage.upsert(
            "tracking_data",
            list(unified),
            unified,
            ("component_type", "record_kind", "participant_name", "task_name"),
        )
    return summaries


@app.get("/api/admin/data/{dataset}")
def admin_tracking_data(dataset: str, role: str = Depends(authenticated_role)) -> dict[str, Any]:
    if role != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    config = {
        "participants": ("Participant Profiles", "participants", ("participant_id", "full_name", "age_group", "domain", "ai_familiarity", "received_at")),
        "tracking": ("Unified Tracking Data", "tracking_data", ()),
        "eye-tracking": ("Eye Tracking", "eye_tracking", ("participant_id", "task_number", "captured_at", "direction", "saccade", "blinked", "blink_count", "blink_latency_ms", "ear", "perclos", "fatigue", "head_pitch", "head_yaw", "tracking_confidence")),
        "facial-expression": ("Facial Expression", "facial_expression", ("participant_id", "question_id", "task_number", "elapsed_second", "emotion", "confidence", "average_model_confidence", "valid_frames", "total_frames", "expected_frames", "record_reason", "previous_emotion", "segment_start_second", "segment_end_second", "previous_segment_start_second", "previous_segment_end_second", "emotion_changed", "tie_break_reason", "result_status", "captured_at", "received_at")),
        "keyboard": ("Keyboard Tracking", "keyboard_tracking", ("participant_id", "question_id", "question_category", "backspace_count", "backspace_time_seconds", "thinking_pause_seconds", "is_final")),
        "mouse": ("Mouse & Cursor Tracking", "mouse_tracking", ("participant_id", "question_id", "question_category", "scroll_up_count", "scroll_down_count", "scroll_timestep_count", "scroll_event_timestamps", "mouse_move_count", "cursor_distance_px")),
        "prompt-tracking": ("Prompt Tracking", "prompt_tracking", ("participant_name", "task_name", "total_prompt_attempt", "successful_attempt_number", "sentiment_progress", "average_prompt_length_words", "final_prompt")),
        "multimodal-second": (
            "Multimodal Second-Level Dataset",
            "multimodal_tracking",
            MULTIMODAL_SECOND_EXPORT_FIELDS,
        ),
        "question-features": (
            "Question-Level Feature Dataset",
            "question_tracking",
            QUESTION_LEVEL_EXPORT_FIELDS,
        ),
        "nasa-tlx": (
            "NASA-TLX Workload Ratings",
            "nasa_tlx",
            ("participant_id", "session_started_at", "session_ended_at", "mental_demand", "physical_demand", "temporal_demand", "performance", "effort", "frustration", "overall_score", "received_at"),
        ),
        "question-component-scores": (
            "Question-Level Component Scores",
            "question_level_component_scores",
            QUESTION_LEVEL_COMPONENT_FIELDS,
        ),
        "session-cognitive-load": (
            "Session Cognitive Load Summary",
            "session_cognitive_load",
            SESSION_COGNITIVE_LOAD_FIELDS,
        ),
    }
    selected = config.get(dataset)
    if selected is None:
        raise HTTPException(status_code=404, detail="Unknown administrator dataset")
    title, component_type, fields = selected
    if dataset in ("nasa-tlx", "question-component-scores", "session-cognitive-load"):
        if dataset in ("question-component-scores", "session-cognitive-load"):
            rebuild_all_derived_cognitive_load_records()
        records = [
            {field: row.get(field, "") for field in fields}
            for row in storage.list_records(component_type, 50_000)
        ]
        return {"success": True, "dataset": dataset, "title": title, "records": records}
    if dataset == "prompt-tracking":
        persist_prompt_tracking_summaries()
        records = [
            {field: row.get(field, "") for field in PROMPT_TRACKING_FIELDS}
            for row in storage.list_records("tracking_data", 50_000)
            if row.get("component_type") == "prompt_tracking"
        ]
        return {
            "success": True,
            "dataset": dataset,
            "title": title,
            "records": records,
        }
    if dataset == "question-features":
        persist_question_tracking_summaries()
    if dataset == "facial-expression":
        backfill_facial_expression_table()
        return {
            "success": True,
            "dataset": dataset,
            "title": title,
            "records": [
                {field: row.get(field, "") for field in fields}
                for row in storage.list_records("facial_expression", 50_000)
            ],
        }
    records = []
    for row in storage.list_records("tracking_data", 50_000):
        if row.get("component_type") == component_type:
            records.append({field: row.get(field, "") for field in fields})
    if dataset == "participants":
        records = [
            {field: row.get(field, "") for field in fields}
            for row in storage.list_records("participants", 50_000)
        ]
        for record in records:
            digits = "".join(character for character in str(record.get("participant_id", "")) if character.isdigit())
            if digits:
                record["participant_number"] = int(digits)
        records.sort(key=lambda record: record.get("participant_number", 0))
    if dataset == "tracking":
        excluded = {"id", "tracking_key", "question_number", "left_click_count", "right_click_count", "middle_click_count", "save_reason"}
        records = [{key: value for key, value in row.items() if key not in excluded} for row in storage.list_records("tracking_data", 50_000)]
    return {"success": True, "dataset": dataset, "title": title, "records": records}


@app.get("/api/admin/exports/{export_name}.csv")
def download_tracking_export(
    export_name: str,
    role: str = Depends(authenticated_role),
) -> StreamingResponse:
    if role != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required")
    component_types = {
        "mouse": "mouse_tracking",
        "keyboard": "keyboard_tracking",
        "eye": "eye_tracking",
        "facial": "facial_expression",
        "multimodal-second-level": "multimodal_tracking",
        "question-level-features": "question_tracking",
    }
    direct_exports = {
        "nasa-tlx": ("nasa_tlx", ("participant_id", "session_started_at", "session_ended_at", "mental_demand", "physical_demand", "temporal_demand", "performance", "effort", "frustration", "overall_score", "received_at")),
        "question-level-component-scores": ("question_level_component_scores", QUESTION_LEVEL_COMPONENT_FIELDS),
        "question_level_component_scores": ("question_level_component_scores", QUESTION_LEVEL_COMPONENT_FIELDS),
        "session-cognitive-load": ("session_cognitive_load", SESSION_COGNITIVE_LOAD_FIELDS),
        "session_cognitive_load": ("session_cognitive_load", SESSION_COGNITIVE_LOAD_FIELDS),
    }
    if export_name in direct_exports:
        table, fields = direct_exports[export_name]
        if export_name in ("question-level-component-scores", "question_level_component_scores", "session-cognitive-load", "session_cognitive_load"):
            rebuild_all_derived_cognitive_load_records()
        rows = [{field: row.get(field, "") for field in fields} for row in storage.list_records(table, 100_000)]
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        response = StreamingResponse(iter([output.getvalue()]), media_type="text/csv; charset=utf-8")
        filename_map = {
            "question-level-component-scores": "question_level_component_scores.csv",
            "question_level_component_scores": "question_level_component_scores.csv",
            "session-cognitive-load": "session_cognitive_load.csv",
            "session_cognitive_load": "session_cognitive_load.csv",
        }
        fname = filename_map.get(export_name, f"cognitrack-{export_name}.csv")
        response.headers["Content-Disposition"] = f'attachment; filename="{fname}"'
        return response
    component_type = component_types.get(export_name)
    if export_name == "prompt":
        persist_prompt_tracking_summaries()
        source_rows = [
            row
            for row in storage.list_records("tracking_data", 100_000)
            if row.get("component_type") == "prompt_tracking"
        ]
    elif component_type is None:
        raise HTTPException(status_code=404, detail="Unknown tracking export")
    else:
        if export_name == "facial":
            backfill_facial_expression_table()
        if export_name == "question-level-features":
            persist_question_tracking_summaries()
        source_rows = (
            storage.list_records("facial_expression", 100_000)
            if export_name == "facial"
            else [
                row
                for row in storage.list_records("tracking_data", 100_000)
                if (
                    row.get("component_type") == component_type
                    and (
                        export_name not in {
                            "multimodal-second-level",
                            "question-level-features",
                        }
                        or (
                            export_name == "multimodal-second-level"
                            and row.get("record_kind") == "second"
                        )
                        or (
                            export_name == "question-level-features"
                            and row.get("record_kind") == "summary"
                        )
                    )
                )
            ]
        )
    field_map = {
        "keyboard": ("participant_id", "question_id", "question_category", "backspace_count", "backspace_time_seconds", "thinking_pause_seconds", "is_final"),
        "eye": ("participant_id", "task_number", "captured_at", "direction", "saccade", "blinked", "blink_count", "blink_latency_ms", "ear", "perclos", "fatigue", "head_pitch", "head_yaw", "tracking_confidence"),
        "facial": ("participant_id", "question_id", "task_number", "elapsed_second", "emotion", "confidence", "average_model_confidence", "valid_frames", "total_frames", "expected_frames", "record_reason", "previous_emotion", "segment_start_second", "segment_end_second", "previous_segment_start_second", "previous_segment_end_second", "emotion_changed", "tie_break_reason", "result_status", "captured_at", "received_at"),
        "mouse": ("participant_id", "question_id", "question_category", "scroll_up_count", "scroll_down_count", "scroll_timestep_count", "scroll_event_timestamps", "mouse_move_count", "cursor_distance_px"),
        "prompt": ("participant_name", "task_name", "total_prompt_attempt", "successful_attempt_number", "sentiment_progress", "average_prompt_length_words", "final_prompt"),
        "multimodal-second-level": MULTIMODAL_SECOND_EXPORT_FIELDS,
        "question-level-features": QUESTION_LEVEL_EXPORT_FIELDS,
    }
    rows = source_rows
    fields = field_map[export_name]
    rows = [{field: row.get(field, "") for field in fields} for row in rows]
    fieldnames = list(fields)
    output = io.StringIO(newline="")
    if fieldnames:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    response = StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv; charset=utf-8",
    )

    export_filenames = {
        "multimodal-second-level": "multimodal_second_level.csv",
        "question-level-features": "question_level_features.csv",
    }

    filename = export_filenames.get(
        export_name,
        f"cognitrack-{export_name}-tracking.csv",
    )

    response.headers["Content-Disposition"] = (
        f'attachment; filename="{filename}"'
    )

    return response


@app.post("/api/llm/chat/stream")
def chat_stream(
    payload: ChatRequest,
    authenticated_id: str = Depends(active_participant),
) -> StreamingResponse:
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the requested chat")
    _validate_question_identity(payload.question_id, payload.question_number)
    context = _question_context(payload.question_id)
    if not _question_was_started(authenticated_id, payload.question_id):
        raise HTTPException(status_code=409, detail="Question must be started before requesting guidance")
    request_time = utc_now()
    prompt_id = f"PROMPT-{uuid.uuid4().hex}"
    prompt_sentiment = analyze_prompt_sentiment(payload.message)
    model_name = {"chatgpt": OPENAI_MODEL, "ollama": OLLAMA_MODEL, "groq": GROQ_MODEL}.get(
        payload.provider.lower(), "unknown"
    )
    storage.append(
        "chat_logs.csv",
        [
            "participant_id", "topic_id", "question_id", "elapsed_second", "task_name", "question_number", "subquestion_number",
            "question_part", "trial_number", "selected_provider", "prompt_id", "sentiment_analysis",
            "prompt_timestamp", "role", "message", "model", "timestamp",
        ],
        {
            "participant_id": payload.participant_id, "topic_id": payload.topic_id,
            "question_id": payload.question_id, "elapsed_second": payload.elapsed_second, "task_name": payload.task_name, "question_number": payload.question_number,
            "subquestion_number": payload.subquestion_number, "question_part": payload.question_part,
            "trial_number": payload.trial_number, "selected_provider": payload.provider,
            "prompt_id": prompt_id, "sentiment_analysis": prompt_sentiment,
            "prompt_timestamp": request_time, "role": "user", "message": payload.message,
            "model": model_name, "timestamp": request_time,
        },
    )
    messages = [{
        "role": "system",
        "content": (
            "You are a Socratic assessment tutor. The following task context is authoritative and must be used; "
            "do not substitute another task, search result, or remembered example. Give the participant a solution "
            "path: clarify the goal, list reasoning steps, identify relevant conditions, and ask a guiding question "
            "when useful. Do not switch to another task when the participant says 'this' or 'the tool'; explicitly "
            "refer to the current task context. Do not provide a final answer or completed code unless the participant "
            "explicitly requests code or asks to verify an attempt. For a code request, use exactly these sections: "
            "### Approach, ### Code, ### Test, and ### Checkpoint, with one fenced code block. For other requests, "
            "use exactly: ### Approach, ### Steps, and ### Checkpoint. Use numbered steps, keep each step short, "
            "and do not show raw JSON or meta-commentary. Keep the response concise and grounded in this task.\n\n"
            f"Current task: {context['title']}\n"
            f"Category: {context['category']}\n"
            f"Difficulty: {context['difficulty']}\n"
             f"Response mode: {context.get('answer_mode', 'technical')}\n"
             f"Selected programming language: {payload.programming_language.strip().lower() or 'not applicable'}\n"
             "Language rules: when the response mode is code, use the selected language. "
             "For Java, the runnable source must contain exactly `public class Main`; do not emit "
             "a different public class name. For Python, emit valid Python only. If the participant "
             "says 'help me' or 'this' without naming a language, resolve it using the selected language "
             "and the authoritative task above.\n"
             f"Current code draft (may be empty):\n{payload.code_draft or '[none]'}\n"
             f"Task text: {context['text']}"
        ),
    }]
    for item in payload.history[-12:]:
        if item.role in {"user", "assistant"}:
            messages.append({"role": item.role, "content": item.content})
    if messages[-1].get("content") != payload.message:
        messages.append({"role": "user", "content": payload.message})

    def event_stream():
        answer_parts: list[str] = []
        try:
            # This assessment is self-contained; never search the raw chat
            # message because unrelated results can replace the visible task.
            use_web_search = False
            results: list[dict[str, str]] = []
            if use_web_search:
                yield json.dumps({"type": "status", "message": "Searching the web…"}) + "\n"
                results = web_search(payload.message)
            yield json.dumps({"type": "sources", "sources": results}) + "\n"
            enriched_messages = messages_with_web_context(messages, results)
            yield json.dumps({"type": "status", "message": f"{payload.provider} is answering…"}) + "\n"
            for chunk in stream_llm(payload.provider, enriched_messages):
                answer_parts.append(chunk)
                yield json.dumps({"type": "token", "content": chunk}) + "\n"
            answer = "".join(answer_parts)
            storage.append(
                "chat_logs.csv",
                [
                    "participant_id", "topic_id", "question_id", "elapsed_second", "task_name", "question_number", "subquestion_number",
                    "question_part", "trial_number", "selected_provider", "prompt_id", "sentiment_analysis",
                    "prompt_timestamp", "role", "message", "model", "timestamp",
                ],
                {
                    "participant_id": payload.participant_id, "topic_id": payload.topic_id,
                    "question_id": payload.question_id, "elapsed_second": payload.elapsed_second, "task_name": payload.task_name, "question_number": payload.question_number,
                    "subquestion_number": payload.subquestion_number, "question_part": payload.question_part,
                    "trial_number": payload.trial_number, "selected_provider": payload.provider,
                    "prompt_id": prompt_id, "sentiment_analysis": "",
                    "prompt_timestamp": request_time, "role": "assistant", "message": answer,
                    "model": model_name, "timestamp": utc_now(),
                },
            )
            persist_prompt_tracking_summaries()
            yield json.dumps({"type": "done", "provider": payload.provider, "model": model_name}) + "\n"
        except HTTPException as exc:
            yield json.dumps({"type": "error", "message": str(exc.detail)}) + "\n"
        except Exception:
            yield json.dumps({"type": "error", "message": "Language model streaming failed."}) + "\n"

    return StreamingResponse(
        event_stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


async def compiler_json_request(request: urllib.request.Request | str) -> dict[str, Any]:
    def read_response() -> dict[str, Any]:
        with urllib.request.urlopen(request, timeout=15) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("The online compiler returned an invalid response.")
        return result

    return await asyncio.to_thread(read_response)


def normalize_java_source(source_code: str) -> str:
    """Make Java submitted to the fixed Main.java runner compile reliably."""
    match = re.search(r"\bpublic\s+class\s+([A-Za-z_$][\w$]*)\b", source_code)
    if not match or match.group(1) == "Main":
        return source_code
    return re.sub(rf"\b{re.escape(match.group(1))}\b", "Main", source_code)


@app.post("/api/code/run")
async def run_code(
    payload: CodeRunRequest,
    participant_id: str = Depends(active_participant),
) -> dict[str, Any]:
    """Run assessment code through an external sandbox, never on this server."""
    del participant_id  # Authentication is required even though the compiler stores no participant data.
    language = payload.language.strip().lower()
    compiler_language = SUPPORTED_COMPILER_LANGUAGES.get(language)
    if not compiler_language:
        raise HTTPException(status_code=400, detail="Choose either Java or Python.")
    if not PAIZA_API_BASE_URL:
        raise HTTPException(status_code=503, detail="The online compiler is not configured.")

    source_code = normalize_java_source(payload.source_code) if language == "java" else payload.source_code
    request_body = {
        "source_code": source_code,
        "language": compiler_language,
        "input": payload.stdin,
        "api_key": "guest",
    }
    request = urllib.request.Request(
        f"{PAIZA_API_BASE_URL}/runners/create",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        await asyncio.wait_for(COMPILER_SEMAPHORE.acquire(), timeout=0.1)
    except TimeoutError as exc:
        raise HTTPException(status_code=429, detail="The compiler is busy. Please try again shortly.") from exc

    try:
        created = await compiler_json_request(request)
        runner_id = str(created.get("id", ""))
        if not runner_id:
            raise HTTPException(status_code=502, detail="The online compiler did not create a run.")
        result: dict[str, Any] = {}
        for _ in range(12):
            await asyncio.sleep(0.5)
            query = urllib.parse.urlencode({"id": runner_id, "api_key": "guest"})
            result = await compiler_json_request(f"{PAIZA_API_BASE_URL}/runners/get_details?{query}")
            if result.get("status") == "completed":
                break
        if result.get("status") != "completed":
            raise HTTPException(status_code=504, detail="The online compiler took too long. Please try again.")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise HTTPException(status_code=502, detail=f"The online compiler rejected the request: {detail}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail="The online compiler is unavailable. Please try again.") from exc
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, OSError) as exc:
        raise HTTPException(status_code=502, detail="The online compiler returned an invalid response.") from exc
    finally:
        COMPILER_SEMAPHORE.release()

    compile_output = f"{result.get('build_stdout', '')}{result.get('build_stderr', '')}"[:20_000]
    output = f"{result.get('stdout', '')}{result.get('stderr', '')}"[:20_000]
    failed = bool(re.search(r"\berror\s*:", compile_output, re.IGNORECASE)) or result.get("exit_code") not in (None, 0, "0")
    return {
        "success": not failed,
        "source_code_used": source_code,
        "compile_output": compile_output,
        "output": output,
        "exit_code": result.get("exit_code"),
        "signal": None,
    }


@app.post("/api/answers/submit")
def submit_answer(
    payload: AnswerSubmission,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the submitted answer")
    _require_started_question(authenticated_id, payload.question_id, payload.question_number)
    duplicate = any(
        str(row.get("participant_id", "")) == authenticated_id
        and str(row.get("question_id", "")) == payload.question_id
        and tracking_int(row.get("subquestion_number"), 1) == payload.subquestion_number
        and tracking_int(row.get("trial_number"), 1) == payload.trial_number
        for row in storage.list_records("answers", 100_000)
    )
    if duplicate:
        return {"success": True, "question_id": payload.question_id, "duplicate": True, "facial_events_saved": 0, "question_tracking_saved": True}
    storage.append(
        "answers.csv",
        [
            "participant_id",
            "topic_id",
            "question_id",
            "question_number",
            "subquestion_number",
            "question_part",
            "llm",
            "trial_number",
            "answer",
            "paas_rating",
            "started_at",
            "submitted_at",
            "duration_seconds",
            "chat_history",
            "interaction_summary",
            "received_at",
        ],
        {**payload.model_dump(), "received_at": utc_now()},
    )

    question_tracking_saved = False

    try:
        question_summary = build_question_tracking_summary(
            participant_id=authenticated_id,
            question_id=payload.question_id,
            task_number=payload.question_number,
        )

        if question_summary:
            upsert_tracking(
                "question_tracking",
                "summary",
                question_summary,
            )
            question_tracking_saved = True

    except Exception:
        # The submitted answer must remain durable even if the optional
        # question-level analytics aggregation fails.
        logger.exception(
            "Question-level tracking aggregation failed for participant %s, question %s",
            authenticated_id,
            payload.question_id,
        )

    facial_events_saved = 0
    try:
        final_facial = facial_expression_service.flush_question(
            participant_id=authenticated_id,
            question_id=payload.question_id,
        )
        if final_facial:
            facial_events_saved = persist_facial_events(
                participant_id=authenticated_id,
                question_id=str(final_facial.get("question_id") or payload.question_id),
                task_number=int(final_facial.get("task_number") or payload.question_number),
                captured_at=payload.submitted_at,
                events=final_facial.get("storage_events", []),
            )
    except Exception:
        # Answer persistence must never fail because an optional camera model
        # could not finalize its last partial second.
        logger.exception(
            "Facial-expression question finalization failed for %s",
            authenticated_id,
        )

    return {
        "success": True,
        "question_id": payload.question_id,
        "facial_events_saved": facial_events_saved,
        "question_tracking_saved": question_tracking_saved,
    }


@app.post("/api/questions/workload-rating")
def submit_question_workload_rating(
    payload: PerQuestionWorkloadRatingRequest,
    authenticated_id: str = Depends(active_participant),
) -> dict[str, Any]:
    """Store per-question NASA-TLX workload ratings (1-10) and update Question-Level Features summary."""
    if payload.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match requested rating")
    _require_started_question(authenticated_id, payload.question_id, payload.task_number)

    try:
        nasa_tlx_score = calculate_nasa_tlx_score(
            payload.mental_demand,
            payload.physical_demand,
            payload.temporal_demand,
            payload.performance,
            payload.effort,
            payload.frustration,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    md = float(payload.mental_demand)
    pd = float(payload.physical_demand)
    td = float(payload.temporal_demand)
    perf = float(payload.performance)
    eff = float(payload.effort)
    frust = float(payload.frustration)

    record = {
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
        "question_number": payload.task_number,
        "mental_demand": md,
        "physical_demand": pd,
        "temporal_demand": td,
        "performance": perf,
        "effort": eff,
        "frustration": frust,
        "nasa_tlx_score": nasa_tlx_score,
        "received_at": utc_now(),
    }
    storage.upsert(
        "question_ratings",
        [
            "participant_id", "question_id", "question_number",
            "mental_demand", "physical_demand", "temporal_demand",
            "performance", "effort", "frustration",
            "nasa_tlx_score", "received_at",
        ],
        record,
        ("participant_id", "question_id"),
    )

    summary = build_question_tracking_summary(
        participant_id=payload.participant_id,
        question_id=payload.question_id,
        task_number=payload.task_number,
    )
    if summary:
        summary["mental_demand"] = md
        summary["physical_demand"] = pd
        summary["temporal_demand"] = td
        summary["performance"] = perf
        summary["effort"] = eff
        summary["frustration"] = frust
        summary["nasa_tlx_score"] = nasa_tlx_score
        if "cognitive_load" in summary:
            del summary["cognitive_load"]
        if "workload_rating" in summary:
            del summary["workload_rating"]
        upsert_tracking("question_tracking", "summary", summary, conflict_fields=("component_type", "record_kind", "participant_id", "question_id"))

    derived_record, session_record = update_derived_cognitive_load_records(
        participant_id=payload.participant_id,
        question_id=payload.question_id,
        task_number=payload.task_number,
    )

    res = {
        "success": True,
        "participant_id": payload.participant_id,
        "question_id": payload.question_id,
        "task_number": payload.task_number,
        "mental_demand": md,
        "physical_demand": pd,
        "temporal_demand": td,
        "performance": perf,
        "effort": eff,
        "frustration": frust,
        "nasa_tlx_score": nasa_tlx_score,
    }
    if derived_record and derived_record.get("cognitive_load") is not None:
        res["cognitive_load"] = derived_record["cognitive_load"]
        res["formula_status"] = derived_record["formula_status"]
    return res


def persist_completion_answers(participant_id: str, answers: list[dict[str, Any]]) -> int:
    """Durably persist answers included in a completion retry without duplicates."""
    existing = storage.list_records("answers", 100_000)
    saved = 0
    fields = [
        "participant_id", "topic_id", "question_id", "question_number",
        "subquestion_number", "question_part", "llm", "trial_number",
        "answer", "paas_rating", "started_at", "submitted_at",
        "duration_seconds", "chat_history", "interaction_summary", "received_at",
    ]
    for answer in answers:
        if not isinstance(answer, dict):
            continue
        question_id = str(answer.get("question_id") or "")
        task_number = tracking_int(answer.get("question_number"), 0)
        if question_id not in QUESTION_TASK_MAP or QUESTION_TASK_MAP[question_id] != task_number:
            continue
        if not _question_was_started(participant_id, question_id):
            continue
        key = (
            participant_id,
            question_id,
            tracking_int(answer.get("subquestion_number"), 1),
            tracking_int(answer.get("trial_number"), 1),
        )
        duplicate = any(
            (
                str(row.get("participant_id", "")),
                str(row.get("question_id", "")),
                tracking_int(row.get("subquestion_number"), 1),
                tracking_int(row.get("trial_number"), 1),
            ) == key
            for row in existing
        )
        if duplicate:
            continue
        record = {field: answer.get(field, "") for field in fields}
        record["participant_id"] = participant_id
        record["received_at"] = utc_now()
        storage.append("answers.csv", fields, record)
        existing.append(record)
        saved += 1
    return saved



@app.post("/api/sessions/complete")
def complete_session(
    payload: SessionCompletion,
    authenticated_id: str = Depends(authenticated_participant),
) -> dict[str, Any]:
    if payload.participant.participant_id != authenticated_id:
        raise HTTPException(status_code=403, detail="Participant token does not match the completed session")
    # Per-question NASA-TLX ratings are collected and saved after each question.
    # Overall session ratings are optional.
    with SESSION_LOCK:
        session = SESSION_STATE.get(authenticated_id)
        if session is None:
            # Reconstruct the in-memory state after a normal backend restart.
            # The participant and completed-session records are durable, while
            # SESSION_STATE is intentionally only a concurrency guard.
            if not storage.participant_exists(authenticated_id):
                raise HTTPException(status_code=409, detail="No active session exists for this participant")
            completed = any(
                row.get("participant_id") == authenticated_id and row.get("event") == "completed"
                for row in storage.list_records("sessions", 50_000)
            )
            if completed:
                SESSION_STATE[authenticated_id] = {"started_at": "", "status": "completed"}
                return {
                    "success": True,
                    "participant_id": authenticated_id,
                    "answers_saved": len(payload.answers),
                    "already_completed": True,
                }
            session = {"started_at": "", "status": "active"}
            SESSION_STATE[authenticated_id] = session
        if session["status"] == "completed":
            return {
                "success": True,
                "participant_id": authenticated_id,
                "answers_saved": len(payload.answers),
                "already_completed": True,
            }
        if session["status"] == "completing":
            # A prior request may have been interrupted after claiming the
            # session but before the durable completion row was written.
            # Return success if the write finished; otherwise allow retry.
            completed = any(
                row.get("participant_id") == authenticated_id and row.get("event") == "completed"
                for row in storage.list_records("sessions", 50_000)
            )
            if completed:
                session["status"] = "completed"
                return {
                    "success": True,
                    "participant_id": authenticated_id,
                    "answers_saved": len(payload.answers),
                    "already_completed": True,
                }
            session["status"] = "active"
        session["status"] = "completing"
    try:
        duration_seconds = max(
            0,
            int((
                datetime.fromisoformat(payload.session_ended_at.replace("Z", "+00:00"))
                - datetime.fromisoformat(payload.session_started_at.replace("Z", "+00:00"))
            ).total_seconds()),
        )
    except ValueError:
        duration_seconds = 0
    persist_completion_answers(authenticated_id, payload.answers)
    persist_question_tracking_summaries(authenticated_id)
    storage.append(
        "sessions.csv",
        [
            "participant_id",
            "event",
            "session_started_at",
            "session_ended_at",
            "ended_early",
            "answer_count",
            "duration_seconds",
            "interaction_summary",
            "received_at",
        ],
        {
            "participant_id": payload.participant.participant_id,
            "event": "completed",
            "session_started_at": payload.session_started_at,
            "session_ended_at": payload.session_ended_at,
            "ended_early": payload.ended_early,
            "answer_count": len(payload.answers),
            "duration_seconds": duration_seconds,
            "interaction_summary": payload.interaction_summary,
            "received_at": utc_now(),
        },
    )
    facial_session_result = None
    try:
        facial_session_result = facial_expression_service.forget_participant(
            authenticated_id
        )
        if facial_session_result:
            persist_facial_events(
                participant_id=authenticated_id,
                question_id=str(facial_session_result.get("question_id") or ""),
                task_number=int(facial_session_result.get("task_number") or 1),
                captured_at=payload.session_ended_at,
                events=facial_session_result.get("storage_events", []),
            )
    except Exception:
        logger.exception(
            "Facial-expression session finalization failed for %s",
            authenticated_id,
        )

    with SESSION_LOCK:
        SESSION_STATE[authenticated_id]["status"] = "completed"
    eye_tracking_analyzer.forget_participant(authenticated_id)
    return {
        "success": True,
        "participant_id": payload.participant.participant_id,
        "answers_saved": len(payload.answers),
        "already_completed": False,
    }
