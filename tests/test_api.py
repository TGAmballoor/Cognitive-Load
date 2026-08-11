from __future__ import annotations

import os
import sys
import unittest
import uuid
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

TEST_ADMIN_PASSWORD = "test-admin-password"
TEST_HOST_PASSWORD = "test-host-password"
os.environ.setdefault("ADMIN_USERNAME", "admin")
os.environ.setdefault("ADMIN_PASSWORD", TEST_ADMIN_PASSWORD)
os.environ.setdefault("HOST_USERNAME", "host")
os.environ.setdefault("HOST_PASSWORD", TEST_HOST_PASSWORD)
os.environ.setdefault("PARTICIPANT_TOKEN_SECRET", "test-participant-secret")
os.environ.setdefault("ALLOW_SQLITE_FALLBACK", "true")

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

import main
from storage import SqliteStorage
from vision_analysis import VisionState


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        # The managed runner denies SQLite access inside OS temp directories.
        # Keep each test database in this writable checkout instead.
        self.db_path = Path(__file__).resolve().parents[1] / f".test-{uuid.uuid4().hex}.sqlite3"
        main.storage = SqliteStorage(self.db_path)
        main.AUTH_TOKENS.clear()
        main.SESSION_STATE.clear()
        main.LOGIN_FAILURES.clear()
        self.client = TestClient(main.app)

    def tearDown(self) -> None:
        self.client.close()
        self.db_path.unlink(missing_ok=True)

    def start_participant(self, name: str = "Test Participant") -> tuple[dict, dict[str, str]]:
        response = self.client.post(
            "/api/sessions/start",
            json={
                "participant_id": "",
                "full_name": name,
                "age_group": "18-22",
                "domain": "Computer Science",
                "ai_familiarity": "Beginner",
            },
        )
        self.assertEqual(response.status_code, 200)
        session = response.json()
        return session, {"Authorization": f"Bearer {session['participant_session_token']}"}

    def start_question(self, session: dict, headers: dict[str, str], question_id: str = "C1-MAIN") -> None:
        assessment = self.client.post(
            "/api/sessions/assessment-start",
            headers=headers,
            json={
                "participant_id": session["participant_id"],
                "assessment_started_at": "2026-08-12T00:00:00+00:00",
                "camera_permission": "granted",
                "calibration_status": "test",
            },
        )
        self.assertIn(assessment.status_code, (200, 409))
        task_number = main.QUESTION_TASK_MAP[question_id]
        subquestion_number = 2 if question_id.endswith("SUB1") else 1
        response = self.client.post(
            "/api/questions/start",
            headers=headers,
            json={
                "participant_id": session["participant_id"],
                "topic_id": question_id.split("-", 1)[0],
                "question_id": question_id,
                "question_number": task_number,
                "subquestion_number": subquestion_number,
                "question_part": "Main Question",
                "llm": "Groq",
                "trial_number": 1,
                "started_at": "2026-08-12T00:00:00+00:00",
            },
        )
        self.assertEqual(response.status_code, 200)

    def test_role_token_is_required_and_logout_revokes_it(self) -> None:
        self.assertEqual(self.client.get("/api/auth/me").status_code, 401)
        response = self.client.post(
            "/api/auth/admin/login",
            json={"username": main.ADMIN_USERNAME, "password": self._admin_password()},
        )
        self.assertEqual(response.status_code, 200)
        token = response.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        self.assertEqual(self.client.get("/api/auth/me", headers=headers).json()["role"], "admin")
        self.assertEqual(self.client.post("/api/auth/logout", headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/api/auth/me", headers=headers).status_code, 401)

    def test_question_and_rating_require_assessment_lifecycle(self) -> None:
        session, headers = self.start_participant("Lifecycle Test")
        participant_id = session["participant_id"]
        question = {
            "participant_id": participant_id,
            "question_id": "C1-MAIN",
            "question_number": 1,
            "llm": "Groq",
            "started_at": "2026-08-12T00:00:00Z",
        }
        self.assertEqual(self.client.post("/api/questions/start", headers=headers, json=question).status_code, 409)
        rating = {
            "participant_id": participant_id,
            "question_id": "C1-MAIN",
            "task_number": 1,
            "mental_demand": 5,
            "physical_demand": 5,
            "temporal_demand": 5,
            "performance": 5,
            "effort": 5,
            "frustration": 5,
        }
        self.assertEqual(self.client.post("/api/questions/workload-rating", headers=headers, json=rating).status_code, 409)
        self.assertEqual(
            self.client.post(
                "/api/sessions/assessment-start",
                headers=headers,
                json={"participant_id": participant_id, "assessment_started_at": "2026-08-12T00:00:00Z"},
            ).status_code,
            200,
        )
        self.assertEqual(self.client.post("/api/questions/start", headers=headers, json=question).status_code, 200)

    def test_answer_retry_is_idempotent(self) -> None:
        session, headers = self.start_participant("Answer Retry Test")
        self.start_question(session, headers)
        answer = {
            "participant_id": session["participant_id"],
            "question_id": "C1-MAIN",
            "question_number": 1,
            "subquestion_number": 1,
            "llm": "Groq",
            "trial_number": 1,
            "answer": "A valid answer that is long enough.",
            "started_at": "2026-08-12T00:00:00Z",
            "submitted_at": "2026-08-12T00:01:00Z",
            "duration_seconds": 60,
        }
        first = self.client.post("/api/answers/submit", headers=headers, json=answer)
        second = self.client.post("/api/answers/submit", headers=headers, json=answer)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["duplicate"])
        rows = [row for row in main.storage.list_records("answers", 20) if row.get("question_id") == "C1-MAIN"]
        self.assertEqual(len(rows), 1)

    def test_prompt_sentiment_recognizes_normal_positive_and_negative_phrases(self) -> None:
        self.assertEqual(main.analyze_prompt_sentiment("Thank you, that was very helpful."), "Positive")
        self.assertEqual(main.analyze_prompt_sentiment("I don't understand; this is not clear."), "Negative")
        self.assertEqual(main.analyze_prompt_sentiment("Can you explain the algorithm?"), "Neutral")

    def test_blink_detection_counts_a_short_closure_without_two_frames(self) -> None:
        state = VisionState(ear_threshold=0.20)
        analyzer = main.eye_tracking_analyzer

        self.assertFalse(analyzer._update_blink_state(state, 0.27, 10.00))
        self.assertFalse(analyzer._update_blink_state(state, 0.14, 10.10))
        self.assertTrue(analyzer._update_blink_state(state, 0.27, 10.24))
        self.assertEqual(state.blink_count, 1)
        self.assertEqual(state.last_blink_latency_ms, 140.0)

        long_closure = VisionState(ear_threshold=0.20)
        analyzer._update_blink_state(long_closure, 0.14, 20.00)
        self.assertFalse(analyzer._update_blink_state(long_closure, 0.27, 20.90))
        self.assertEqual(long_closure.blink_count, 0)

    def test_admin_and_host_activity_is_not_persisted(self) -> None:
        for role, username, password in (
            ("admin", main.ADMIN_USERNAME, self._admin_password()),
            ("host", main.HOST_USERNAME, self._host_password()),
        ):
            login = self.client.post(
                f"/api/auth/{role}/login",
                json={"username": username, "password": password},
            )
            self.assertEqual(login.status_code, 200)
            headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
            self.assertEqual(self.client.get("/api/auth/me", headers=headers).status_code, 200)
            self.assertEqual(self.client.get("/api/dashboard/overview", headers=headers).status_code, 200)
            self.assertEqual(self.client.post("/api/auth/logout", headers=headers).status_code, 200)
        with main.storage._connect() as connection:
            tables = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        self.assertEqual(tables, [])

    def test_admin_eye_tracking_page_projects_only_eye_columns(self) -> None:
        main.append_tracking(
            "eye_tracking",
            "sample",
            {
                "participant_id": "COG0007",
                "question_id": "Q1",
                "captured_at": "2026-08-04T12:00:00Z",
                "direction": "Center",
                "blink_count": 2,
            },
        )
        login = self.client.post(
            "/api/auth/admin/login",
            json={"username": main.ADMIN_USERNAME, "password": self._admin_password()},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        eye_response = self.client.get("/api/admin/data/eye-tracking", headers=headers)
        self.assertEqual(eye_response.status_code, 200)
        eye_record = eye_response.json()["records"][0]
        self.assertEqual(eye_record["direction"], "Center")
        self.assertEqual(eye_record["blink_count"], "2")
        self.assertIn("blink_latency_ms", eye_response.json()["records"][0])
        self.assertIn("fatigue", eye_response.json()["records"][0])
        for excluded in ("id", "tracking_key", "question_id"):
            self.assertNotIn(excluded, eye_record)

        unified_record = self.client.get("/api/admin/data/tracking", headers=headers).json()["records"][0]
        for excluded in (
            "id", "tracking_key", "question_number", "left_click_count",
            "right_click_count", "middle_click_count", "save_reason",
        ):
            self.assertNotIn(excluded, unified_record)

    def test_session_start_assigns_unique_server_id(self) -> None:
        payload = {
            "participant_id": "",
            "full_name": "Test Participant",
            "age_group": "18-22",
            "domain": "Computer Science",
            "ai_familiarity": "Beginner",
        }
        first = self.client.post("/api/sessions/start", json=payload)
        second = self.client.post("/api/sessions/start", json=payload)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json()["participant_id"], "COG0001")
        self.assertEqual(second.json()["participant_id"], "COG0002")
        self.assertTrue(first.json()["participant_session_token"])

    def test_session_completion_is_idempotent(self) -> None:
        session, headers = self.start_participant("End Session Test")
        participant_id = session["participant_id"]
        payload = {
            "participant": {
                "participant_id": participant_id,
                "full_name": "End Session Test",
                "age_group": "18-22",
                "domain": "Computer Science",
                "ai_familiarity": "Beginner",
            },
            "session_started_at": "2026-08-05T12:00:00Z",
            "session_ended_at": "2026-08-05T12:01:00Z",
            "ended_early": True,
            "answers": [],
            "interaction_summary": {},
        }
        first = self.client.post("/api/sessions/complete", headers=headers, json=payload)
        second = self.client.post("/api/sessions/complete", headers=headers, json=payload)
        self.assertEqual(first.status_code, 200)
        self.assertFalse(first.json()["already_completed"])
        self.assertEqual(second.status_code, 200)
        self.assertTrue(second.json()["already_completed"])
        completed_rows = [
            row for row in main.storage.list_records("sessions", 10)
            if row.get("participant_id") == participant_id and row.get("event") == "completed"
        ]
        self.assertEqual(len(completed_rows), 1)


    def test_assessment_start_is_authenticated_and_persisted(self) -> None:
        session, headers = self.start_participant("Calibration Test")
        participant_id = session["participant_id"]
        denied = self.client.post(
            "/api/sessions/assessment-start",
            json={
                "participant_id": participant_id,
                "assessment_started_at": "2026-08-05T04:30:00Z",
                "camera_permission": "granted",
                "calibration_status": "started",
            },
        )
        self.assertEqual(denied.status_code, 401)
        response = self.client.post(
            "/api/sessions/assessment-start",
            headers=headers,
            json={
                "participant_id": participant_id,
                "assessment_started_at": "2026-08-05T04:30:00Z",
                "camera_permission": "granted",
                "calibration_status": "started",
            },
        )
        self.assertEqual(response.status_code, 200)
        records = main.storage.list_records("assessment_starts", limit=10)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["participant_id"], participant_id)
        self.assertEqual(records[0]["camera_permission"], "granted")

    def test_code_run_requires_session_and_keeps_diagnostics_and_output(self) -> None:
        denied = self.client.post(
            "/api/code/run",
            json={"language": "python", "source_code": "print('ok')"},
        )
        self.assertEqual(denied.status_code, 401)

        session = self.client.post(
            "/api/sessions/start",
            json={
                "participant_id": "",
                "full_name": "Compiler Test",
                "age_group": "18-22",
                "domain": "Computer Science",
                "ai_familiarity": "Beginner",
            },
        ).json()
        original = main.compiler_json_request
        main.compiler_json_request = AsyncMock(side_effect=[
            {"id": "run-1"},
            {"status": "completed", "build_stderr": "warning\\n", "stdout": "ok\\n", "exit_code": 0},
        ])
        try:
            response = self.client.post(
                "/api/code/run",
                headers={"Authorization": f"Bearer {session['participant_session_token']}"},
                json={"language": " Python ", "source_code": "print('ok')"},
            )
        finally:
            main.compiler_json_request = original
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["compile_output"], "warning\\n")
        self.assertEqual(response.json()["output"], "ok\\n")

    def test_ollama_uses_local_chat_api(self) -> None:
        captured: dict[str, object] = {}
        original = main.json_request

        def fake_json_request(url, payload, headers=None):
            captured.update({"url": url, "payload": payload, "headers": headers})
            return {"message": {"role": "assistant", "content": "local answer"}}

        main.json_request = fake_json_request
        try:
            answer, provider, model = main.request_llm(
                "Ollama", [{"role": "user", "content": "Help"}]
            )
        finally:
            main.json_request = original

        self.assertEqual(answer, "local answer")
        self.assertEqual(provider, "Ollama")
        self.assertEqual(model, main.OLLAMA_MODEL)
        self.assertEqual(captured["url"], f"{main.OLLAMA_BASE_URL}/api/chat")
        self.assertFalse(captured["payload"]["stream"])
        self.assertEqual(captured["payload"]["keep_alive"], main.OLLAMA_KEEP_ALIVE)
        self.assertEqual(captured["payload"]["options"]["num_predict"], main.OLLAMA_NUM_PREDICT)
        self.assertEqual(captured["payload"]["options"]["num_ctx"], main.OLLAMA_NUM_CTX)

    def test_streaming_chat_uses_current_question_context_and_emits_tokens(self) -> None:
        original_search = main.web_search
        original_stream = main.stream_llm
        captured: dict[str, object] = {}
        main.web_search = lambda _query: self.fail("Assessment chat must not search unrelated web content")

        def fake_stream(provider, messages):
            captured["provider"] = provider
            captured["messages"] = messages
            yield "streamed "
            yield "answer"

        main.stream_llm = fake_stream
        session, headers = self.start_participant("Streaming Test")
        self.start_question(session, headers)
        try:
            response = self.client.post(
                "/api/llm/chat/stream",
                headers=headers,
                json={
                    "participant_id": session["participant_id"], "question_id": "C1-MAIN",
                    "question_number": 1,
                    "provider": "Groq", "message": "Find this fact", "history": [],
                    "programming_language": "java",
                    "code_draft": "public class NumberClassifier {}",
                },
            )
        finally:
            main.web_search = original_search
            main.stream_llm = original_stream

        self.assertEqual(response.status_code, 200)
        events = [main.json.loads(line) for line in response.text.splitlines()]
        self.assertEqual([event["content"] for event in events if event["type"] == "token"], ["streamed ", "answer"])
        self.assertEqual(captured["provider"], "Groq")
        system_context = captured["messages"][0]["content"]
        self.assertIn("Build a number classifier", system_context)
        self.assertIn("reads a number and reports whether it is positive, negative, or zero", system_context)
        self.assertIn("### Code", system_context)
        self.assertIn("one fenced code block", system_context)
        self.assertIn("Selected programming language: java", system_context)
        self.assertIn("public class NumberClassifier {}", system_context)
        self.assertNotIn("Give.do", system_context)
        self.assertEqual(events[-1]["type"], "done")

    def test_streaming_ollama_skips_web_search(self) -> None:
        original_search = main.web_search
        original_stream = main.stream_llm
        main.web_search = lambda _query: self.fail("Ollama should answer without web-search latency")
        main.stream_llm = lambda _provider, _messages: iter(("fast ", "answer"))
        session, headers = self.start_participant("Ollama Streaming Test")
        self.start_question(session, headers)
        try:
            response = self.client.post(
                "/api/llm/chat/stream",
                headers=headers,
                json={
                    "participant_id": session["participant_id"], "question_id": "C1-MAIN",
                    "question_number": 1,
                    "provider": "Ollama", "message": "Explain this code", "history": [],
                },
            )
        finally:
            main.web_search = original_search
            main.stream_llm = original_stream

        self.assertEqual(response.status_code, 200)
        events = [main.json.loads(line) for line in response.text.splitlines()]
        self.assertEqual([event["content"] for event in events if event["type"] == "token"], ["fast ", "answer"])
        self.assertEqual([event for event in events if event["type"] == "sources"][0]["sources"], [])

    def test_groq_generates_valid_diverse_question_set(self) -> None:
        class FakeCompletions:
            @staticmethod
            def create(**_kwargs):
                content = main.json.dumps({
                    "questions": [
                        {"topic": "Generated coding", "subquestions": [
                            {"title": "Write a checker", "text": "Design the condition flow."},
                            {"title": "Test the checker", "text": "Choose representative test cases."},
                        ]},
                        {"topic": "Generated logic", "subquestions": [
                            {"title": "Find the order", "text": "Apply each constraint systematically."},
                            {"title": "Explain the proof", "text": "Show why alternatives fail."},
                        ]},
                        {"topic": "Generated arithmetic", "subquestions": [
                            {"title": "Compute the result", "text": "Separate the relevant quantities."},
                            {"title": "Check the method", "text": "Verify the units and assumptions."},
                        ]},
                    ]
                })
                return type("Completion", (), {
                    "choices": [type("Choice", (), {
                        "message": type("Message", (), {"content": content})()
                    })()]
                })()

        fake_client = type("Client", (), {"chat": type("Chat", (), {"completions": FakeCompletions()})()})()
        original_client = main.groq_client
        main.groq_client = lambda: fake_client
        try:
            session, headers = self.start_participant("Generated Questions")
            response = self.client.post(
                "/api/questions/generate",
                headers=headers,
                json={
                    "participant_id": session["participant_id"],
                    "full_name": "Generated Questions",
                    "age_group": "18-22",
                    "domain": "Computer Science",
                    "ai_familiarity": "Beginner",
                },
            )
        finally:
            main.groq_client = original_client

        self.assertEqual(response.status_code, 200)
        generated = response.json()
        self.assertEqual(generated["generated_by"], "Groq")
        self.assertEqual([question["id"] for question in generated["questions"]], ["C1", "L1", "A3"])
        self.assertEqual(
            [question["category"] for question in generated["questions"]],
            ["Coding & Programming", "Logical Reasoning", "Quantitative Aptitude"],
        )
        self.assertEqual(generated["questions"][0]["subquestions"][0]["id"], "C1-MAIN")
        self.assertEqual(
            main._question_context("C1-MAIN", session["participant_id"])["title"],
            "Write a checker",
        )

    def test_eye_metrics_are_persisted_in_unified_tracking_table(self) -> None:
        original = main.eye_tracking_analyzer.analyze_eye_frame
        main.eye_tracking_analyzer.analyze_eye_frame = lambda *_args: {
            "face_detected": True,
            "pupils_detected": True,
            "calibration_point": 0,
            "calibration_point_complete": True,
            "calibration_percent": 6,
            "direction": "Centre",
            "fatigue": "low",
        }
        session, headers = self.start_participant("Vision Persistence Test")
        try:
            response = self.client.post(
                "/api/eye-tracking/frame",
                headers=headers,
                json={
                    "participant_id": session["participant_id"],
                    "question_id": "C1-MAIN",
                    "task_number": 1,
                    "captured_at": "2026-08-01T00:00:00Z",
                    "image": "data:image/jpeg;base64," + "A" * 100,
                    "calibration_point": 0,
                    "calibration_target_x": 0.125,
                    "calibration_target_y": 0.125,
                },
            )
        finally:
            main.eye_tracking_analyzer.analyze_eye_frame = original
        self.assertEqual(response.status_code, 200)
        with main.storage._connect() as connection:
            eye_count = connection.execute("SELECT COUNT(*) FROM tracking_data WHERE component_type='eye_tracking'").fetchone()[0]
            calibration = connection.execute("SELECT pupils_detected, calibration_point FROM tracking_data WHERE component_type='eye_tracking'").fetchone()
            legacy_table = connection.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='vision_metrics'"
            ).fetchone()[0]
        self.assertEqual(eye_count, 1)
        self.assertEqual(calibration, ("1", "0"))
        self.assertEqual(legacy_table, 0)

    def test_high_frequency_eye_frame_can_skip_database_persistence(self) -> None:
        original = main.eye_tracking_analyzer.analyze_eye_frame
        main.eye_tracking_analyzer.analyze_eye_frame = lambda *_args: {
            "face_detected": True, "pupils_detected": True, "direction": "Centre",
            "tracking_confidence": 0.95, "valid_sample_count": 25,
        }
        try:
            session = self.client.post(
                "/api/sessions/start",
                json={
                    "participant_id": "", "full_name": "Eye Test", "age_group": "18-22",
                    "domain": "Computer Science", "ai_familiarity": "Beginner",
                },
            ).json()
            response = self.client.post(
                "/api/eye-tracking/frame",
                headers={"Authorization": f"Bearer {session['participant_session_token']}"},
                json={
                    "participant_id": session["participant_id"], "question_id": "C1-MAIN",
                    "task_number": 1, "captured_at": "2026-08-01T00:00:00Z",
                    "image": "data:image/jpeg;base64," + "A" * 100, "persist": False,
                },
            )
        finally:
            main.eye_tracking_analyzer.analyze_eye_frame = original
        self.assertEqual(response.status_code, 200)
        with main.storage._connect() as connection:
            table_count = connection.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='tracking_data'"
            ).fetchone()[0]
        self.assertEqual(table_count, 0)

    def test_blink_event_is_persisted_even_between_regular_eye_samples(self) -> None:
        original = main.eye_tracking_analyzer.analyze_eye_frame
        main.eye_tracking_analyzer.analyze_eye_frame = lambda *_args: {
            "face_detected": True, "pupils_detected": True, "direction": "Centre",
            "blinked": True, "blink_count": 1, "ear": 0.12,
        }
        try:
            session, headers = self.start_participant("Blink Persistence Test")
            response = self.client.post(
                "/api/eye-tracking/frame",
                headers=headers,
                json={
                    "participant_id": session["participant_id"], "question_id": "C1-MAIN",
                    "task_number": 1, "captured_at": "2026-08-01T00:00:00Z",
                    "image": "data:image/jpeg;base64," + "A" * 100, "persist": False,
                },
            )
        finally:
            main.eye_tracking_analyzer.analyze_eye_frame = original
        self.assertEqual(response.status_code, 200)
        with main.storage._connect() as connection:
            eye_count = connection.execute(
                "SELECT COUNT(*) FROM tracking_data WHERE component_type='eye_tracking'"
            ).fetchone()[0]
        self.assertEqual(eye_count, 1)

    def test_no_face_frame_returns_safe_eye_metrics(self) -> None:
        session, headers = self.start_participant("No Face Test")
        original_eye = main.eye_tracking_analyzer.analyze_eye_frame
        main.eye_tracking_analyzer.analyze_eye_frame = lambda *_args: {
            "face_detected": False,
            "pupils_detected": False,
            "tracking_confidence": 0.0,
        }
        try:
            response = self.client.post(
                "/api/eye-tracking/frame",
                headers=headers,
                json={
                    "participant_id": session["participant_id"],
                    "question_id": "C1-MAIN",
                    "task_number": 1,
                    "captured_at": "2026-08-01T00:00:00Z",
                    "image": "data:image/jpeg;base64," + "A" * 100,
                    "persist": False,
                },
            )
        finally:
            main.eye_tracking_analyzer.analyze_eye_frame = original_eye
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["metrics"]["face_detected"])
        self.assertEqual(response.json()["metrics"]["tracking_confidence"], 0.0)

    def test_eye_endpoint_requires_matching_participant_token(self) -> None:
        session = self.client.post(
            "/api/sessions/start",
            json={"participant_id": "", "full_name": "Vision Test", "age_group": "18-22", "domain": "CS", "ai_familiarity": "Beginner"},
        ).json()
        payload = {
            "participant_id": session["participant_id"], "question_id": "C1-MAIN", "task_number": 1,
            "captured_at": "2026-08-01T00:00:00Z", "image": "data:image/jpeg;base64," + "A" * 100,
        }
        self.assertEqual(self.client.post("/api/eye-tracking/frame", json=payload).status_code, 401)
        payload["participant_id"] = "another-participant"
        headers = {"Authorization": f"Bearer {session['participant_session_token']}"}
        self.assertEqual(self.client.post("/api/eye-tracking/frame", json=payload, headers=headers).status_code, 403)

        payload["participant_id"] = session["participant_id"]
        original_eye = main.eye_tracking_analyzer.analyze_eye_frame
        main.eye_tracking_analyzer.analyze_eye_frame = lambda *_args: {"face_detected": True, "pupils_detected": True, "direction": "Centre"}
        try:
            self.assertEqual(self.client.post("/api/eye-tracking/frame", json=payload, headers=headers).status_code, 200)
        finally:
            main.eye_tracking_analyzer.analyze_eye_frame = original_eye

    def test_keyboard_saves_only_backspaces_and_thinking_pause_time(self) -> None:
        session, headers = self.start_participant("Keyboard Test")
        payload = {
            "participant_id": session["participant_id"],
            "question_id": "C1-MAIN",
            "question_number": 1,
            "question_category": "Coding & Programming",
            "backspace_count": 1,
            "thinking_pause_seconds": 3,
            "save_reason": "idle_autosave",
            "is_final": False,
        }
        first = self.client.put("/api/keyboard", json=payload, headers=headers)
        payload.update(backspace_count=3, thinking_pause_seconds=5, save_reason="question_submit", is_final=True)
        second = self.client.put("/api/keyboard", json=payload, headers=headers)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        with main.storage._connect() as connection:
            rows = connection.execute(
                "SELECT backspace_count, thinking_pause_seconds, is_final FROM tracking_data WHERE component_type='keyboard_tracking' AND record_kind='summary'"
            ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "3")
        self.assertEqual(rows[0][1], "5")
        self.assertEqual(rows[0][2], "1")

    def test_mouse_cursor_scroll_summary_is_persisted(self) -> None:
        session = self.client.post(
            "/api/sessions/start",
            json={"participant_id": "", "full_name": "Mouse Test", "age_group": "18-22", "domain": "CS", "ai_familiarity": "Beginner"},
        ).json()
        response = self.client.put(
            "/api/mouse",
            headers={"Authorization": f"Bearer {session['participant_session_token']}"},
            json={
                "participant_id": session["participant_id"], "question_id": "C1-MAIN", "question_number": 1,
                "scroll_up_count": 2, "scroll_down_count": 3,
                "scroll_event_timestamps": ["2026-08-04T12:00:00Z"], "cursor_samples": [{"x": 1, "y": 2}],
                "save_reason": "question_submit", "is_final": True,
            },
        )
        self.assertEqual(response.status_code, 200)
        with main.storage._connect() as connection:
            row = connection.execute(
                "SELECT scroll_up_count, scroll_down_count FROM tracking_data WHERE component_type='mouse_tracking'"
            ).fetchone()
        self.assertEqual(row, ("2", "3"))
        with main.storage._connect() as connection:
            columns = {item[1] for item in connection.execute("PRAGMA table_info(tracking_data)").fetchall()}
        self.assertNotIn("cursor_samples", columns)

    def test_dashboard_is_protected_and_has_only_cognitive_load_tracking(self) -> None:
        participant, _participant_headers = self.start_participant("Dashboard Participant")
        self.assertEqual(self.client.get("/api/dashboard/overview").status_code, 401)
        login = self.client.post(
            "/api/auth/host/login",
            json={"username": main.HOST_USERNAME, "password": self._host_password()},
        )
        token = login.json()["access_token"]
        dashboard = self.client.get(
            "/api/dashboard/overview",
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(dashboard.status_code, 200)
        self.assertEqual(dashboard.json()["participants"][0]["participant_id"], participant["participant_id"])
        self.assertEqual(dashboard.json()["role"], "host")
        self.assertEqual(dashboard.json()["tracking_scope"], ["eye", "facial", "mouse", "keyboard", "prompting"])
        host_participant = dashboard.json()["participants"][0]
        self.assertEqual(host_participant["participant_id"], participant["participant_id"])
        self.assertEqual(host_participant["session_duration_seconds"], 0)
        self.assertNotIn("agent_reports", host_participant)

        admin_login = self.client.post(
            "/api/auth/admin/login",
            json={"username": main.ADMIN_USERNAME, "password": self._admin_password()},
        )
        admin_dashboard = self.client.get(
            "/api/dashboard/overview",
            headers={"Authorization": f"Bearer {admin_login.json()['access_token']}"},
        ).json()
        self.assertEqual(admin_dashboard["role"], "admin")
        self.assertIn("keyboard_records", admin_dashboard["summary"])
        self.assertIn("eye_tracking_records", admin_dashboard["summary"])
        self.assertIn("stored_results", admin_dashboard)
        self.assertIn("component_totals", admin_dashboard["analytics"])

        admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}
        self.client.post(
            "/api/sessions/start",
            json={
                "participant_id": "",
                "full_name": "First Participant",
                "age_group": "18-22",
                "domain": "Computer Science",
                "ai_familiarity": "Beginner",
            },
        )
        participant_page = self.client.get("/api/admin/data/participants", headers=admin_headers)
        self.assertEqual(participant_page.status_code, 200)
        self.assertEqual(participant_page.json()["dataset"], "participants")
        self.assertIn("records", participant_page.json())
        self.assertEqual(participant_page.json()["records"][0]["participant_number"], 1)
        self.assertEqual(
            self.client.get("/api/admin/data/tracking", headers={"Authorization": f"Bearer {token}"}).status_code,
            403,
        )

    def test_completed_session_rejects_further_participant_activity(self) -> None:
        session, headers = self.start_participant("Completed Session")
        participant_id = session["participant_id"]
        participant = {
            "participant_id": participant_id,
            "full_name": "Completed Session",
            "age_group": "18-22",
            "domain": "Computer Science",
            "ai_familiarity": "Beginner",
        }
        completion = self.client.post(
            "/api/sessions/complete",
            headers=headers,
            json={
                "participant": participant,
                "session_started_at": "2026-08-05T12:00:00Z",
                "session_ended_at": "2026-08-05T12:01:00Z",
                "ended_early": True,
                "overall_paas_rating": None,
                "answers": [],
                "interaction_summary": {},
            },
        )
        self.assertEqual(completion.status_code, 200)

        requests = (
            ("post", "/api/sessions/assessment-start", {
                "participant_id": participant_id,
                "assessment_started_at": "2026-08-05T12:00:00Z",
                "camera_permission": "granted",
                "calibration_status": "not-required",
            }),
            ("post", "/api/questions/start", {
                "participant_id": participant_id,
                "question_id": "C1-MAIN",
                "llm": "Ollama",
                "started_at": "2026-08-05T12:00:00Z",
            }),
            ("put", "/api/keyboard", {
                "participant_id": participant_id,
                "question_id": "C1-MAIN",
            }),
            ("put", "/api/mouse", {
                "participant_id": participant_id,
                "question_id": "C1-MAIN",
            }),
            ("post", "/api/llm/chat/stream", {
                "participant_id": participant_id,
                "question_id": "C1-MAIN",
                "provider": "Ollama",
                "message": "This must not be streamed after completion.",
            }),
            ("post", "/api/code/run", {
                "language": "python",
                "source_code": "print(1)",
            }),
            ("post", "/api/answers/submit", {
                "participant_id": participant_id,
                "question_id": "C1-MAIN",
                "question_number": 1,
                "llm": "Ollama",
                "answer": "This answer must not be saved after completion.",
                "started_at": "2026-08-05T12:00:00Z",
                "submitted_at": "2026-08-05T12:01:00Z",
                "duration_seconds": 60,
            }),
        )
        for method, path, payload in requests:
            with self.subTest(path=path):
                response = getattr(self.client, method)(path, headers=headers, json=payload)
                self.assertEqual(response.status_code, 409)
                self.assertEqual(response.json()["detail"], "Participant session has ended")

        # The durable completion record must still block activity after a
        # backend restart clears the in-memory concurrency state.
        main.SESSION_STATE.clear()
        response = self.client.put(
            "/api/keyboard",
            headers=headers,
            json={"participant_id": participant_id, "question_id": "C1-MAIN"},
        )
        self.assertEqual(response.status_code, 409)

    def test_static_health_and_common_endpoint_errors(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/app.js").status_code, 200)
        self.assertEqual(self.client.get("/styles.css").status_code, 200)
        self.assertEqual(self.client.get("/api/health").json()["database_connected"], True)
        self.assertEqual(self.client.post("/api/sessions/start", json={}).status_code, 422)

        session, headers = self.start_participant("Error Contract Test")
        self.assertEqual(
            self.client.post(
                "/api/code/run",
                headers=headers,
                json={"language": "javascript", "source_code": "console.log(1)"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.put(
                "/api/keyboard",
                json={"participant_id": session["participant_id"], "question_id": "C1-MAIN"},
            ).status_code,
            401,
        )

    def test_admin_unknown_routes_return_not_found(self) -> None:
        login = self.client.post(
            "/api/auth/admin/login",
            json={"username": main.ADMIN_USERNAME, "password": self._admin_password()},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        self.assertEqual(self.client.get("/api/admin/data/unknown", headers=headers).status_code, 404)
        self.assertEqual(self.client.get("/api/admin/exports/unknown.csv", headers=headers).status_code, 404)

    def test_removed_unused_routes_are_not_available(self) -> None:
        self.assertEqual(self.client.get("/api/auth/status").status_code, 404)
        self.assertEqual(self.client.post("/api/session-recordings/start").status_code, 404)
        self.assertEqual(self.client.get("/api/admin/reports/answers.csv").status_code, 404)
        self.assertEqual(self.client.post("/api/llm/chat").status_code, 404)

    def test_storage_adds_new_columns_to_existing_tracking_table(self) -> None:
        main.storage.upsert("schema_evolution", ["participant_id", "status"], {"participant_id": "P1", "status": "active"}, ("participant_id",))
        main.storage.upsert("schema_evolution", ["participant_id", "status", "detail"], {"participant_id": "P1", "status": "active", "detail": "Ready"}, ("participant_id",))
        with main.storage._connect() as connection:
            value = connection.execute("SELECT detail FROM schema_evolution WHERE participant_id='P1'").fetchone()[0]
        self.assertEqual(value, "Ready")

    def test_nasa_tlx_workload_rating_validation_and_calculation(self) -> None:
        session, headers = self.start_participant("NASA TLX Validation Participant")
        p_id = session["participant_id"]
        self.start_question(session, headers, "C1-MAIN")

        # Reject values < 1
        r_zero = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "mental_demand": 0, "physical_demand": 5, "temporal_demand": 5,
                "performance": 5, "effort": 5, "frustration": 5,
            },
        )
        self.assertEqual(r_zero.status_code, 422)

        # Reject values > 10
        r_eleven = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "mental_demand": 11, "physical_demand": 5, "temporal_demand": 5,
                "performance": 5, "effort": 5, "frustration": 5,
            },
        )
        self.assertEqual(r_eleven.status_code, 422)

        # Reject incomplete survey (missing dimension)
        r_incomplete = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "mental_demand": 5, "physical_demand": 5,
            },
        )
        self.assertEqual(r_incomplete.status_code, 422)

        # Single legacy workload_rating alone must be rejected
        r_legacy_only = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "workload_rating": 7,
            },
        )
        self.assertEqual(r_legacy_only.status_code, 422)

        # Min valid input (all 1 -> 1.0)
        r_min = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "mental_demand": 1, "physical_demand": 1, "temporal_demand": 1,
                "performance": 1, "effort": 1, "frustration": 1,
            },
        )
        self.assertEqual(r_min.status_code, 200)
        self.assertEqual(r_min.json()["nasa_tlx_score"], 1.0)

        # Max valid input (all 10 -> 10.0)
        r_max = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "mental_demand": 10, "physical_demand": 10, "temporal_demand": 10,
                "performance": 10, "effort": 10, "frustration": 10,
            },
        )
        self.assertEqual(r_max.status_code, 200)
        self.assertEqual(r_max.json()["nasa_tlx_score"], 10.0)

        # Example ratings: 8, 2, 7, 6, 8, 5 -> 36 / 6 = 6.0
        r_example = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "mental_demand": 8, "physical_demand": 2, "temporal_demand": 7,
                "performance": 6, "effort": 8, "frustration": 5,
            },
        )
        self.assertEqual(r_example.status_code, 200)
        self.assertEqual(r_example.json()["nasa_tlx_score"], 6.0)

    def test_question_difficulty_mapping(self) -> None:
        self.assertEqual(main.QUESTION_DIFFICULTY_MAP.get("C1-MAIN"), "Easy")
        self.assertEqual(main.QUESTION_DIFFICULTY_MAP.get("C1-SUB1"), "Easy")
        self.assertEqual(main.QUESTION_DIFFICULTY_MAP.get("L1-MAIN"), "Easy")
        self.assertEqual(main.QUESTION_DIFFICULTY_MAP.get("L1-SUB1"), "Easy")
        self.assertEqual(main.QUESTION_DIFFICULTY_MAP.get("A3-MAIN"), "Medium")
        self.assertEqual(main.QUESTION_DIFFICULTY_MAP.get("A3-SUB1"), "Medium")

    def test_workload_rating_updates_correct_participant_and_question(self) -> None:
        session, headers = self.start_participant("Rating Update Test")
        p_id = session["participant_id"]
        self.start_question(session, headers, "C1-MAIN")

        # Insert second level rows for C1-MAIN
        for sec in range(1, 4):
            self.client.post(
                "/api/multimodal-tracking/second",
                headers=headers,
                json={
                    "participant_id": p_id,
                    "question_id": "C1-MAIN",
                    "task_number": 1,
                    "elapsed_second": sec,
                    "camera": {
                        "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": sec,
                        "first_frame_id": sec*5-4, "last_frame_id": sec*5, "frame_count": 5, "paired_frame_count": 5,
                        "first_captured_at": "2026-08-10T00:00:00Z", "last_captured_at": "2026-08-10T00:00:01Z",
                        "eye_sample_count": 5, "eye_face_detected_ratio": 1.0, "mean_ear": 0.28, "min_ear": 0.22, "max_ear": 0.30,
                        "mean_perclos": 0.05, "max_perclos": 0.10, "dominant_gaze": "center", "gaze_change_count": 1, "saccade_count": 2,
                        "blink_events": 1, "blink_count_end": sec, "mean_blink_latency_ms": 150.0, "mean_head_pitch": 0.0, "mean_head_yaw": 0.0,
                        "dominant_fatigue": "low", "mean_tracking_confidence": 0.95, "facial_sample_count": 5, "facial_face_detected_ratio": 1.0,
                        "dominant_emotion": "neutral", "mean_emotion_confidence": 0.90, "emotion_change_count": 0, "angry_ratio": 0.0,
                        "disgust_ratio": 0.0, "fearful_ratio": 0.0, "happy_ratio": 0.1, "neutral_ratio": 0.9, "sad_ratio": 0.0, "surprised_ratio": 0.0
                    }
                }
            )

        resp = self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1,
                "mental_demand": 8, "physical_demand": 8, "temporal_demand": 8,
                "performance": 8, "effort": 8, "frustration": 8,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["nasa_tlx_score"], 8.0)

        summaries = [
            row for row in main.storage.list_records("tracking_data", 50)
            if row.get("component_type") == "question_tracking" and row.get("record_kind") == "summary"
            and str(row.get("participant_id")) == p_id and str(row.get("question_id")) == "C1-MAIN"
        ]
        self.assertEqual(len(summaries), 1)
        self.assertEqual(float(summaries[0]["nasa_tlx_score"]), 8.0)
        self.assertNotIn("cognitive_load", summaries[0])

    def test_workload_rating_upsert_prevents_duplicate_question_summary_rows(self) -> None:
        session, headers = self.start_participant("Upsert Test")
        p_id = session["participant_id"]
        self.start_question(session, headers, "L1-MAIN")

        for sec in range(1, 3):
            self.client.post(
                "/api/multimodal-tracking/second",
                headers=headers,
                json={
                    "participant_id": p_id, "question_id": "L1-MAIN", "task_number": 2, "elapsed_second": sec,
                    "behavior": {
                        "participant_id": p_id, "question_id": "L1-MAIN", "task_number": 2, "elapsed_second": sec,
                        "captured_at": "2026-08-10T00:00:00Z",
                        "keypress_count": 10, "backspace_count": 1, "typing_active": True, "thinking_pause_seconds": 0,
                        "mouse_move_count": 5, "cursor_distance_px": 100, "scroll_up_count": 0, "scroll_down_count": 0,
                        "scroll_count": 0, "mouse_active": True, "prompt_sent": False, "prompt_length_words": 0,
                        "prompt_count_so_far": 0, "time_since_last_prompt_seconds": 0, "prompt_sentiment": "none"
                    }
                }
            )

        self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "L1-MAIN", "task_number": 2,
                "mental_demand": 5, "physical_demand": 5, "temporal_demand": 5,
                "performance": 5, "effort": 5, "frustration": 5,
            },
        )
        self.client.post(
            "/api/questions/workload-rating",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "L1-MAIN", "task_number": 2,
                "mental_demand": 6, "physical_demand": 6, "temporal_demand": 6,
                "performance": 6, "effort": 6, "frustration": 6,
            },
        )

        summaries = [
            row for row in main.storage.list_records("tracking_data", 50)
            if row.get("component_type") == "question_tracking" and row.get("record_kind") == "summary"
            and str(row.get("participant_id")) == p_id and str(row.get("question_id")) == "L1-MAIN"
        ]
        self.assertEqual(len(summaries), 1)
        self.assertEqual(float(summaries[0]["nasa_tlx_score"]), 6.0)

    def test_one_participant_with_multiple_questions_receives_independent_ratings(self) -> None:
        session, headers = self.start_participant("Multi Question Rating Test")
        p_id = session["participant_id"]

        for q_id, task_num, rating_val in (
            ("C1-MAIN", 1, 2.0),
            ("C1-SUB1", 1, 5.0),
            ("L1-MAIN", 2, 9.0),
        ):
            self.start_question(session, headers, q_id)
            self.client.post(
                "/api/multimodal-tracking/second",
                headers=headers,
                json={
                    "participant_id": p_id, "question_id": q_id, "task_number": task_num, "elapsed_second": 1,
                    "behavior": {
                        "participant_id": p_id, "question_id": q_id, "task_number": task_num, "elapsed_second": 1,
                        "captured_at": "2026-08-10T00:00:00Z",
                        "keypress_count": 5, "backspace_count": 0, "typing_active": True, "thinking_pause_seconds": 0,
                        "mouse_move_count": 2, "cursor_distance_px": 20, "scroll_up_count": 0, "scroll_down_count": 0,
                        "scroll_count": 0, "mouse_active": True, "prompt_sent": False, "prompt_length_words": 0,
                        "prompt_count_so_far": 0, "time_since_last_prompt_seconds": 0, "prompt_sentiment": "none"
                    }
                }
            )
            res = self.client.post(
                "/api/questions/workload-rating",
                headers=headers,
                json={
                    "participant_id": p_id, "question_id": q_id, "task_number": task_num,
                    "mental_demand": rating_val, "physical_demand": rating_val, "temporal_demand": rating_val,
                    "performance": rating_val, "effort": rating_val, "frustration": rating_val,
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json()["nasa_tlx_score"], rating_val)

        ratings_records = main.storage.list_records("question_ratings", 10)
        p_ratings = [r for r in ratings_records if str(r.get("participant_id")) == p_id]
        self.assertEqual(len(p_ratings), 3)

    def test_second_level_multimodal_storage_allows_consecutive_seconds(self) -> None:
        session, headers = self.start_participant("Second Level Seq Test")
        p_id = session["participant_id"]

        for sec in range(1, 4):
            res = self.client.post(
                "/api/multimodal-tracking/second",
                headers=headers,
                json={
                    "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": sec,
                    "behavior": {
                        "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": sec,
                        "captured_at": "2026-08-10T00:00:00Z",
                        "keypress_count": 2, "backspace_count": 0, "typing_active": True, "thinking_pause_seconds": 0,
                        "mouse_move_count": 1, "cursor_distance_px": 10, "scroll_up_count": 0, "scroll_down_count": 0,
                        "scroll_count": 0, "mouse_active": True, "prompt_sent": False, "prompt_length_words": 0,
                        "prompt_count_so_far": 0, "time_since_last_prompt_seconds": 0, "prompt_sentiment": "none"
                    }
                }
            )
            self.assertEqual(res.status_code, 200)

        seconds = [
            row for row in main.storage.list_records("tracking_data", 50)
            if row.get("component_type") == "multimodal_tracking" and row.get("record_kind") == "second"
            and str(row.get("participant_id")) == p_id
        ]
        self.assertEqual(len(seconds), 3)

    def test_question_aggregation_excludes_missing_ear_zeros(self) -> None:
        session, headers = self.start_participant("EAR Math Test")
        p_id = session["participant_id"]

        # Second 1: valid eye data, mean_ear = 0.30
        self.client.post(
            "/api/multimodal-tracking/second",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 1,
                "camera": {
                    "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 1,
                    "first_frame_id": 1, "last_frame_id": 5, "frame_count": 5, "paired_frame_count": 5,
                    "first_captured_at": "2026-08-10T00:00:00Z", "last_captured_at": "2026-08-10T00:00:01Z",
                    "eye_sample_count": 5, "eye_face_detected_ratio": 1.0, "mean_ear": 0.30, "min_ear": 0.25, "max_ear": 0.32,
                    "mean_perclos": 0.0, "max_perclos": 0.0, "dominant_gaze": "center", "gaze_change_count": 0, "saccade_count": 0,
                    "blink_events": 0, "blink_count_end": 0, "mean_blink_latency_ms": 0.0, "mean_head_pitch": 0.0, "mean_head_yaw": 0.0,
                    "dominant_fatigue": "low", "mean_tracking_confidence": 0.95, "facial_sample_count": 0, "facial_face_detected_ratio": 0.0,
                    "dominant_emotion": "unknown", "mean_emotion_confidence": 0.0, "emotion_change_count": 0, "angry_ratio": 0.0,
                    "disgust_ratio": 0.0, "fearful_ratio": 0.0, "happy_ratio": 0.0, "neutral_ratio": 0.0, "sad_ratio": 0.0, "surprised_ratio": 0.0
                }
            }
        )
        # Second 2: no face detected (eye_face_detected_ratio = 0.0, mean_ear = 0.0)
        self.client.post(
            "/api/multimodal-tracking/second",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 2,
                "camera": {
                    "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 2,
                    "first_frame_id": 6, "last_frame_id": 10, "frame_count": 5, "paired_frame_count": 5,
                    "first_captured_at": "2026-08-10T00:00:01Z", "last_captured_at": "2026-08-10T00:00:02Z",
                    "eye_sample_count": 5, "eye_face_detected_ratio": 0.0, "mean_ear": 0.0, "min_ear": 0.0, "max_ear": 0.0,
                    "mean_perclos": 0.0, "max_perclos": 0.0, "dominant_gaze": "unknown", "gaze_change_count": 0, "saccade_count": 0,
                    "blink_events": 0, "blink_count_end": 0, "mean_blink_latency_ms": 0.0, "mean_head_pitch": 0.0, "mean_head_yaw": 0.0,
                    "dominant_fatigue": "unknown", "mean_tracking_confidence": 0.0, "facial_sample_count": 0, "facial_face_detected_ratio": 0.0,
                    "dominant_emotion": "unknown", "mean_emotion_confidence": 0.0, "emotion_change_count": 0, "angry_ratio": 0.0,
                    "disgust_ratio": 0.0, "fearful_ratio": 0.0, "happy_ratio": 0.0, "neutral_ratio": 0.0, "sad_ratio": 0.0, "surprised_ratio": 0.0
                }
            }
        )

        summary = main.build_question_tracking_summary(p_id, "C1-MAIN", 1)
        self.assertIsNotNone(summary)
        self.assertAlmostEqual(summary["mean_ear"], 0.30, places=2)
        self.assertAlmostEqual(summary["min_ear"], 0.25, places=2)

    def test_question_mean_blink_latency_weighted_by_blink_events(self) -> None:
        session, headers = self.start_participant("Blink Latency Math Test")
        p_id = session["participant_id"]

        # Second 1: 1 blink, latency = 100ms
        self.client.post(
            "/api/multimodal-tracking/second",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 1,
                "camera": {
                    "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 1,
                    "first_frame_id": 1, "last_frame_id": 5, "frame_count": 5, "paired_frame_count": 5,
                    "first_captured_at": "2026-08-10T00:00:00Z", "last_captured_at": "2026-08-10T00:00:01Z",
                    "eye_sample_count": 5, "eye_face_detected_ratio": 1.0, "mean_ear": 0.28, "min_ear": 0.22, "max_ear": 0.30,
                    "mean_perclos": 0.0, "max_perclos": 0.0, "dominant_gaze": "center", "gaze_change_count": 0, "saccade_count": 0,
                    "blink_events": 1, "blink_count_end": 1, "mean_blink_latency_ms": 100.0, "mean_head_pitch": 0.0, "mean_head_yaw": 0.0,
                    "dominant_fatigue": "low", "mean_tracking_confidence": 0.95, "facial_sample_count": 0, "facial_face_detected_ratio": 0.0,
                    "dominant_emotion": "unknown", "mean_emotion_confidence": 0.0, "emotion_change_count": 0, "angry_ratio": 0.0,
                    "disgust_ratio": 0.0, "fearful_ratio": 0.0, "happy_ratio": 0.0, "neutral_ratio": 0.0, "sad_ratio": 0.0, "surprised_ratio": 0.0
                }
            }
        )
        # Second 2: 3 blinks, latency = 200ms
        self.client.post(
            "/api/multimodal-tracking/second",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 2,
                "camera": {
                    "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 2,
                    "first_frame_id": 6, "last_frame_id": 10, "frame_count": 5, "paired_frame_count": 5,
                    "first_captured_at": "2026-08-10T00:00:01Z", "last_captured_at": "2026-08-10T00:00:02Z",
                    "eye_sample_count": 5, "eye_face_detected_ratio": 1.0, "mean_ear": 0.28, "min_ear": 0.22, "max_ear": 0.30,
                    "mean_perclos": 0.0, "max_perclos": 0.0, "dominant_gaze": "center", "gaze_change_count": 0, "saccade_count": 0,
                    "blink_events": 3, "blink_count_end": 4, "mean_blink_latency_ms": 200.0, "mean_head_pitch": 0.0, "mean_head_yaw": 0.0,
                    "dominant_fatigue": "low", "mean_tracking_confidence": 0.95, "facial_sample_count": 0, "facial_face_detected_ratio": 0.0,
                    "dominant_emotion": "unknown", "mean_emotion_confidence": 0.0, "emotion_change_count": 0, "angry_ratio": 0.0,
                    "disgust_ratio": 0.0, "fearful_ratio": 0.0, "happy_ratio": 0.0, "neutral_ratio": 0.0, "sad_ratio": 0.0, "surprised_ratio": 0.0
                }
            }
        )

        summary = main.build_question_tracking_summary(p_id, "C1-MAIN", 1)
        self.assertIsNotNone(summary)
        # (1*100 + 3*200) / 4 = 175.0
        self.assertAlmostEqual(summary["mean_blink_latency_ms"], 175.0, places=2)
        self.assertEqual(summary["total_blink_events"], 4)

    def test_total_blink_events_is_question_specific(self) -> None:
        session, headers = self.start_participant("Blink Count Test")
        p_id = session["participant_id"]

        self.client.post(
            "/api/multimodal-tracking/second",
            headers=headers,
            json={
                "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 1,
                "camera": {
                    "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": 1,
                    "first_frame_id": 1, "last_frame_id": 5, "frame_count": 5, "paired_frame_count": 5,
                    "first_captured_at": "2026-08-10T00:00:00Z", "last_captured_at": "2026-08-10T00:00:01Z",
                    "eye_sample_count": 5, "eye_face_detected_ratio": 1.0, "mean_ear": 0.28, "min_ear": 0.22, "max_ear": 0.30,
                    "mean_perclos": 0.0, "max_perclos": 0.0, "dominant_gaze": "center", "gaze_change_count": 0, "saccade_count": 0,
                    "blink_events": 2, "blink_count_end": 50, "mean_blink_latency_ms": 150.0, "mean_head_pitch": 0.0, "mean_head_yaw": 0.0,
                    "dominant_fatigue": "low", "mean_tracking_confidence": 0.95, "facial_sample_count": 0, "facial_face_detected_ratio": 0.0,
                    "dominant_emotion": "unknown", "mean_emotion_confidence": 0.0, "emotion_change_count": 0, "angry_ratio": 0.0,
                    "disgust_ratio": 0.0, "fearful_ratio": 0.0, "happy_ratio": 0.0, "neutral_ratio": 0.0, "sad_ratio": 0.0, "surprised_ratio": 0.0
                }
            }
        )
        summary = main.build_question_tracking_summary(p_id, "C1-MAIN", 1)
        self.assertEqual(summary["total_blink_events"], 2)

    def test_facial_dominant_emotion_transition_count_across_adjacent_seconds(self) -> None:
        session, headers = self.start_participant("Facial Transitions Test")
        p_id = session["participant_id"]

        emotions = ["neutral", "happy", "sad"]
        for sec, emotion in enumerate(emotions, 1):
            self.client.post(
                "/api/multimodal-tracking/second",
                headers=headers,
                json={
                    "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": sec,
                    "camera": {
                        "participant_id": p_id, "question_id": "C1-MAIN", "task_number": 1, "elapsed_second": sec,
                        "first_frame_id": sec*5-4, "last_frame_id": sec*5, "frame_count": 5, "paired_frame_count": 5,
                        "first_captured_at": "2026-08-10T00:00:00Z", "last_captured_at": "2026-08-10T00:00:01Z",
                        "eye_sample_count": 0, "eye_face_detected_ratio": 0.0, "mean_ear": 0.0, "min_ear": 0.0, "max_ear": 0.0,
                        "mean_perclos": 0.0, "max_perclos": 0.0, "dominant_gaze": "unknown", "gaze_change_count": 0, "saccade_count": 0,
                        "blink_events": 0, "blink_count_end": 0, "mean_blink_latency_ms": 0.0, "mean_head_pitch": 0.0, "mean_head_yaw": 0.0,
                        "dominant_fatigue": "low", "mean_tracking_confidence": 0.0, "facial_sample_count": 5, "facial_face_detected_ratio": 1.0,
                        "dominant_emotion": emotion, "mean_emotion_confidence": 0.90, "emotion_change_count": 0, "angry_ratio": 0.0,
                        "disgust_ratio": 0.0, "fearful_ratio": 0.0, "happy_ratio": 1.0 if emotion == "happy" else 0.0,
                        "neutral_ratio": 1.0 if emotion == "neutral" else 0.0, "sad_ratio": 1.0 if emotion == "sad" else 0.0, "surprised_ratio": 0.0
                    }
                }
            )

        summary = main.build_question_tracking_summary(p_id, "C1-MAIN", 1)
        self.assertEqual(summary["dominant_emotion_transition_count"], 2)

    def test_csv_export_contains_new_ground_truth_fields(self) -> None:
        login = self.client.post(
            "/api/auth/admin/login",
            json={"username": main.ADMIN_USERNAME, "password": self._admin_password()},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        res = self.client.get("/api/admin/exports/question-level-features.csv", headers=headers)
        self.assertEqual(res.status_code, 200)
        header_line = res.text.splitlines()[0]
        self.assertIn("question_difficulty", header_line)
        self.assertIn("mental_demand", header_line)
        self.assertIn("physical_demand", header_line)
        self.assertIn("temporal_demand", header_line)
        self.assertIn("performance", header_line)
        self.assertIn("effort", header_line)
        self.assertIn("frustration", header_line)
        self.assertIn("nasa_tlx_score", header_line)
        self.assertNotIn("cognitive_load", header_line)
        self.assertNotIn("workload_rating", header_line)

    def test_session_completion_succeeds_without_overall_nasa_survey(self) -> None:
        session, headers = self.start_participant("Session Completion Test")
        p_id = session["participant_id"]
        participant = {
            "participant_id": p_id, "full_name": "Session Completion Test", "age_group": "18-22",
            "domain": "Computer Science", "ai_familiarity": "Beginner",
        }
        completion = self.client.post(
            "/api/sessions/complete",
            headers=headers,
            json={
                "participant": participant,
                "session_started_at": "2026-08-05T12:00:00Z",
                "session_ended_at": "2026-08-05T12:10:00Z",
                "ended_early": False,
                "answers": [],
                "interaction_summary": {},
            },
        )
        self.assertEqual(completion.status_code, 200)
        self.assertEqual(completion.json()["success"], True)

    def test_removed_ml_training_and_inference_endpoints(self) -> None:
        login = self.client.post(
            "/api/auth/admin/login",
            json={"username": main.ADMIN_USERNAME, "password": self._admin_password()},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        train_res = self.client.post("/api/admin/ml/train", headers=headers, json={"use_synthetic_if_empty": True})
        self.assertEqual(train_res.status_code, 404)

        session, p_headers = self.start_participant("ML Inference Test")
        pred_res = self.client.post(
            "/api/ml/predict-question-load",
            headers=p_headers,
            json={"question_id": "C1-MAIN"},
        )
        self.assertEqual(pred_res.status_code, 404)

    def test_formula_v1_top_level_weights_sum_to_one(self) -> None:
        from cognitive_load_formula import TOP_LEVEL_WEIGHTS
        total = sum(TOP_LEVEL_WEIGHTS.values())
        self.assertAlmostEqual(total, 1.00, places=6)

    def test_formula_v1_internal_component_weights(self) -> None:
        from cognitive_load_formula import (
            EYE_INTERNAL_WEIGHTS,
            FACIAL_INTERNAL_WEIGHTS,
            KEYBOARD_INTERNAL_WEIGHTS,
            MOUSE_INTERNAL_WEIGHTS,
            AI_INTERNAL_WEIGHTS,
        )
        self.assertAlmostEqual(sum(EYE_INTERNAL_WEIGHTS.values()), 1.00, places=6)
        self.assertAlmostEqual(sum(FACIAL_INTERNAL_WEIGHTS.values()), 1.00, places=6)
        self.assertAlmostEqual(sum(KEYBOARD_INTERNAL_WEIGHTS.values()), 1.00, places=6)
        self.assertAlmostEqual(sum(MOUSE_INTERNAL_WEIGHTS.values()), 1.00, places=6)
        self.assertAlmostEqual(sum(AI_INTERNAL_WEIGHTS.values()), 1.00, places=6)

    def test_question_level_semantics_one_row_and_rate_calculations(self) -> None:
        from cognitive_load_formula import calculate_question_feature_rates
        # 120 second question
        row = {
            "duration_seconds": 120,
            "total_blink_events": 30,
            "total_saccades": 40,
            "total_gaze_changes": 20,
            "total_emotion_changes": 10,
            "dominant_emotion_transition_count": 4,
            "thinking_pause_count": 6,
            "total_mouse_moves": 100,
            "total_cursor_distance_px": 300,
            "total_scroll_count": 12,
            "total_prompts": 3,
            "prompt_active_seconds": 30,
            "neutral_ratio": 0.8,
            "angry_ratio": 0.05,
            "disgust_ratio": 0.05,
            "fearful_ratio": 0.0,
            "sad_ratio": 0.0,
        }
        rates = calculate_question_feature_rates(row)
        # 120s = 2 mins. 30 blinks / 2 mins = 15 blinks/min
        self.assertEqual(rates["blink_rate_per_min"], 15.0)
        self.assertEqual(rates["saccade_rate_per_min"], 20.0)
        self.assertEqual(rates["gaze_change_rate_per_min"], 10.0)
        self.assertEqual(rates["emotion_change_rate_per_min"], 5.0)
        self.assertEqual(rates["emotion_transition_rate_per_min"], 2.0)
        self.assertEqual(rates["thinking_pause_rate_per_min"], 3.0)
        self.assertEqual(rates["mouse_move_rate_per_min"], 50.0)
        # Cursor distance per sec: 300 / 120 = 2.5 px/sec
        self.assertEqual(rates["cursor_distance_rate_px_per_sec"], 2.5)
        self.assertEqual(rates["scroll_rate_per_min"], 6.0)
        self.assertEqual(rates["prompt_rate_per_min"], 1.5)
        self.assertEqual(rates["reprompt_rate_per_min"], 1.0)
        self.assertIsNone(rates["prompt_active_ratio"])
        self.assertEqual(rates["prompt_sent_ratio"], 0.25)
        self.assertAlmostEqual(rates["non_neutral_ratio"], 0.20, places=4)
        self.assertAlmostEqual(rates["negative_affect_ratio"], 0.10, places=4)

    def test_nasa_component_normalization_and_performance_direction(self) -> None:
        from cognitive_load_formula import calculate_nasa_component
        n_min, _ = calculate_nasa_component(1.0)
        self.assertEqual(n_min, 0.0)

        n_max, _ = calculate_nasa_component(10.0)
        self.assertEqual(n_max, 1.0)

        n_seven, _ = calculate_nasa_component(7.0)
        self.assertAlmostEqual(n_seven, 6.0 / 9.0, places=6)

        score_good_perf = main.calculate_nasa_tlx_score(1, 1, 1, 1, 1, 1)
        score_poor_perf = main.calculate_nasa_tlx_score(1, 1, 1, 10, 1, 1)
        self.assertGreater(score_poor_perf, score_good_perf)

    def test_exact_final_formula_example_63_67(self) -> None:
        from cognitive_load_formula import build_question_component_score
        mock_profile = {
            "version": "V1.0",
            "features": {
                "mean_ear": {"p05": 0.0, "p95": 1.0},
                "mean_perclos": {"p05": 0.0, "p95": 1.0},
                "blink_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
                "mean_blink_latency_ms": {"p05": 0.0, "p95": 1.0},
                "saccade_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
                "gaze_change_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},

                "emotion_change_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "emotion_transition_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "non_neutral_ratio": {"p05": 0.0, "p95": 1.0},
                "negative_affect_ratio": {"p05": 0.0, "p95": 1.0},

                "backspace_rate": {"p05": 0.0, "p95": 1.0},
                "thinking_pause_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "mean_thinking_pause_seconds": {"p05": 0.0, "p95": 1.0},
                "max_thinking_pause_seconds": {"p05": 0.0, "p95": 1.0},

                "scroll_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "cursor_distance_rate_px_per_sec": {"p05": 0.0, "p95": 1.0},
                "mouse_move_rate_per_min": {"p05": 0.0, "p95": 1.0},

                "prompt_rate_per_min": {"p05": 0.0, "p95": 2.3333333333333335},
                "reprompt_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "average_prompt_length_words": {"p05": 0.0, "p95": 1.0},
                "max_prompt_length_words": {"p05": 0.0, "p95": 1.0},
                "prompt_active_ratio": {"p05": 0.0, "p95": 1.0},
            }
        }
        row = {
            "duration_seconds": 60,
            "mean_ear": 0.30,
            "mean_perclos": 0.70,
            "total_blink_events": 0.70,
            "mean_blink_latency_ms": 0.70,
            "total_saccades": 0.70,
            "total_gaze_changes": 0.70,

            "total_emotion_changes": 0.40,
            "dominant_emotion_transition_count": 0.40,
            "neutral_ratio": 0.60,
            "angry_ratio": 0.40,

            "backspace_rate": 0.65,
            "thinking_pause_count": 0.65,
            "mean_thinking_pause_seconds": 0.65,
            "max_thinking_pause_seconds": 0.65,

            "total_scroll_count": 0.45,
            "total_cursor_distance_px": 27.0,
            "total_mouse_moves": 0.45,
            "mouse_active_ratio": 0.55,

            "total_prompts": 1.75,
            "average_prompt_length_words": 0.75,
            "max_prompt_length_words": 0.75,
            "prompt_sent_seconds": 45,

            "nasa_tlx_score": 7.0,
            "camera_available_ratio": 1.0,
            "behavior_available_ratio": 1.0,
            "mean_tracking_confidence": 0.9,
            "face_detected_ratio": 1.0,
            "valid_eye_metric_samples": 10,
            "total_eye_samples": 10,
            "total_facial_samples": 10,
        }
        res = build_question_component_score(row, mock_profile)
        self.assertEqual(res["eye_score"], 0.70)
        self.assertEqual(res["facial_score"], 0.40)
        self.assertEqual(res["keyboard_score"], 0.65)
        self.assertEqual(res["mouse_score"], 0.45)
        self.assertEqual(res["ai_interaction_score"], 0.75)
        self.assertEqual(res["nasa_tlx_score"], 7.0)
        self.assertAlmostEqual(res["nasa_component"], 6.0/9.0, places=4)
        self.assertEqual(res["cognitive_load"], 63.67)

    def test_formula_boundaries(self) -> None:
        from cognitive_load_formula import build_question_component_score
        mock_profile = {
            "version": "V1.0",
            "features": {
                "mean_ear": {"p05": 0.0, "p95": 1.0},
                "mean_perclos": {"p05": 0.0, "p95": 1.0},
                "blink_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
                "mean_blink_latency_ms": {"p05": 0.0, "p95": 1.0},
                "saccade_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
                "gaze_change_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},

                "emotion_change_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "emotion_transition_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "non_neutral_ratio": {"p05": 0.0, "p95": 1.0},
                "negative_affect_ratio": {"p05": 0.0, "p95": 1.0},

                "backspace_rate": {"p05": 0.0, "p95": 1.0},
                "thinking_pause_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "mean_thinking_pause_seconds": {"p05": 0.0, "p95": 1.0},
                "max_thinking_pause_seconds": {"p05": 0.0, "p95": 1.0},

                "scroll_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "cursor_distance_rate_px_per_sec": {"p05": 0.0, "p95": 1.0},
                "mouse_move_rate_per_min": {"p05": 0.0, "p95": 1.0},

                "prompt_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "reprompt_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "average_prompt_length_words": {"p05": 0.0, "p95": 1.0},
                "max_prompt_length_words": {"p05": 0.0, "p95": 1.0},
                "prompt_active_ratio": {"p05": 0.0, "p95": 1.0},
            }
        }
        row_min = {
            "duration_seconds": 60,
            "total_eye_samples": 100,
            "valid_eye_metric_samples": 100,
            "total_facial_samples": 100,
            "face_detected_ratio": 1.0,
            "behavior_available_ratio": 1.0,
            "mean_ear": 1.0,
            "mean_perclos": 0.0,
            "total_blink_events": 0,
            "mean_blink_latency_ms": 0.0,
            "total_saccades": 0,
            "total_gaze_changes": 0,
            "total_emotion_changes": 0,
            "dominant_emotion_transition_count": 0,
            "neutral_ratio": 1.0,
            "angry_ratio": 0.0,
            "backspace_rate": 0.0,
            "thinking_pause_count": 0,
            "mean_thinking_pause_seconds": 0.0,
            "max_thinking_pause_seconds": 0.0,
            "total_scroll_count": 0,
            "total_cursor_distance_px": 0,
            "total_mouse_moves": 0,
            "mouse_active_ratio": 1.0,
            "total_prompts": 0,
            "average_prompt_length_words": 0.0,
            "max_prompt_length_words": 0.0,
            "prompt_sent_seconds": 0,
            "nasa_tlx_score": 1.0,
        }
        res_min = build_question_component_score(row_min, mock_profile)
        self.assertEqual(res_min["cognitive_load"], 0.0)

        row_max = {
            "duration_seconds": 60,
            "total_eye_samples": 100,
            "valid_eye_metric_samples": 100,
            "total_facial_samples": 100,
            "face_detected_ratio": 1.0,
            "behavior_available_ratio": 1.0,
            "mean_ear": 0.0,
            "mean_perclos": 1.0,
            "total_blink_events": 1,
            "mean_blink_latency_ms": 1.0,
            "total_saccades": 60,
            "total_gaze_changes": 60,
            "total_emotion_changes": 60,
            "dominant_emotion_transition_count": 60,
            "neutral_ratio": 0.0,
            "angry_ratio": 1.0,
            "backspace_rate": 1.0,
            "thinking_pause_count": 60,
            "mean_thinking_pause_seconds": 1.0,
            "max_thinking_pause_seconds": 1.0,
            "total_scroll_count": 60,
            "total_cursor_distance_px": 60,
            "total_mouse_moves": 60,
            "mouse_active_ratio": 0.0,
            "total_prompts": 60,
            "average_prompt_length_words": 1.0,
            "max_prompt_length_words": 1.0,
            "prompt_sent_seconds": 60,
            "nasa_tlx_score": 10.0,
        }
        res_max = build_question_component_score(row_max, mock_profile)
        self.assertEqual(res_max["cognitive_load"], 100.0)

    def test_missing_data_and_coverage(self) -> None:
        from cognitive_load_formula import build_question_component_score
        res_no_prof = build_question_component_score({"duration_seconds": 60, "nasa_tlx_score": 5.0}, None)
        self.assertEqual(res_no_prof["formula_status"], "normalization_profile_missing")
        self.assertIsNone(res_no_prof["cognitive_load"])

    def test_session_cognitive_load_aggregation(self) -> None:
        from cognitive_load_formula import build_session_cognitive_load
        q1 = {"participant_id": "COG0001", "question_id": "C1-MAIN", "task_number": 1, "duration_seconds": 60, "cognitive_load": 40.0, "eye_score": 0.4, "facial_score": 0.4, "keyboard_score": 0.4, "mouse_score": 0.4, "ai_interaction_score": 0.4, "nasa_component": 0.4, "data_quality_score": 90.0, "formula_version": "V1.0", "normalization_version": "V1.0", "formula_status": "ok"}
        q2 = {"participant_id": "COG0001", "question_id": "C1-SUB1", "task_number": 1, "duration_seconds": 120, "cognitive_load": 60.0, "eye_score": 0.6, "facial_score": 0.6, "keyboard_score": 0.6, "mouse_score": 0.6, "ai_interaction_score": 0.6, "nasa_component": 0.6, "data_quality_score": 80.0, "formula_version": "V1.0", "normalization_version": "V1.0", "formula_status": "ok"}
        q3 = {"participant_id": "COG0001", "question_id": "L1-MAIN", "task_number": 2, "duration_seconds": 60, "cognitive_load": 80.0, "eye_score": 0.8, "facial_score": 0.8, "keyboard_score": 0.8, "mouse_score": 0.8, "ai_interaction_score": 0.8, "nasa_component": 0.8, "data_quality_score": 85.0, "formula_version": "V1.0", "normalization_version": "V1.0", "formula_status": "ok"}

        session_summary = build_session_cognitive_load([q1, q2, q3])
        self.assertIsNotNone(session_summary)
        self.assertEqual(session_summary["questions_completed"], 3)
        self.assertEqual(session_summary["total_session_duration_seconds"], 240.0)
        self.assertEqual(session_summary["mean_cognitive_load"], 60.0)
        self.assertEqual(session_summary["duration_weighted_cognitive_load"], 60.0)
        self.assertEqual(session_summary["min_cognitive_load"], 40.0)
        self.assertEqual(session_summary["max_cognitive_load"], 80.0)
        self.assertEqual(session_summary["highest_load_question"], "L1-MAIN")
        self.assertEqual(session_summary["lowest_load_question"], "C1-MAIN")

    def test_derived_tables_exports_and_uniqueness(self) -> None:
        login = self.client.post(
            "/api/auth/admin/login",
            json={"username": main.ADMIN_USERNAME, "password": self._admin_password()},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        r1 = self.client.get("/api/admin/exports/question-level-component-scores.csv", headers=headers)
        self.assertEqual(r1.status_code, 200)
        self.assertIn("eye_score", r1.text)
        self.assertIn("cognitive_load", r1.text)

        r2 = self.client.get("/api/admin/exports/session-cognitive-load.csv", headers=headers)
        self.assertEqual(r2.status_code, 200)
        self.assertIn("mean_cognitive_load", r2.text)
        self.assertIn("duration_weighted_cognitive_load", r2.text)

    def test_normalization_missing_and_empty_profile(self) -> None:
        from cognitive_load_formula import build_question_component_score
        empty_prof = {"version": "V1.0", "features": {}}
        row = {"duration_seconds": 60, "nasa_tlx_score": 5.0, "total_eye_samples": 100, "valid_eye_metric_samples": 100}
        res = build_question_component_score(row, empty_prof)
        self.assertIsNone(res["cognitive_load"])
        self.assertEqual(res["formula_status"], "insufficient_component_data")

    def test_normalization_invalid_p05_p95_and_deviation(self) -> None:
        from cognitive_load_formula import normalize_feature_r, normalize_feature_d
        self.assertIsNone(normalize_feature_r(0.5, None, 1.0))
        self.assertIsNone(normalize_feature_r(0.5, 0.0, None))
        self.assertIsNone(normalize_feature_r(0.5, 0.5, 0.5))
        self.assertIsNone(normalize_feature_d(0.5, None, 1.0))
        self.assertIsNone(normalize_feature_d(0.5, 0.5, 0.0))

    def test_missing_modality_vs_genuine_zero(self) -> None:
        from cognitive_load_formula import calculate_eye_score, calculate_facial_score, calculate_mouse_score, calculate_ai_interaction_score
        prof = {
            "mean_ear": {"p05": 0.0, "p95": 1.0},
            "mean_perclos": {"p05": 0.0, "p95": 1.0},
            "blink_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
            "mean_blink_latency_ms": {"p05": 0.0, "p95": 1.0},
            "saccade_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
            "gaze_change_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},

            "emotion_change_rate_per_min": {"p05": 0.0, "p95": 1.0},
            "emotion_transition_rate_per_min": {"p05": 0.0, "p95": 1.0},
            "non_neutral_ratio": {"p05": 0.0, "p95": 1.0},
            "negative_affect_ratio": {"p05": 0.0, "p95": 1.0},

            "scroll_rate_per_min": {"p05": 0.0, "p95": 1.0},
            "cursor_distance_rate_px_per_sec": {"p05": 0.0, "p95": 1.0},
            "mouse_move_rate_per_min": {"p05": 0.0, "p95": 1.0},

            "prompt_rate_per_min": {"p05": 0.0, "p95": 1.0},
            "reprompt_rate_per_min": {"p05": 0.0, "p95": 1.0},
            "average_prompt_length_words": {"p05": 0.0, "p95": 1.0},
            "max_prompt_length_words": {"p05": 0.0, "p95": 1.0},
        }

        # 1. No eye samples -> Eye score = None
        rates_empty = {"duration_minutes": 1.0, "duration_seconds": 60.0}
        row_no_eye = {"total_eye_samples": 0, "valid_eye_metric_samples": 0}
        e_score, _ = calculate_eye_score(rates_empty, row_no_eye, prof)
        self.assertIsNone(e_score)

        # 2. Eye active, zero blinks -> blink_rate = 0 legitimate zero, blink_latency = None
        row_eye_zero_blinks = {"total_eye_samples": 100, "valid_eye_metric_samples": 100, "mean_ear": 0.3, "mean_perclos": 0.1, "total_blink_events": 0, "total_saccades": 10, "total_gaze_changes": 5}
        rates_eye = {"blink_rate_per_min": 0.0, "saccade_rate_per_min": 10.0, "gaze_change_rate_per_min": 5.0}
        e_score2, cov2 = calculate_eye_score(rates_eye, row_eye_zero_blinks, prof)
        self.assertIsNotNone(e_score2)
        self.assertEqual(cov2, 0.85)

        # 3. No facial samples -> Facial score = None
        row_no_facial = {"total_facial_samples": 0, "face_detected_ratio": 0.0}
        f_score, _ = calculate_facial_score(rates_empty, row_no_facial, prof)
        self.assertIsNone(f_score)

        # 4. Mouse tracking unavailable -> Mouse score = None, mouse_active_ratio not treated as 0 (inactivity not 1)
        row_no_mouse = {"behavior_available_ratio": 0.0, "mouse_active_ratio": None}
        m_score, _ = calculate_mouse_score(rates_empty, row_no_mouse, prof)
        self.assertIsNone(m_score)

        # 5. Mouse tracking valid, participant never moved mouse -> mouse_active_ratio = 0 is legitimate
        row_mouse_zero = {"behavior_available_ratio": 1.0, "mouse_active_ratio": 0.0, "total_mouse_moves": 0, "total_cursor_distance_px": 0, "total_scroll_count": 0}
        rates_mouse = {"scroll_rate_per_min": 0.0, "cursor_distance_rate_px_per_sec": 0.0, "mouse_move_rate_per_min": 0.0}
        m_score2, _ = calculate_mouse_score(rates_mouse, row_mouse_zero, prof)
        self.assertIsNotNone(m_score2)

        # 6. Prompt tracking unavailable -> AI score = None
        row_no_ai = {"behavior_available_ratio": 0.0}
        a_score, _ = calculate_ai_interaction_score(rates_empty, row_no_ai, prof)
        self.assertIsNone(a_score)

    def test_second_level_duplicate_upsert_uniqueness(self) -> None:
        storage = main.storage
        rec1 = {
            "component_type": "multimodal_tracking",
            "record_kind": "second",
            "participant_id": "COGTEST_DUP",
            "question_id": "Q1",
            "task_number": 1,
            "elapsed_second": 1,
            "captured_at": "2026-08-11T04:00:00Z",
            "camera_available": True,
            "behavior_available": True,
        }
        rec1_update = {**rec1, "captured_at": "2026-08-11T04:00:01Z"}

        conflicts = ("component_type", "record_kind", "participant_id", "question_id", "task_number", "elapsed_second")
        fields = list(rec1.keys())

        storage.upsert("tracking_data", fields, rec1, conflict_fields=conflicts)
        storage.upsert("tracking_data", fields, rec1_update, conflict_fields=conflicts)

        rows = [
            r for r in storage.list_records("tracking_data", 10_000)
            if r.get("participant_id") == "COGTEST_DUP"
            and r.get("record_kind") == "second"
            and int(float(r.get("elapsed_second", 0))) == 1
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["captured_at"], "2026-08-11T04:00:01Z")

        rec2 = {**rec1, "elapsed_second": 2}
        storage.upsert("tracking_data", fields, rec2, conflict_fields=conflicts)

        all_sec_rows = [
            r for r in storage.list_records("tracking_data", 10_000)
            if r.get("participant_id") == "COGTEST_DUP"
            and r.get("record_kind") == "second"
        ]
        self.assertEqual(len(all_sec_rows), 2)

    def test_session_version_isolation(self) -> None:
        from cognitive_load_formula import build_session_cognitive_load
        q1_n1 = {
            "participant_id": "P_VER",
            "question_id": "Q1",
            "task_number": 1,
            "duration_seconds": 60,
            "cognitive_load": 50.0,
            "formula_version": "V1.0",
            "normalization_version": "N1",
            "formula_status": "ok",
        }
        q1_n2 = {
            "participant_id": "P_VER",
            "question_id": "Q1",
            "task_number": 1,
            "duration_seconds": 60,
            "cognitive_load": 70.0,
            "formula_version": "V1.0",
            "normalization_version": "N2",
            "formula_status": "ok",
        }

        all_rows = [q1_n1, q1_n2]
        s_n1 = build_session_cognitive_load(all_rows, participant_id="P_VER", target_formula_version="V1.0", target_normalization_version="N1")
        self.assertIsNotNone(s_n1)
        self.assertEqual(s_n1["questions_completed"], 1)
        self.assertEqual(s_n1["mean_cognitive_load"], 50.0)

        s_n2 = build_session_cognitive_load(all_rows, participant_id="P_VER", target_formula_version="V1.0", target_normalization_version="N2")
        self.assertIsNotNone(s_n2)
        self.assertEqual(s_n2["questions_completed"], 1)
        self.assertEqual(s_n2["mean_cognitive_load"], 70.0)

        q2_n2 = {
            "participant_id": "P_VER",
            "question_id": "Q2",
            "task_number": 2,
            "duration_seconds": 60,
            "cognitive_load": 50.0,
            "formula_version": "V1.0",
            "normalization_version": "N2",
            "formula_status": "ok",
        }
        s_n2_multi = build_session_cognitive_load([q1_n1, q1_n2, q2_n2], participant_id="P_VER", target_formula_version="V1.0", target_normalization_version="N2")
        self.assertIsNotNone(s_n2_multi)
        self.assertEqual(s_n2_multi["questions_completed"], 2)
        self.assertEqual(s_n2_multi["mean_cognitive_load"], 60.0)

    def test_e2e_second_level_data_preservation_across_workflow(self) -> None:
        """Integration test verifying 120 second-level records are preserved across the entire workflow."""
        storage = main.storage
        pid = "COGTEST_E2E"
        qid = "C1-MAIN"
        tnum = 1

        sec_conflicts = ("component_type", "record_kind", "participant_id", "question_id", "task_number", "elapsed_second")

        # 1. Store 120 second-level multimodal records
        for sec in range(1, 121):
            record = {
                "component_type": "multimodal_tracking",
                "record_kind": "second",
                "participant_id": pid,
                "question_id": qid,
                "task_number": tnum,
                "elapsed_second": sec,
                "captured_at": f"2026-08-11T05:00:{sec:02d}Z",
                "camera_available": True,
                "behavior_available": True,
            }
            storage.upsert("tracking_data", list(record.keys()), record, conflict_fields=sec_conflicts)

        def get_sec_count() -> int:
            return len([
                r for r in storage.list_records("tracking_data", 50_000)
                if r.get("component_type") == "multimodal_tracking"
                and r.get("record_kind") == "second"
                and str(r.get("participant_id")) == pid
                and str(r.get("question_id")) == qid
            ])

        # VERIFY: 120 second-level rows stored
        self.assertEqual(get_sec_count(), 120)

        # 2. Save Question-Level Summary
        summary_rec = {
            "component_type": "question_tracking",
            "record_kind": "summary",
            "participant_id": pid,
            "question_id": qid,
            "task_number": tnum,
            "duration_seconds": 120,
            "total_blink_events": 30,
            "total_saccades": 40,
            "total_gaze_changes": 20,
            "total_mouse_moves": 100,
            "total_cursor_distance_px": 300,
            "total_scroll_count": 12,
            "total_prompts": 2,
            "mouse_active_ratio": 0.5,
            "behavior_available_ratio": 1.0,
            "face_detected_ratio": 1.0,
            "total_eye_samples": 100,
            "valid_eye_metric_samples": 100,
            "total_facial_samples": 100,
        }
        sum_conflicts = ("component_type", "record_kind", "participant_id", "question_id", "task_number")
        storage.upsert("tracking_data", list(summary_rec.keys()), summary_rec, conflict_fields=sum_conflicts)

        # VERIFY AGAIN: still 120 second-level rows
        self.assertEqual(get_sec_count(), 120)

        # 3. Save NASA-TLX workload rating
        summary_rec["mental_demand"] = "5"
        summary_rec["physical_demand"] = "3"
        summary_rec["temporal_demand"] = "4"
        summary_rec["performance"] = "2"
        summary_rec["effort"] = "5"
        summary_rec["frustration"] = "3"
        summary_rec["nasa_tlx_score"] = "3.666667"
        storage.upsert("tracking_data", list(summary_rec.keys()), summary_rec, conflict_fields=sum_conflicts)

        # VERIFY AGAIN: still 120 second-level rows
        self.assertEqual(get_sec_count(), 120)

        # 4. Save Question-Level Component Score
        from cognitive_load_formula import build_question_component_score
        prof = main.NORMALIZATION_PROFILE or {"version": "V1.0", "features": {}}
        comp_score_rec = build_question_component_score(summary_rec, prof)
        comp_conflicts = ("participant_id", "question_id", "task_number", "formula_version", "normalization_version")
        storage.upsert("question_level_component_scores", list(comp_score_rec.keys()), comp_score_rec, conflict_fields=comp_conflicts)

        # VERIFY AGAIN: still 120 second-level rows
        self.assertEqual(get_sec_count(), 120)

        # 5. Save Session Cognitive Load
        from cognitive_load_formula import build_session_cognitive_load
        session_rec = build_session_cognitive_load([comp_score_rec], participant_id=pid)
        if session_rec:
            sess_conflicts = ("participant_id", "formula_version", "normalization_version")
            storage.upsert("session_cognitive_load", list(session_rec.keys()), session_rec, conflict_fields=sess_conflicts)

        # VERIFY AGAIN: still 120 second-level rows
        self.assertEqual(get_sec_count(), 120)

    def test_missing_behavior_data_vs_genuine_zeros(self) -> None:
        """Test State C (unavailable) produces None, while State B (measured 0) computes valid score."""
        from cognitive_load_formula import build_question_component_score
        prof = {
            "version": "V1.0",
            "features": {
                "mean_ear": {"p05": 0.0, "p95": 1.0},
                "mean_perclos": {"p05": 0.0, "p95": 1.0},
                "blink_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
                "mean_blink_latency_ms": {"p05": 0.0, "p95": 1.0},
                "saccade_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
                "gaze_change_rate_per_min": {"median": 0.0, "p95_absolute_deviation": 1.0},
                "emotion_change_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "emotion_transition_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "non_neutral_ratio": {"p05": 0.0, "p95": 1.0},
                "negative_affect_ratio": {"p05": 0.0, "p95": 1.0},
                "backspace_rate": {"p05": 0.0, "p95": 1.0},
                "thinking_pause_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "mean_thinking_pause_seconds": {"p05": 0.0, "p95": 1.0},
                "max_thinking_pause_seconds": {"p05": 0.0, "p95": 1.0},
                "scroll_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "cursor_distance_rate_px_per_sec": {"p05": 0.0, "p95": 1.0},
                "mouse_move_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "prompt_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "reprompt_rate_per_min": {"p05": 0.0, "p95": 1.0},
                "average_prompt_length_words": {"p05": 0.0, "p95": 1.0},
                "max_prompt_length_words": {"p05": 0.0, "p95": 1.0},
            }
        }

        # Unavailable behavior (behavior_available_ratio = 0)
        row_unavail = {
            "duration_seconds": 60,
            "behavior_available_ratio": 0.0,
            "nasa_tlx_score": 5.0,
            "total_eye_samples": 100,
            "valid_eye_metric_samples": 100,
            "total_facial_samples": 100,
            "face_detected_ratio": 1.0,
        }
        res_unavail = build_question_component_score(row_unavail, prof)
        self.assertIsNone(res_unavail["keyboard_score"])
        self.assertIsNone(res_unavail["mouse_score"])
        self.assertIsNone(res_unavail["ai_interaction_score"])
        self.assertIsNone(res_unavail["cognitive_load"])
        self.assertEqual(res_unavail["formula_status"], "insufficient_component_data")

        # Measured zero behavior (behavior_available_ratio = 1.0, explicit zeros)
        row_zero = {
            "duration_seconds": 60,
            "behavior_available_ratio": 1.0,
            "mouse_active_ratio": 0.0,
            "total_mouse_moves": 0,
            "total_cursor_distance_px": 0,
            "total_scroll_count": 0,
            "total_prompts": 0,
            "average_prompt_length_words": 0,
            "max_prompt_length_words": 0,
            "total_keypresses": 0,
            "backspace_rate": 0,
            "thinking_pause_count": 0,
            "mean_thinking_pause_seconds": 0,
            "max_thinking_pause_seconds": 0,
            "nasa_tlx_score": 5.0,
            "total_eye_samples": 100,
            "valid_eye_metric_samples": 100,
            "total_facial_samples": 100,
            "face_detected_ratio": 1.0,
        }
        res_zero = build_question_component_score(row_zero, prof)
        self.assertIsNotNone(res_zero["keyboard_score"])
        self.assertIsNotNone(res_zero["mouse_score"])
        self.assertIsNotNone(res_zero["ai_interaction_score"])

    def test_normalization_unavailable_row_filtering(self) -> None:
        """Test build_normalization_profile filters out unavailable modality rows from reference distributions."""
        from cognitive_load_formula import build_normalization_profile
        row_mouse_avail = {
            "duration_seconds": 60,
            "behavior_available_ratio": 1.0,
            "mouse_active_ratio": 0.5,
            "total_mouse_moves": 60,
            "total_cursor_distance_px": 300,
            "total_scroll_count": 12,
        }
        row_mouse_unavail = {
            "duration_seconds": 60,
            "behavior_available_ratio": 0.0,
            "mouse_active_ratio": None,
            "total_mouse_moves": 0,
            "total_cursor_distance_px": 0,
            "total_scroll_count": 0,
        }
        rows = [row_mouse_avail, row_mouse_unavail]
        prof = build_normalization_profile(rows)
        # Because only 1 row had valid mouse tracking, sample count for mouse features < 2 -> available = False
        self.assertFalse(prof["features"]["mouse_move_rate_per_min"]["available"])

    def test_late_modality_merges_without_erasing_first_modality(self) -> None:
        session, headers = self.start_participant("Delayed Modality Test")
        participant_id = session["participant_id"]
        camera = {
            "participant_id": participant_id,
            "question_id": "C1-MAIN",
            "task_number": 1,
            "elapsed_second": 1,
            "first_frame_id": 1,
            "last_frame_id": 5,
            "frame_count": 5,
            "first_captured_at": "2026-08-12T00:00:00+00:00",
            "last_captured_at": "2026-08-12T00:00:00.800000+00:00",
            "eye_sample_count": 5,
            "dominant_gaze": "center",
        }
        behavior = {
            "participant_id": participant_id,
            "question_id": "C1-MAIN",
            "task_number": 1,
            "elapsed_second": 1,
            "captured_at": "2026-08-12T00:00:00+00:00",
            "keypress_count": 3,
            "mouse_move_count": 4,
            "prompt_sent": True,
            "prompt_length_words": 5,
            "prompt_sentiment": "neutral",
        }

        first = self.client.post(
            "/api/multimodal-tracking/second",
            headers=headers,
            json={
                "participant_id": participant_id,
                "question_id": "C1-MAIN",
                "task_number": 1,
                "elapsed_second": 1,
                "camera": camera,
            },
        )
        second = self.client.post(
            "/api/multimodal-tracking/second",
            headers=headers,
            json={
                "participant_id": participant_id,
                "question_id": "C1-MAIN",
                "task_number": 1,
                "elapsed_second": 1,
                "behavior": behavior,
            },
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        rows = [
            row for row in main.storage.list_records("tracking_data", 100)
            if row.get("component_type") == "multimodal_tracking"
        ]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["camera_available"], "1")
        self.assertEqual(rows[0]["behavior_available"], "1")
        self.assertEqual(rows[0]["frame_count"], "5")
        self.assertEqual(rows[0]["keypress_count"], "3")

    @staticmethod
    def _admin_password() -> str:
        return TEST_ADMIN_PASSWORD

    @staticmethod
    def _host_password() -> str:
        return TEST_HOST_PASSWORD


if __name__ == "__main__":
    unittest.main()

