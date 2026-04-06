from __future__ import annotations

import sqlite3
import threading
from pathlib import Path


class ProgressService:
    """Tracks per-user topic performance for weakness detection."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_progress (
                    user_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    questions_attempted INTEGER NOT NULL DEFAULT 0,
                    correct_answers INTEGER NOT NULL DEFAULT 0,
                    weak_area_flag INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (user_id, topic)
                )
                """
            )
            conn.commit()

    def track_question(self, user_id: str, topic: str) -> None:
        """Increment question attempts when /ask is called."""
        self._upsert_progress(user_id=user_id, topic=topic, correct_delta=0)

    def record_mcq_attempt(self, user_id: str, topic: str, is_correct: bool) -> None:
        """Increment attempts and correct answers for MCQ evaluation endpoint."""
        self._upsert_progress(user_id=user_id, topic=topic, correct_delta=1 if is_correct else 0)

    def suggestion(self, user_id: str, topic: str) -> str:
        row = self._fetch_row(user_id=user_id, topic=topic)
        if row is None:
            return "You are building momentum in this topic."

        attempts = int(row["questions_attempted"])
        correct = int(row["correct_answers"])
        accuracy = (correct / attempts) if attempts else 1.0

        if attempts >= 3 and accuracy < 0.60:
            return f"You are weak in {topic} -> practice more"
        return f"Progress in {topic} looks stable. Keep practicing mixed-difficulty questions."

    def _upsert_progress(self, user_id: str, topic: str, correct_delta: int) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO user_progress (user_id, topic, questions_attempted, correct_answers, weak_area_flag)
                    VALUES (?, ?, 1, ?, 0)
                    ON CONFLICT(user_id, topic)
                    DO UPDATE SET
                        questions_attempted = user_progress.questions_attempted + 1,
                        correct_answers = user_progress.correct_answers + excluded.correct_answers
                    """,
                    (user_id, topic, correct_delta),
                )
                conn.commit()

                row = self._fetch_row_with_conn(conn=conn, user_id=user_id, topic=topic)
                if row is None:
                    return

                attempts = int(row["questions_attempted"])
                correct = int(row["correct_answers"])
                accuracy = (correct / attempts) if attempts else 1.0
                weak_flag = 1 if attempts >= 3 and accuracy < 0.60 else 0

                conn.execute(
                    "UPDATE user_progress SET weak_area_flag = ? WHERE user_id = ? AND topic = ?",
                    (weak_flag, user_id, topic),
                )
                conn.commit()

    def _fetch_row(self, user_id: str, topic: str) -> sqlite3.Row | None:
        with self._connect() as conn:
            return self._fetch_row_with_conn(conn=conn, user_id=user_id, topic=topic)

    @staticmethod
    def _fetch_row_with_conn(conn: sqlite3.Connection, user_id: str, topic: str) -> sqlite3.Row | None:
        cursor = conn.execute(
            "SELECT user_id, topic, questions_attempted, correct_answers, weak_area_flag FROM user_progress WHERE user_id = ? AND topic = ?",
            (user_id, topic),
        )
        return cursor.fetchone()
