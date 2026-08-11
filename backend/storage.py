import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

logger = logging.getLogger(__name__)


class PostgresStorage:
    """Process-safe PostgreSQL store for assessment records."""

    def __init__(self, database_url: str) -> None:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError("Install psycopg[binary] to use PostgreSQL") from exc
        self.backend = "postgresql"
        self.database_url = database_url
        self._psycopg = psycopg
        self._schema_lock = threading.Lock()

    @staticmethod
    def _serialize(value: Any) -> Any:
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, bool):
            return str(value).lower()
        if value is None:
            return ""
        return str(value)

    @staticmethod
    def _identifier(value: str) -> str:
        if not value.replace("_", "").isalnum() or value[0].isdigit():
            raise ValueError(f"Unsafe PostgreSQL identifier: {value!r}")
        return f'"{value}"'

    @contextmanager
    def _connect(self) -> Iterator[Any]:
        with self._psycopg.connect(self.database_url) as connection:
            yield connection

    def _ensure_table(self, cursor: Any, table: str, fields: list[str]) -> None:
        quoted_table = self._identifier(table)
        quoted_fields = [self._identifier(field) for field in fields]
        columns = ", ".join(f"{field} TEXT" for field in quoted_fields)
        cursor.execute(
            f"CREATE TABLE IF NOT EXISTS {quoted_table} "
            f"(id BIGSERIAL PRIMARY KEY, {columns})"
        )
        for field in quoted_fields:
            cursor.execute(f"ALTER TABLE {quoted_table} ADD COLUMN IF NOT EXISTS {field} TEXT")

    def append(self, table: str, fieldnames: Iterable[str], record: dict[str, Any]) -> None:
        table_name = table.removesuffix(".csv")
        fields = list(fieldnames)
        values = [self._serialize(record.get(field, "")) for field in fields]
        quoted_table = self._identifier(table_name)
        quoted_fields = [self._identifier(field) for field in fields]
        with self._schema_lock, self._connect() as connection:
            with connection.cursor() as cursor:
                self._ensure_table(cursor, table_name, fields)
                placeholders = ", ".join("%s" for _ in fields)
                cursor.execute(
                    f"INSERT INTO {quoted_table} ({', '.join(quoted_fields)}) VALUES ({placeholders})",
                    values,
                )

    def ensure_table(self, table: str, fields: Iterable[str]) -> None:
        """Create a PostgreSQL table and any missing columns without inserting data."""
        table_name = table.removesuffix(".csv")
        with self._schema_lock, self._connect() as connection:
            with connection.cursor() as cursor:
                self._ensure_table(cursor, table_name, list(fields))

    def upsert(
        self,
        table: str,
        fieldnames: Iterable[str],
        record: dict[str, Any],
        conflict_fields: Iterable[str],
    ) -> None:
        table_name = table.removesuffix(".csv")
        fields = list(fieldnames)
        conflicts = list(conflict_fields)
        values = [self._serialize(record.get(field, "")) for field in fields]
        quoted_table = self._identifier(table_name)
        quoted_fields = [self._identifier(field) for field in fields]
        conflict_sql = ", ".join(self._identifier(field) for field in conflicts)

        if table_name == "tracking_data":
            record_kind = str(record.get("record_kind", ""))
            if record_kind == "second":
                index_predicate = " WHERE \"record_kind\" = 'second'"
                index_name = self._identifier(f"uq_{table_name}_second_{'_'.join(conflicts)}")
            elif record_kind == "summary":
                index_predicate = " WHERE \"record_kind\" = 'summary'"
                index_name = self._identifier(f"uq_{table_name}_summary_{'_'.join(conflicts)}")
            else:
                index_predicate = ""
                index_name = self._identifier(f"uq_{table_name}_{'_'.join(conflicts)}")
        else:
            index_predicate = ""
            index_name = self._identifier(f"uq_{table_name}_{'_'.join(conflicts)}")

        with self._schema_lock, self._connect() as connection:
            with connection.cursor() as cursor:
                self._ensure_table(cursor, table_name, fields)
                cursor.execute(
                    f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} "
                    f"ON {quoted_table} ({conflict_sql}){index_predicate}"
                )
                placeholders = ", ".join("%s" for _ in fields)
                conflict_set = {self._identifier(field) for field in conflicts}
                updates = ", ".join(
                    f"{field}=EXCLUDED.{field}"
                    for field in quoted_fields
                    if field not in conflict_set
                )
                cursor.execute(
                    f"INSERT INTO {quoted_table} ({', '.join(quoted_fields)}) VALUES ({placeholders}) "
                    f"ON CONFLICT ({conflict_sql}){index_predicate} DO UPDATE SET {updates}",
                    values,
                )

    def participant_exists(self, participant_id: str) -> bool:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT to_regclass('public.participants')")
                if cursor.fetchone()[0] is None:
                    return False
                cursor.execute("SELECT 1 FROM participants WHERE participant_id = %s LIMIT 1", (participant_id,))
                return cursor.fetchone() is not None

    def next_participant_id(self) -> str:
        with self._connect() as connection:
            with connection.cursor() as cursor:
                # Serialize allocation and reset a previously-used empty
                # database so the first real participant always starts at
                # COG0001 without creating duplicate IDs under concurrency.
                cursor.execute("SELECT pg_advisory_xact_lock(hashtext('cognitrack_participant_ids'))")
                cursor.execute("CREATE SEQUENCE IF NOT EXISTS participant_id_sequence START 1")
                cursor.execute("SELECT to_regclass('public.participants')")
                participants_table = cursor.fetchone()[0]
                if participants_table is None:
                    cursor.execute("SELECT setval('participant_id_sequence', 1, false)")
                else:
                    cursor.execute("SELECT COUNT(*) FROM participants")
                    if cursor.fetchone()[0] == 0:
                        cursor.execute("SELECT setval('participant_id_sequence', 1, false)")
                cursor.execute("SELECT nextval('participant_id_sequence')")
                return f"COG{cursor.fetchone()[0]:04d}"

    def health_check(self) -> bool:
        with self._psycopg.connect(self.database_url, connect_timeout=5) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
                return cursor.fetchone()[0] == 1

    def list_records(self, table: str, limit: int = 500) -> list[dict[str, Any]]:
        table_name = table.removesuffix(".csv")
        quoted_table = self._identifier(table_name)
        from psycopg.rows import dict_row
        with self._psycopg.connect(self.database_url, row_factory=dict_row) as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT to_regclass(%s)", (f"public.{table_name}",))
                if cursor.fetchone()["to_regclass"] is None:
                    return []
                cursor.execute(f"SELECT * FROM {quoted_table} ORDER BY id DESC LIMIT %s", (limit,))
                return list(cursor.fetchall())


import sqlite3
from pathlib import Path


class SqliteStorage:
    """Thread-safe SQLite store for assessment records."""

    def __init__(self, db_path: str | Path) -> None:
        self.backend = "sqlite"
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def _serialize(value: Any) -> Any:
        if isinstance(value, bool):
            return "1" if value else "0"
        if isinstance(value, (dict, list, tuple)):
            return json.dumps(value, ensure_ascii=False)
        if value is None:
            return ""
        return str(value)

    @staticmethod
    def _identifier(value: str) -> str:
        if not value.replace("_", "").isalnum() or value[0].isdigit():
            raise ValueError(f"Unsafe SQLite identifier: {value!r}")
        return f'"{value}"'

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _ensure_table(self, cursor: sqlite3.Cursor, table: str, fields: list[str]) -> None:
        quoted_table = self._identifier(table)
        quoted_fields = [self._identifier(field) for field in fields]
        columns = ", ".join(f"{field} TEXT" for field in quoted_fields)
        cursor.execute(
            f"CREATE TABLE IF NOT EXISTS {quoted_table} "
            f"(id INTEGER PRIMARY KEY AUTOINCREMENT, {columns})"
        )
        existing_cols = {row[1] for row in cursor.execute(f"PRAGMA table_info({quoted_table})").fetchall()}
        for field, qf in zip(fields, quoted_fields):
            if field not in existing_cols:
                cursor.execute(f"ALTER TABLE {quoted_table} ADD COLUMN {qf} TEXT")

    def append(self, table: str, fieldnames: Iterable[str], record: dict[str, Any]) -> None:
        table_name = table.removesuffix(".csv")
        fields = list(fieldnames)
        values = [self._serialize(record.get(field, "")) for field in fields]
        quoted_table = self._identifier(table_name)
        quoted_fields = [self._identifier(field) for field in fields]
        with self._lock, self._connect() as connection:
            cursor = connection.cursor()
            self._ensure_table(cursor, table_name, fields)
            placeholders = ", ".join("?" for _ in fields)
            cursor.execute(
                f"INSERT INTO {quoted_table} ({', '.join(quoted_fields)}) VALUES ({placeholders})",
                values,
            )

    def ensure_table(self, table: str, fields: Iterable[str]) -> None:
        table_name = table.removesuffix(".csv")
        with self._lock, self._connect() as connection:
            cursor = connection.cursor()
            self._ensure_table(cursor, table_name, list(fields))

    def upsert(
        self,
        table: str,
        fieldnames: Iterable[str],
        record: dict[str, Any],
        conflict_fields: Iterable[str],
    ) -> None:
        table_name = table.removesuffix(".csv")
        fields = list(fieldnames)
        conflicts = list(conflict_fields)
        values = [self._serialize(record.get(field, "")) for field in fields]
        quoted_table = self._identifier(table_name)
        quoted_fields = [self._identifier(field) for field in fields]
        conflict_sql = ", ".join(self._identifier(field) for field in conflicts)

        if table_name == "tracking_data":
            record_kind = str(record.get("record_kind", ""))
            if record_kind == "second":
                index_predicate = " WHERE \"record_kind\" = 'second'"
                index_name = self._identifier(f"uq_{table_name}_second_{'_'.join(conflicts)}")
            elif record_kind == "summary":
                index_predicate = " WHERE \"record_kind\" = 'summary'"
                index_name = self._identifier(f"uq_{table_name}_summary_{'_'.join(conflicts)}")
            else:
                index_predicate = ""
                index_name = self._identifier(f"uq_{table_name}_{'_'.join(conflicts)}")
        else:
            index_predicate = ""
            index_name = self._identifier(f"uq_{table_name}_{'_'.join(conflicts)}")

        with self._lock, self._connect() as connection:
            cursor = connection.cursor()
            self._ensure_table(cursor, table_name, fields)
            cursor.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} "
                f"ON {quoted_table} ({conflict_sql}){index_predicate}"
            )
            placeholders = ", ".join("?" for _ in fields)
            conflict_set = {self._identifier(field) for field in conflicts}
            updates = ", ".join(
                f"{field}=excluded.{field}"
                for field in quoted_fields
                if field not in conflict_set
            )
            cursor.execute(
                f"INSERT INTO {quoted_table} ({', '.join(quoted_fields)}) VALUES ({placeholders}) "
                f"ON CONFLICT ({conflict_sql}){index_predicate} DO UPDATE SET {updates}",
                values,
            )

    def participant_exists(self, participant_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.cursor()
            tables = [row[0] for row in cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='participants'").fetchall()]
            if not tables:
                return False
            row = cursor.execute("SELECT 1 FROM participants WHERE participant_id = ? LIMIT 1", (participant_id,)).fetchone()
            return row is not None

    def next_participant_id(self) -> str:
        with self._lock, self._connect() as connection:
            cursor = connection.cursor()
            cursor.execute("CREATE TABLE IF NOT EXISTS participant_sequence (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT)")
            cursor.execute("INSERT INTO participant_sequence (created_at) VALUES (datetime('now'))")
            seq_id = cursor.lastrowid
            return f"COG{seq_id:04d}"

    def health_check(self) -> bool:
        try:
            with self._connect() as connection:
                connection.execute("SELECT 1")
                return True
        except Exception:
            return False

    def list_records(self, table: str, limit: int = 500) -> list[dict[str, Any]]:
        table_name = table.removesuffix(".csv")
        quoted_table = self._identifier(table_name)
        with self._connect() as connection:
            cursor = connection.cursor()
            cursor.row_factory = sqlite3.Row
            tables = [row[0] for row in cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (table_name,)).fetchall()]
            if not tables:
                return []
            cursor.execute(f"SELECT * FROM {quoted_table} ORDER BY id DESC LIMIT ?", (limit,))
            return [dict(row) for row in cursor.fetchall()]



def create_storage(database_url: str) -> PostgresStorage | SqliteStorage:
    if database_url and (database_url.startswith("postgresql://") or database_url.startswith("postgres://")):
        try:
            pg_storage = PostgresStorage(database_url)
            if pg_storage.health_check():
                logger.info("Successfully connected to PostgreSQL database")
                return pg_storage
            logger.warning("PostgreSQL health check failed.")
        except Exception as exc:
            logger.warning("PostgreSQL connection error (%s).", exc)

        if os.getenv("ALLOW_SQLITE_FALLBACK", "false").strip().lower() not in {"1", "true", "yes"}:
            raise RuntimeError("DATABASE_URL points to PostgreSQL but the database is unavailable")

    sqlite_path = ""
    if database_url and ("sqlite" in database_url or database_url.endswith(".sqlite3")):
        sqlite_path = database_url.replace("sqlite:///", "").replace("sqlite://", "")
    if not sqlite_path:
        sqlite_path = str(Path(__file__).resolve().parent.parent / "data" / "cognitrack.sqlite3")
    return SqliteStorage(sqlite_path)

