from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .security import decrypt_bytes, encrypt_bytes, hash_password, verify_password

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_code TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user',
    department TEXT DEFAULT '',
    email TEXT DEFAULT '',
    password_hash TEXT DEFAULT '',
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_templates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE,
    embedding_encrypted BLOB NOT NULL,
    dim INTEGER NOT NULL,
    sample_count INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS attendance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    user_code TEXT,
    name TEXT,
    status TEXT NOT NULL,
    confidence REAL,
    liveness_passed INTEGER NOT NULL DEFAULT 0,
    snapshot_path TEXT DEFAULT '',
    timestamp TEXT NOT NULL,
    note TEXT DEFAULT '',
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS auth_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    username TEXT,
    success INTEGER NOT NULL DEFAULT 0,
    ip TEXT DEFAULT '',
    details TEXT DEFAULT '',
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recognition_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    name TEXT,
    score REAL,
    liveness_passed INTEGER,
    accepted INTEGER NOT NULL DEFAULT 0,
    reason TEXT DEFAULT '',
    timestamp TEXT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL
);
"""


class Database:
    def __init__(self, db_path: Path, key_path: Path):
        self.db_path = Path(db_path)
        self.key_path = Path(key_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    # ---- users ----
    def create_user(self, user_code: str, name: str, role: str = "user", department: str = "",
                    email: str = "", password: str = "", is_active: int = 1) -> int:
        password_hash = hash_password(password) if password else ""
        now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO users (user_code, name, role, department, email, password_hash, is_active, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_code.strip(), name.strip(), role, department, email, password_hash, is_active, now),
            )
            return int(cur.lastrowid)

    def update_user(self, user_id: int, **fields: Any) -> None:
        if not fields:
            return
        allowed = {"user_code", "name", "role", "department", "email", "is_active"}
        sets: list[str] = []
        vals: list[Any] = []
        for k, v in fields.items():
            if k in allowed:
                sets.append(f"{k} = ?")
                vals.append(v)
        if "password" in fields and fields["password"]:
            sets.append("password_hash = ?")
            vals.append(hash_password(fields["password"]))
        if not sets:
            return
        vals.append(user_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE users SET {', '.join(sets)} WHERE id = ?", vals)

    def delete_user(self, user_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))

    def get_user_by_id(self, user_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def get_user_by_code(self, user_code: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_code = ?", (user_code,)).fetchone()
            return dict(row) if row else None

    def get_user_by_username(self, username: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_code = ? OR name = ?",
                (username, username),
            ).fetchone()
            return dict(row) if row else None

    def list_users(self, role: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if role:
                rows = conn.execute("SELECT * FROM users WHERE role = ? ORDER BY created_at DESC", (role,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    def count_users(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM users WHERE role != 'admin'").fetchone()
            return int(row["c"]) if row else 0

    def verify_user_password(self, username: str, password: str) -> Optional[dict]:
        user = self.get_user_by_username(username)
        if not user or not user.get("password_hash"):
            return None
        if not user.get("is_active"):
            return None
        if verify_password(password, user["password_hash"]):
            return user
        return None

    # ---- embeddings ----
    def upsert_face_template(self, user_id: int, embedding: np.ndarray, sample_count: int = 1) -> None:
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        blob = encrypt_bytes(emb.tobytes(), self.key_path)
        now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO face_templates (user_id, embedding_encrypted, dim, sample_count, updated_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(user_id) DO UPDATE SET
                     embedding_encrypted=excluded.embedding_encrypted,
                     dim=excluded.dim,
                     sample_count=excluded.sample_count,
                     updated_at=excluded.updated_at""",
                (user_id, blob, int(emb.shape[0]), int(sample_count), now),
            )

    def get_face_template(self, user_id: int) -> Optional[np.ndarray]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT embedding_encrypted, dim FROM face_templates WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if not row:
                return None
            raw = decrypt_bytes(row["embedding_encrypted"], self.key_path)
            emb = np.frombuffer(raw, dtype=np.float32).copy()
            return emb

    def load_all_templates(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT ft.user_id, ft.embedding_encrypted, ft.dim, ft.sample_count, u.user_code, u.name, u.role, u.is_active
                   FROM face_templates ft JOIN users u ON u.id = ft.user_id
                   WHERE u.is_active = 1"""
            ).fetchall()
        out: list[dict] = []
        for r in rows:
            raw = decrypt_bytes(r["embedding_encrypted"], self.key_path)
            emb = np.frombuffer(raw, dtype=np.float32).astype(np.float32)
            norm = float(np.linalg.norm(emb) + 1e-9)
            out.append(
                {
                    "user_id": r["user_id"],
                    "user_code": r["user_code"],
                    "name": r["name"],
                    "role": r["role"],
                    "embedding": emb,
                    "embedding_normed": emb / norm,
                    "sample_count": r["sample_count"],
                }
            )
        return out

    # ---- attendance ----
    def record_attendance(self, user_id: int | None, user_code: str, name: str, status: str,
                          confidence: float | None, liveness_passed: bool, snapshot_path: str = "", note: str = "") -> int:
        now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO attendance (user_id, user_code, name, status, confidence, liveness_passed, snapshot_path, timestamp, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (user_id, user_code, name, status, confidence, int(liveness_passed), snapshot_path, now, note),
            )
            return int(cur.lastrowid)

    def has_recent_attendance(self, user_id: int, window_seconds: int) -> bool:
        if window_seconds <= 0:
            return False
        cutoff = (datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=window_seconds)).isoformat(timespec="seconds")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM attendance WHERE user_id = ? AND timestamp >= ? AND status = 'present' ORDER BY timestamp DESC LIMIT 1",
                (user_id, cutoff),
            ).fetchone()
            return row is not None

    def list_attendance(self, limit: int = 200, user_code: str | None = None,
                        date_from: str | None = None, date_to: str | None = None) -> list[dict]:
        q = "SELECT * FROM attendance WHERE 1=1"
        args: list[Any] = []
        if user_code:
            q += " AND (user_code LIKE ? OR name LIKE ?)"
            args.extend([f"%{user_code}%", f"%{user_code}%"])
        if date_from:
            q += " AND date(timestamp) >= date(?)"
            args.append(date_from)
        if date_to:
            q += " AND date(timestamp) <= date(?)"
            args.append(date_to)
        q += " ORDER BY timestamp DESC LIMIT ?"
        args.append(limit)
        with self._connect() as conn:
            rows = conn.execute(q, args).fetchall()
            return [dict(r) for r in rows]

    def attendance_stats(self) -> dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) c FROM attendance").fetchone()["c"]
            today = conn.execute("SELECT COUNT(*) c FROM attendance WHERE date(timestamp)=date('now')").fetchone()["c"]
            present_today = conn.execute(
                "SELECT COUNT(DISTINCT user_id) c FROM attendance WHERE date(timestamp)=date('now') AND status='present'"
            ).fetchone()["c"]
            unknown_today = conn.execute(
                "SELECT COUNT(*) c FROM attendance WHERE date(timestamp)=date('now') AND status='unknown'"
            ).fetchone()["c"]
        return {
            "total_records": int(total),
            "today_records": int(today),
            "present_today": int(present_today),
            "unknown_today": int(unknown_today),
        }

    # ---- logs ----
    def log_auth(self, event_type: str, username: str | None, success: bool, ip: str = "", details: str = "") -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO auth_logs (event_type, username, success, ip, details, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
                (event_type, username, int(success), ip, details, now),
            )

    def log_recognition(self, user_id: int | None, name: str | None, score: float | None,
                        liveness_passed: bool | None, accepted: bool, reason: str = "") -> None:
        now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO recognition_events (user_id, name, score, liveness_passed, accepted, reason, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (user_id, name, score, None if liveness_passed is None else int(liveness_passed), int(accepted), reason, now),
            )

    def list_auth_logs(self, limit: int = 200) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM auth_logs ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def list_recognition_events(self, limit: int = 200) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM recognition_events ORDER BY timestamp DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def ensure_admin(self, username: str, password: str) -> None:
        existing = self.get_user_by_username(username)
        if existing:
            return
        self.create_user(user_code=username, name="Administrator", role="admin", password=password, is_active=1)

