from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.database import Database
from app.core.security import hash_password, verify_password, encrypt_bytes, decrypt_bytes


def test_password_hash_and_verify():
    pw = "S3cure!Pass"
    hashed = hash_password(pw)
    assert hashed != pw
    assert verify_password(pw, hashed)
    assert not verify_password("wrong", hashed)


def test_encrypt_decrypt_roundtrip(tmp_path: Path):
    key_path = tmp_path / "secret.key"
    data = b"face-embedding-bytes"
    token = encrypt_bytes(data, key_path)
    assert token != data
    out = decrypt_bytes(token, key_path)
    assert out == data


def test_database_user_and_template(tmp_path: Path):
    db = Database(tmp_path / "test.db", tmp_path / "secret.key")
    user_id = db.create_user("U1", "Alice", role="user", department="Engineering")
    assert user_id > 0
    emb = np.arange(128, dtype=np.float32)
    db.upsert_face_template(user_id, emb, sample_count=3)
    got = db.get_face_template(user_id)
    assert got is not None
    assert got.shape == (128,)
    assert np.allclose(got, emb)

    templates = db.load_all_templates()
    assert len(templates) == 1
    assert templates[0]["user_code"] == "U1"
    assert templates[0]["name"] == "Alice"


def test_attendance_dedup(tmp_path: Path):
    db = Database(tmp_path / "test.db", tmp_path / "secret.key")
    user_id = db.create_user("U2", "Bob", role="user")
    db.record_attendance(user_id, "U2", "Bob", "present", 0.9, True, "", "auto")
    assert db.has_recent_attendance(user_id, 300) is True
    assert db.has_recent_attendance(user_id, 0) is False
