from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import load_config, resolve_path
from app.core.database import Database
from app.core.engine import FaceEngine


def make_face_image(seed: int = 0) -> np.ndarray:
    """Create a synthetic face-like image for pipeline smoke testing (not for accuracy)."""
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 220, dtype=np.uint8)
    # background noise
    noise = rng.integers(0, 20, size=img.shape, dtype=np.uint8)
    img = cv2.subtract(img, noise)
    # face oval
    center = (320, 240)
    axes = (110, 140)
    cv2.ellipse(img, center, axes, 0, 0, 360, (190, 180, 170), -1)
    cv2.ellipse(img, center, axes, 0, 0, 360, (120, 110, 100), 2)
    # eyes
    cv2.ellipse(img, (275, 210), (18, 10), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (365, 210), (18, 10), 0, 0, 360, (255, 255, 255), -1)
    cv2.circle(img, (278, 212), 5, (40, 40, 40), -1)
    cv2.circle(img, (368, 212), 5, (40, 40, 40), -1)
    # nose
    cv2.line(img, (320, 215), (305, 270), (120, 110, 100), 2)
    cv2.line(img, (305, 270), (330, 270), (120, 110, 100), 2)
    # mouth
    cv2.ellipse(img, (320, 315), (45, 20), 0, 0, 180, (90, 70, 120), 2)
    # eyebrows
    cv2.line(img, (250, 185), (300, 175), (60, 50, 40), 3)
    cv2.line(img, (340, 175), (390, 185), (60, 50, 40), 3)
    # slight blur for realism
    img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def main() -> None:
    config = load_config(ROOT / "config.yaml")
    det_path = resolve_path(config["paths"]["detection_model"])
    rec_path = resolve_path(config["paths"]["recognition_model"])
    print("det model exists:", det_path.exists(), det_path)
    print("rec model exists:", rec_path.exists(), rec_path)

    engine = FaceEngine(det_path, rec_path)
    img = make_face_image(1)
    dets = engine.detect_and_extract(img)
    print("detections:", len(dets))
    for d in dets:
        print("  box=", d["box"], "score=", round(d["score"], 3), "emb_shape=", d["embedding"].shape)

    # DB smoke test in temp location
    tmp_db = ROOT / "data" / "smoke_test.db"
    tmp_key = ROOT / "data" / "smoke_test.key"
    if tmp_db.exists():
        tmp_db.unlink()
    if tmp_key.exists():
        tmp_key.unlink()
    db = Database(tmp_db, tmp_key)
    user_id = db.create_user("SMOKE001", "Smoke User", role="user")
    emb = np.ones((128,), dtype=np.float32)
    db.upsert_face_template(user_id, emb, sample_count=1)
    got = db.get_face_template(user_id)
    assert got is not None and got.shape == (128,)
    print("db template roundtrip ok:", np.allclose(emb, got))
    # cleanup
    try:
        os.remove(tmp_db)
        os.remove(tmp_key)
    except Exception:
        pass
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
