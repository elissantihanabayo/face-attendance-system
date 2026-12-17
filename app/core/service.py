from __future__ import annotations

import csv
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import BASE_DIR, load_config, resolve_path
from .database import Database
from .engine import FaceEngine
from .liveness import LivenessChecker
from .metrics import Metrics


class AttendanceService:
    def __init__(self, config_path: Path | None = None):
        self.config = load_config(config_path)
        self.paths = self.config["paths"]
        self.rec_cfg = self.config["recognition"]
        self.live_cfg = self.config["liveness"]
        self.cam_cfg = self.config["camera"]
        self.perf_cfg = self.config.get("performance", {})

        self.db = Database(resolve_path(self.paths["database"]), resolve_path("data/secret.key"))
        self.db.ensure_admin(self.config["app"]["admin_username"], self.config["app"]["admin_password"])

        self.engine = FaceEngine(
            det_model=resolve_path(self.paths["detection_model"]),
            rec_model=resolve_path(self.paths["recognition_model"]),
            det_size=(int(self.cam_cfg["width"]), int(self.cam_cfg["height"])),
            score_threshold=float(self.rec_cfg["detection_score_threshold"]),
            nms_threshold=float(self.rec_cfg["nms_threshold"]),
            top_k=int(self.rec_cfg["top_k"]),
        )
        self.liveness = LivenessChecker(
            motion_threshold=float(self.live_cfg["motion_threshold"]),
            texture_threshold=float(self.live_cfg["texture_threshold"]),
            min_history=int(self.live_cfg["min_history"]),
            enabled=bool(self.live_cfg["enabled"]),
        )
        self.metrics = Metrics()

        self._lock = threading.Lock()
        self._templates: list[dict] = []
        self._templates_loaded_at = 0.0
        self.reload_templates()

        self._camera = None
        self._camera_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_annotated: np.ndarray | None = None
        self._latest_results: list[dict[str, Any]] = []
        self._running = False
        self._thread: threading.Thread | None = None
        self._last_attendance_mark: dict[int, float] = {}

        # ensure dirs
        for key in ["enrollments_dir", "snapshots_dir", "exports_dir", "logs_dir"]:
            resolve_path(self.paths[key]).mkdir(parents=True, exist_ok=True)

    # ---- templates ----
    def reload_templates(self) -> None:
        templates = self.db.load_all_templates()
        with self._lock:
            self._templates = templates
            self._templates_loaded_at = time.time()

    def get_templates(self) -> list[dict]:
        with self._lock:
            return list(self._templates)

    # ---- camera / processing ----
    def start(self) -> None:
        with self._camera_lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._loop, name="camera-loop", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._camera_lock:
            self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        self._release_camera()

    def _open_camera(self):
        src = self.cam_cfg.get("source", 0)
        # allow numeric strings
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        cap = cv2.VideoCapture(src)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cam_cfg["width"]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cam_cfg["height"]))
        cap.set(cv2.CAP_PROP_FPS, int(self.cam_cfg.get("target_fps", 30)))
        return cap

    def _release_camera(self) -> None:
        if self._camera is not None:
            try:
                self._camera.release()
            except Exception:
                pass
            self._camera = None

    def _loop(self) -> None:
        process_every = max(1, int(self.cam_cfg.get("process_every_n_frames", 1)))
        frame_index = 0
        while True:
            with self._camera_lock:
                running = self._running
            if not running:
                break
            if self._camera is None or not self._camera.isOpened():
                self._camera = self._open_camera()
                if not self._camera.isOpened():
                    self.metrics.note_error()
                    time.sleep(1.0)
                    continue
            ok, frame = self._camera.read()
            if not ok or frame is None:
                self.metrics.note_error()
                time.sleep(0.1)
                self._release_camera()
                continue

            frame_index += 1
            if frame_index % process_every != 0:
                # still update latest frame for stream
                with self._frame_lock:
                    self._latest_frame = frame
                continue

            annotated, results = self.process_frame(frame, record_attendance=True)
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_annotated = annotated
                self._latest_results = results
            self.metrics.note_frame()

        self._release_camera()

    def get_latest_jpeg(self, annotated: bool = True) -> bytes | None:
        with self._frame_lock:
            frame = self._latest_annotated if annotated and self._latest_annotated is not None else self._latest_frame
            if frame is None:
                return None
            ok, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                return None
            return bytes(buf)

    def get_latest_results(self) -> list[dict[str, Any]]:
        with self._frame_lock:
            return list(self._latest_results)

    # ---- core recognition ----
    def process_frame(self, frame: np.ndarray, record_attendance: bool = False) -> tuple[np.ndarray, list[dict[str, Any]]]:
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        annotated = frame.copy()
        try:
            detections = self.engine.detect_and_extract(frame, min_face_size=int(self.rec_cfg["min_face_size"]))
        except Exception:
            self.metrics.note_error()
            return annotated, results

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.note_detection(len(detections), latency_ms)

        templates = self.get_templates()
        for det in detections:
            x, y, w, h = det["box"]
            track_key = f"{x//20}_{y//20}_{w//20}_{h//20}"
            live = self.liveness.check(frame, det["box"], track_key)
            match = self.engine.match(
                det["embedding"],
                templates,
                metric=str(self.rec_cfg.get("metric", "cosine")),
                cosine_threshold=float(self.rec_cfg["cosine_threshold"]),
                l2_threshold=float(self.rec_cfg["l2_threshold"]),
            )
            name = match["name"]
            score = match["match_score"]
            recognized = bool(match["is_match"])
            accepted = False
            reason = "unknown"

            if not live["passed"]:
                reason = f"liveness:{live['reason']}"
                self.metrics.note_liveness_failure()
                name_display = "Liveness check..."
                color = (0, 165, 255)
            elif recognized:
                self.metrics.note_recognition(True)
                name_display = f"{name} ({score:.2f})"
                color = (0, 200, 0)
                reason = "recognized"
                accepted = True
                if record_attendance:
                    accepted = self._maybe_record_attendance(match, score, live, frame, det["box"])
                    if not accepted:
                        reason = "duplicate"
            else:
                self.metrics.note_recognition(False)
                name_display = f"Unknown ({score:.2f})" if score is not None else "Unknown"
                color = (0, 0, 255)
                reason = "no_match"
                if record_attendance:
                    self._record_unknown(score, live, frame, det["box"])

            # draw
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            label = name_display
            cv2.putText(annotated, label, (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(annotated, f"live:{live['passed']} tex:{live['texture']}", (x, y + h + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

            results.append({
                "user_id": match.get("user_id"),
                "user_code": match.get("user_code", ""),
                "name": name,
                "score": score,
                "box": [int(x), int(y), int(w), int(h)],
                "liveness": live,
                "recognized": recognized and live["passed"],
                "accepted": accepted,
                "reason": reason,
            })

            # log recognition event (sampling-safe but simple)
            try:
                self.db.log_recognition(match.get("user_id"), name, score, live["passed"], accepted, reason)
            except Exception:
                pass

        return annotated, results

    def _maybe_record_attendance(self, match: dict, score: float | None, live: dict, frame: np.ndarray, box: tuple[int,int,int,int]) -> bool:
        user_id = match.get("user_id")
        if not user_id:
            return False
        window = int(self.rec_cfg.get("duplicate_window_seconds", 300))
        now = time.time()
        last = self._last_attendance_mark.get(int(user_id), 0)
        if now - last < window or self.db.has_recent_attendance(int(user_id), window):
            self.metrics.note_duplicate()
            return False
        snapshot_path = self._save_snapshot(frame, box, match.get("user_code", "user"))
        self.db.record_attendance(
            user_id=int(user_id),
            user_code=match.get("user_code", ""),
            name=match.get("name", ""),
            status="present",
            confidence=float(score) if score is not None else None,
            liveness_passed=bool(live.get("passed")),
            snapshot_path=snapshot_path,
            note="auto",
        )
        self._last_attendance_mark[int(user_id)] = now
        self.metrics.note_attendance()
        return True

    def _record_unknown(self, score: float | None, live: dict, frame: np.ndarray, box: tuple[int,int,int,int]) -> None:
        # Rate-limit unknown snapshots/logs using a simple time bucket
        bucket = int(time.time() // 10)
        key = f"unknown_{bucket}"
        if hasattr(self, "_unknown_bucket") and getattr(self, "_unknown_bucket") == key:
            return
        self._unknown_bucket = key
        snapshot_path = self._save_snapshot(frame, box, "unknown")
        self.db.record_attendance(
            user_id=None,
            user_code="UNKNOWN",
            name="Unknown",
            status="unknown",
            confidence=float(score) if score is not None else None,
            liveness_passed=bool(live.get("passed")),
            snapshot_path=snapshot_path,
            note="unrecognized_face",
        )

    def _save_snapshot(self, frame: np.ndarray, box: tuple[int, int, int, int], label: str) -> str:
        x, y, w, h = box
        h_img, w_img = frame.shape[:2]
        pad = 20
        x1 = max(0, x - pad); y1 = max(0, y - pad)
        x2 = min(w_img, x + w + pad); y2 = min(h_img, y + h + pad)
        crop = frame[y1:y2, x1:x2]
        ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
        safe = ''.join(c for c in label if c.isalnum() or c in ('-', '_'))[:40] or 'face'
        out_dir = resolve_path(self.paths["snapshots_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{ts}_{safe}.jpg"
        try:
            cv2.imwrite(str(out_path), crop)
            return str(out_path.relative_to(BASE_DIR))
        except Exception:
            return ""

    # ---- enrollment ----
    def enroll_user_from_images(self, user_code: str, name: str, role: str, department: str,
                                email: str, images: list[np.ndarray]) -> dict[str, Any]:
        if not images:
            return {"ok": False, "error": "No images provided"}
        embeddings: list[np.ndarray] = []
        saved_samples = 0
        enroll_dir = resolve_path(self.paths["enrollments_dir"]) / "".join(c for c in user_code if c.isalnum() or c in ('-','_'))
        enroll_dir.mkdir(parents=True, exist_ok=True)

        for idx, img in enumerate(images):
            if img is None or img.size == 0:
                continue
            dets = self.engine.detect_and_extract(img, min_face_size=int(self.rec_cfg["min_face_size"]))
            if not dets:
                continue
            # pick largest face
            det = max(dets, key=lambda d: d["box"][2] * d["box"][3])
            embeddings.append(det["embedding"])
            # save sample crop
            x,y,w,h = det["box"]
            crop = img[max(0,y):y+h, max(0,x):x+w]
            cv2.imwrite(str(enroll_dir / f"sample_{idx+1}.jpg"), crop)
            saved_samples += 1

        if not embeddings:
            return {"ok": False, "error": "No face detected in provided images"}

        # average embedding then normalize
        mean_emb = np.mean(np.stack(embeddings, axis=0), axis=0).astype(np.float32)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)

        existing = self.db.get_user_by_code(user_code)
        if existing:
            user_id = int(existing["id"])
            self.db.update_user(user_id, name=name, role=role, department=department, email=email, is_active=1)
        else:
            user_id = self.db.create_user(user_code=user_code, name=name, role=role, department=department, email=email)

        self.db.upsert_face_template(user_id=user_id, embedding=mean_emb, sample_count=len(embeddings))
        self.reload_templates()
        return {"ok": True, "user_id": user_id, "samples_used": len(embeddings), "samples_saved": saved_samples}

    # ---- reporting ----
    def export_attendance_csv(self, date_from: str | None = None, date_to: str | None = None) -> Path:
        rows = self.db.list_attendance(limit=100000, date_from=date_from, date_to=date_to)
        out_dir = resolve_path(self.paths["exports_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"attendance_export_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
        with open(out, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=["id","user_id","user_code","name","status","confidence","liveness_passed","snapshot_path","timestamp","note"])
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k) for k in writer.fieldnames})
        return out

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "templates": len(self.get_templates()),
            "metrics": self.metrics.snapshot(),
            "camera": self.cam_cfg,
            "recognition": self.rec_cfg,
            "liveness": self.live_cfg,
        }

