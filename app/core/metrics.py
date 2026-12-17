from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Metrics:
    started_at: float = field(default_factory=time.time)
    frames_processed: int = 0
    faces_detected: int = 0
    recognitions_attempted: int = 0
    recognized_count: int = 0
    unknown_count: int = 0
    liveness_failures: int = 0
    attendance_records: int = 0
    duplicate_prevented: int = 0
    errors: int = 0
    last_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    fps: float = 0.0
    _latencies: deque = field(default_factory=lambda: deque(maxlen=300))
    _frame_times: deque = field(default_factory=lambda: deque(maxlen=120))
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def note_frame(self) -> None:
        now = time.time()
        with self._lock:
            self.frames_processed += 1
            self._frame_times.append(now)
            if len(self._frame_times) >= 2:
                dt = self._frame_times[-1] - self._frame_times[0]
                if dt > 0:
                    self.fps = (len(self._frame_times) - 1) / dt

    def note_detection(self, n_faces: int, latency_ms: float) -> None:
        with self._lock:
            self.faces_detected += n_faces
            self.last_latency_ms = latency_ms
            self._latencies.append(latency_ms)
            self.avg_latency_ms = sum(self._latencies) / len(self._latencies)

    def note_recognition(self, recognized: bool) -> None:
        with self._lock:
            self.recognitions_attempted += 1
            if recognized:
                self.recognized_count += 1
            else:
                self.unknown_count += 1

    def note_liveness_failure(self) -> None:
        with self._lock:
            self.liveness_failures += 1

    def note_attendance(self) -> None:
        with self._lock:
            self.attendance_records += 1

    def note_duplicate(self) -> None:
        with self._lock:
            self.duplicate_prevented += 1

    def note_error(self) -> None:
        with self._lock:
            self.errors += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            uptime = max(0.0, time.time() - self.started_at)
            total = self.recognized_count + self.unknown_count
            recognition_rate = (self.recognized_count / total * 100.0) if total else 0.0
            return {
                "uptime_seconds": round(uptime, 1),
                "frames_processed": self.frames_processed,
                "faces_detected": self.faces_detected,
                "recognitions_attempted": self.recognitions_attempted,
                "recognized_count": self.recognized_count,
                "unknown_count": self.unknown_count,
                "recognition_rate_percent": round(recognition_rate, 2),
                "liveness_failures": self.liveness_failures,
                "attendance_records": self.attendance_records,
                "duplicate_prevented": self.duplicate_prevented,
                "errors": self.errors,
                "last_latency_ms": round(self.last_latency_ms, 2),
                "avg_latency_ms": round(self.avg_latency_ms, 2),
                "fps": round(self.fps, 2),
            }

    def reset(self) -> None:
        with self._lock:
            self.__init__()  # type: ignore[misc]
