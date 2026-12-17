from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class LivenessState:
    history: dict[str, list[float]] = field(default_factory=dict)
    last_centers: dict[str, tuple[float, float]] = field(default_factory=dict)
    passed_ids: set[str] = field(default_factory=set)


class LivenessChecker:
    """Lightweight anti-spoof heuristics.

    This is NOT a certified PAD model. It provides basic protection against static
    photo attacks by requiring small natural motion across frames and reasonable
    texture/sharpness. For production/high-security use, integrate a dedicated
    presentation-attack-detection model.
    """

    def __init__(self, motion_threshold: float = 1.8, texture_threshold: float = 25.0,
                 min_history: int = 8, enabled: bool = True):
        self.motion_threshold = motion_threshold
        self.texture_threshold = texture_threshold
        self.min_history = min_history
        self.enabled = enabled
        self.state = LivenessState()

    def reset(self) -> None:
        self.state = LivenessState()

    @staticmethod
    def _texture_score(face_bgr: np.ndarray) -> float:
        if face_bgr is None or face_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_LINEAR)
        # Laplacian variance as sharpness/texture proxy
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # local contrast
        contrast = float(gray.std())
        return lap_var * 0.7 + contrast * 1.5

    @staticmethod
    def _motion_score(prev: tuple[float, float] | None, center: tuple[float, float]) -> float:
        if prev is None:
            return 0.0
        return float(((center[0] - prev[0]) ** 2 + (center[1] - prev[1]) ** 2) ** 0.5)

    def check(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int], track_key: str) -> dict[str, Any]:
        if not self.enabled:
            return {"passed": True, "reason": "disabled", "motion": 0.0, "texture": 0.0, "frames": 0}

        x, y, w, h = box
        h_img, w_img = frame_bgr.shape[:2]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)
        face = frame_bgr[y1:y2, x1:x2]
        center = (x + w / 2.0, y + h / 2.0)

        texture = self._texture_score(face)
        motion = self._motion_score(self.state.last_centers.get(track_key), center)
        self.state.last_centers[track_key] = center

        hist = self.state.history.setdefault(track_key, [])
        # accumulate motion; keep texture samples too (encode as negative? no, keep tuple-like via separate list)
        hist.append(motion)
        if len(hist) > 30:
            del hist[:-30]

        # track texture separately using a parallel key
        tex_key = f"{track_key}__tex"
        tex_hist = self.state.history.setdefault(tex_key, [])
        tex_hist.append(texture)
        if len(tex_hist) > 30:
            del tex_hist[:-30]

        frames = len(hist)
        motion_total = float(sum(hist))
        motion_mean = float(np.mean(hist)) if hist else 0.0
        texture_mean = float(np.mean(tex_hist)) if tex_hist else 0.0

        # Heuristic: require enough frames, some cumulative motion, and non-flat texture.
        passed = (
            frames >= self.min_history
            and motion_total >= self.motion_threshold
            and texture_mean >= self.texture_threshold
        )
        # once passed, keep pass for this track key to avoid flicker
        if passed:
            self.state.passed_ids.add(track_key)
        elif track_key in self.state.passed_ids:
            passed = True

        reason = "ok" if passed else "pending"
        if frames >= self.min_history and texture_mean < self.texture_threshold:
            reason = "low_texture_or_static"
        elif frames >= self.min_history and motion_total < self.motion_threshold:
            reason = "insufficient_motion"

        return {
            "passed": bool(passed),
            "reason": reason,
            "motion_total": round(motion_total, 3),
            "motion_mean": round(motion_mean, 3),
            "texture": round(texture_mean, 2),
            "frames": frames,
        }
