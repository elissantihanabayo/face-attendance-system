from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np


@dataclass
class FaceMatch:
    user_id: int | None
    user_code: str
    name: str
    score: float
    box: tuple[int, int, int, int]
    landmarks: np.ndarray
    liveness_ok: bool
    liveness_info: dict[str, Any]


class FaceEngine:
    """YuNet detection + SFace recognition using OpenCV DNN/Face modules."""

    def __init__(self, det_model: Path, rec_model: Path, det_size: tuple[int, int] = (640, 480),
                 score_threshold: float = 0.75, nms_threshold: float = 0.3, top_k: int = 5000):
        self.det_model = str(det_model)
        self.rec_model = str(rec_model)
        self.det_size = det_size
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._lock = threading.Lock()
        self._init_models()

    def _init_models(self) -> None:
        self.detector = cv2.FaceDetectorYN.create(
            model=self.det_model,
            config="",
            input_size=self.det_size,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=self.top_k,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(self.rec_model, "")

    def set_input_size(self, width: int, height: int) -> None:
        if (width, height) != self.det_size:
            self.det_size = (width, height)
            self.detector.setInputSize(self.det_size)

    def detect(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        self.set_input_size(w, h)
        # FaceDetectorYN expects BGR image
        _, faces = self.detector.detect(image)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces.astype(np.float32)

    def align_and_extract(self, image: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        # face_row: [x, y, w, h, x_re, y_re, x_le, y_le, x_nt, y_nt, x_rcm, y_rcm, x_lcm, y_lcm, score]
        aligned = self.recognizer.alignCrop(image, face_row)
        feat = self.recognizer.feature(aligned)
        # feature is 1x128
        return feat.reshape(-1).astype(np.float32)

    @staticmethod
    def cosine_score(feat1: np.ndarray, feat2_normed: np.ndarray) -> float:
        # SFace match() cosine returns sum of normalized product; we replicate with normalized feat1.
        a = feat1.astype(np.float32).reshape(-1)
        a = a / (np.linalg.norm(a) + 1e-9)
        return float(np.dot(a, feat2_normed))

    @staticmethod
    def l2_distance(feat1: np.ndarray, feat2: np.ndarray) -> float:
        a = feat1.astype(np.float32).reshape(-1)
        b = feat2.astype(np.float32).reshape(-1)
        a = a / (np.linalg.norm(a) + 1e-9)
        b = b / (np.linalg.norm(b) + 1e-9)
        return float(np.linalg.norm(a - b))

    def extract_embedding(self, image: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        with self._lock:
            return self.align_and_extract(image, face_row)

    def detect_and_extract(self, image: np.ndarray, min_face_size: int = 60) -> list[dict[str, Any]]:
        faces = self.detect(image)
        results: list[dict[str, Any]] = []
        for face in faces:
            x, y, w, h = face[:4].astype(int).tolist()
            if w < min_face_size or h < min_face_size:
                continue
            embedding = self.extract_embedding(image, face)
            results.append({
                "box": (max(0, x), max(0, y), max(0, w), max(0, h)),
                "score": float(face[14]),
                "landmarks": face[4:14].reshape(5, 2).copy(),
                "face_row": face.copy(),
                "embedding": embedding,
            })
        return results

    def match(self, embedding: np.ndarray, templates: list[dict], metric: str = "cosine",
              cosine_threshold: float = 0.363, l2_threshold: float = 1.128) -> dict[str, Any]:
        best: dict[str, Any] | None = None
        best_score = -1.0 if metric == "cosine" else float("inf")
        for t in templates:
            if metric == "l2":
                score = self.l2_distance(embedding, t["embedding"])
                is_better = score < best_score
                is_match = score <= l2_threshold
            else:
                score = self.cosine_score(embedding, t["embedding_normed"])
                is_better = score > best_score
                is_match = score >= cosine_threshold
            if is_better:
                best_score = score
                best = {**t, "match_score": score, "is_match": is_match}
        if best is None:
            return {"is_match": False, "match_score": None, "user_id": None, "user_code": "", "name": "Unknown"}
        if not best["is_match"]:
            return {"is_match": False, "match_score": best["match_score"], "user_id": None, "user_code": "", "name": "Unknown"}
        return {
            "is_match": True,
            "match_score": best["match_score"],
            "user_id": best["user_id"],
            "user_code": best["user_code"],
            "name": best["name"],
        }
