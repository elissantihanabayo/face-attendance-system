from __future__ import annotations

"""Evaluate recognition accuracy/FAR/FRR and performance on a labeled dataset.

Dataset layout:
  dataset/
    PersonA/
      img1.jpg
      img2.jpg
    PersonB/
      ...

Usage:
  .venv\Scripts\python.exe scripts/evaluate.py --dataset path\to\dataset --enroll-per-person 3
"""

import argparse
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import load_config, resolve_path
from app.core.engine import FaceEngine


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_images_for_person(folder: Path) -> list[Path]:
    return [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTS]


def get_embedding(engine: FaceEngine, image_path: Path, min_face_size: int) -> np.ndarray | None:
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    dets = engine.detect_and_extract(img, min_face_size=min_face_size)
    if not dets:
        return None
    det = max(dets, key=lambda d: d["box"][2] * d["box"][3])
    emb = det["embedding"].astype(np.float32)
    emb = emb / (np.linalg.norm(emb) + 1e-9)
    return emb


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate face recognition performance.")
    parser.add_argument("--dataset", required=True, help="Path to labeled dataset (one folder per person)")
    parser.add_argument("--enroll-per-person", type=int, default=3, help="Number of images per person to enroll")
    parser.add_argument("--max-per-person", type=int, default=0, help="Limit images per person (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    dataset = Path(args.dataset)
    if not dataset.exists():
        print(f"Dataset not found: {dataset}")
        sys.exit(1)

    config = load_config(ROOT / "config.yaml")
    rec = config["recognition"]
    engine = FaceEngine(
        det_model=resolve_path(config["paths"]["detection_model"]),
        rec_model=resolve_path(config["paths"]["recognition_model"]),
        det_size=(640, 480),
        score_threshold=float(rec["detection_score_threshold"]),
        nms_threshold=float(rec["nms_threshold"]),
        top_k=int(rec["top_k"]),
    )

    people = [p for p in sorted(dataset.iterdir()) if p.is_dir()]
    if len(people) < 2:
        print("Need at least 2 person folders for FAR/FRR evaluation.")
        sys.exit(1)

    templates: list[dict] = []
    tests: list[tuple[str, Path]] = []
    skipped = 0

    for person_dir in people:
        images = load_images_for_person(person_dir)
        if args.max_per_person > 0:
            images = images[: args.max_per_person]
        if len(images) < args.enroll_per_person + 1:
            print(f"[skip] {person_dir.name}: not enough images ({len(images)})")
            skipped += 1
            continue
        random.shuffle(images)
        enroll_imgs = images[: args.enroll_per_person]
        test_imgs = images[args.enroll_per_person :]

        embs = []
        for img_path in enroll_imgs:
            emb = get_embedding(engine, img_path, int(rec["min_face_size"]))
            if emb is not None:
                embs.append(emb)
        if not embs:
            print(f"[skip] {person_dir.name}: no enrollable faces detected")
            skipped += 1
            continue
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)
        templates.append({
            "name": person_dir.name,
            "embedding": mean_emb,
            "embedding_normed": mean_emb,
        })
        for t in test_imgs:
            tests.append((person_dir.name, t))

    if not templates or not tests:
        print("No usable data. Check dataset structure and image quality.")
        sys.exit(1)

    metric = str(rec.get("metric", "cosine"))
    cos_th = float(rec["cosine_threshold"])
    l2_th = float(rec["l2_threshold"])

    total = 0
    correct = 0
    genuine_accept = 0
    genuine_reject = 0
    impostor_accept = 0
    impostor_reject = 0
    no_face = 0
    latencies = []

    for true_name, img_path in tests:
        img = cv2.imread(str(img_path))
        if img is None:
            no_face += 1
            continue
        t0 = time.perf_counter()
        dets = engine.detect_and_extract(img, min_face_size=int(rec["min_face_size"]))
        if not dets:
            no_face += 1
            continue
        det = max(dets, key=lambda d: d["box"][2] * d["box"][3])
        emb = det["embedding"]
        match = engine.match(emb, templates, metric=metric, cosine_threshold=cos_th, l2_threshold=l2_th)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pred_name = match["name"] if match["is_match"] else "Unknown"
        is_genuine = True  # this sample belongs to an enrolled identity

        total += 1
        if pred_name == true_name:
            correct += 1
            genuine_accept += 1
        else:
            # either rejected as unknown or misidentified as someone else
            genuine_reject += 1
            if match["is_match"] and pred_name != true_name:
                impostor_accept += 1  # misidentification (cross-person accept)

        # For FAR estimation, also do an impostor probe: compare against templates excluding the true one
        impostor_templates = [t for t in templates if t["name"] != true_name]
        if impostor_templates:
            imp_match = engine.match(emb, impostor_templates, metric=metric, cosine_threshold=cos_th, l2_threshold=l2_th)
            if imp_match["is_match"]:
                # counted above only when misidentified; but we track impostor trials separately below
                pass
            else:
                pass

    # Proper FAR/FRR on genuine + impostor trials
    genuine_trials = 0
    genuine_accepts = 0
    impostor_trials = 0
    impostor_accepts = 0
    for true_name, img_path in tests:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        dets = engine.detect_and_extract(img, min_face_size=int(rec["min_face_size"]))
        if not dets:
            continue
        det = max(dets, key=lambda d: d["box"][2] * d["box"][3])
        emb = det["embedding"]
        # genuine: best match among all templates should be true identity above threshold
        match = engine.match(emb, templates, metric=metric, cosine_threshold=cos_th, l2_threshold=l2_th)
        genuine_trials += 1
        if match["is_match"] and match["name"] == true_name:
            genuine_accepts += 1
        # impostor: remove true template, see if any other accepts
        impostor_templates = [t for t in templates if t["name"] != true_name]
        if impostor_templates:
            imp = engine.match(emb, impostor_templates, metric=metric, cosine_threshold=cos_th, l2_threshold=l2_th)
            impostor_trials += 1
            if imp["is_match"]:
                impostor_accepts += 1

    accuracy = (correct / total * 100.0) if total else 0.0
    far = (impostor_accepts / impostor_trials * 100.0) if impostor_trials else 0.0
    frr = ((genuine_trials - genuine_accepts) / genuine_trials * 100.0) if genuine_trials else 0.0
    avg_latency = float(np.mean(latencies)) if latencies else 0.0
    p95_latency = float(np.percentile(latencies, 95)) if latencies else 0.0
    fps = (1000.0 / avg_latency) if avg_latency > 0 else 0.0

    print()
    print("=== Face Recognition Evaluation ===")
    print(f"Dataset:            {dataset}")
    print(f"People enrolled:    {len(templates)} (skipped {skipped})")
    print(f"Test images:        {len(tests)} (no-face/ unreadable: {no_face})")
    print(f"Metric:             {metric} (cosine_th={cos_th}, l2_th={l2_th})")
    print()
    print(f"Top-1 accuracy:     {accuracy:.2f}% ({correct}/{total})")
    print(f"FAR (impostor):     {far:.2f}% ({impostor_accepts}/{impostor_trials})")
    print(f"FRR (genuine):      {frr:.2f}% ({genuine_trials - genuine_accepts}/{genuine_trials})")
    print()
    print(f"Avg latency:        {avg_latency:.2f} ms")
    print(f"P95 latency:        {p95_latency:.2f} ms")
    print(f"Approx throughput:  {fps:.2f} FPS (single-face pipeline, per image)")
    print()
    print("Notes:")
    print("- FAR/FRR depend heavily on threshold and dataset quality.")
    print("- For production, evaluate on a representative dataset and tune thresholds.")
    print("- This script measures recognition pipeline latency (detect+embed+match), not camera/UI overhead.")


if __name__ == "__main__":
    main()

