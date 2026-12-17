# High-Performance Face Recognition and Attendance Management System

An AI-powered biometric identification and automated attendance platform built with Python, OpenCV (YuNet + SFace), ONNX Runtime, Flask, and SQLite.

## Features
- Real-time face detection (YuNet) and recognition (SFace embeddings, cosine similarity)
- Multi-face detection and recognition in a single frame
- Automated attendance recording with duplicate-prevention window
- Liveness/anti-spoof checks (motion + texture/blur heuristics) to reduce photo/replay attacks
- Secure biometric storage: facial embeddings encrypted at rest (Fernet/AES-128-CBC + HMAC), hashed admin passwords (PBKDF2)
- Role-based access (admin login required for enrollment/user management/exports)
- Admin web dashboard: live recognition, enrollment, user management, attendance history, reports/CSV export, performance analytics
- Performance monitoring: FPS, recognition latency, detection/recognition counts, unknown/failed attempts
- Evaluation script for accuracy/FAR/FRR/latency/FPS on a labeled dataset

## Project structure
```
FaceAttendanceSystem/
  app/
    core/            # config, db, security, detection/recognition, liveness, metrics
    web/             # Flask app, templates, static assets
  cpp/               # Optional C++ high-performance demo (OpenCV DNN)
  data/              # SQLite DB, enrollments, snapshots, exports (created at runtime)
  models/            # YuNet + SFace ONNX models
  scripts/           # evaluation and utility scripts
  tests/             # unit tests
  config.yaml
  run.py
  run_desktop.bat
```

## Requirements
- Windows 10/11 (developed/tested on Windows)
- Python 3.12+ (recommended)
- Webcam for live recognition (optional for dashboard browsing)
- Dependencies: `opencv-python`, `numpy`, `onnxruntime`, `flask`, `cryptography`, `pyyaml`, `pillow`, `pytest`

> Note: The project uses OpenCV's YuNet (face detection) and SFace (face recognition) ONNX models, distributed with OpenCV Zoo under Apache-2.0. The model files are included in `models/`.

## Quick start after cloning (Windows)
1. Run `setup.bat` once. This creates `.venv` and installs dependencies from `requirements.txt`.
2. Double-click `run_desktop.bat` to start the app.
3. Open http://127.0.0.1:5000 in your browser.
4. Log in with the default admin credentials from `config.yaml` (`admin` / `admin123`) and change them.

### Manual run
```powershell
cd path\to\face-attendance-system
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

## How to use
1. **Login** as admin.
2. **Enroll** a person: go to *Enroll* page, enter name/ID/role, capture samples from webcam (or upload images). The system stores the mean embedding encrypted in the DB and saves enrollment snapshots.
3. **Live recognition**: open *Live* page. The system detects faces, extracts embeddings, matches against enrolled users, applies liveness checks, and records attendance automatically.
4. **Attendance**: view/search/filter attendance records; export CSV from the *Reports* page.
5. **Performance**: see FPS/latency/recognition stats on the *Dashboard* and *Performance* page.

## Configuration
Edit `config.yaml`:
- `recognition.cosine_threshold` (default 0.363 for SFace cosine). Lower = stricter (fewer false accepts), higher = more permissive.
- `recognition.duplicate_window_seconds` to prevent repeated check-ins.
- `liveness.*` to tune anti-spoof heuristics.
- `camera.source` (0 for default webcam, or a video file/RTSP URL).

## Evaluation / performance testing
The `scripts/evaluate.py` script measures recognition accuracy, FAR/FRR, latency, and FPS on a labeled folder dataset.

Dataset layout (one folder per person):
```
dataset/
  Alice/
    1.jpg
    2.jpg
  Bob/
    img1.png
```

Run:
```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset path\to\dataset --enroll-per-person 3
```

## Security notes
- Facial embeddings are encrypted at rest using a per-installation key stored in `data/secret.key` (file permissions should be restricted).
- Passwords are hashed with PBKDF2-HMAC-SHA256 and salted.
- Change the default admin password and `app.secret_key` before real use.
- For production deployment, run behind HTTPS and a hardened reverse proxy; use a managed DB (PostgreSQL) and a proper KMS for keys.
- Liveness detection here is heuristic (motion/texture) and provides basic anti-photo protection; for high-security deployments integrate a dedicated PAD model.

## C++ high-performance demo (optional)
```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build --config Release
```

## Running tests
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## License
This project code is provided for educational/demonstration purposes. The bundled OpenCV Zoo models (YuNet, SFace) are licensed under Apache-2.0 by their respective authors; see the OpenCV Zoo repository for details.
