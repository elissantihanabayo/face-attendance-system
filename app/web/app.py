from __future__ import annotations

import base64
import io
import os
from datetime import datetime
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
from flask import (
    Flask,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from app.core.config import BASE_DIR, load_config, resolve_path
from app.core.service import AttendanceService


def create_app(config_path: Path | None = None) -> Flask:
    config = load_config(config_path)
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.secret_key = config["app"].get("secret_key") or os.urandom(24).hex()
    app.config["APP_CONFIG"] = config

    service = AttendanceService(config_path=config_path)
    app.config["SERVICE"] = service

    def svc() -> AttendanceService:
        return app.config["SERVICE"]

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not session.get("user"):
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            user = session.get("user")
            if not user:
                return redirect(url_for("login", next=request.path))
            if user.get("role") != "admin":
                flash("Admin access required.", "error")
                return redirect(url_for("dashboard"))
            return view(*args, **kwargs)
        return wrapped

    @app.context_processor
    def inject_globals():
        return {
            "app_name": config["app"]["name"],
            "current_user": session.get("user"),
            "now_year": datetime.now().year,
        }

    @app.route("/")
    def index():
        if session.get("user"):
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            user = svc().db.verify_user_password(username, password)
            ip = request.remote_addr or ""
            if user:
                session["user"] = {
                    "id": user["id"],
                    "username": user["user_code"],
                    "name": user["name"],
                    "role": user["role"],
                }
                svc().db.log_auth("login", username, True, ip, "success")
                flash("Logged in successfully.", "success")
                nxt = request.args.get("next") or url_for("dashboard")
                return redirect(nxt)
            svc().db.log_auth("login", username, False, ip, "invalid credentials")
            flash("Invalid username or password.", "error")
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        user = session.get("user")
        if user:
            svc().db.log_auth("logout", user.get("username"), True, request.remote_addr or "", "")
        session.clear()
        flash("Logged out.", "success")
        return redirect(url_for("login"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        stats = svc().db.attendance_stats()
        stats["registered_users"] = svc().db.count_users()
        recent = svc().db.list_attendance(limit=10)
        metrics = svc().metrics.snapshot()
        return render_template("dashboard.html", stats=stats, recent=recent, metrics=metrics, status=svc().status())

    @app.route("/live")
    @login_required
    def live():
        return render_template("live.html", status=svc().status())

    @app.route("/video_feed")
    @login_required
    def video_feed():
        def generate():
            # Start camera loop on demand
            svc().start()
            last = None
            while True:
                frame = svc().get_latest_jpeg(annotated=True)
                if frame is None:
                    # send a placeholder frame
                    placeholder = _placeholder_frame("Camera not available. Check camera source in config.yaml.")
                    frame = placeholder
                if frame != last:
                    last = frame
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
                # small sleep to avoid busy loop
                import time as _t
                _t.sleep(0.05)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/api/live_status")
    @login_required
    def api_live_status():
        return jsonify({
            "status": svc().status(),
            "results": svc().get_latest_results(),
        })

    @app.route("/api/camera/start", methods=["POST"])
    @admin_required
    def api_camera_start():
        svc().start()
        return jsonify({"ok": True, "status": svc().status()})

    @app.route("/api/camera/stop", methods=["POST"])
    @admin_required
    def api_camera_stop():
        svc().stop()
        return jsonify({"ok": True, "status": svc().status()})

    @app.route("/enroll", methods=["GET", "POST"])
    @admin_required
    def enroll():
        if request.method == "POST":
            user_code = request.form.get("user_code", "").strip()
            name = request.form.get("name", "").strip()
            role = request.form.get("role", "user").strip() or "user"
            department = request.form.get("department", "").strip()
            email = request.form.get("email", "").strip()
            if not user_code or not name:
                flash("User ID and Name are required.", "error")
                return render_template("enroll.html")

            images: list[np.ndarray] = []
            # handle uploaded files
            for f in request.files.getlist("images"):
                if not f or not f.filename:
                    continue
                data = f.read()
                img = _decode_image_bytes(data)
                if img is not None:
                    images.append(img)

            # handle webcam-captured base64 images
            captured = request.form.getlist("captured_images")
            for data_url in captured:
                img = _decode_data_url(data_url)
                if img is not None:
                    images.append(img)

            if not images:
                flash("No valid images provided. Upload or capture at least one face image.", "error")
                return render_template("enroll.html")

            result = svc().enroll_user_from_images(user_code, name, role, department, email, images)
            if result.get("ok"):
                svc().db.log_auth("enroll", session["user"]["username"], True, request.remote_addr or "",
                                  f"enrolled {user_code} samples={result.get('samples_used')}")
                flash(f"Enrolled {name} ({user_code}) successfully. Samples used: {result.get('samples_used')}.", "success")
                return redirect(url_for("users"))
            flash(f"Enrollment failed: {result.get('error')}", "error")
        return render_template("enroll.html")

    @app.route("/users")
    @admin_required
    def users():
        all_users = svc().db.list_users()
        # attach template info
        templates = {t["user_id"]: t for t in svc().get_templates()}
        for u in all_users:
            t = templates.get(u["id"])
            u["has_template"] = bool(t)
            u["sample_count"] = t["sample_count"] if t else 0
        return render_template("users.html", users=all_users)

    @app.route("/users/<int:user_id>/delete", methods=["POST"])
    @admin_required
    def delete_user(user_id: int):
        user = svc().db.get_user_by_id(user_id)
        if not user:
            flash("User not found.", "error")
            return redirect(url_for("users"))
        if user.get("role") == "admin":
            flash("Cannot delete admin user.", "error")
            return redirect(url_for("users"))
        svc().db.delete_user(user_id)
        svc().reload_templates()
        svc().db.log_auth("delete_user", session["user"]["username"], True, request.remote_addr or "", f"deleted {user.get('user_code')}")
        flash("User deleted.", "success")
        return redirect(url_for("users"))

    @app.route("/users/<int:user_id>/toggle", methods=["POST"])
    @admin_required
    def toggle_user(user_id: int):
        user = svc().db.get_user_by_id(user_id)
        if not user:
            flash("User not found.", "error")
            return redirect(url_for("users"))
        svc().db.update_user(user_id, is_active=0 if user.get("is_active") else 1)
        svc().reload_templates()
        flash("User status updated.", "success")
        return redirect(url_for("users"))

    @app.route("/attendance")
    @login_required
    def attendance():
        q = request.args.get("q", "").strip()
        date_from = request.args.get("from", "").strip() or None
        date_to = request.args.get("to", "").strip() or None
        rows = svc().db.list_attendance(limit=500, user_code=q or None, date_from=date_from, date_to=date_to)
        return render_template("attendance.html", rows=rows, q=q, date_from=date_from or "", date_to=date_to or "")

    @app.route("/reports")
    @admin_required
    def reports():
        stats = svc().db.attendance_stats()
        stats["registered_users"] = svc().db.count_users()
        return render_template("reports.html", stats=stats)

    @app.route("/reports/export")
    @admin_required
    def export_report():
        date_from = request.args.get("from") or None
        date_to = request.args.get("to") or None
        path = svc().export_attendance_csv(date_from=date_from, date_to=date_to)
        return send_file(path, as_attachment=True, download_name=path.name)

    @app.route("/performance")
    @login_required
    def performance():
        return render_template("performance.html", metrics=svc().metrics.snapshot(), status=svc().status())

    @app.route("/logs")
    @admin_required
    def logs():
        auth_logs = svc().db.list_auth_logs(limit=200)
        rec_logs = svc().db.list_recognition_events(limit=200)
        return render_template("logs.html", auth_logs=auth_logs, rec_logs=rec_logs)

    @app.route("/api/metrics")
    @login_required
    def api_metrics():
        return jsonify(svc().metrics.snapshot())

    @app.route("/api/recognize_image", methods=["POST"])
    @login_required
    def api_recognize_image():
        # Accept uploaded image for one-shot recognition (useful when no camera)
        f = request.files.get("image")
        if not f:
            return jsonify({"ok": False, "error": "No image uploaded"}), 400
        img = _decode_image_bytes(f.read())
        if img is None:
            return jsonify({"ok": False, "error": "Invalid image"}), 400
        annotated, results = svc().process_frame(img, record_attendance=bool(request.form.get("record") == "1"))
        ok, buf = cv2.imencode('.jpg', annotated)
        img_b64 = base64.b64encode(bytes(buf)).decode('ascii') if ok else None
        return jsonify({"ok": True, "results": results, "annotated_jpeg_base64": img_b64})

    @app.route("/about")
    @login_required
    def about():
        return render_template("about.html", config=config)

    def _decode_image_bytes(data: bytes) -> np.ndarray | None:
        if not data:
            return None
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img

    def _decode_data_url(data_url: str) -> np.ndarray | None:
        if not data_url:
            return None
        try:
            if "," in data_url:
                _, b64 = data_url.split(",", 1)
            else:
                b64 = data_url
            data = base64.b64decode(b64)
            return _decode_image_bytes(data)
        except Exception:
            return None

    def _placeholder_frame(message: str) -> bytes:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)
        y = 220
        for i, line in enumerate(_wrap_text(message, 42)):
            cv2.putText(img, line, (30, y + i * 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(img, "Face Attendance System", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)
        ok, buf = cv2.imencode('.jpg', img)
        return bytes(buf) if ok else b""

    def _wrap_text(text: str, width: int) -> list[str]:
        words = text.split()
        lines: list[str] = []
        cur = ""
        for w in words:
            test = (cur + " " + w).strip()
            if len(test) <= width:
                cur = test
            else:
                if cur:
                    lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines or [text[:width]]

    return app

