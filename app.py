"""
app.py
======
Flask web application for the Real-Time Face Mask Detection System.
Provides dashboard, multi-camera detection, violation reports, training info, and about pages.

Usage:
    python app.py
"""

import os
import json
from datetime import datetime
from flask import (
    Flask, render_template, Response, jsonify, request, send_file,
)
from camera import CameraManager
from violation_tracker import ViolationTracker

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)
app.secret_key = "facemask_detection_2026"

# Global managers
cam_manager = CameraManager()
tracker = ViolationTracker()

# Add default webcam (Camera 0 = system camera)
cam_manager.add_camera("cam_0", source=0, name="System Webcam")


# ---------------------------------------------------------------------------
# Template Context Helpers
# ---------------------------------------------------------------------------

def get_training_history():
    """Load training history JSON if available."""
    path = os.path.join(BASE_DIR, "models", "training_history.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Dashboard home page."""
    stats = tracker.get_today_stats()
    weekly = tracker.get_weekly_summary()
    cameras = cam_manager.get_camera_list()
    return render_template("index.html",
                           stats=stats, weekly=weekly,
                           cameras=cameras, page="dashboard")


@app.route("/detect")
def detect():
    """Multi-camera live detection page."""
    cameras = cam_manager.get_camera_list()
    return render_template("detect.html", cameras=cameras, page="detect")


@app.route("/reports")
def reports():
    """Violation reports page."""
    date_str = request.args.get("date", datetime.now().strftime("%Y-%m-%d"))
    report = tracker.get_daily_report(date_str)
    weekly = tracker.get_weekly_summary()
    return render_template("reports.html",
                           report=report, weekly=weekly,
                           selected_date=date_str, page="reports")


@app.route("/train")
def train():
    """Training results page."""
    history = get_training_history()
    return render_template("train.html", history=history, page="train")


@app.route("/about")
def about():
    """About the project page."""
    return render_template("about.html", page="about")


# ---------------------------------------------------------------------------
# Video Feed & Camera API
# ---------------------------------------------------------------------------

@app.route("/video_feed/<camera_id>")
def video_feed(camera_id):
    """MJPEG streaming endpoint for a specific camera."""
    def gen_with_tracking():
        if camera_id not in cam_manager.cameras:
            return
        cam = cam_manager.cameras[camera_id]
        if not cam.is_running():
            cam.start()

        import time
        frame_count = 0
        while cam.is_running():
            frame = cam.read()
            if frame is None:
                time.sleep(0.05)
                continue

            annotated, detections = cam_manager.detector.detect_faces(frame)
            cam_manager.update_stats(detections)

            # Record violations (every 10th frame to reduce I/O)
            frame_count += 1
            if frame_count % 10 == 0:
                tracker.record_detections(detections, camera_id)

            import cv2
            ret, buffer = cv2.imencode(".jpg", annotated)
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )
            time.sleep(0.03)

    return Response(gen_with_tracking(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/camera/start/<camera_id>", methods=["POST"])
def api_camera_start(camera_id):
    ok = cam_manager.start_camera(camera_id)
    return jsonify({"success": ok})


@app.route("/api/camera/stop/<camera_id>", methods=["POST"])
def api_camera_stop(camera_id):
    ok = cam_manager.stop_camera(camera_id)
    return jsonify({"success": ok})


@app.route("/api/camera/add", methods=["POST"])
def api_camera_add():
    data = request.get_json()
    cam_id = data.get("id", f"cam_{len(cam_manager.cameras)}")
    source = data.get("source", 0)
    name = data.get("name", f"Camera {len(cam_manager.cameras)}")

    # If source is a digit string, convert to int (USB camera index)
    if isinstance(source, str) and source.isdigit():
        source = int(source)

    ok = cam_manager.add_camera(cam_id, source=source, name=name)
    return jsonify({"success": ok, "cameras": cam_manager.get_camera_list()})


@app.route("/api/camera/remove/<camera_id>", methods=["DELETE"])
def api_camera_remove(camera_id):
    ok = cam_manager.remove_camera(camera_id)
    return jsonify({"success": ok, "cameras": cam_manager.get_camera_list()})


@app.route("/api/cameras")
def api_cameras():
    return jsonify({"cameras": cam_manager.get_camera_list()})


# ---------------------------------------------------------------------------
# Stats & Reports API
# ---------------------------------------------------------------------------

@app.route("/api/stats")
def api_stats():
    """Real-time detection statistics."""
    detection_stats = cam_manager.get_stats()
    today_stats = tracker.get_today_stats()
    return jsonify({
        "session": detection_stats,
        "today": today_stats,
        "cameras_active": sum(1 for c in cam_manager.cameras.values() if c.is_running()),
    })


@app.route("/api/report/<date_str>")
def api_report(date_str):
    return jsonify(tracker.get_daily_report(date_str))


@app.route("/api/report/weekly")
def api_weekly():
    return jsonify(tracker.get_weekly_summary())


@app.route("/api/violations")
def api_violations():
    date_str = request.args.get("date")
    limit = int(request.args.get("limit", 50))
    return jsonify(tracker.get_violations_log(date_str, limit))


@app.route("/api/export/<date_str>")
def api_export(date_str):
    csv_path = tracker.export_csv(date_str)
    return send_file(csv_path, as_attachment=True,
                     download_name=f"mask_report_{date_str}.csv")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  🎭 Face Mask Detection System")
    print("  🌐 Open http://localhost:5000 in your browser")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5050, debug=True, threaded=True)
