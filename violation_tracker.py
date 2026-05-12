"""
violation_tracker.py
====================
Tracks mask violations (no_mask, incorrect_mask) with timestamps,
generates daily reports, hourly breakdowns, and CSV exports.
"""

import os
import json
import csv
import threading
from datetime import datetime, timedelta
from collections import defaultdict

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)


class ViolationTracker:
    """Thread-safe violation counter with daily persistence."""

    def __init__(self):
        self._lock = threading.Lock()
        self._today = datetime.now().strftime("%Y-%m-%d")
        self._data = self._load_or_create(self._today)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _empty_day(self):
        return {
            "date": self._today,
            "total_faces": 0,
            "with_mask": 0,
            "without_mask": 0,
            "incorrect_mask": 0,
            "hourly": {str(h).zfill(2): {
                "with_mask": 0, "without_mask": 0, "incorrect_mask": 0
            } for h in range(24)},
            "violations_log": [],  # list of {time, type, camera_id}
        }

    def _file_path(self, date_str):
        return os.path.join(REPORTS_DIR, f"report_{date_str}.json")

    def _load_or_create(self, date_str):
        path = self._file_path(date_str)
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        data = self._empty_day()
        data["date"] = date_str
        return data

    def _save(self):
        path = self._file_path(self._data["date"])
        with open(path, "w") as f:
            json.dump(self._data, f, indent=2)

    def _check_date_rollover(self):
        """If we've crossed midnight, save old day and start fresh."""
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._today:
            self._save()
            self._today = today
            self._data = self._load_or_create(today)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_detection(self, label, camera_id="cam_0"):
        """Record a single face detection. label should be one of:
        'with_mask', 'without_mask', 'incorrect_mask'."""
        with self._lock:
            self._check_date_rollover()
            hour = datetime.now().strftime("%H")
            key = label.lower().replace(" ", "_")

            self._data["total_faces"] += 1
            if key in ("with_mask", "without_mask", "incorrect_mask"):
                self._data[key] += 1
                self._data["hourly"][hour][key] += 1

            # Log violations only
            if key in ("without_mask", "incorrect_mask"):
                self._data["violations_log"].append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "type": key,
                    "camera": camera_id,
                })

            self._save()

    def record_detections(self, detections, camera_id="cam_0"):
        """Record a batch of detections from one frame."""
        for d in detections:
            self.record_detection(d["label"], camera_id)

    def get_today_stats(self):
        """Return today's summary statistics."""
        with self._lock:
            self._check_date_rollover()
            total = self._data["total_faces"]
            violations = self._data["without_mask"] + self._data["incorrect_mask"]
            compliance = ((total - violations) / total * 100) if total > 0 else 100.0

            return {
                "date": self._data["date"],
                "total_faces": total,
                "with_mask": self._data["with_mask"],
                "without_mask": self._data["without_mask"],
                "incorrect_mask": self._data["incorrect_mask"],
                "violations": violations,
                "compliance_rate": round(compliance, 1),
            }

    def get_hourly_data(self, date_str=None):
        """Return hourly breakdown for a given date (default today)."""
        with self._lock:
            if date_str and date_str != self._today:
                data = self._load_or_create(date_str)
            else:
                self._check_date_rollover()
                data = self._data
            return data.get("hourly", {})

    def get_violations_log(self, date_str=None, limit=50):
        """Return recent violations log entries."""
        with self._lock:
            if date_str and date_str != self._today:
                data = self._load_or_create(date_str)
            else:
                self._check_date_rollover()
                data = self._data
            log = data.get("violations_log", [])
            return list(reversed(log[-limit:]))

    def get_daily_report(self, date_str):
        """Return full daily report data."""
        with self._lock:
            data = self._load_or_create(date_str)
            total = data["total_faces"]
            violations = data["without_mask"] + data["incorrect_mask"]
            compliance = ((total - violations) / total * 100) if total > 0 else 100.0

            # Find peak hour
            peak_hour = "00"
            peak_count = 0
            for h, counts in data.get("hourly", {}).items():
                v = counts.get("without_mask", 0) + counts.get("incorrect_mask", 0)
                if v > peak_count:
                    peak_count = v
                    peak_hour = h

            return {
                "date": data["date"],
                "total_faces": total,
                "with_mask": data["with_mask"],
                "without_mask": data["without_mask"],
                "incorrect_mask": data["incorrect_mask"],
                "violations": violations,
                "compliance_rate": round(compliance, 1),
                "peak_violation_hour": f"{peak_hour}:00",
                "hourly": data.get("hourly", {}),
                "violations_log": data.get("violations_log", []),
            }

    def get_weekly_summary(self):
        """Return 7-day trend data."""
        summary = []
        today = datetime.now()
        for i in range(6, -1, -1):
            day = (today - timedelta(days=i)).strftime("%Y-%m-%d")
            data = self._load_or_create(day)
            total = data["total_faces"]
            violations = data["without_mask"] + data["incorrect_mask"]
            compliance = ((total - violations) / total * 100) if total > 0 else 100.0
            summary.append({
                "date": day,
                "day_label": (today - timedelta(days=i)).strftime("%a"),
                "total_faces": total,
                "violations": violations,
                "compliance_rate": round(compliance, 1),
            })
        return summary

    def export_csv(self, date_str):
        """Export daily report as CSV and return file path."""
        report = self.get_daily_report(date_str)
        csv_path = os.path.join(REPORTS_DIR, f"report_{date_str}.csv")

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)

            # Summary section
            writer.writerow(["Face Mask Detection — Daily Report"])
            writer.writerow(["Date", report["date"]])
            writer.writerow(["Total Faces Scanned", report["total_faces"]])
            writer.writerow(["With Mask", report["with_mask"]])
            writer.writerow(["Without Mask", report["without_mask"]])
            writer.writerow(["Incorrect Mask", report["incorrect_mask"]])
            writer.writerow(["Compliance Rate (%)", report["compliance_rate"]])
            writer.writerow(["Peak Violation Hour", report["peak_violation_hour"]])
            writer.writerow([])

            # Hourly breakdown
            writer.writerow(["Hour", "With Mask", "Without Mask", "Incorrect Mask"])
            for h in range(24):
                hh = str(h).zfill(2)
                hdata = report["hourly"].get(hh, {})
                writer.writerow([
                    f"{hh}:00",
                    hdata.get("with_mask", 0),
                    hdata.get("without_mask", 0),
                    hdata.get("incorrect_mask", 0),
                ])
            writer.writerow([])

            # Violations log
            writer.writerow(["Time", "Type", "Camera"])
            for v in report.get("violations_log", []):
                writer.writerow([v["time"], v["type"], v["camera"]])

        return csv_path
