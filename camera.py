"""
camera.py
=========
Multi-camera manager and face mask detection engine.
Supports system webcam (camera 0) plus additional USB/IP cameras.
Uses OpenCV Haar Cascade for face detection and the trained CNN for classification.
"""

import os
import cv2
import time
import threading
import numpy as np

# Suppress TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "mask_detector.h5")
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Class labels — must match the order from training (alphabetical by default)
CLASS_NAMES = ["Incorrect Mask", "With Mask", "Without Mask"]
CLASS_COLORS = {
    "With Mask": (0, 200, 0),        # Green
    "Without Mask": (0, 0, 230),     # Red (BGR)
    "Incorrect Mask": (0, 200, 255), # Yellow/Amber (BGR)
}


class MaskDetector:
    """Loads the trained model and performs face mask classification.
    Optimized for detecting 6-8+ people simultaneously via batched
    inference and multi-pass face detection.
    """

    MAX_FACES = 10  # Upper limit to keep frame-rate acceptable

    def __init__(self):
        self.model = None
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        # Load a second Haar cascade (profile faces) for wider coverage
        self.profile_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml"
        )
        self._load_model()

    def _load_model(self):
        if os.path.exists(MODEL_PATH):
            try:
                self.model = tf.keras.models.load_model(MODEL_PATH)
                print(f"✅ Model loaded from {MODEL_PATH}")
            except Exception as e:
                print(f"⚠️  Could not load model: {e}")
                self.model = None
        else:
            print(f"⚠️  Model not found at {MODEL_PATH}. Run train_model.py first.")

    # ------------------------------------------------------------------
    # Multi-face detection (Haar multi-pass)
    # ------------------------------------------------------------------
    def _detect_all_faces(self, gray):
        """Run multiple Haar cascade passes with relaxed params to
        find as many faces as possible (up to MAX_FACES)."""

        all_boxes = []

        # --- Primary frontal pass (relaxed params) ---
        faces1 = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,   # finer scale steps → catches more sizes
            minNeighbors=3,     # lower threshold → more detections
            minSize=(30, 30),   # allow smaller / distant faces
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces1):
            all_boxes.extend(faces1.tolist())

        # --- Second frontal pass with different params for variety ---
        faces2 = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=4,
            minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces2):
            all_boxes.extend(faces2.tolist())

        # --- Profile face pass (catches side-angled faces) ---
        profiles = self.profile_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(profiles):
            all_boxes.extend(profiles.tolist())

        # --- Histogram-equalized pass (handles poor lighting) ---
        eq_gray = cv2.equalizeHist(gray)
        faces_eq = self.face_cascade.detectMultiScale(
            eq_gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces_eq):
            all_boxes.extend(faces_eq.tolist())

        # Remove duplicate / overlapping boxes via non-max suppression
        unique = self._non_max_suppression(all_boxes, overlap_thresh=0.4)
        return unique[:self.MAX_FACES]

    @staticmethod
    def _non_max_suppression(boxes, overlap_thresh=0.4):
        """Simple NMS to merge overlapping bounding boxes."""
        if not boxes:
            return []

        bboxes = np.array(boxes, dtype=np.float32)
        x1 = bboxes[:, 0]
        y1 = bboxes[:, 1]
        x2 = bboxes[:, 0] + bboxes[:, 2]
        y2 = bboxes[:, 1] + bboxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = areas.argsort()[::-1]  # largest first

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            remaining = np.where(iou < overlap_thresh)[0]
            order = order[remaining + 1]

        return [boxes[i] for i in keep]

    # ------------------------------------------------------------------
    # Batched classification
    # ------------------------------------------------------------------
    def _classify_batch(self, face_rois):
        """Classify a list of face ROI images in one batched predict call."""
        if not face_rois or self.model is None:
            return [("With Mask", 0.0)] * len(face_rois)

        batch = np.zeros((len(face_rois), 128, 128, 3), dtype=np.float32)
        for idx, roi in enumerate(face_rois):
            resized = cv2.resize(roi, (128, 128))
            batch[idx] = resized.astype("float32") / 255.0

        # Single batched prediction — MUCH faster than N individual calls
        all_preds = self.model.predict(batch, verbose=0)

        results = []
        for i, predictions in enumerate(all_preds):
            conf_incorrect = float(predictions[0])
            conf_mask = float(predictions[1])
            conf_nomask = float(predictions[2])
            if conf_mask > 0.85:
                label, confidence = "With Mask", conf_mask
            elif conf_nomask > 0.85:
                label, confidence = "Without Mask", conf_nomask
            elif conf_incorrect > 0.5:
                label, confidence = "Incorrect Mask", conf_incorrect
            else:
                label, confidence = self._check_incorrect(
                    face_rois[i], conf_mask, conf_nomask, conf_incorrect)
            results.append((label, confidence))
        return results

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def detect_faces(self, frame):
        """Detect up to MAX_FACES faces and classify mask status."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Multi-pass face detection
        faces = self._detect_all_faces(gray)

        if not faces:
            return frame, []

        # Extract all face ROIs
        face_rois = []
        valid_boxes = []
        fh, fw = frame.shape[:2]
        for (x, y, w, h) in faces:
            # Clamp to frame boundaries
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(fw, int(x + w))
            y2 = min(fh, int(y + h))
            if x2 - x1 < 10 or y2 - y1 < 10:
                continue
            face_rois.append(frame[y1:y2, x1:x2])
            valid_boxes.append((x1, y1, x2 - x1, y2 - y1))

        # Batched classification (one predict call for all faces)
        labels_confs = self._classify_batch(face_rois)

        # Draw results
        detections = []
        for (x, y, w, h), (label, confidence) in zip(valid_boxes, labels_confs):
            color = CLASS_COLORS.get(label, (200, 200, 200))
            detections.append({"label": label, "confidence": confidence,
                               "box": (x, y, w, h)})
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{label}: {confidence:.0%}"
            (tw, th2), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y - th2 - 10), (x + tw + 4, y), color, -1)
            cv2.putText(frame, text, (x + 2, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame, detections

    def _check_incorrect(self, face_roi, conf_mask, conf_nomask, conf_incorrect):
        """Analyze face halves to detect incorrect mask wearing."""
        fh, fw = face_roi.shape[:2]
        lower = face_roi[int(fh * 0.45):, :]
        lower_hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        lower_sat_std = float(np.std(lower_hsv[:, :, 1]))
        lower_val_std = float(np.std(lower_hsv[:, :, 2]))
        lower_uniform = lower_sat_std < 35 and lower_val_std < 45
        if conf_mask > conf_nomask and not lower_uniform:
            return "Incorrect Mask", max(conf_incorrect, 0.6)
        elif conf_nomask > conf_mask and lower_uniform:
            return "Incorrect Mask", max(conf_incorrect, 0.6)
        elif conf_mask > conf_nomask:
            return "With Mask", conf_mask
        elif conf_nomask > 0.5:
            return "Without Mask", conf_nomask
        else:
            return "Incorrect Mask", max(conf_incorrect, 0.55)


class CameraStream:
    """Thread-safe single camera stream."""

    def __init__(self, source=0, name="Camera 0"):
        self.source = source
        self.name = name
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self._thread = None

    def start(self):
        if self.running:
            return True
        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            print(f"❌ Cannot open camera: {self.source}")
            return False
        self.running = True
        self._thread = threading.Thread(target=self._read_frames, daemon=True)
        self._thread.start()
        print(f"📷 {self.name} started (source={self.source})")
        return True

    def _read_frames(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
            time.sleep(0.01)  # ~100 FPS cap to reduce CPU

    def read(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        if self._thread:
            self._thread.join(timeout=2)
        if self.cap:
            self.cap.release()
        self.frame = None
        print(f"⏹️  {self.name} stopped.")

    def is_running(self):
        return self.running


class CameraManager:
    """Manages multiple camera streams and the shared mask detector."""

    def __init__(self):
        self.detector = MaskDetector()
        self.cameras = {}  # camera_id -> CameraStream
        self._stats = {
            "total_faces": 0,
            "with_mask": 0,
            "without_mask": 0,
            "incorrect_mask": 0,
        }
        self._stats_lock = threading.Lock()

    def add_camera(self, camera_id, source=0, name=None):
        if camera_id in self.cameras:
            return False
        if name is None:
            name = f"Camera {camera_id}"
        self.cameras[camera_id] = CameraStream(source=source, name=name)
        return True

    def remove_camera(self, camera_id):
        if camera_id in self.cameras:
            self.cameras[camera_id].stop()
            del self.cameras[camera_id]
            return True
        return False

    def start_camera(self, camera_id):
        if camera_id in self.cameras:
            return self.cameras[camera_id].start()
        return False

    def stop_camera(self, camera_id):
        if camera_id in self.cameras:
            self.cameras[camera_id].stop()
            return True
        return False

    def get_camera_list(self):
        return [
            {
                "id": cid,
                "name": cam.name,
                "source": str(cam.source),
                "running": cam.is_running(),
            }
            for cid, cam in self.cameras.items()
        ]

    def update_stats(self, detections):
        with self._stats_lock:
            for d in detections:
                self._stats["total_faces"] += 1
                label_key = d["label"].lower().replace(" ", "_")
                if label_key in self._stats:
                    self._stats[label_key] += 1

    def get_stats(self):
        with self._stats_lock:
            return dict(self._stats)

    def reset_stats(self):
        with self._stats_lock:
            for k in self._stats:
                self._stats[k] = 0

    def generate_frames(self, camera_id):
        """Generator that yields MJPEG frames with detection overlays."""
        if camera_id not in self.cameras:
            return

        cam = self.cameras[camera_id]
        if not cam.is_running():
            cam.start()

        while cam.is_running():
            frame = cam.read()
            if frame is None:
                time.sleep(0.05)
                continue

            # Run detection
            annotated, detections = self.detector.detect_faces(frame)
            self.update_stats(detections)

            # Encode as JPEG
            ret, buffer = cv2.imencode(".jpg", annotated)
            if not ret:
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
            )

            time.sleep(0.03)  # ~30 FPS

    def stop_all(self):
        for cam in self.cameras.values():
            cam.stop()
