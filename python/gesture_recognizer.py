"""Lightweight ONNX hand/gesture recognition with temporal debounce for safe robot control.

Supports:
  1. Two-stage MediaPipe ONNX: palm_detection*.onnx + hand_landmark*.onnx (21 keypoints)
  2. Single-stage YOLO gesture ONNX: gesture_yolo*.onnx
  3. Gesture classification ONNX: gesture_cls*.onnx

Recognized control gestures:
  - peace        : happy wheee duck-speak
  - thumbs_up    : greet duck-speak
  - finger_heart : head-tilt + excited wheee duck-speak
"""
import math
from pathlib import Path
import time
import numpy as np
from PIL import Image

from app_paths import DATA, ROOT

GESTURE_LABELS = ('peace', 'thumbs_up', 'finger_heart')


def _dist(a, b):
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def classify_hand_landmarks(landmarks):
    """Classify 21 hand keypoints [(x, y), ...] into a discrete gesture and confidence."""
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape[0] < 21 or pts.shape[1] < 2:
        return None
    wrist = pts[0]
    palm_size = max(_dist(wrist, pts[9]), _dist(pts[5], pts[17]), 1e-4)

    # Finger extension check relative to wrist vs PIP/MCP joints.
    index_ext = _dist(wrist, pts[8]) > _dist(wrist, pts[6]) + 0.12 * palm_size
    middle_ext = _dist(wrist, pts[12]) > _dist(wrist, pts[10]) + 0.12 * palm_size
    ring_ext = _dist(wrist, pts[16]) > _dist(wrist, pts[14]) + 0.12 * palm_size
    pinky_ext = _dist(wrist, pts[20]) > _dist(wrist, pts[18]) + 0.12 * palm_size
    thumb_ext = _dist(pts[4], pts[17]) > _dist(pts[3], pts[17]) + 0.08 * palm_size

    ext_count = int(index_ext) + int(middle_ext) + int(ring_ext) + int(pinky_ext)
    pinch_dist = _dist(pts[4], pts[8])
    index_raised = _dist(wrist, pts[8]) > _dist(wrist, pts[5]) + 0.15 * palm_size

    if index_ext and middle_ext and not ring_ext and not pinky_ext:
        return ('peace', 0.88)
    if not middle_ext and not ring_ext and not pinky_ext and index_raised and pinch_dist <= 0.42 * palm_size:
        return ('finger_heart', 0.87)
    if thumb_ext and ext_count == 0 and pts[4][1] < pts[2][1]:
        return ('thumbs_up', 0.86)
    return None


class TwoStageHandGestureDetector:
    """Runs palm detection + 21-keypoint hand landmark ONNX models via onnxruntime."""

    def __init__(self, palm_path, landmark_path, session_factory=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        make = session_factory or (lambda p: ort.InferenceSession(str(p), opts, providers=['CPUExecutionProvider']))
        self.palm_sess = make(palm_path)
        self.land_sess = make(landmark_path)
        self.palm_in = self.palm_sess.get_inputs()[0]
        self.land_in = self.land_sess.get_inputs()[0]
        pshape = self.palm_in.shape
        lshape = self.land_in.shape
        self.palm_h = int(pshape[2]) if len(pshape) == 4 and isinstance(pshape[2], int) and pshape[1] == 3 else (
            int(pshape[1]) if len(pshape) == 4 and isinstance(pshape[1], int) else 192)
        self.palm_w = int(pshape[3]) if len(pshape) == 4 and isinstance(pshape[3], int) and pshape[1] == 3 else (
            int(pshape[2]) if len(pshape) == 4 and isinstance(pshape[2], int) else 192)
        self.palm_nchw = (len(pshape) == 4 and pshape[1] == 3)
        self.land_h = int(lshape[2]) if len(lshape) == 4 and isinstance(lshape[2], int) and lshape[1] == 3 else (
            int(lshape[1]) if len(lshape) == 4 and isinstance(lshape[1], int) else 224)
        self.land_w = int(lshape[3]) if len(lshape) == 4 and isinstance(lshape[3], int) and lshape[1] == 3 else (
            int(lshape[2]) if len(lshape) == 4 and isinstance(lshape[2], int) else 224)
        self.land_nchw = (len(lshape) == 4 and lshape[1] == 3)

    def detect(self, image):
        resized = image.resize((self.palm_w, self.palm_h), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        blob = (arr.transpose(2, 0, 1) if self.palm_nchw else arr)[None, ...]
        palm_out = self.palm_sess.run(None, {self.palm_in.name: blob})
        # Generic parsing for palm boxes: find [N, >=4] boxes + scores
        box_crop = self._best_palm_crop(image, palm_out)
        if box_crop is None:
            return []
        crop_img, (x1, y1, x2, y2), palm_score = box_crop
        l_arr = np.asarray(crop_img.resize((self.land_w, self.land_h), Image.BILINEAR), dtype=np.float32) / 255.0
        l_blob = (l_arr.transpose(2, 0, 1) if self.land_nchw else l_arr)[None, ...]
        land_out = self.land_sess.run(None, {self.land_in.name: l_blob})
        pts = None
        for tensor in land_out:
            flat = np.asarray(tensor, dtype=np.float32).reshape(-1)
            if flat.size in (42, 63):
                pts = flat.reshape(21, -1)[:, :2]
                break
        if pts is None:
            return []
        cls = classify_hand_landmarks(pts)
        if cls is None:
            return []
        name, g_score = cls
        score = min(0.98, 0.5 * palm_score + 0.5 * g_score)
        cx = (x1 + x2) - 1.0
        cy = (y1 + y2) - 1.0
        return [dict(name=name, score=round(score, 3), cx=round(cx, 3), cy=round(cy, 3))]

    @staticmethod
    def _best_palm_crop(image, outputs):
        scores = boxes = None
        for t in outputs:
            a = np.asarray(t, dtype=np.float32)
            if a.ndim == 3 and a.shape[0] == 1:
                a = a[0]
            if a.ndim == 2 and a.shape[1] >= 4 and a.shape[0] > 1:
                if a.shape[1] >= 6 and scores is None:
                    # [x1, y1, x2, y2, score, ...]
                    boxes, scores = a[:, :4], a[:, 4]
                elif boxes is None:
                    boxes = a[:, :4]
            elif a.ndim == 2 and a.shape[1] == 1:
                scores = a[:, 0]
            elif a.ndim == 1:
                scores = a
        if boxes is None or scores is None or len(boxes) != len(scores):
            return None
        # Apply sigmoid if logits
        if np.max(scores) > 1.0 or np.min(scores) < 0.0:
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores, -20.0, 20.0)))
        idx = int(np.argmax(scores))
        best_score = float(scores[idx])
        if best_score < 0.55:
            return None
        x1, y1, x2, y2 = [float(v) for v in boxes[idx]]
        if max(x2, y2) > 2.0:
            w, h = image.size
            x1, y1, x2, y2 = x1 / max(w, 1), y1 / max(h, 1), x2 / max(w, 1), y2 / max(h, 1)
        x1, y1 = max(0.0, x1 - 0.08), max(0.0, y1 - 0.08)
        x2, y2 = min(1.0, x2 + 0.08), min(1.0, y2 + 0.08)
        if x2 <= x1 or y2 <= y1:
            return None
        w, h = image.size
        crop = image.crop((int(x1 * w), int(y1 * h), max(1, int(x2 * w)), max(1, int(y2 * h))))
        return crop, (x1, y1, x2, y2), best_score


class GestureClsDetector:
    """Single-model gesture classifier ONNX (e.g. MobileNet/YOLOv8-cls exporting 5+ classes)."""

    def __init__(self, model_path, labels=GESTURE_LABELS, session_factory=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = (session_factory(str(model_path)) if session_factory
                        else ort.InferenceSession(str(model_path), opts, providers=['CPUExecutionProvider']))
        self.labels = tuple(labels)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.height = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 224
        self.width = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 224

    def detect(self, image):
        resized = image.resize((self.width, self.height), Image.BILINEAR)
        blob = (np.asarray(resized, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        logits = np.asarray(self.session.run(None, {self.input_name: blob})[0], dtype=np.float32).reshape(-1)
        if logits.size == 0:
            return []
        if np.max(logits) > 1.0 or np.min(logits) < 0.0:
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
        else:
            probs = logits
        idx = int(np.argmax(probs))
        score = float(probs[idx])
        if score < 0.70 or idx >= len(self.labels):
            return []
        name = self.labels[idx]
        if name == 'none':
            return []
        return [dict(name=name, score=round(score, 3), cx=0.0, cy=0.0)]


def discover_gesture_detector(search_dirs=None):
    dirs = list(search_dirs) if search_dirs is not None else [DATA / 'models/vision', ROOT / 'python/models/vision']
    for directory in dirs:
        path = Path(directory)
        if not path.is_dir():
            continue
        palm = next((path / n for n in ('palm_detection_full_192.onnx', 'palm_detection.onnx') if (path / n).is_file()), None)
        land = next((path / n for n in ('hand_landmark_sparse_192.onnx', 'hand_landmark.onnx') if (path / n).is_file()), None)
        if palm and land:
            return TwoStageHandGestureDetector(palm, land), 'onnx_hand_landmark'
        cls_model = next((path / n for n in ('gesture_cls.onnx', 'hand_gesture.onnx') if (path / n).is_file()), None)
        if cls_model:
            return GestureClsDetector(cls_model), 'onnx_gesture_cls'
    return None, 'none'


class GestureTracker:
    """Debounces raw gesture predictions across frames and applies trigger cooldown."""

    def __init__(self, search_dirs=None, *, detector=None, backend=None,
                 confirm_frames=2, hold_s=1.2, cooldown_s=3.5, clock=time.monotonic):
        self.clock = clock
        self.confirm_frames = max(1, int(confirm_frames))
        self.hold_s = float(hold_s)
        self.cooldown_s = float(cooldown_s)
        if detector is not None:
            self.detector = detector
            self.backend = backend or 'custom'
        else:
            self.detector, self.backend = discover_gesture_detector(search_dirs)
        self.last_error = ''
        self._candidate = None
        self._hits = 0
        self._last_seen = float('-inf')
        self._last_triggered_at = float('-inf')
        self._seq = 0
        self.current = None

    def available(self):
        return self.detector is not None

    def update(self, image):
        now = self.clock()
        if self.detector is None:
            return None
        try:
            preds = self.detector.detect(image)
        except Exception as exc:
            self.last_error = str(exc)[:120]
            preds = []
        if not preds:
            if self.current and now - self._last_seen > self.hold_s:
                self.current = None
                self._candidate = None
                self._hits = 0
            return self.status()
        best = max(preds, key=lambda p: p.get('score', 0.0))
        name = best['name']
        if self._candidate == name and now - self._last_seen <= self.hold_s:
            self._hits += 1
        else:
            self._candidate = name
            self._hits = 1
        self._last_seen = now
        confirmed = self._hits >= self.confirm_frames
        if confirmed and (now - self._last_triggered_at >= self.cooldown_s):
            self._seq += 1
            self._last_triggered_at = now
        self.current = dict(
            name=name,
            score=best['score'],
            confirmed=confirmed,
            seq=self._seq,
            timestamp=now,
        )
        return self.status()

    def status(self):
        now = self.clock()
        if self.current is None:
            return None
        age = max(0.0, now - self.current['timestamp'])
        if age > self.hold_s:
            return None
        return dict(self.current, age_s=round(age, 2), backend=self.backend)
