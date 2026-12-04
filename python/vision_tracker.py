"""Lightweight local vision detection/tracking (ONNX + pure-NumPy fallback) with cloud VLM synergy.

Runs in the voice/media process on shared MediaBench JPEG frames at 3-5 Hz.
Never blocks the 50 Hz RL motion process or requires OpenCV/PyTorch.
"""
import io
import json
import math
from pathlib import Path
import re
import threading
import time
import numpy as np
from PIL import Image

from app_paths import DATA, ROOT
from gesture_recognizer import GestureTracker

TARGET_PRIORITY = {
    'face': 100,
    'person': 90,
    'cat': 85,
    'dog': 85,
    'sports ball': 80,
    'teddy bear': 75,
    'ball_like': 70,
    'face_like': 60,
    'bottle': 45,
    'cup': 45,
    'motion': 40,
}

COCO_INTERESTING = {
    0: 'person',
    15: 'cat',
    16: 'dog',
    32: 'sports ball',
    39: 'bottle',
    41: 'cup',
    56: 'chair',
    63: 'laptop',
    67: 'cell phone',
    77: 'teddy bear',
}

CURIOSITY_PROMPT = (
    '用简短JSON描述画面最主要的对象，格式: '
    '{"summary":"15字以内中文描述","target":"person|pet|ball|toy|obstacle|other",'
    '"mood":"greet|wheee|inquire|alarm|coo|chirp"}'
)

VALID_MOODS = ('greet', 'wheee', 'inquire', 'alarm', 'coo', 'chirp', 'peck')


def _nms(boxes, scores, iou_threshold=0.35, max_keep=8):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-scores)
    keep = []
    while order.size > 0 and len(keep) < max_keep:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area_i = max(0.0, boxes[i, 2] - boxes[i, 0]) * max(0.0, boxes[i, 3] - boxes[i, 1])
        area_r = np.maximum(0.0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0.0, boxes[rest, 3] - boxes[rest, 1])
        iou = inter / (area_i + area_r - inter + 1e-6)
        order = rest[iou <= iou_threshold]
    return keep


def _make_detection(label, score, x1, y1, x2, y2):
    x1, y1 = max(0.0, min(1.0, float(x1))), max(0.0, min(1.0, float(y1)))
    x2, y2 = max(x1, min(1.0, float(x2))), max(y1, min(1.0, float(y2)))
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) - 1.0  # [-1, +1]: negative=left, positive=right
    cy = (y1 + y2) - 1.0  # [-1, +1]: negative=up, positive=down
    return dict(
        label=label,
        score=round(float(score), 3),
        cx=round(cx, 3),
        cy=round(cy, 3),
        w=round(w, 3),
        h=round(h, 3),
        area=round(w * h, 4),
    )


class UltraFaceDetector:
    """Lightweight UltraFace-RFB-320 ONNX face detector (~1.2 MB, 1x3x240x320)."""

    def __init__(self, model_path, session_factory=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = (session_factory(str(model_path)) if session_factory
                        else ort.InferenceSession(str(model_path), opts, providers=['CPUExecutionProvider']))
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, image):
        resized = image.resize((320, 240), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        blob = ((arr - 127.0) / 128.0).transpose(2, 0, 1)[None, ...]
        outputs = self.session.run(None, {self.input_name: blob})
        scores_raw, boxes_raw = outputs[0][0], outputs[1][0]
        probs = scores_raw[:, 1]
        mask = probs >= 0.65
        if not np.any(mask):
            return []
        boxes = boxes_raw[mask]
        scores = probs[mask]
        keep = _nms(boxes, scores, iou_threshold=0.35, max_keep=4)
        return [_make_detection('face', scores[i], *boxes[i]) for i in keep]


class YoloOnnxDetector:
    """Optional lightweight YOLOv8n/YOLO11n ONNX COCO detector."""

    def __init__(self, model_path, session_factory=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = (session_factory(str(model_path)) if session_factory
                        else ort.InferenceSession(str(model_path), opts, providers=['CPUExecutionProvider']))
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.height = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else 320
        self.width = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else 320

    def detect(self, image):
        resized = image.resize((self.width, self.height), Image.BILINEAR)
        blob = (np.asarray(resized, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        out = self.session.run(None, {self.input_name: blob})[0]
        preds = out[0]
        if preds.ndim != 2:
            return []
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # [N, 4 + num_classes]
        if preds.shape[1] < 6:
            return []
        class_scores = preds[:, 4:]
        cls_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(preds)), cls_ids]
        mask = confs >= 0.45
        if not np.any(mask):
            return []
        preds, cls_ids, confs = preds[mask], cls_ids[mask], confs[mask]
        cx, cy, bw, bh = preds[:, 0] / self.width, preds[:, 1] / self.height, preds[:, 2] / self.width, preds[:, 3] / self.height
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        keep = _nms(boxes, confs, iou_threshold=0.45, max_keep=6)
        results = []
        for i in keep:
            label = COCO_INTERESTING.get(int(cls_ids[i]))
            if label:
                results.append(_make_detection(label, confs[i], *boxes[i]))
        return results


class HeuristicSaliencyDetector:
    """Zero-model pure-NumPy fallback detector for bright balls, skin clusters, and stationary motion."""

    def __init__(self):
        self._prev_gray = None

    def reset_motion(self):
        self._prev_gray = None

    @staticmethod
    def _mask_bbox(mask, min_area=0.012, max_area=0.48, aspect_range=(0.45, 2.2)):
        h, w = mask.shape
        total = float(h * w)
        count = int(np.count_nonzero(mask))
        frac = count / total
        if not (min_area <= frac <= max_area):
            return None
        ys, xs = np.nonzero(mask)
        # Robust 10th-90th percentile bounds reject scattered single-pixel noise.
        x1, x2 = float(np.percentile(xs, 10)) / w, float(np.percentile(xs, 90)) / w
        y1, y2 = float(np.percentile(ys, 10)) / h, float(np.percentile(ys, 90)) / h
        bw, bh = x2 - x1, y2 - y1
        if bw < 0.06 or bh < 0.06:
            return None
        aspect = bw / max(bh, 1e-6)
        if not (aspect_range[0] <= aspect <= aspect_range[1]):
            return None
        density = frac / max(bw * bh, 1e-6)
        if density < 0.28:
            return None
        score = min(0.88, 0.45 + 0.4 * min(1.0, density))
        return x1, y1, x2, y2, score

    def detect(self, image, *, camera_moving=False):
        small = image.resize((160, 120), Image.BILINEAR)
        rgb = np.asarray(small, dtype=np.float32)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        detections = []

        # 1. Bright high-saturation warm ball/toy target (red/orange/yellow)
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        sat = (cmax - cmin) / (cmax + 1e-5)
        ball_mask = (cmax > 110.0) & (sat > 0.58) & (r > b + 45.0)
        ball = self._mask_bbox(ball_mask, min_area=0.008, max_area=0.35, aspect_range=(0.5, 2.0))
        if ball is not None:
            detections.append(_make_detection('ball_like', ball[4], *ball[:4]))

        # 2. YCbCr skin-tone cluster in upper 80% of frame (face-like fallback)
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
        skin_mask = (y > 65.0) & (cb >= 77.0) & (cb <= 127.0) & (cr >= 133.0) & (cr <= 173.0)
        skin_mask[int(skin_mask.shape[0] * 0.82):, :] = False
        skin = self._mask_bbox(skin_mask, min_area=0.018, max_area=0.40, aspect_range=(0.55, 1.85))
        if skin is not None:
            detections.append(_make_detection('face_like', skin[4], *skin[:4]))

        # 3. Stationary foreground motion blob (disabled while robot head/body is moving)
        gray = y
        if camera_moving or self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
        else:
            diff = np.abs(gray - self._prev_gray) > 22.0
            self._prev_gray = 0.7 * self._prev_gray + 0.3 * gray
            mot = self._mask_bbox(diff, min_area=0.015, max_area=0.45, aspect_range=(0.35, 3.0))
            if mot is not None:
                detections.append(_make_detection('motion', mot[4], *mot[:4]))

        return detections


def parse_vlm_insight(response_text):
    """Extract structured {summary, target, mood} from cloud VLM reply with safe fallback."""
    text = (response_text or '').strip()
    if not text:
        return None
    match = re.search(r'\{[^{}]+\}', text, re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            mood = str(data.get('mood', 'chirp')).strip().lower()
            if mood not in VALID_MOODS:
                mood = 'chirp'
            return dict(
                summary=str(data.get('summary', text))[:80],
                target=str(data.get('target', 'other'))[:24],
                mood=mood,
            )
        except (ValueError, TypeError):
            pass
    low = text.lower()
    mood = 'chirp'
    if any(k in low for k in ('人', '脸', 'person', 'face', '微笑', 'smile', '你好')):
        mood = 'greet'
    elif any(k in low for k in ('球', '玩具', '猫', '狗', 'ball', 'toy', 'cat', 'dog')):
        mood = 'wheee'
    elif any(k in low for k in ('障碍', '墙', '危险', '边', 'obstacle', 'wall', 'edge')):
        mood = 'alarm'
    return dict(summary=text[:80], target='other', mood=mood)


def _discover_vision_models(search_dirs=None):
    dirs = list(search_dirs) if search_dirs is not None else [DATA / 'models/vision', ROOT / 'python/models/vision']
    found = {}
    for directory in dirs:
        path = Path(directory)
        if not path.is_dir():
            continue
        for name, key in (('ultraface_rfb_320.onnx', 'ultraface'),
                          ('yolov8n.onnx', 'yolo'), ('yolo11n.onnx', 'yolo')):
            candidate = path / name
            if key not in found and candidate.is_file():
                found[key] = candidate
    return found


class LocalVisionTracker:
    """Shared-camera 4 Hz local target tracker with optional rate-limited cloud VLM curiosity."""

    def __init__(self, bench=None, *, vision_client_getter=None, on_vlm_insight=None,
                 search_dirs=None, fps=4.0, vlm_cooldown_s=25.0, clock=time.monotonic):
        self.bench = bench
        self.vision_client_getter = vision_client_getter
        self.on_vlm_insight = on_vlm_insight
        self.fps = max(1.0, min(10.0, float(fps)))
        self.vlm_cooldown_s = max(5.0, float(vlm_cooldown_s))
        self.clock = clock

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.active = False
        self.camera_moving = False
        self.chat_idle = True
        self._last_frame_id = -1

        self.detectors = []
        self.backend = 'heuristic_fallback'
        self.fallback = HeuristicSaliencyDetector()
        self.gesture_tracker = GestureTracker(search_dirs=search_dirs, clock=clock)
        self.vision_enabled = True
        self.gesture_enabled = True
        self._load_detectors(search_dirs)
        if self.gesture_tracker.available():
            self.backend += '+' + self.gesture_tracker.backend

        self.detections = []
        self.primary_target = None
        self._target_since = None
        self._target_hits = 0
        self._last_seen_at = float('-inf')
        self.frames_processed = 0
        self.last_error = ''
        self.last_vlm_at = float('-inf')
        self.vlm_busy = False
        self.last_vlm_insight = None

    def _load_detectors(self, search_dirs):
        found = _discover_vision_models(search_dirs)
        names = []
        if 'ultraface' in found:
            try:
                self.detectors.append(UltraFaceDetector(found['ultraface']))
                names.append('onnx_ultraface')
            except Exception as exc:
                self.last_error = f'ultraface load failed: {exc}'
        if 'yolo' in found:
            try:
                self.detectors.append(YoloOnnxDetector(found['yolo']))
                names.append('onnx_yolo')
            except Exception as exc:
                self.last_error = f'yolo load failed: {exc}'
        self.backend = '+'.join(names) if names else 'heuristic_fallback'

    def set_active(self, active, *, camera_moving=None, chat_idle=None,
                   vision_enabled=None, gesture_enabled=None):
        with self.lock:
            self.active = bool(active)
            if camera_moving is not None:
                self.camera_moving = bool(camera_moving)
            if chat_idle is not None:
                self.chat_idle = bool(chat_idle)
            if vision_enabled is not None:
                self.vision_enabled = bool(vision_enabled)
                if not self.vision_enabled:
                    self.primary_target = None
                    self.detections = []
            if gesture_enabled is not None:
                self.gesture_enabled = bool(gesture_enabled)
            if not self.active:
                self.fallback.reset_motion()

    def process_image(self, image, jpeg=None):
        """Run local detection on one PIL RGB image and update tracked primary target."""
        now = self.clock()
        with self.lock:
            moving = self.camera_moving
            vision_on = self.vision_enabled
            gesture_on = self.gesture_enabled
        found = []
        if vision_on:
            for detector in self.detectors:
                try:
                    found.extend(detector.detect(image))
                except Exception as exc:
                    with self.lock:
                        self.last_error = str(exc)[:160]
            if not found:
                found.extend(self.fallback.detect(image, camera_moving=moving))

            found.sort(key=lambda d: (TARGET_PRIORITY.get(d['label'], 10), d['score'], d['area']), reverse=True)
        best = found[0] if found else None
        gesture = self.gesture_tracker.update(image) if (gesture_on and self.gesture_tracker.available()) else None

        trigger_vlm = False
        with self.lock:
            self.frames_processed += 1
            self.detections = found[:6]
            if best is not None:
                if (self.primary_target is not None
                        and self.primary_target['label'] == best['label']
                        and now - self._last_seen_at <= 1.5):
                    # Smooth EMA tracking to prevent head servo jitter.
                    a = 0.45
                    smoothed = dict(best)
                    smoothed['cx'] = round(a * best['cx'] + (1.0 - a) * self.primary_target['cx'], 3)
                    smoothed['cy'] = round(a * best['cy'] + (1.0 - a) * self.primary_target['cy'], 3)
                    smoothed['area'] = round(a * best['area'] + (1.0 - a) * self.primary_target['area'], 4)
                    self.primary_target = smoothed
                    self._target_hits += 1
                else:
                    self.primary_target = dict(best)
                    self._target_since = now
                    self._target_hits = 1
                self._last_seen_at = now
                held_s = now - (self._target_since or now)
                if (jpeg is not None and self.chat_idle and not self.vlm_busy
                        and self._target_hits >= 2 and held_s >= 2.0
                        and now - self.last_vlm_at >= self.vlm_cooldown_s):
                    trigger_vlm = True
            elif self.primary_target is not None and now - self._last_seen_at > 1.5:
                self.primary_target = None
                self._target_since = None
                self._target_hits = 0

        if trigger_vlm:
            self._maybe_trigger_vlm(jpeg)
        return self.status()

    def _maybe_trigger_vlm(self, jpeg):
        getter = self.vision_client_getter
        client = getter() if callable(getter) else None
        if client is None or not getattr(client, 'ready', False):
            return
        with self.lock:
            if self.vlm_busy:
                return
            self.vlm_busy = True
            self.last_vlm_at = self.clock()

        def worker():
            try:
                reply = client.explain(CURIOSITY_PROMPT, jpeg)
                insight = parse_vlm_insight(reply)
                if insight is not None:
                    insight['timestamp'] = self.clock()
                    with self.lock:
                        self.last_vlm_insight = dict(insight)
                    if callable(self.on_vlm_insight):
                        self.on_vlm_insight(dict(insight))
            except Exception as exc:
                with self.lock:
                    self.last_error = f'vlm curiosity: {type(exc).__name__}'
            finally:
                with self.lock:
                    self.vlm_busy = False

        threading.Thread(target=worker, name='vlm-curiosity', daemon=True).start()

    def start(self):
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, name='local-vision', daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _run(self):
        period = 1.0 / self.fps
        while not self.stop_event.is_set():
            started = self.clock()
            with self.lock:
                active = self.active
            if not active or self.bench is None:
                self.stop_event.wait(0.2)
                continue
            try:
                if not self.bench.camera_path():
                    self.stop_event.wait(0.5)
                    continue
                self.bench.camera_start()
                with self.bench.lock:
                    jpeg = self.bench.jpeg
                    frame_id = self.bench.frames
                if jpeg and frame_id != self._last_frame_id:
                    self._last_frame_id = frame_id
                    img = Image.open(io.BytesIO(jpeg)).convert('RGB')
                    self.process_image(img, jpeg=jpeg)
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)[:160]
            elapsed = self.clock() - started
            self.stop_event.wait(max(0.02, period - elapsed))

    def status(self):
        now = self.clock()
        with self.lock:
            target = dict(self.primary_target) if self.primary_target else None
            if target is not None:
                target['age_s'] = round(max(0.0, now - self._last_seen_at), 2)
                target['confirmed'] = self._target_hits >= 2
            insight = dict(self.last_vlm_insight) if self.last_vlm_insight else None
            return dict(
                active=self.active,
                backend=self.backend,
                frames_processed=self.frames_processed,
                target=target,
                gesture=self.gesture_tracker.status() if (self.gesture_enabled and self.gesture_tracker.available()) else None,
                detections=list(self.detections),
                vlm_busy=self.vlm_busy,
                last_vlm_insight=insight,
                last_error=self.last_error,
            )
