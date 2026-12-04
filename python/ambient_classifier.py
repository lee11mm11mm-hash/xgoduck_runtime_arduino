"""On-device YAMNet ambient sound event classifier via onnxruntime (online + offline).

Reuses the existing 521-class sound_labels.csv catalog from vendor/luwu_os and
shares the active microphone worker stream without opening a second audio device.
"""
from collections import deque
import csv
from pathlib import Path
import threading
import time
import numpy as np

from app_paths import DATA, ROOT, VENDOR

SAMPLE_RATE = 16000
YAMNET_SAMPLES = 15600  # 0.975 s at 16 kHz
HOP_SAMPLES = 8000      # 0.50 s hop
DEFAULT_LABELS_PATH = VENDOR / 'apps/voice_chat/sound_labels.csv'

# Map high-level acoustic events to expressive duck-speech moods.
# Ordinary Speech/Conversation stays None so it won't spam duck calls during chat.
_LABEL_MOOD_OVERRIDES = {
    'clapping': 'wheee',
    'applause': 'wheee',
    'cheering': 'giggle',
    'laughter': 'giggle',
    'giggle': 'giggle',
    'belly laugh': 'giggle',
    'baby laughter': 'giggle',
    'music': 'chirp',
    'singing': 'chirp',
    'whistling': 'chirp',
    'knock': 'alarm',
    'doorbell': 'alarm',
    'ding-dong': 'alarm',
    'alarm': 'alarm',
    'siren': 'alarm',
    'smoke detector, smoke alarm': 'alarm',
    'glass': 'alarm',
    'shatter': 'alarm',
    'screaming': 'alarm',
    'cat': 'inquire',
    'meow': 'inquire',
    'purr': 'trill',
    'dog': 'inquire',
    'bark': 'inquire',
    'bow-wow': 'inquire',
    'bird': 'chirp',
    'crying, sobbing': 'whimper',
    'baby cry, infant cry': 'whimper',
    'sigh': 'sleepy',
}

_EMOTION_TO_MOOD = {
    'happy': 'chirp',
    'guffaw': 'giggle',
    'cute': 'trill',
    'surprise': 'inquire',
    'sad': 'whimper',
    'scared': 'alarm',
    'angry': 'alarm',
}


def load_sound_catalog(path=DEFAULT_LABELS_PATH):
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 521:
        raise ValueError('YAMNet catalog must contain 521 classes')
    catalog = []
    for row in rows:
        catalog.append(dict(
            index=int(row['index']),
            label_en=row['label_en'].strip(),
            label_cn=row['label_cn'].strip(),
            emotion=row['emotion'].strip(),
            threshold=float(row['threshold']) if row.get('threshold') else None,
            confirmations=int(row['confirmations']) if row.get('confirmations') else None,
            enabled=row.get('enabled', 'true').strip().lower() not in ('0', 'false', 'no'),
        ))
    return catalog


def mood_for_sound(label_en, emotion):
    low = (label_en or '').strip().lower()
    if low in _LABEL_MOOD_OVERRIDES:
        return _LABEL_MOOD_OVERRIDES[low]
    if low in ('speech', 'child speech, kid speaking', 'conversation',
               'narration, monologue', 'silence', 'white noise'):
        return None
    return _EMOTION_TO_MOOD.get((emotion or '').strip().lower())


_MUSICAL_KEYWORDS = (
    'music', 'singing', 'song', 'choir', 'chant', 'humming', 'whistling', 'vocal'
)


def is_musical_sound(label_en):
    low = (label_en or '').strip().lower()
    if not low or 'bird' in low or 'whale' in low:
        return False
    return any(kw in low for kw in _MUSICAL_KEYWORDS)


def estimate_tempo_hz(audio_16k, *, sample_rate=SAMPLE_RATE, default_hz=1.8, min_hz=1.2, max_hz=2.6):
    """Lightweight pure-NumPy onset-envelope autocorrelation tempo estimator (Hz)."""
    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    hop = max(1, int(sample_rate * 0.02))  # 50 Hz envelope
    n_frames = arr.size // hop
    if n_frames < 24:
        return float(default_hz)
    frames = arr[:n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-10)
    onset = np.maximum(0.0, np.diff(rms))
    if onset.size < 16 or float(np.max(onset)) < 1e-4:
        return float(default_hz)
    onset = onset - float(np.mean(onset))
    denom = float(np.dot(onset, onset))
    if denom <= 1e-12:
        return float(default_hz)

    env_rate = sample_rate / float(hop)
    min_lag = max(2, int(round(env_rate / max_hz)))
    max_lag = min(onset.size - 2, int(round(env_rate / min_hz)))
    if max_lag < min_lag:
        return float(default_hz)

    best_corr = 0.0
    best_lag = 0
    for lag in range(min_lag, max_lag + 1):
        corr = float(np.dot(onset[:-lag], onset[lag:])) / denom
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    if best_lag <= 0 or best_corr < 0.22:
        return float(default_hz)
    return round(max(min_hz, min(max_hz, env_rate / float(best_lag))), 2)


class YamnetOnnxModel:
    """Runs yamnet.onnx via onnxruntime (single thread, CPU)."""

    def __init__(self, model_path, session_factory=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = (session_factory(str(model_path)) if session_factory
                        else ort.InferenceSession(str(model_path), opts, providers=['CPUExecutionProvider']))
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_rank = len(inp.shape)

    def predict(self, pcm_15600):
        arr = np.asarray(pcm_15600, dtype=np.float32).reshape(-1)
        if arr.size < YAMNET_SAMPLES:
            pad = np.zeros(YAMNET_SAMPLES - arr.size, dtype=np.float32)
            arr = np.concatenate((arr, pad))
        elif arr.size > YAMNET_SAMPLES:
            arr = arr[-YAMNET_SAMPLES:]
        blob = arr[None, :] if self.input_rank == 2 else arr
        out = np.asarray(self.session.run(None, {self.input_name: blob})[0], dtype=np.float32)
        if out.ndim == 2:
            scores = out.mean(axis=0) if out.shape[0] > 1 else out[0]
        else:
            scores = out.reshape(-1)
        return scores


def discover_yamnet_model(search_dirs=None):
    dirs = list(search_dirs) if search_dirs is not None else [DATA / 'models/audio', ROOT / 'python/models/audio']
    for directory in dirs:
        candidate = Path(directory) / 'yamnet.onnx'
        if candidate.is_file():
            return candidate
    return None


class AmbientSoundClassifier:
    """Thread-safe sliding-window YAMNet classifier sharing the mic capture stream."""

    def __init__(self, *, model=None, search_dirs=None, labels_path=DEFAULT_LABELS_PATH,
                 score_threshold=0.38, confirmations=2, hold_s=3.0,
                 is_suppressed=None, on_event=None, clock=time.monotonic):
        self.clock = clock
        self.score_threshold = float(score_threshold)
        self.confirmations = max(1, int(confirmations))
        self.hold_s = float(hold_s)
        self.is_suppressed = is_suppressed
        self.on_event = on_event

        self.catalog = load_sound_catalog(labels_path)
        self.last_error = ''
        if model is not None:
            self.model = model
            self.backend = 'custom'
        else:
            path = discover_yamnet_model(search_dirs)
            if path is not None:
                try:
                    self.model = YamnetOnnxModel(path)
                    self.backend = 'onnx_yamnet'
                except Exception as exc:
                    self.model = None
                    self.backend = 'none'
                    self.last_error = str(exc)[:140]
            else:
                self.model = None
                self.backend = 'none'

        self.enabled = True
        self.lock = threading.Lock()
        self._queue = deque(maxlen=16)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None

        self._ring = np.empty(0, dtype=np.float32)
        self._pending = 0
        self._candidate = None
        self._hits = 0
        self._last_changed_at = float('-inf')
        self.seq = 0
        self.frames_inferred = 0
        self.last_event = None

    def available(self):
        return self.model is not None

    def start(self):
        if self.model is None:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='ambient-onnx', daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)

    def observe_mono(self, samples):
        """Non-blocking ingest from capture worker."""
        if not self.enabled or self.model is None:
            return
        if self.is_suppressed and self.is_suppressed():
            with self.lock:
                self._queue.clear()
                self._ring = np.empty(0, dtype=np.float32)
                self._pending = 0
                self._candidate = None
                self._hits = 0
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        with self.lock:
            self._queue.append(arr.copy())
        self._wake.set()

    def process_scores(self, scores, tempo_hz=1.8):
        """Evaluate one 521-class score vector and return event if confirmed."""
        now = self.clock()
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if scores.size != len(self.catalog) or not np.isfinite(scores).all():
            return None
        idx = int(np.argmax(scores))
        row = self.catalog[idx]
        thresh = self.score_threshold if row['threshold'] is None else row['threshold']
        score = float(scores[idx])
        with self.lock:
            self.frames_inferred += 1
            if not row['enabled'] or score < thresh:
                self._candidate = None
                self._hits = 0
                return None
            if self._candidate == idx:
                self._hits += 1
            else:
                self._candidate = idx
                self._hits = 1
            req = row['confirmations'] or self.confirmations
            if self._hits < req:
                return None
            if (self.last_event is not None
                    and self.last_event['index'] == idx
                    and now - self._last_changed_at < self.hold_s):
                return None
            self._last_changed_at = now
            self.seq += 1
            musical = is_musical_sound(row['label_en'])
            event = dict(
                seq=self.seq,
                index=idx,
                label_en=row['label_en'],
                label_cn=row['label_cn'],
                emotion=row['emotion'],
                react_mood=mood_for_sound(row['label_en'], row['emotion']),
                musical=musical,
                tempo_hz=round(float(tempo_hz), 2) if musical else None,
                score=round(score, 3),
                timestamp=now,
            )
            self.last_event = event
        if callable(self.on_event):
            try:
                self.on_event(dict(event))
            except Exception:
                pass
        return event

    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(0.25)
            self._wake.clear()
            while not self._stop.is_set():
                with self.lock:
                    chunk = self._queue.popleft() if self._queue else None
                if chunk is None:
                    break
                if self.is_suppressed and self.is_suppressed():
                    self._ring = np.empty(0, dtype=np.float32)
                    self._pending = 0
                    continue
                self._ring = np.concatenate((self._ring, chunk))[-YAMNET_SAMPLES:]
                self._pending += len(chunk)
                if len(self._ring) < YAMNET_SAMPLES or self._pending < HOP_SAMPLES:
                    continue
                self._pending = 0
                try:
                    scores = self.model.predict(self._ring)
                    if self.is_suppressed and self.is_suppressed():
                        continue
                    self.process_scores(scores, tempo_hz=estimate_tempo_hz(self._ring))
                except Exception as exc:
                    with self.lock:
                        self.last_error = str(exc)[:140]

    def status(self):
        now = self.clock()
        with self.lock:
            ev = dict(self.last_event) if self.last_event else None
            if ev is not None:
                ev['age_s'] = round(max(0.0, now - ev['timestamp']), 2)
            return dict(
                available=self.available(),
                enabled=self.enabled,
                backend=self.backend,
                frames_inferred=self.frames_inferred,
                last_event=ev,
                last_error=self.last_error,
            )
