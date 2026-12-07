"""Offline voice command recognition & intent router (no cloud required).

Uses optional sherpa-onnx (3.3 MB Chinese KWS or streaming/offline Zipformer ASR)
stored under data/models/asr/ or python/models/asr/.
When cloud chat is offline/unbound, captures short utterances on the shared
OfflineDoaCapture microphone stream and executes bounded robot actions.
"""
from collections import deque
import math
from pathlib import Path
import re
import threading
import time
import numpy as np

from app_paths import DATA, ROOT

SAMPLE_RATE = 16000
MAX_UTTERANCE_S = 2.8
MIN_UTTERANCE_S = 0.32

# Ordered from highest safety priority to general motion/autonomy commands.
# Includes common Chinese ASR homophones for 14M streaming models.
OFFLINE_COMMAND_RULES = (
    ('stop', re.compile(r'(?:停下|停止|别动|站住|停下来|听下|廷下|stop|halt)', re.I), {}),
    ('sit', re.compile(r'(?:坐下|蹲下|趴下|做下|座下|作下|sit\s*down|sit)', re.I), {}),
    ('stand', re.compile(r'(?:站起来|起立|站好|站稳|战起来|占起来|stand\s*up|stand)', re.I), {}),
    ('autonomy_roam', re.compile(r'(?:自己逛逛|自主漫游|自由活动|去巡逻|开始漫游|roam|wander)', re.I), {'mode': 'roam'}),
    ('autonomy_companion', re.compile(r'(?:原地陪我|陪着我|看着我|伴随模式|companion)', re.I), {'mode': 'companion'}),
    ('autonomy_off', re.compile(r'(?:关闭自主|别逛了|退出自主|autonomy\s*off)', re.I), {'mode': 'off'}),
    ('voice_robotese', re.compile(r'(?:说鸭语|机器人语|别说人话|duck\s*speak|robotese)', re.I), {'mode': 'robotese'}),
    ('voice_human', re.compile(r'(?:说人话|恢复人声|普通说话|human\s*voice)', re.I), {'mode': 'human'}),
    ('move_forward', re.compile(r'(?:往前走|向前走|前进|过来|过来点|往钱走|望前走|forward|come\s*here)', re.I), {'direction': 'forward', 'seconds': 2.5}),
    ('move_backward', re.compile(r'(?:往后退|后退|退后|往后推|backward|back\s*up)', re.I), {'direction': 'backward', 'seconds': 2.0}),
    ('turn_left', re.compile(r'(?:向左转|左转|做转|佐转|turn\s*left)', re.I), {'yaw_rate': 1.0, 'seconds': 2.0}),
    ('turn_right', re.compile(r'(?:向右转|右转|又转|幼转|turn\s*right)', re.I), {'yaw_rate': -1.0, 'seconds': 2.0}),
    ('left_kick', re.compile(r'(?:左脚踢球|左踢|left\s*kick)', re.I), {}),
    ('right_kick', re.compile(r'(?:右脚踢球|右踢|right\s*kick)', re.I), {}),
    ('pick', re.compile(r'(?:叼东西|捡东西|抓取|pick)', re.I), {}),
    ('roulade', re.compile(r'(?:翻滚|打滚|反滚|番滚|roulade|roll\s*over)', re.I), {}),
    ('bainian', re.compile(r'(?:拜年|作揖|鞠躬|拱手|bainian|bow)', re.I), {}),
    ('head_flick', re.compile(r'(?:前拱|上挑|顶球|挑球|甩头顶球|head\s*flick)', re.I), {}),
    ('handstand', re.compile(r'(?:倒立|拿大顶|头顶倒立|handstand)', re.I), {}),
    ('quack', re.compile(r'(?:叫一声|打招呼|quack|greet)', re.I), {'emotion': 'greet'}),
)


def match_offline_command(text):
    """Parse recognized text into a deterministic offline command dict, or None."""
    cleaned = re.sub(r'\s+', ' ', (text or '')).strip()
    if not cleaned:
        return None
    # BPE/transducer models may emit spaces between CJK characters.
    cleaned = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', cleaned)
    for name, pattern, params in OFFLINE_COMMAND_RULES:
        if pattern.search(cleaned):
            return dict(command=name, text=cleaned, params=dict(params))
    return None


class SherpaOfflineBackend:
    """Optional sherpa-onnx KWS or OfflineRecognizer backend."""

    def __init__(self, model_dir):
        import sherpa_onnx
        self.model_dir = Path(model_dir)
        self.mode = None
        self.kws = None
        self.recognizer = None
        self.online_recognizer = None

        tokens = self.model_dir / 'tokens.txt'
        keywords = self.model_dir / 'keywords.txt'
        encoder = (next(self.model_dir.glob('*encoder*int8*.onnx'), None)
                   or next(self.model_dir.glob('*encoder*.onnx'), None))
        decoder = (next(self.model_dir.glob('*decoder*int8*.onnx'), None)
                   or next(self.model_dir.glob('*decoder*.onnx'), None))
        joiner = (next(self.model_dir.glob('*joiner*int8*.onnx'), None)
                  or next(self.model_dir.glob('*joiner*.onnx'), None))
        if not (tokens.is_file() and encoder and decoder and joiner):
            raise ValueError(f'Incomplete sherpa-onnx model files in {self.model_dir}')

        if keywords.is_file() and hasattr(sherpa_onnx, 'KeywordSpotter'):
            self.kws = sherpa_onnx.KeywordSpotter(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                keywords_file=str(keywords),
                num_threads=1,
            )
            self.mode = 'sherpa_kws'
        elif 'streaming' in self.model_dir.name.lower() and hasattr(sherpa_onnx, 'OnlineRecognizer'):
            self.online_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=1,
                sample_rate=SAMPLE_RATE,
            )
            self.mode = 'sherpa_streaming_asr'
        elif hasattr(sherpa_onnx, 'OfflineRecognizer'):
            try:
                self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
                    tokens=str(tokens),
                    encoder=str(encoder),
                    decoder=str(decoder),
                    joiner=str(joiner),
                    num_threads=1,
                    sample_rate=SAMPLE_RATE,
                )
                self.mode = 'sherpa_asr'
            except Exception:
                if not hasattr(sherpa_onnx, 'OnlineRecognizer'):
                    raise
                self.online_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(tokens),
                    encoder=str(encoder),
                    decoder=str(decoder),
                    joiner=str(joiner),
                    num_threads=1,
                    sample_rate=SAMPLE_RATE,
                )
                self.mode = 'sherpa_streaming_asr'
        elif hasattr(sherpa_onnx, 'OnlineRecognizer'):
            self.online_recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tokens),
                encoder=str(encoder),
                decoder=str(decoder),
                joiner=str(joiner),
                num_threads=1,
                sample_rate=SAMPLE_RATE,
            )
            self.mode = 'sherpa_streaming_asr'
        else:
            raise ValueError('sherpa_onnx lacks KeywordSpotter, OfflineRecognizer, and OnlineRecognizer')

    def recognize(self, samples):
        pcm = np.asarray(samples, dtype=np.float32).reshape(-1)
        if self.kws is not None:
            stream = self.kws.create_stream()
            stream.accept_waveform(SAMPLE_RATE, pcm)
            tail = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
            stream.accept_waveform(SAMPLE_RATE, tail)
            stream.input_finished()
            while self.kws.is_ready(stream):
                self.kws.decode_stream(stream)
            return str(self.kws.get_result(stream) or '').strip()
        if self.online_recognizer is not None:
            stream = self.online_recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, pcm)
            tail = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
            stream.accept_waveform(SAMPLE_RATE, tail)
            stream.input_finished()
            while self.online_recognizer.is_ready(stream):
                self.online_recognizer.decode_stream(stream)
            return str(self.online_recognizer.get_result(stream) or '').strip()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, pcm)
        self.recognizer.decode_stream(stream)
        return str(stream.result.text or '').strip()


def discover_asr_backend(search_dirs=None, errors=None):
    dirs = list(search_dirs) if search_dirs is not None else [DATA / 'models/asr', ROOT / 'python/models/asr']
    for directory in dirs:
        base = Path(directory)
        if not base.is_dir():
            continue
        candidates = [base] + [p for p in sorted(base.iterdir()) if p.is_dir()]
        for cand in candidates:
            if (cand / 'tokens.txt').is_file():
                try:
                    backend = SherpaOfflineBackend(cand)
                    return backend, backend.mode
                except Exception as exc:
                    if errors is not None:
                        errors.append(f'{cand.name}: {exc}')
                    continue
    return None, 'none'


class OfflineVoiceCommandEngine:
    """Energy-gated utterance buffer + local ASR/KWS command dispatcher."""

    def __init__(self, *, backend=None, backend_name=None, search_dirs=None,
                 on_command=None, is_suppressed=None, speech_rms=0.014,
                 silence_hang_s=0.45, cooldown_s=1.2, clock=time.monotonic):
        self.clock = clock
        self.on_command = on_command
        self.is_suppressed = is_suppressed
        self.speech_rms = float(speech_rms)
        self.silence_hang_s = float(silence_hang_s)
        self.cooldown_s = float(cooldown_s)

        init_errors = []
        if backend is not None:
            self.backend = backend
            self.backend_name = backend_name or 'custom'
        else:
            self.backend, self.backend_name = discover_asr_backend(search_dirs, errors=init_errors)

        self.enabled = True
        self.lock = threading.Lock()
        self._preroll = deque(maxlen=4)
        self._active = []
        self._recording = False
        self._voiced_blocks = 0
        self._speech_started = 0.0
        self._last_voice_at = 0.0
        self._last_cmd_at = float('-inf')
        self._noise_floor = self.speech_rms * 0.45
        self.utterances = 0
        self.last_text = ''
        self.last_command = None
        self.last_error = '; '.join(init_errors)[:160] if (self.backend is None and init_errors) else ''

    def available(self):
        return self.backend is not None

    def observe_mono(self, samples):
        """Consume 16 kHz mono float32 block from capture worker."""
        if not self.enabled or self.backend is None:
            return None
        if self.is_suppressed and self.is_suppressed():
            with self.lock:
                self._recording = False
                self._active.clear()
                self._preroll.clear()
            return None

        x = np.asarray(samples, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return None
        x = x - float(np.mean(x))
        rms = float(math.sqrt(float(np.mean(x * x))))
        now = self.clock()

        utterance = None
        with self.lock:
            if not self._recording:
                if rms < self._noise_floor:
                    self._noise_floor = 0.75 * self._noise_floor + 0.25 * rms
                else:
                    self._noise_floor = 0.96 * self._noise_floor + 0.04 * rms
                self._preroll.append(x.copy())
                thresh = max(self.speech_rms, self._noise_floor * 2.4)
                if rms >= thresh and now - self._last_cmd_at >= self.cooldown_s:
                    self._recording = True
                    self._voiced_blocks = 1
                    self._speech_started = now
                    self._last_voice_at = now
                    self._active = list(self._preroll)
            else:
                self._active.append(x.copy())
                if rms >= max(self.speech_rms * 0.75, self._noise_floor * 1.7):
                    self._last_voice_at = now
                    self._voiced_blocks += 1
                dur = sum(len(c) for c in self._active) / SAMPLE_RATE
                ended = (now - self._last_voice_at >= self.silence_hang_s) or (dur >= MAX_UTTERANCE_S)
                if ended:
                    self._recording = False
                    if dur >= MIN_UTTERANCE_S and self._voiced_blocks >= 2:
                        utterance = np.concatenate(self._active)
                    self._voiced_blocks = 0
                    self._active.clear()
                    self._preroll.clear()

        if utterance is None:
            return None

        # Normalize quiet room-distance speech before ASR without clipping loud speech.
        utterance = utterance - float(np.mean(utterance))
        peak = float(np.max(np.abs(utterance))) if utterance.size else 0.0
        if 1e-4 < peak < 0.35:
            utterance = utterance * min(8.0, 0.35 / peak)

        try:
            text = self.backend.recognize(utterance)
            with self.lock:
                self.utterances += 1
                if text:
                    self.last_text = text
            cmd = match_offline_command(text)
            if cmd is not None:
                with self.lock:
                    self._last_cmd_at = self.clock()
                    self.last_command = dict(cmd, timestamp=self._last_cmd_at)
                if callable(self.on_command):
                    self.on_command(cmd)
                return cmd
        except Exception as exc:
            with self.lock:
                self.last_error = str(exc)[:140]
        return None

    def status(self):
        with self.lock:
            return dict(
                available=self.available(),
                enabled=self.enabled,
                backend=self.backend_name,
                utterances=self.utterances,
                last_text=self.last_text,
                last_command=dict(self.last_command) if self.last_command else None,
                last_error=self.last_error,
            )
