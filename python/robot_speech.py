"""Expressive multi-syllable bionic duck speech ('robotese') with 50 Hz mouth sync.

Translates semantic emotion and sentence prosody (length, punctuation, intent)
into natural multi-syllable MicroDuck vocalizations so the robot understands
human speech via cloud ASR/LLM/MCP while never speaking human words.
"""
import asyncio
from collections import deque
import concurrent.futures
import json
import math
import os
import re
import threading
import time
import numpy as np

from duck_sound import KINDS, amplify_sound
from vendor.microduck_voice import SR, TAGS as VOICE_TAGS, VARIANTS, pcm16, render, seed_from_id

VOICE_MODES = ('robotese', 'human')
MAX_PHRASE_SECONDS = 3.2
MAX_PHRASES_PER_TURN = 2
SELF_SOUND_TAIL_S = 0.35

_QUESTION_RE = re.compile(r'[?？]|(?:吗|呢|什么|怎么|哪儿?|谁|几|多少|是不是|好不好|对不对|\b(?:what|why|how|where|who|when|which)\b)', re.I)
_EXCLAIM_RE = re.compile(r'[!！]|(?:太好了|真棒|哇|耶|哈哈|小心|注意|\b(?:wow|yay|great|awesome)\b)', re.I)
_GREET_RE = re.compile(r'^(?:你好|您好|嗨|哈喽|早上好|下午好|晚上好|很高兴|\b(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))\b)', re.I)

_EMOTION_RECIPES = {
    'happy': ('chirp', 'giggle', 'chirp'),
    'laughing': ('giggle', 'wheee', 'greet'),
    'excited': ('giggle', 'wheee', 'chirp'),
    'loving': ('trill', 'coo', 'greet'),
    'funny': ('snicker', 'peck', 'giggle'),
    'mischievous': ('snicker', 'mumble', 'chirp'),
    'wheee': ('wheee', 'giggle', 'chirp'),
    'surprised': ('chirp', 'inquire', 'wheee'),
    'curious': ('chirp', 'inquire', 'mumble'),
    'confused': ('inquire', 'whimper', 'inquire'),
    'thinking': ('mumble', 'inquire'),
    'inquire': ('inquire', 'mumble', 'chirp'),
    'sad': ('whimper', 'coo'),
    'crying': ('whimper', 'whimper', 'coo'),
    'sleepy': ('yawn', 'coo'),
    'relaxed': ('mumble', 'trill', 'coo'),
    'coo': ('coo', 'trill', 'mumble'),
    'angry': ('alarm', 'peck', 'alarm'),
    'shocked': ('alarm', 'inquire'),
    'scared': ('alarm', 'whimper'),
    'warning': ('alarm', 'peck'),
    'alarm': ('alarm', 'peck'),
    'peck': ('peck', 'chirp'),
    'greet': ('greet', 'trill', 'chirp'),
    'chirp': ('chirp', 'giggle', 'trill'),
    'trill': ('trill', 'coo'),
    'yawn': ('yawn',),
    'whimper': ('whimper', 'coo'),
    'giggle': ('giggle', 'chirp'),
    'mumble': ('mumble', 'chirp'),
    'snicker': ('snicker', 'mumble'),
    'tada': ('tada',),
    'proud': ('tada', 'trill'),
    'gag': ('gag',),
    'disgust': ('gag', 'whimper'),
    'disgusted': ('gag', 'whimper'),
    'hate': ('gag', 'alarm'),
    'neutral': ('greet', 'chirp', 'coo'),
}


def _fade_edges(samples, ms=6.0):
    n = min(int(SR * ms / 1000.0), len(samples) // 2)
    if n <= 0:
        return samples
    out = samples.copy()
    out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    return out


def _pitch_stretch(samples, ratio=1.0):
    if not math.isfinite(ratio) or abs(ratio - 1.0) < 0.015 or len(samples) < 16:
        return samples
    ratio = max(0.82, min(1.25, float(ratio)))
    n_out = max(8, int(round(len(samples) / ratio)))
    grid = np.linspace(0.0, len(samples) - 1, n_out, dtype=np.float64)
    return np.interp(grid, np.arange(len(samples), dtype=np.float64), samples).astype(np.float32)


def _clean_text(text):
    if not isinstance(text, str):
        return ''
    return re.sub(r'\s+', ' ', text).strip()


def plan_syllables(emotion='', text='', phrase_index=0):
    """Map semantic emotion and sentence prosody into a sequence of (tag, pitch_ratio, gap_s)."""
    emo = (emotion or '').strip().lower()
    cleaned = _clean_text(text)
    is_question = bool(_QUESTION_RE.search(cleaned)) or emo in ('inquire', 'curious', 'confused')
    is_exclaim = bool(_EXCLAIM_RE.search(cleaned)) or emo in ('excited', 'happy', 'laughing', 'surprised', 'wheee')
    is_greet = bool(_GREET_RE.search(cleaned)) or emo == 'greet'
    is_alert = emo in ('angry', 'shocked', 'scared', 'warning', 'alarm')

    # Determine syllable count from text length or fallback to emotion recipe.
    char_count = len(re.sub(r'[^\w\u4e00-\u9fff]', '', cleaned))
    if char_count == 0:
        if emo in ('peck', 'alarm', 'yawn', 'whimper', 'tada', 'gag'):
            n_syllables = 1
        elif emo in ('curious', 'excited', 'happy', 'loving', 'confused', 'surprised', 'laughing', 'relaxed'):
            n_syllables = 2 + (phrase_index % 2)
        elif emo in ('chirp', 'coo', 'greet', 'inquire', 'wheee'):
            n_syllables = 1 + (phrase_index % 2)
        else:
            n_syllables = 2
    elif char_count <= 5:
        n_syllables = 1
    elif char_count <= 16:
        n_syllables = 2
    elif char_count <= 38:
        n_syllables = 3
    else:
        n_syllables = 4

    base_recipe = list(_EMOTION_RECIPES.get(emo, _EMOTION_RECIPES['neutral']))
    tags = []
    for i in range(n_syllables):
        tags.append(base_recipe[(i + phrase_index) % len(base_recipe)])

    if is_greet and tags:
        tags[0] = 'greet'
    if is_alert and tags:
        tags[0] = 'alarm'
        if len(tags) > 1:
            tags[-1] = 'peck'
    elif is_question and tags:
        tags[-1] = 'inquire'
        if len(tags) >= 2 and tags[0] == 'inquire':
            tags[0] = 'chirp'
    elif is_exclaim and tags:
        tags[-1] = 'wheee' if len(tags) <= 2 else 'chirp'
        if len(tags) >= 2 and 'wheee' not in tags:
            tags[-1] = 'wheee'

    plan = []
    for i, tag in enumerate(tags):
        # Subtle prosody contour across the phrase: rising on questions, lively on exclamations.
        if is_question and i == len(tags) - 1:
            pitch = 1.10
        elif is_exclaim:
            pitch = 1.04 + 0.05 * ((i + phrase_index) % 2)
        elif emo in ('sad', 'sleepy', 'coo'):
            pitch = 0.93 + 0.03 * (i % 2)
        else:
            pitch = (0.97, 1.05, 1.01, 1.08)[(i + phrase_index) % 4]
        gap = 0.0 if i == len(tags) - 1 else (0.065 if is_alert or is_exclaim else 0.105)
        plan.append((tag, round(pitch, 3), gap))
    return plan


def compose_robot_phrase(emotion='', text='', identity='XGO-Duck', phrase_index=0, rate=16000, gain_db=0):
    """Synthesize a bounded multi-syllable bionic duck phrase in mono 16-bit PCM."""
    if rate not in (8000, 16000, 24000, 48000):
        raise ValueError('unsupported sound output rate')
    seed = seed_from_id(identity or 'XGO-Duck')
    plan = plan_syllables(emotion=emotion, text=text, phrase_index=phrase_index)
    pieces = []
    total_samples = 0
    max_samples = int(MAX_PHRASE_SECONDS * SR)

    for idx, (tag, pitch_ratio, gap_s) in enumerate(plan):
        if tag not in VOICE_TAGS:
            tag = 'chirp'
        variant = (phrase_index * 3 + idx * 5 + len(text or '')) % VARIANTS[tag]
        raw = render(tag, seed, variant)
        if tag == 'wheee' and len(plan) > 1:
            # Trim long joy call slightly when part of a multi-syllable sentence.
            raw = raw[:min(len(raw), int(0.85 * SR))]
        shaped = _fade_edges(_pitch_stretch(raw, pitch_ratio), ms=6.0)
        if total_samples + len(shaped) > max_samples:
            remaining = max_samples - total_samples
            if remaining < int(0.18 * SR):
                break
            shaped = _fade_edges(shaped[:remaining], ms=8.0)
        pieces.append(shaped)
        total_samples += len(shaped)
        if gap_s > 0:
            gap_n = min(int(gap_s * SR), max(0, max_samples - total_samples))
            if gap_n > 0:
                pieces.append(np.zeros(gap_n, dtype=np.float32))
                total_samples += gap_n

    if not pieces:
        pieces.append(_fade_edges(render('chirp', seed, 0), ms=6.0))
    combined = np.concatenate(pieces).astype(np.float32)
    peak = float(np.max(np.abs(combined))) + 1e-9
    combined = (combined / peak * 0.68).astype(np.float32)
    pcm = pcm16(combined, rate, max(0, min(18, gain_db)))
    return dict(
        pcm=pcm,
        duration_s=round(len(pcm) / (2 * rate), 3),
        emotion=emotion or 'neutral',
        syllables=[tag for tag, _, _ in plan],
        text_preview=_clean_text(text)[:60],
    )


class RobotSpeechPlayer:
    """Plays local bionic duck phrases instead of human TTS and drives 50 Hz mouth sync."""

    def __init__(self, app, settings=None, composer=compose_robot_phrase, mouth=None):
        self.app = app
        self.settings = settings
        self.composer = composer
        self.mouth = mouth
        self.phrase_counter = 0
        self.turn_phrases = 0
        self.turn_emotion = 'neutral'
        self.turn_active = False
        self.playing = False
        self.last_ended_at = float('-inf')
        self.task = None
        self.queue = deque(maxlen=4)
        self.last = dict(state='idle', mode='robotese', syllables=[], emotion='neutral', duration_s=0.0)
        self._lock = threading.Lock()

    def is_robotese_enabled(self):
        if self.settings is not None:
            try:
                cfg = self.settings.get()
                if isinstance(cfg, dict) and 'voice_reply_mode' in cfg:
                    return cfg['voice_reply_mode'] == 'robotese'
            except Exception:
                pass
        return self.app.config.get('voice_reply_mode') == 'robotese'

    def self_speaking_active(self, tail_s=SELF_SOUND_TAIL_S):
        """True while robotese or audio output is active or within the acoustic echo tail."""
        now = time.monotonic()
        audio = getattr(self.app, 'audio', None)
        audio_busy = bool(audio and hasattr(audio, 'is_playback_idle') and not audio.is_playback_idle())
        duck_busy = bool(getattr(getattr(self.app, 'duck_sounds', None), 'playing', False))
        return self.playing or audio_busy or duck_busy or (now - self.last_ended_at) < tail_s

    def begin_turn(self, emotion=None):
        self.turn_active = True
        self.turn_phrases = 0
        if isinstance(emotion, str) and emotion.strip():
            self.turn_emotion = emotion.strip().lower()
        else:
            self.turn_emotion = 'neutral'
        self.queue.clear()

    def set_emotion(self, emotion):
        if isinstance(emotion, str) and emotion.strip():
            self.turn_emotion = emotion.strip().lower()

    def enqueue_sentence(self, text, emotion=None):
        if not self.turn_active or self.turn_phrases >= MAX_PHRASES_PER_TURN:
            return False
        emo = (emotion or self.turn_emotion or 'neutral').strip().lower()
        self.turn_phrases += 1
        self.phrase_counter += 1
        self.queue.append((emo, _clean_text(text), self.phrase_counter))
        self._ensure_worker()
        return True

    def ensure_turn_voiced(self):
        """If tts:stop arrived without sentence_start, emit one short phrase for the turn."""
        if self.turn_active and self.turn_phrases == 0:
            self.enqueue_sentence('', emotion=self.turn_emotion)
        self.turn_active = False

    def _ensure_worker(self):
        loop = getattr(self.app, 'loop', None)
        if loop is None or getattr(self.app, '_closing', False):
            return
        if self.task is None or self.task.done():
            self.task = loop.create_task(self._drain_queue())

    def _queue_voiced_pcm(self, audio, pcm):
        """Feed PCM to AudioCodec so DAC timing and SpeechMouthPublisher lip-sync run."""
        if hasattr(audio, '_play_pcm_lock') and hasattr(audio, '_play_state_lock') and hasattr(audio, '_play_pcm_buf'):
            with audio._play_state_lock:
                stream = getattr(audio, 'output_stream', None)
                if not getattr(audio, '_running', False) or not stream or not getattr(stream, 'active', True):
                    raise ValueError('USB speaker output stream unavailable')
                with audio._play_pcm_lock:
                    audio._play_pcm_buf += pcm
                    return getattr(audio, '_pcm_generation', 0)
        # Fallback for lightweight test doubles (e.g. FakeAudio):
        rate = getattr(audio, 'output_rate', 16000)
        max_chunk = rate * 2 * 2
        ticket = 0
        for offset in range(0, len(pcm), max_chunk):
            ticket = audio.queue_local_pcm(pcm[offset:offset + max_chunk])
        return ticket

    async def _drain_queue(self):
        app, audio = self.app, getattr(self.app, 'audio', None)
        if app is None or audio is None or getattr(app, '_closing', False):
            self.queue.clear()
            return
        self.playing = True
        try:
            while self.queue and not getattr(app, '_closing', False):
                emo, text, index = self.queue.popleft()
                gain = self.settings.get()['output_gain_db'] if self.settings is not None else 0
                identity = os.environ.get('DUCK_DEVICE_ID', 'XGO-Duck')
                rate = getattr(audio, 'output_rate', 16000)
                phrase = await asyncio.to_thread(
                    self.composer, emo, text, identity, index, rate, gain)
                if getattr(app, '_closing', False) or getattr(app, 'aborted', False):
                    break
                mouth = self.mouth if self.mouth is not None else getattr(app, '_mouth', None)
                session = getattr(app, '_duck_session', None)
                if (mouth is not None and session is not None
                        and app.config.get('tts_mouth_enabled', True)
                        and getattr(mouth, 'context', None) is None):
                    mouth.begin(session)
                ticket = self._queue_voiced_pcm(audio, phrase['pcm'])
                self.last = dict(
                    state='playing',
                    mode='robotese',
                    emotion=phrase['emotion'],
                    syllables=phrase['syllables'],
                    duration_s=phrase['duration_s'],
                    text_preview=phrase['text_preview'],
                )
                deadline = time.monotonic() + phrase['duration_s'] + 1.5
                while not audio.is_playback_idle() and time.monotonic() < deadline:
                    if hasattr(audio, 'local_pcm_current') and not audio.local_pcm_current(ticket):
                        break
                    await asyncio.sleep(0.02)
                self.last_ended_at = time.monotonic()
            self.last = dict(self.last, state='completed')
        except asyncio.CancelledError:
            self.last = dict(self.last, state='cancelled')
            raise
        except Exception as exc:
            self.last = dict(self.last, state='error', reason=str(exc))
        finally:
            self.playing = False
            self.last_ended_at = time.monotonic()

    async def wait_done(self, timeout=8.0):
        task = self.task
        if task is not None and not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass

    def cancel(self, reason='interrupted'):
        self.turn_active = False
        self.queue.clear()
        if self.task is not None and not self.task.done():
            self.last = dict(self.last, state='cancelled', reason=reason)
            self.task.cancel()
        self.playing = False
        self.last_ended_at = time.monotonic()

    async def play_event(self, emotion='chirp', text='', *, software_gain=1.0, mouth=None, session=None):
        """Play a standalone autonomous/pet reaction phrase when chat is idle."""
        app, audio = self.app, getattr(self.app, 'audio', None)
        if app is None or audio is None or getattr(app, '_closing', False) or not app.config.get('audio_available', True):
            return dict(status='skipped', reason='audio unavailable')
        if getattr(app, 'state', 'idle') != 'idle' or not audio.is_playback_idle() or self.playing:
            return dict(status='busy', reason='speaker busy')
        self.phrase_counter += 1
        gain = self.settings.get()['output_gain_db'] if self.settings is not None else 0
        identity = os.environ.get('DUCK_DEVICE_ID', 'XGO-Duck')
        rate = getattr(audio, 'output_rate', 16000)
        phrase = await asyncio.to_thread(
            self.composer, emotion, text, identity, self.phrase_counter, rate, gain)
        pcm = amplify_sound(phrase['pcm'], software_gain, gain)
        wake = getattr(app, 'wakeword', None)
        wake_running = bool(wake and getattr(wake, '_running', False))
        capture = bool(getattr(audio, '_capture_enabled', False))
        self.playing = True
        try:
            if wake_running:
                await asyncio.to_thread(wake.stop)
            audio.set_capture_enabled(False)
            if mouth is not None and session is not None and app.config.get('tts_mouth_enabled', True):
                mouth.begin(session)
            ticket = self._queue_voiced_pcm(audio, pcm)
            self.last = dict(
                state='playing',
                mode='event',
                emotion=phrase['emotion'],
                syllables=phrase['syllables'],
                duration_s=phrase['duration_s'],
                text_preview=phrase['text_preview'],
            )
            deadline = time.monotonic() + phrase['duration_s'] + 1.2
            while not audio.is_playback_idle() and time.monotonic() < deadline:
                if hasattr(audio, 'local_pcm_current') and not audio.local_pcm_current(ticket):
                    break
                await asyncio.sleep(0.02)
            self.last = dict(self.last, state='completed')
            print('[robot-speech]', json.dumps(self.last, ensure_ascii=False), flush=True)
            return dict(status='success', speech=dict(self.last))
        finally:
            self.playing = False
            self.last_ended_at = time.monotonic()
            if mouth is not None:
                mouth.stop()
            if not getattr(app, '_closing', False) and getattr(app, 'state', 'idle') == 'idle':
                audio.set_capture_enabled(capture)
                if wake_running:
                    wake.start()

    def call_event(self, emotion='chirp', text='', *, software_gain=1.0, mouth=None, session=None):
        """Thread-safe synchronous entry for IPC / autonomy triggers."""
        loop = getattr(self.app, 'loop', None)
        if loop is None or not loop.is_running():
            raise ValueError('Chat audio loop is not running.')
        future = asyncio.run_coroutine_threadsafe(
            self.play_event(emotion, text, software_gain=software_gain, mouth=mouth, session=session),
            loop,
        )
        try:
            return future.result(timeout=4.5)
        except concurrent.futures.TimeoutError:
            future.cancel()
            raise ValueError('Robot speech timed out.') from None
