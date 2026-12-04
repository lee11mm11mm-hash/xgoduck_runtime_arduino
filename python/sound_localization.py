"""Dual-mic Sound Source Localization (GCC-PHAT TDOA + ILD fusion) with self-sound gating.

Convention:
  azimuth_deg > 0  -> sound is to the robot's LEFT  (matches head3 > 0 and yaw_rate > 0)
  azimuth_deg < 0  -> sound is to the robot's RIGHT (matches head3 < 0 and yaw_rate < 0)
  azimuth_deg == 0 -> sound is straight ahead (or behind; resolved via head sweep)
"""
from collections import deque
import math
import threading
import time
import numpy as np

SPEED_OF_SOUND_MPS = 343.0
SPEECH_LOW_HZ = 300.0
SPEECH_HIGH_HZ = 3800.0
CENTER_DEADBAND_DEG = 14.0


class SoundLocalizer:
    """Estimates sound direction from 2-channel 16 kHz capture frames (or mono energy fallback)."""

    def __init__(self, *, rate=16000, mic_spacing_m=0.05, swap_channels=False, invert_right=False,
                 polarity='auto', min_rms=0.012, snr_ratio=2.3, enabled=True,
                 is_suppressed=None, clock=time.monotonic):
        self.rate = int(rate)
        self.mic_spacing_m = max(0.02, min(0.20, float(mic_spacing_m)))
        self.swap_channels = bool(swap_channels)
        self.invert_right = bool(invert_right)
        self.polarity = polarity if polarity in ('auto', 'normal') else 'auto'
        self.min_rms = float(min_rms)
        self.snr_ratio = float(snr_ratio)
        self.enabled = bool(enabled)
        self.is_suppressed = is_suppressed
        self.clock = clock
        self.locomotion_active = False

        self.lock = threading.Lock()
        self.noise_floor = min_rms * 0.5
        self._recent_angles = deque(maxlen=3)
        self._last_candidate_at = float('-inf')
        self._last_candidate_deg = None
        self._hits = 0
        self.seq = 0
        self.frames = 0
        self.suppressed_frames = 0
        self.mode = 'idle'
        self.last_event = None
        self.last_rms = 0.0

    def configure(self, *, enabled=None, mic_spacing_m=None, swap_channels=None,
                  invert_right=None, locomotion_active=None):
        with self.lock:
            if enabled is not None:
                self.enabled = bool(enabled)
            if mic_spacing_m is not None and math.isfinite(mic_spacing_m):
                self.mic_spacing_m = max(0.02, min(0.20, float(mic_spacing_m)))
            if swap_channels is not None:
                self.swap_channels = bool(swap_channels)
            if invert_right is not None:
                self.invert_right = bool(invert_right)
            if locomotion_active is not None:
                self.locomotion_active = bool(locomotion_active)

    def _estimate_tdoa(self, left, right):
        n = len(left)
        if n < 64:
            return 0.0, 0.0
        win = np.hanning(n).astype(np.float32)
        n_fft = 1 << (2 * n - 1).bit_length()
        L = np.fft.rfft(left * win, n=n_fft)
        R = np.fft.rfft(right * win, n=n_fft)
        # G = R * conj(L): if sound reaches Left before Right (R delayed by +tau),
        # irfft(G / |G|) peaks at +tau -> positive azimuth (LEFT).
        G = R * np.conj(L)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.rate)
        band = (freqs >= SPEECH_LOW_HZ) & (freqs <= SPEECH_HIGH_HZ)
        mag = np.abs(G)
        max_mag = float(np.max(mag[band])) if np.any(band) else 0.0
        if max_mag <= 1e-12:
            return 0.0, 0.0
        G_phat = np.zeros_like(G)
        G_phat[band] = G[band] / (mag[band] + 0.03 * max_mag + 1e-12)
        corr = np.fft.irfft(G_phat, n=n_fft)

        max_phys_lag = self.mic_spacing_m * self.rate / SPEED_OF_SOUND_MPS
        search = max(2, int(math.ceil(max_phys_lag)) + 2)
        # Assemble centered lag window [-search, ..., +search]
        window = np.concatenate((corr[-search:], corr[:search + 1]))
        metric = np.abs(window) if self.polarity == 'auto' else window
        peak_idx = int(np.argmax(metric))
        peak_val = float(metric[peak_idx])
        # Compute peak-to-sidelobe ratio for confidence.
        mask = np.ones(len(metric), dtype=bool)
        mask[max(0, peak_idx - 1):min(len(metric), peak_idx + 2)] = False
        sidelobe = float(np.median(metric[mask])) if np.any(mask) else 1e-6
        psr = peak_val / (sidelobe + 1e-9)
        confidence = max(0.0, min(1.0, (psr - 1.35) / 3.5))

        # 3-point parabolic sub-sample interpolation around peak.
        delta = 0.0
        if 0 < peak_idx < len(metric) - 1:
            y0, y1, y2 = float(metric[peak_idx - 1]), float(metric[peak_idx]), float(metric[peak_idx + 1])
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-9:
                delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
        lag = (peak_idx - search) + delta
        ratio = max(-1.0, min(1.0, lag / max(max_phys_lag, 1e-6)))
        azimuth_deg = math.degrees(math.asin(ratio))
        return azimuth_deg, confidence

    def observe(self, samples):
        """Process one captured audio block of shape (N, 1) or (N, 2) float32."""
        now = self.clock()
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.size == 0:
            return None
        channels = x.shape[1]

        with self.lock:
            self.frames += 1
            if not self.enabled:
                self.mode = 'disabled'
                return None
            suppressed = bool(self.is_suppressed and self.is_suppressed())
            if suppressed:
                self.suppressed_frames += 1
                self._hits = 0
                return None
            mic_spacing = self.mic_spacing_m
            swap = self.swap_channels
            invert_right = self.invert_right
            locomotion = self.locomotion_active

        # Remove DC per channel
        x = x - np.mean(x, axis=0, keepdims=True)
        energies = np.mean(x * x, axis=0)
        rms = float(math.sqrt(float(np.max(energies))))
        with self.lock:
            self.last_rms = rms
            # Adaptive noise floor: rise slowly, fall quickly.
            if rms < self.noise_floor:
                self.noise_floor = 0.7 * self.noise_floor + 0.3 * rms
            else:
                self.noise_floor = 0.96 * self.noise_floor + 0.04 * rms
            # Raise gate slightly while walking to reject servo/footstep rumble.
            gate_mult = self.snr_ratio * (1.45 if locomotion else 1.0)
            threshold = max(self.min_rms * (1.6 if locomotion else 1.0), self.noise_floor * gate_mult)

        if rms < threshold:
            with self.lock:
                if now - self._last_candidate_at > 0.4:
                    self._hits = 0
            return None

        if channels < 2:
            with self.lock:
                self.mode = 'mono_energy'
                if now - self._last_candidate_at <= 0.45:
                    self._hits += 1
                else:
                    self._hits = 1
                self._last_candidate_at = now
                if self._hits >= 2:
                    self.seq += 1
                    event = dict(
                        seq=self.seq,
                        mode='mono_energy',
                        azimuth_deg=None,
                        direction='omni',
                        confidence=round(min(1.0, rms / max(threshold, 1e-6) * 0.5), 3),
                        rms=round(rms, 5),
                        ild_db=0.0,
                        tdoa_deg=None,
                        timestamp=now,
                    )
                    self.last_event = event
                    return dict(event)
            return None

        left = x[:, 1] if swap else x[:, 0]
        right = x[:, 0] if swap else x[:, 1]
        if invert_right:
            right = -right

        e_l = float(np.mean(left * left))
        e_r = float(np.mean(right * right))
        ild_db = 10.0 * math.log10((e_l + 1e-12) / (e_r + 1e-12))
        azimuth_ild = max(-65.0, min(65.0, (ild_db / 10.0) * 60.0))
        conf_ild = min(1.0, abs(ild_db) / 8.0)

        tdoa_deg, conf_tdoa = self._estimate_tdoa(left, right)
        # Fuse TDOA and ILD; rely more on TDOA when phase peak is sharp, fall back smoothly to ILD.
        w_tdoa = 0.78 * conf_tdoa
        w_ild = max(0.22, 0.55 * conf_ild)
        fused_deg = (w_tdoa * tdoa_deg + w_ild * azimuth_ild) / (w_tdoa + w_ild)
        fused_deg = max(-90.0, min(90.0, fused_deg))
        confidence = max(conf_tdoa, 0.72 * conf_ild, 0.35 if abs(fused_deg) < CENTER_DEADBAND_DEG else 0.0)
        confidence = max(0.0, min(1.0, confidence))

        with self.lock:
            self.mode = 'stereo_doa'
            consistent = (
                self._last_candidate_deg is not None
                and now - self._last_candidate_at <= 0.45
                and abs(fused_deg - self._last_candidate_deg) <= 38.0
            )
            self._hits = (self._hits + 1) if consistent else 1
            self._last_candidate_at = now
            self._last_candidate_deg = fused_deg
            self._recent_angles.append(fused_deg)
            if self._hits >= 2 and confidence >= 0.40:
                smooth_deg = float(np.median(list(self._recent_angles)))
                direction = (
                    'left' if smooth_deg > CENTER_DEADBAND_DEG else
                    'right' if smooth_deg < -CENTER_DEADBAND_DEG else
                    'center'
                )
                self.seq += 1
                event = dict(
                    seq=self.seq,
                    mode='stereo_doa',
                    azimuth_deg=round(smooth_deg, 1),
                    direction=direction,
                    confidence=round(confidence, 3),
                    rms=round(rms, 5),
                    ild_db=round(ild_db, 2),
                    tdoa_deg=round(tdoa_deg, 1),
                    timestamp=now,
                )
                self.last_event = event
                return dict(event)
        return None

    def status(self):
        now = self.clock()
        with self.lock:
            event = dict(self.last_event) if self.last_event else None
            if event is not None:
                event['age_s'] = round(max(0.0, now - event['timestamp']), 2)
            return dict(
                enabled=self.enabled,
                mode=self.mode,
                mic_spacing_m=self.mic_spacing_m,
                swap_channels=self.swap_channels,
                invert_right=self.invert_right,
                frames=self.frames,
                suppressed_frames=self.suppressed_frames,
                noise_floor=round(self.noise_floor, 5),
                last_rms=round(self.last_rms, 5),
                last_event=event,
            )


class OfflineDoaCapture:
    """Standalone USB mic capture for SoundLocalizer and offline voice commands."""

    def __init__(self, localizer, *, mono_observer=None, clock=time.monotonic):
        self.localizer = localizer
        self.mono_observer = mono_observer
        self.clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._queue = deque(maxlen=16)
        self._stream = None
        self._thread = None
        self._signature = None
        self._next_retry = 0.0
        self.capture_channels = None
        self.last_error = ''

    @staticmethod
    def _cfg_signature(cards, cfg):
        return (
            [(c['key'], c['card']) for c in cards if c.get('input')],
            cfg.get('input_device'),
            cfg.get('input_auto_gain'),
            cfg.get('input_sample_rate'),
            cfg.get('input_gain_db', 0),
            cfg.get('input_channel_mode', 'auto'),
        )

    def running(self):
        with self._lock:
            return self._stream is not None and self._thread is not None and self._thread.is_alive()

    def ensure(self, want, cfg):
        """Start, refresh on USB device/config change, or stop standalone capture."""
        if not want:
            self.stop()
            return False
        now = self.clock()
        from audio_devices import usb_audio_cards
        cards = usb_audio_cards()
        if not any(c.get('input') for c in cards):
            self.stop()
            return False
        sig = self._cfg_signature(cards, cfg)
        if self.running() and sig == self._signature:
            return True
        if self.running():
            self.stop()
        if now < self._next_retry:
            return False
        try:
            self._start(cards, cfg, sig)
            return True
        except Exception as exc:
            self.last_error = str(exc)[:160]
            self._next_retry = self.clock() + 2.0
            self.stop()
            return False

    def _start(self, cards, cfg, sig):
        import os
        import sys
        from audio_devices import (CaptureGain, capture_capabilities, prepare_capture,
                                   prepare_portaudio, select_audio)
        from capture_channels import CaptureChannels, hardware_channels

        input_card = select_audio(cards, 'input', cfg.get('input_device'))
        try:
            output_card = select_audio(cards, 'output', cfg.get('output_device'))
        except ValueError:
            output_card = input_card
        prepare_capture(input_card, cfg.get('input_auto_gain'))
        os.environ['ALSA_CONFIG_PATH'] = str(prepare_portaudio(input_card, output_card))
        already_imported = 'sounddevice' in sys.modules
        import sounddevice as sd
        if already_imported:
            sd._terminate()
            sd._initialize()
        devices = sd.query_devices()
        channels = hardware_channels(devices, input_card)
        capabilities = capture_capabilities(input_card)
        if capabilities.get('channels'):
            channels = min(2, max(capabilities['channels']))
        capture_rate = cfg.get('input_sample_rate')
        if (capture_rate is None and input_card['key'].startswith('usb:0c45:636b:')
                and 48000 in capabilities.get('rates', [])):
            capture_rate = 48000
        prepare_portaudio(input_card, output_card, capture_rate, channels)
        sd._terminate()
        sd._initialize()
        devices = sd.query_devices()
        choices = [i for i, d in enumerate(devices) if 'duck_input' in d['name'] and d['max_input_channels'] > 0]
        if not choices:
            raise ValueError('ALSA plug device unavailable: duck_input')
        input_index = choices[0]

        gain = CaptureGain(cfg.get('input_gain_db', 0))
        cc = CaptureChannels(channels, cfg.get('input_channel_mode', 'auto'),
                             stereo_observer=self.localizer.observe)
        self._stop.clear()
        self._wake.clear()
        self._queue.clear()

        def callback(indata, frames, time_info, status):
            if self._stop.is_set():
                return
            self._queue.append(np.asarray(indata, dtype=np.float32).copy())
            self._wake.set()

        stream = sd.InputStream(
            device=input_index,
            samplerate=16000,
            channels=channels,
            dtype='float32',
            blocksize=960,
            latency=0.32,
            callback=callback,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise

        def worker():
            while not self._stop.is_set():
                self._wake.wait(0.2)
                self._wake.clear()
                while not self._stop.is_set():
                    try:
                        block = self._queue.popleft()
                    except IndexError:
                        break
                    try:
                        mono = cc.floats(gain.floats(block))
                        if callable(self.mono_observer):
                            self.mono_observer(mono)
                    except Exception as exc:
                        self.last_error = str(exc)[:160]

        thread = threading.Thread(target=worker, name='offline-doa', daemon=True)
        with self._lock:
            self._stream = stream
            self._thread = thread
            self._signature = sig
            self.capture_channels = cc
            self.last_error = ''
        thread.start()
        print(f'[doa] offline capture started: channels={channels} rate={capture_rate or "auto"}', flush=True)

    def stop(self):
        self._stop.set()
        self._wake.set()
        with self._lock:
            stream, self._stream = self._stream, None
            thread, self._thread = self._thread, None
            self._signature = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._queue.clear()

