"""Unit tests for robotese speech, dual-mic DOA, hybrid vision, 8x8 ToF navigation, and two-tier autonomy."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'python'), str(ROOT / 'python/vendor/luwu_os/apps/voice_chat')]

from autonomy import AutonomyEngine
from capture_channels import CaptureChannels
from duck_thing import DuckThing
from iot.thing import ThingManager
from mcp_server import McpServer
from motion_access import MotionAccess
from robot_speech import MAX_PHRASE_SECONDS, compose_robot_phrase, plan_syllables
from sound_localization import SoundLocalizer
from tof_navigator import ToFSpatialNavigator
from vision_tracker import HeuristicSaliencyDetector, LocalVisionTracker, parse_vlm_insight
from voice_application import application_type
from voice_config import VoiceConfig


def _make_grid(default_mm=1500, overrides=None):
    grid = [[default_mm for _ in range(8)] for _ in range(8)]
    if overrides:
        for (r, c), val in overrides.items():
            grid[r][c] = val
    return dict(state='ranging', fresh=True, seq=10, age_ms=40.0, valid_zones=64, grid_mm=grid)


class RobotSpeechTest(unittest.IsolatedAsyncioTestCase):
    def test_syllable_planning_and_pcm_synthesis_are_bounded_and_expressive(self):
        q_plan = plan_syllables('neutral', '你今天去哪里玩了？')
        self.assertEqual(q_plan[-1][0], 'inquire')
        ex_plan = plan_syllables('happy', '太棒了，真开心！')
        self.assertIn('wheee', [t for t, _, _ in ex_plan])
        alert_plan = plan_syllables('alarm', '小心障碍物！')
        self.assertEqual(alert_plan[0][0], 'alarm')

        phrase = compose_robot_phrase('happy', '你好呀，今天天气真不错！', identity='duck-01', rate=16000, gain_db=6)
        self.assertGreater(len(phrase['pcm']), 0)
        self.assertEqual(len(phrase['pcm']) % 2, 0)
        self.assertLessEqual(phrase['duration_s'], MAX_PHRASE_SECONDS + 0.05)
        samples = np.frombuffer(phrase['pcm'], dtype='<i2')
        self.assertTrue(np.isfinite(samples).all())
        self.assertGreater(int(np.max(np.abs(samples))), 2000)

    async def test_robotese_mode_drops_human_opus_and_speaks_local_duck_with_mouth(self):
        class FakeAudio:
            def __init__(self):
                self.output_rate = 16000
                self.aec_enabled = False
                self._capture_enabled = True
                self.idle = True
                self.queued = []
                self.wavs = []
                self.clear_count = 0

            def is_playback_idle(self):
                return self.idle

            def wait_playback_done(self, timeout=5.0):
                self.idle = True
                return True

            def set_capture_enabled(self, v):
                self._capture_enabled = v

            def queue_local_pcm(self, pcm):
                self.queued.append(pcm)
                self.idle = False
                return 1

            def local_pcm_current(self, ticket):
                return ticket == 1

            def clear_play_queue(self, *args, **kwargs):
                self.clear_count += 1
                self.idle = True

            def play_wav(self, path):
                self.wavs.append(path)

        class FakeSDK:
            def __init__(self, config):
                self.config, self._closing = config, False
                self.state, self.audio = 'listening', FakeAudio()
                self.wakeword = Mock(_running=False)
                self.loop = asyncio.get_running_loop()
                self.keep_listening = True
                self.aborted = False
                self._tts_generation = 0
                self.protocol = Mock()
                self.protocol.is_audio_channel_opened.return_value = True
                self.protocol.send_start_listening = AsyncMock(return_value=True)
                self.human_audio = []

            def _set_state(self, state):
                self.state = state

            def _handle_tts(self, data):
                if data.get('state') == 'start':
                    self._tts_generation += 1
                    self.aborted = False
                    self._set_state('speaking')

            def _on_incoming_audio(self, payload, timestamp):
                self.human_audio.append(payload)

            def _on_incoming_json(self, data):
                pass

            async def abort_speaking(self):
                self.audio.clear_play_queue()

            async def shutdown(self):
                self._closing = True

        runtime = Mock()
        runtime.config.get.return_value = {'output_gain_db': 0, 'voice_reply_mode': 'robotese'}
        app = application_type(FakeSDK, runtime)({'audio_available': True, 'tts_mouth_enabled': True, 'voice_reply_mode': 'robotese'})
        app._duck_session = 777
        app.robot_speech.composer = lambda emo, text, identity, idx, rate, gain: dict(
            pcm=b'\x20\x02' * 800, duration_s=0.05, emotion=emo, syllables=['greet'], text_preview=text
        )

        # STT arrives -> no mechanical send.wav played
        app._on_incoming_json({'type': 'stt', 'text': '你今天开心吗'})
        self.assertEqual(app.audio.wavs, [])
        # LLM emotion + TTS start + sentence_start + human Opus packets
        app._on_incoming_json({'type': 'llm', 'emotion': 'happy'})
        app._handle_tts({'state': 'start'})
        app._handle_tts({'state': 'sentence_start', 'text': '我今天非常开心呀！'})
        app._on_incoming_audio(b'human-opus-frame-1', 100)
        app._on_incoming_audio(b'human-opus-frame-2', 160)
        # Human TTS must be completely dropped!
        self.assertEqual(app.human_audio, [])
        runtime.mouth.begin.assert_called_once_with(777)

        # Wait briefly for robotese worker to enqueue local duck PCM
        for _ in range(50):
            if app.audio.queued:
                break
            await asyncio.sleep(0.01)
        self.assertTrue(app.audio.queued)

        # Simulate playback draining and tts:stop -> returns to listening without ding.wav
        app.audio.idle = True
        app._handle_tts({'state': 'stop'})
        await asyncio.sleep(0.05)
        self.assertEqual(app.state, 'listening')
        self.assertEqual(app.audio.wavs, [])
        app.protocol.send_start_listening.assert_awaited_once()

        # Switch to 'human' mode -> human Opus flows normally
        runtime.config.get.return_value = {'output_gain_db': 0, 'voice_reply_mode': 'human'}
        app._on_incoming_audio(b'human-opus-frame-3', 220)
        self.assertEqual(app.human_audio, [b'human-opus-frame-3'])


class SoundLocalizationTest(unittest.TestCase):
    @staticmethod
    def _stereo_signal(delay_samples, left_gain=1.0, right_gain=1.0, invert_right=False, n=960, seed=1):
        rng = np.random.default_rng(seed)
        # Band-limited speech-like signal (500-2500 Hz)
        base = rng.standard_normal(n + 20).astype(np.float32)
        t = np.arange(len(base), dtype=np.float32) / 16000.0
        src = 0.25 * np.sin(2 * np.pi * 900 * t) + 0.18 * np.sin(2 * np.pi * 1650 * t) + 0.08 * base
        pad = 10
        left = src[pad:pad + n] * left_gain
        # Positive delay_samples means sound reaches Left FIRST, Right later -> source on LEFT (+deg)
        idx = np.arange(n, dtype=np.float64) + pad - delay_samples
        right = np.interp(idx, np.arange(len(src), dtype=np.float64), src).astype(np.float32) * right_gain
        if invert_right:
            right = -right
        return np.column_stack((left, right))

    def test_left_right_and_antiphase_doa_estimation(self):
        now = [10.0]
        loc = SoundLocalizer(rate=16000, mic_spacing_m=0.06, clock=lambda: now[0])
        # Sound on LEFT (left leads right by +2 samples and is louder)
        ev = None
        for i in range(3):
            now[0] += 0.06
            ev = loc.observe(self._stereo_signal(+2.0, left_gain=1.2, right_gain=0.75, seed=i + 1)) or ev
        self.assertIsNotNone(ev)
        self.assertEqual(ev['direction'], 'left')
        self.assertGreater(ev['azimuth_deg'], 15.0)

        # Sound on RIGHT (right leads left by 2 samples -> delay=-2)
        loc_r = SoundLocalizer(rate=16000, mic_spacing_m=0.06, clock=lambda: now[0])
        ev_r = None
        for i in range(3):
            now[0] += 0.06
            ev_r = loc_r.observe(self._stereo_signal(-2.0, left_gain=0.75, right_gain=1.2, seed=i + 10)) or ev_r
        self.assertIsNotNone(ev_r)
        self.assertEqual(ev_r['direction'], 'right')
        self.assertLess(ev_r['azimuth_deg'], -15.0)

        # Antiphase right channel still resolves LEFT in polarity='auto'
        loc_anti = SoundLocalizer(rate=16000, mic_spacing_m=0.06, polarity='auto', clock=lambda: now[0])
        ev_a = None
        for i in range(3):
            now[0] += 0.06
            ev_a = loc_anti.observe(self._stereo_signal(+2.0, left_gain=1.2, right_gain=0.75, invert_right=True, seed=i + 20)) or ev_a
        self.assertIsNotNone(ev_a)
        self.assertEqual(ev_a['direction'], 'left')

    def test_self_sound_gating_mono_fallback_and_capture_channels_hook(self):
        now = [1.0]
        suppressed = [True]
        loc = SoundLocalizer(is_suppressed=lambda: suppressed[0], clock=lambda: now[0])
        stereo = self._stereo_signal(+2.0, left_gain=1.2, right_gain=0.7)
        for _ in range(4):
            now[0] += 0.06
            self.assertIsNone(loc.observe(stereo))
        self.assertEqual(loc.suppressed_frames, 4)

        suppressed[0] = False
        cc = CaptureChannels(2, 'left', stereo_observer=loc.observe)
        for _ in range(3):
            now[0] += 0.06
            mono = cc.floats(stereo)
            self.assertEqual(len(mono), len(stereo))
        self.assertIsNotNone(loc.status()['last_event'])

        # Mono fallback
        loc_mono = SoundLocalizer(clock=lambda: now[0])
        ev = None
        for _ in range(3):
            now[0] += 0.06
            ev = loc_mono.observe(stereo[:, :1]) or ev
        self.assertIsNotNone(ev)
        self.assertEqual(ev['mode'], 'mono_energy')
        self.assertEqual(ev['direction'], 'omni')
        self.assertIsNone(ev['azimuth_deg'])


class VisionTrackerTest(unittest.TestCase):
    def test_heuristic_detector_finds_red_ball_and_parses_vlm_insight(self):
        img = Image.new('RGB', (160, 120), (30, 40, 50))
        arr = np.array(img)
        # Bright red ball on the left half of image
        arr[40:75, 20:55] = (235, 35, 25)
        img = Image.fromarray(arr)

        det = HeuristicSaliencyDetector()
        results = det.detect(img, camera_moving=False)
        labels = [d['label'] for d in results]
        self.assertIn('ball_like', labels)
        ball = next(d for d in results if d['label'] == 'ball_like')
        self.assertLess(ball['cx'], -0.2)

        parsed = parse_vlm_insight('```json\n{"summary":"一只可爱的红球","target":"ball","mood":"wheee"}\n```')
        self.assertEqual(parsed['mood'], 'wheee')
        self.assertEqual(parsed['target'], 'ball')
        fallback = parse_vlm_insight('画面里有一个微笑的人正在打招呼')
        self.assertEqual(fallback['mood'], 'greet')

    def test_tracker_smooths_target_and_triggers_rate_limited_vlm(self):
        now = [100.0]
        fake_vlm = Mock(ready=True)
        fake_vlm.explain.return_value = '{"summary":"前方有人","target":"person","mood":"greet"}'
        insights = []
        done = asyncio.Event()

        def on_insight(item):
            insights.append(item)

        tracker = LocalVisionTracker(
            bench=None,
            vision_client_getter=lambda: fake_vlm,
            on_vlm_insight=on_insight,
            search_dirs=[],
            vlm_cooldown_s=20.0,
            clock=lambda: now[0],
        )
        img = Image.new('RGB', (160, 120), (20, 30, 40))
        arr = np.array(img)
        arr[35:75, 95:135] = (235, 35, 25)
        img = Image.fromarray(arr)

        tracker.set_active(True, camera_moving=False, chat_idle=True)
        tracker.process_image(img, jpeg=b'fakejpeg')
        for _ in range(3):
            now[0] += 0.8
            st = tracker.process_image(img, jpeg=b'fakejpeg')
        self.assertIsNotNone(st['target'])
        self.assertTrue(st['target']['confirmed'])
        self.assertGreater(st['target']['cx'], 0.2)
        # Wait briefly for background VLM thread
        import time as _time
        for _ in range(50):
            if insights:
                break
            _time.sleep(0.01)
        self.assertEqual(len(insights), 1)
        self.assertEqual(insights[0]['mood'], 'greet')


class ToFNavigatorAndAutonomyTest(unittest.TestCase):
    def test_tof_spatial_navigator_sectors_and_hysteresis(self):
        now = [50.0]
        nav = ToFSpatialNavigator(clock=lambda: now[0])
        self.assertEqual(nav.analyze(_make_grid(1500))['action'], 'clear')

        # Center blocked (250mm), left clear (1200mm), right blocked (300mm) -> turn_left
        overrides = {(r, c): 250 for r in range(2, 5) for c in range(3, 5)}
        overrides.update({(r, c): 300 for r in range(2, 5) for c in range(5, 8)})
        res = nav.analyze(_make_grid(1200, overrides))
        self.assertEqual(res['action'], 'turn_left')
        self.assertEqual(res['turn_direction'], 'left')

        # Even if right suddenly opens slightly more within lock window, hysteresis holds 'left'
        now[0] += 0.5
        overrides_flip = {(r, c): 250 for r in range(2, 5) for c in range(3, 5)}
        overrides_flip.update({(r, c): 400 for r in range(2, 5) for c in range(0, 3)})
        res2 = nav.analyze(_make_grid(1400, overrides_flip))
        self.assertEqual(res2['turn_direction'], 'left')

        # Close obstacle (< 170mm) -> back_and_turn
        overrides_close = {(r, c): 140 for r in range(2, 5) for c in range(2, 6)}
        self.assertEqual(nav.analyze(_make_grid(1400, overrides_close))['action'], 'back_and_turn')

        # Offline ToF -> unavailable
        self.assertFalse(nav.analyze({'state': 'offline', 'fresh': False, 'seq': 0})['available'])

    def test_companion_never_walks_and_tracks_sound_and_vision(self):
        now = [10.0]
        eng = AutonomyEngine(clock=lambda: now[0])
        eng.set_mode('companion')
        eng.update_perception({
            'doa': {'last_event': {'seq': 1, 'azimuth_deg': 45.0, 'direction': 'left', 'confidence': 0.85, 'age_s': 0.1}},
            'vision': None,
            'chat_state': 'idle',
        })
        cmd = eng.step(can_walk=True, can_head=True)
        self.assertEqual(cmd['twist'], [0.0, 0.0, 0.0])
        self.assertEqual(cmd['state'], 'orient_sound')
        self.assertGreater(cmd['head'][2], 0.0)  # Look left
        self.assertEqual(cmd['speak']['emotion'], 'inquire')

        # Vision target on right (cx > 0) -> head3 turns right (< 0) and greets
        now[0] += 5.0
        eng.update_perception({
            'vision': {'target': {'label': 'face', 'cx': 0.5, 'cy': -0.1, 'area': 0.1, 'age_s': 0.05, 'confirmed': True}},
        })
        cmd2 = eng.step(can_walk=True, can_head=True)
        self.assertEqual(cmd2['twist'], [0.0, 0.0, 0.0])
        self.assertEqual(cmd2['state'], 'track_vision')
        self.assertEqual(cmd2['speak']['emotion'], 'greet')

    def test_roam_wanders_avoids_and_downgrades_when_tof_lost(self):
        now = [20.0]
        eng = AutonomyEngine(clock=lambda: now[0])
        eng.set_mode('roam')
        cmd = eng.step(tof_frame=_make_grid(1500), can_walk=True, can_head=True)
        self.assertEqual(cmd['state'], 'wander')
        self.assertGreater(cmd['twist'][0], 0.0)

        # Obstacle in center (cols 3..4) while sides stay open -> turns in place
        now[0] += 0.2
        obs = {(r, c): 240 for r in range(2, 5) for c in range(3, 5)}
        cmd_avoid = eng.step(tof_frame=_make_grid(1500, obs), can_walk=True, can_head=True)
        self.assertEqual(cmd_avoid['state'], 'avoid')
        self.assertLessEqual(cmd_avoid['twist'][0], 0.0)
        self.assertNotEqual(cmd_avoid['twist'][2], 0.0)

        # ToF drops offline -> immediate zero twist and safe downgrade to companion
        now[0] += 0.2
        cmd_lost = eng.step(tof_frame={'state': 'offline', 'fresh': False, 'seq': 0}, can_walk=True, can_head=True)
        self.assertEqual(cmd_lost['twist'], [0.0, 0.0, 0.0])
        self.assertEqual(eng.mode, 'companion')
        self.assertTrue(cmd_lost.get('downgraded'))

    def test_motion_access_manual_takeover_and_mcp_budget(self):
        import controller
        import wire
        from rl_core import DEFAULT_DEG
        now = [50.0]
        c = controller.Controller(Mock())
        c.receive(wire.STATE.pack(b'DQS1', 1, 3, wire.ALL_MASK, 1, 10000, 10000, 0, 0,
                                  10000, 500, 0, 0, 0, 0, 0, -16384, 0, 0, 0,
                                  *DEFAULT_DEG, *([0.] * 15), *DEFAULT_DEG))
        c.set_mode('policy')
        tof_grid = _make_grid(1500)
        access = MotionAccess(c, clock=lambda: now[0], tof_reader=lambda: tof_grid)
        access.set_autonomy_mode('roam')
        self.assertEqual(access.autonomy.mode, 'roam')

        # Manual web command immediately surrenders autonomy
        access.web_command(twist=[0.1, 0.0, 0.0])
        self.assertEqual(access.autonomy.mode, 'off')
        self.assertEqual(c.input_source, 'web')

        # VoiceConfig validation accepts new autonomy/robotese fields
        with tempfile.TemporaryDirectory() as folder:
            cfg = VoiceConfig(Path(folder) / 'voice_config.json')
            self.assertEqual(cfg.get()['voice_reply_mode'], 'robotese')
            cfg.update({'voice_reply_mode': 'human', 'doa_mic_spacing_m': 0.06, 'doa_invert_right': True})
            self.assertEqual(cfg.get()['voice_reply_mode'], 'human')
            with self.assertRaises(ValueError):
                cfg.update({'voice_reply_mode': 'invalid'})

        # Verify MCP tools/list with new Duck.SetAutonomy & Duck.SetVoiceMode still fits 16000 B gateway budget
        tm = ThingManager()
        tm.add_thing(DuckThing(0, 'unused', settings=Mock(), sound_player=Mock()))
        provider = Mock()
        provider.mcp_camera_available.return_value = True
        mcp = McpServer(tm, self_provider=provider)
        reply = mcp.handle_message({'id': 1, 'method': 'tools/list', 'params': {'withUserTools': True}})
        names = {t['name'] for t in reply['result']['tools']}
        self.assertIn('Duck.SetAutonomy', names)
        self.assertIn('Duck.SetVoiceMode', names)
        payload = json.dumps({'session_id': 'a' * 32, 'type': 'mcp', 'payload': reply}).encode('utf-8')
        self.assertLess(len(payload) + 512, 16000)
        self.assertLessEqual(len(reply['result']['tools']), 60)


if __name__ == '__main__':
    unittest.main()
