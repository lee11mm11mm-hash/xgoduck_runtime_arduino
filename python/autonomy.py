"""Two-tier autonomy engine (off / companion / roam) combining 8x8 ToF, DOA, vision, and robotese.

Safety invariants:
  - Always boots in mode='off'.
  - 'companion' NEVER outputs non-zero leg twist (safe for tabletop use).
  - 'roam' requires fresh 8x8 ToF; losing ToF immediately stops travel and downgrades to 'companion'.
  - Any manual takeover (web/cockpit/gamepad/calibrate/servo_debug/explicit voice motion) yields immediately.
"""
import math
import threading
import time

from tof_navigator import ToFSpatialNavigator

AUTONOMY_MODES = ('off', 'companion', 'roam')

ROAM_WALK_VX = 0.09
ROAM_APPROACH_VX = 0.07
ROAM_BACK_VX = -0.08
ROAM_TURN_WZ = 0.65
ROAM_ROLLER_TURN_WZ = 0.22
HEAD_YAW_LIMIT = 0.48
HEAD_PITCH_LIMIT = 0.35
HEAD_ROLL_LIMIT = 0.22


class AutonomyEngine:
    """Deterministic 20 Hz autonomy state machine hosted inside the motion process."""

    def __init__(self, navigator=None, *, clock=time.monotonic):
        self.navigator = navigator or ToFSpatialNavigator(clock=clock)
        self.clock = clock
        self.lock = threading.RLock()

        self.mode = 'off'
        self.state = 'idle'
        self.reason = ''
        self.started_at = 0.0
        self.state_since = 0.0

        # Latest perception pushed from voice_process
        self.perception = dict(
            doa=None,
            ambient=None,
            vision=None,
            chat_state='idle',
            voice_reply_mode='robotese',
            updated_at=float('-inf'),
        )
        self._last_doa_seq = 0
        self._last_doa_handled_at = float('-inf')
        self._last_ambient_seq = 0
        self._last_ambient_handled_at = float('-inf')
        self._last_gesture_seq = 0
        self._last_gesture_handled_at = float('-inf')
        self._last_greet_at = float('-inf')
        self._last_avoid_sound_at = float('-inf')
        self._last_idle_chirp_at = float('-inf')
        self._idle_chirp_seq = 0
        self._avoid_sound_seq = 0
        self._last_speak_at = float('-inf')

        # Roaming internal timers & head tracking state
        self._head = [0.0, 0.0, 0.0, 0.0]
        self._wander_until = 0.0
        self._idle_until = 0.0
        self._back_until = 0.0
        self._avoid_started = None
        self._stuck_cycles = 0
        self._sound_target_deg = 0.0
        self._sound_until = 0.0
        self._sound_turn_until = 0.0
        self._sound_turn_wz = 0.0
        self._dance_until = 0.0
        self._dance_tempo_hz = 1.8
        self._dance_label = ''

    def set_mode(self, mode, *, reason=''):
        if not isinstance(mode, str) or mode not in AUTONOMY_MODES:
            raise ValueError('autonomy mode must be off, companion, or roam')
        now = self.clock()
        with self.lock:
            changed = (self.mode != mode)
            self.mode = mode
            self.reason = reason or ('已关闭自主模式' if mode == 'off' else
                                     '原地伴随：听声看人不动脚' if mode == 'companion' else
                                     '自主漫游：避障巡游 + 声视互动')
            self.started_at = now
            self.state_since = now
            self.state = 'idle' if mode == 'off' else ('idle_look' if mode == 'companion' else 'wander')
            self._wander_until = now + 6.0
            self._idle_until = now + 2.0
            self._back_until = 0.0
            self._avoid_started = None
            self._stuck_cycles = 0
            self._sound_until = 0.0
            self._sound_turn_until = 0.0
            self._dance_until = 0.0
            self._dance_label = ''
            self.navigator.reset()
            return dict(self._status_locked(), changed=changed)

    def suspend(self, reason='manual takeover'):
        with self.lock:
            if self.mode == 'off':
                return False
            self.set_mode('off', reason=reason)
            return True

    def update_perception(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('perception payload must be a JSON object')
        now = self.clock()
        with self.lock:
            if 'doa' in payload:
                self.perception['doa'] = payload['doa']
            if 'ambient' in payload:
                self.perception['ambient'] = payload['ambient']
            if 'vision' in payload:
                self.perception['vision'] = payload['vision']
            if 'offline_commands' in payload:
                self.perception['offline_commands'] = payload['offline_commands']
            if 'cloud_connected' in payload:
                self.perception['cloud_connected'] = bool(payload['cloud_connected'])
            if 'chat_state' in payload and isinstance(payload['chat_state'], str):
                self.perception['chat_state'] = payload['chat_state']
            if 'voice_reply_mode' in payload and payload['voice_reply_mode'] in ('robotese', 'human'):
                self.perception['voice_reply_mode'] = payload['voice_reply_mode']
            self.perception['updated_at'] = now
            return {'ok': True, 'mode': self.mode, 'state': self.state}

    def _fresh_doa(self, now):
        doa = self.perception.get('doa')
        if not isinstance(doa, dict):
            return None
        ev = doa.get('last_event') if 'last_event' in doa else doa
        if not isinstance(ev, dict):
            return None
        seq = ev.get('seq', 0)
        age = ev.get('age_s')
        if age is None and isinstance(ev.get('timestamp'), (int, float)):
            age = max(0.0, now - self.perception['updated_at'])
        if not isinstance(seq, int) or seq <= self._last_doa_seq:
            return None
        if age is None or age > 1.8:
            return None
        if (ev.get('confidence') or 0.0) < 0.40:
            return None
        return ev

    def _fresh_gesture(self, now):
        vision = self.perception.get('vision')
        if not isinstance(vision, dict):
            return None
        g = vision.get('gesture')
        if not isinstance(g, dict) or not g.get('confirmed'):
            return None
        seq = g.get('seq', 0)
        age = g.get('age_s')
        if age is None:
            age = max(0.0, now - self.perception['updated_at'])
        if not isinstance(seq, int) or seq <= self._last_gesture_seq or age > 1.2:
            return None
        return g

    def _fresh_ambient(self, now):
        amb = self.perception.get('ambient')
        if not isinstance(amb, dict):
            return None
        ev = amb.get('last_event') if 'last_event' in amb else amb
        if not isinstance(ev, dict) or not ev.get('react_mood'):
            return None
        seq = ev.get('seq', 0)
        age = ev.get('age_s')
        if age is None:
            age = max(0.0, now - self.perception['updated_at'])
        if not isinstance(seq, int) or seq <= self._last_ambient_seq or age > 2.0:
            return None
        return ev

    def _fresh_vision_target(self, now):
        vision = self.perception.get('vision')
        if not isinstance(vision, dict):
            return None
        target = vision.get('target')
        if not isinstance(target, dict):
            return None
        age = target.get('age_s')
        if age is None:
            age = max(0.0, now - self.perception['updated_at'])
        if age > 1.4:
            return None
        if target.get('confirmed') is False:
            return None
        return target

    def _set_state_locked(self, state, now, reason=''):
        if self.state != state:
            self.state = state
            self.state_since = now
        if reason:
            self.reason = reason

    def _smooth_head(self, target_head, alpha=0.28):
        limits = (HEAD_PITCH_LIMIT, HEAD_PITCH_LIMIT, HEAD_YAW_LIMIT, HEAD_ROLL_LIMIT)
        for i in range(4):
            clamped = max(-limits[i], min(limits[i], float(target_head[i])))
            self._head[i] = round(self._head[i] + alpha * (clamped - self._head[i]), 4)
        return list(self._head)

    def _maybe_speak(self, emotion, now, cooldown_s=5.0, text=''):
        if now - self._last_speak_at < max(2.0, cooldown_s):
            return None
        self._last_speak_at = now
        return dict(emotion=emotion, text=text)

    def _dance_head(self, now, alpha=0.42):
        omega = 2.0 * math.pi * self._dance_tempo_hz
        t = now - self.started_at
        pitch = -0.04 + 0.07 * abs(math.sin(omega * t))
        yaw = 0.22 * math.sin(0.5 * omega * t)
        roll = 0.17 * math.sin(omega * t)
        return self._smooth_head([0.0, pitch, yaw, roll], alpha=alpha)

    def _handle_ambient_locked(self, ambient_ev, now, speak):
        if ambient_ev is None or now - self._last_ambient_handled_at < 4.5:
            return speak, ''
        self._last_ambient_seq = ambient_ev['seq']
        self._last_ambient_handled_at = now
        if speak is None:
            speak = self._maybe_speak(ambient_ev['react_mood'], now, cooldown_s=3.5)
        label = ambient_ev.get('label_cn') or ambient_ev.get('label_en') or '音乐'
        if ambient_ev.get('musical'):
            self._dance_until = now + 4.5
            self._dance_tempo_hz = max(1.0, min(2.8, float(ambient_ev.get('tempo_hz') or 1.8)))
            self._dance_label = label
        return speak, label

    def step(self, *, tof_frame=None, can_walk=False, can_head=False, roller_mode=False):
        """Advance autonomy by one tick (~20 Hz) and return the desired bounded command."""
        now = self.clock()
        with self.lock:
            if self.mode == 'off':
                return dict(active=False, twist=[0.0, 0.0, 0.0], head=None, speak=None, mode='off', state='idle')

            chat_state = self.perception.get('chat_state')
            if chat_state == 'speaking':
                self._set_state_locked('paused_for_chat', now, '语音回复中，暂停自主漫步')
                return dict(active=True, twist=[0.0, 0.0, 0.0], head=None, speak=None,
                            mode=self.mode, state=self.state, walking=False)
            chat_listening = (chat_state == 'listening')

            target = self._fresh_vision_target(now)
            doa_ev = self._fresh_doa(now)
            ambient_ev = self._fresh_ambient(now)
            gesture_ev = self._fresh_gesture(now)
            speak = None
            twist = [0.0, 0.0, 0.0]
            head_cmd = None
            turn_wz = ROAM_ROLLER_TURN_WZ if roller_mode else ROAM_TURN_WZ

            if gesture_ev is not None and now - self._last_gesture_handled_at >= 3.0:
                self._last_gesture_seq = gesture_ev['seq']
                self._last_gesture_handled_at = now
                g_name = gesture_ev.get('name')
                if g_name == 'peace':
                    speak = self._maybe_speak('wheee', now, cooldown_s=2.5)
                    self._set_state_locked('gesture_react', now, '识别到手势：剪刀手 (开心)')
                    return dict(active=True, twist=[0.0, 0.0, 0.0], head=None, speak=speak,
                                mode=self.mode, state=self.state, walking=False)
                elif g_name == 'thumbs_up':
                    speak = self._maybe_speak('greet', now, cooldown_s=2.5)
                    self._set_state_locked('gesture_react', now, '识别到手势：点赞 (打招呼)')
                    return dict(active=True, twist=[0.0, 0.0, 0.0], head=None, speak=speak,
                                mode=self.mode, state=self.state, walking=False)
                elif g_name == 'finger_heart':
                    speak = self._maybe_speak('wheee', now, cooldown_s=2.5)
                    self._set_state_locked('gesture_react', now, '识别到手势：比心 (喜欢)')
                    head_cmd = self._smooth_head([0.0, -0.08, 0.0, 0.14], alpha=0.4)
                    return dict(active=True, twist=[0.0, 0.0, 0.0],
                                head=head_cmd if (can_head and not roller_mode) else None,
                                speak=speak, mode=self.mode, state=self.state, walking=False)

            # === Mode 1: COMPANION (strictly stationary, safe on tabletop) ===
            if self.mode == 'companion':
                if target is not None:
                    self._set_state_locked('track_vision', now, f'注视目标：{target.get("label", "target")}')
                    # cx < 0 means target is to the left -> positive head3 turns left.
                    yaw_err = -float(target.get('cx', 0.0))
                    pitch_err = float(target.get('cy', 0.0))
                    yaw_target = self._head[2] + (0.28 * yaw_err if abs(yaw_err) > 0.08 else 0.0)
                    pitch_target = self._head[1] + (0.20 * pitch_err if abs(pitch_err) > 0.10 else 0.0)
                    roll_target = 0.12 if target.get('label') in ('face', 'person', 'face_like') else 0.0
                    head_cmd = self._smooth_head([0.0, pitch_target, yaw_target, roll_target], alpha=0.35)
                    if now - self._last_greet_at >= 10.0:
                        self._last_greet_at = now
                        emo = 'wheee' if target.get('label') in ('sports ball', 'ball_like') else 'greet'
                        speak = self._maybe_speak(emo, now, cooldown_s=4.0)
                elif doa_ev is not None and now - self._last_doa_handled_at >= 3.5:
                    self._last_doa_seq = doa_ev['seq']
                    self._last_doa_handled_at = now
                    az = doa_ev.get('azimuth_deg')
                    self._sound_target_deg = float(az) if isinstance(az, (int, float)) else 0.0
                    self._sound_until = now + 2.5
                    self._set_state_locked('orient_sound', now,
                                           f'听到{doa_ev.get("direction", "声音")}方向声源 ({self._sound_target_deg:+.0f}°)')
                    speak = self._maybe_speak('inquire', now, cooldown_s=4.0)
                speak, ambient_label = self._handle_ambient_locked(ambient_ev, now, speak)
                if now < self._dance_until and target is None and self.state != 'orient_sound':
                    self._set_state_locked('music_dance', now, f'随音乐律动：{self._dance_label or "音乐"}')
                    head_cmd = self._dance_head(now)
                    if speak is None:
                        speak = self._maybe_speak('giggle' if (self._idle_chirp_seq % 2 == 0) else 'happy', now, cooldown_s=3.2)
                        if speak is not None:
                            self._idle_chirp_seq += 1
                elif self.state == 'orient_sound' and now < self._sound_until and target is None:
                    target_yaw = math.radians(self._sound_target_deg) * 0.65
                    head_cmd = self._smooth_head([0.0, -0.05, target_yaw, 0.08 if target_yaw >= 0 else -0.08], alpha=0.40)
                elif target is None:
                    self._set_state_locked('idle_look', now, '原地伴随：倾听与观察中')
                    phase = (now - self.started_at) * 0.55
                    head_cmd = self._smooth_head([0.0, 0.04 * math.sin(phase * 0.7), 0.22 * math.sin(phase), 0.06 * math.cos(phase * 0.5)], alpha=0.18)
                if ambient_label and now >= self._dance_until:
                    self._set_state_locked(self.state, now, f'听到环境声：{ambient_label}')
                if speak is None and target is None and self.state == 'idle_look' and now - self._last_idle_chirp_at >= 20.0:
                    self._last_idle_chirp_at = now
                    idle_pool = ('curious', 'relaxed', 'thinking', 'sleepy')
                    emo = 'sleepy' if (now - self.state_since >= 90.0) else idle_pool[self._idle_chirp_seq % len(idle_pool)]
                    self._idle_chirp_seq += 1
                    speak = self._maybe_speak(emo, now, cooldown_s=6.0)
                return dict(
                    active=True,
                    twist=[0.0, 0.0, 0.0],
                    head=head_cmd if (can_head and not roller_mode) else None,
                    speak=None if chat_listening else speak,
                    mode=self.mode,
                    state=self.state,
                    walking=False,
                )

            # === Mode 2: ROAM (walking + 8x8 ToF spatial avoidance + DOA + vision) ===
            moving_fwd = (self.state in ('wander', 'interact_vision'))
            clearance = self.navigator.analyze(tof_frame, moving_forward=moving_fwd)
            if not clearance['available']:
                # Hard safety invariant: never walk blind without valid 8x8 ToF!
                self.set_mode('companion', reason='ToF 不可用，已自动降级为原地伴随模式')
                speak = self._maybe_speak('alarm', now, cooldown_s=3.0)
                return dict(active=True, twist=[0.0, 0.0, 0.0], head=None, speak=speak,
                            mode=self.mode, state=self.state, downgraded=True, walking=False)

            if not can_walk:
                self._set_state_locked('waiting_stand', now, '等待站稳后开始自主漫游')
                return dict(active=True, twist=[0.0, 0.0, 0.0], head=None, speak=None,
                            mode=self.mode, state=self.state, walking=False)

            # Priority 1: Proactive 8x8 ToF obstacle/edge avoidance
            if clearance['action'] != 'clear':
                if self._avoid_started is None:
                    self._avoid_started = now
                    if clearance['action'] == 'back_and_turn':
                        self._back_until = now + 0.85
                self._set_state_locked('avoid', now, clearance['reason'])
                if now - self._last_avoid_sound_at >= 6.0:
                    self._last_avoid_sound_at = now
                    avoid_emo = 'alarm' if clearance['edge_hazard'] else ('peck' if self._avoid_sound_seq % 2 == 0 else 'whimper')
                    self._avoid_sound_seq += 1
                    speak = self._maybe_speak(avoid_emo, now, cooldown_s=3.0)
                # Stuck watchdog: after 8s continuous avoidance, pause & flip or downgrade
                if now - self._avoid_started > 8.0:
                    self._stuck_cycles += 1
                    self._avoid_started = None
                    if self._stuck_cycles >= 3:
                        self.set_mode('companion', reason='连续避障受阻，已自动切换为原地伴随模式')
                        speak = self._maybe_speak('confused', now, cooldown_s=2.0)
                        return dict(active=True, twist=[0.0, 0.0, 0.0], head=None, speak=speak,
                                    mode=self.mode, state=self.state, downgraded=True, walking=False)
                    self._idle_until = now + 2.0
                    self._set_state_locked('idle_look', now, '受阻停顿重新观察')
                    return dict(active=True, twist=[0.0, 0.0, 0.0],
                                head=self._smooth_head([0.0, 0.0, 0.0, 0.0]) if (can_head and not roller_mode) else None,
                                speak=self._maybe_speak('inquire', now, cooldown_s=3.0),
                                mode=self.mode, state=self.state, walking=False)
                if now < self._back_until:
                    twist = [ROAM_BACK_VX, 0.0, 0.0]
                else:
                    sign = 1.0 if clearance['turn_direction'] != 'right' else -1.0
                    twist = [0.0, 0.0, sign * turn_wz]
                head_cmd = self._smooth_head([0.0, 0.0, 0.25 if twist[2] > 0 else -0.25, 0.0], alpha=0.35)
                return dict(active=True, twist=twist,
                            head=head_cmd if (can_head and not roller_mode) else None,
                            speak=speak, mode=self.mode, state=self.state, walking=True)

            # Clear ahead: reset avoidance timer
            self._avoid_started = None
            self._stuck_cycles = 0

            # Priority 2: Sound localization orient & turn
            if doa_ev is not None and now - self._last_doa_handled_at >= 4.5:
                self._last_doa_seq = doa_ev['seq']
                self._last_doa_handled_at = now
                az = doa_ev.get('azimuth_deg')
                self._sound_target_deg = float(az) if isinstance(az, (int, float)) else 0.0
                turn_dur = min(1.8, max(0.0, abs(self._sound_target_deg) / 55.0)) if abs(self._sound_target_deg) > 22.0 else 0.0
                self._sound_turn_until = now + turn_dur
                self._sound_turn_wz = (turn_wz if self._sound_target_deg > 0 else -turn_wz) if turn_dur > 0 else 0.0
                self._sound_until = self._sound_turn_until + 2.0
                self._set_state_locked('orient_sound', now, f'听声寻向 ({self._sound_target_deg:+.0f}°)')
                speak = self._maybe_speak('inquire', now, cooldown_s=4.0)

            if self.state == 'orient_sound' and now < self._sound_until:
                if now < self._sound_turn_until:
                    twist = [0.0, 0.0, self._sound_turn_wz]
                    head_cmd = self._smooth_head([0.0, 0.0, 0.0, 0.0], alpha=0.30)
                else:
                    twist = [0.0, 0.0, 0.0]
                    head_cmd = self._smooth_head([0.0, -0.05, math.radians(self._sound_target_deg) * 0.35, 0.08], alpha=0.35)
                return dict(active=True, twist=twist,
                            head=head_cmd if (can_head and not roller_mode) else None,
                            speak=speak, mode=self.mode, state=self.state, walking=any(twist))

            # Priority 3: Visual target interaction
            if target is not None and target.get('label') in ('face', 'person', 'sports ball', 'ball_like', 'face_like', 'cat', 'dog'):
                self._set_state_locked('interact_vision', now, f'发现目标：{target["label"]}')
                cx = float(target.get('cx', 0.0))
                cy = float(target.get('cy', 0.0))
                area = float(target.get('area', 0.0))
                center_mm = clearance.get('center_mm') or 1500.0
                wz = max(-turn_wz * 0.7, min(turn_wz * 0.7, -cx * 0.6)) if abs(cx) > 0.18 else 0.0
                vx = ROAM_APPROACH_VX if (area < 0.12 and center_mm > 520.0 and abs(cx) < 0.35) else 0.0
                twist = [vx, 0.0, wz]
                head_cmd = self._smooth_head([0.0, self._head[1] + 0.18 * cy, -cx * 0.35, 0.10], alpha=0.32)
                if now - self._last_greet_at >= 12.0:
                    self._last_greet_at = now
                    emo = 'wheee' if target['label'] in ('sports ball', 'ball_like') else 'greet'
                    speak = self._maybe_speak(emo, now, cooldown_s=4.0)
                return dict(active=True, twist=twist,
                            head=head_cmd if (can_head and not roller_mode) else None,
                            speak=speak, mode=self.mode, state=self.state, walking=any(twist))

            # Priority 3.5: Musical ambient sound wiggle (head + gentle in-place yaw twist)
            speak, _ = self._handle_ambient_locked(ambient_ev, now, speak)
            if now < self._dance_until:
                self._set_state_locked('music_dance', now, f'随音乐扭动：{self._dance_label or "音乐"}')
                omega = 2.0 * math.pi * self._dance_tempo_hz
                wiggle_wz = min(0.32, turn_wz * 0.5) * math.sin(omega * (now - self.started_at))
                twist = [0.0, 0.0, round(wiggle_wz, 4)]
                head_cmd = self._dance_head(now)
                return dict(active=True, twist=twist,
                            head=head_cmd if (can_head and not roller_mode) else None,
                            speak=speak, mode=self.mode, state=self.state, walking=True)

            # Priority 4: Alternating Wander + brief IdleLook pause (reduces footstep noise for DOA/vision)
            if self.state == 'idle_look' and now < self._idle_until:
                phase = (now - self.state_since) * 1.4
                head_cmd = self._smooth_head([0.0, 0.0, 0.28 * math.sin(phase), 0.06], alpha=0.25)
                return dict(active=True, twist=[0.0, 0.0, 0.0],
                            head=head_cmd if (can_head and not roller_mode) else None,
                            speak=None, mode=self.mode, state=self.state, walking=False)

            if self.state != 'wander':
                self._set_state_locked('wander', now, '自主巡游中')
                self._wander_until = now + 6.0

            if now >= self._wander_until:
                self._set_state_locked('idle_look', now, '驻足倾听与张望')
                self._idle_until = now + 2.2
                if now - self._last_idle_chirp_at >= 18.0:
                    self._last_idle_chirp_at = now
                    roam_pool = ('curious', 'mumble', 'thinking', 'happy')
                    emo = roam_pool[self._idle_chirp_seq % len(roam_pool)]
                    self._idle_chirp_seq += 1
                    speak = self._maybe_speak(emo, now, cooldown_s=5.0)
                return dict(active=True, twist=[0.0, 0.0, 0.0],
                            head=self._smooth_head([0.0, 0.0, 0.0, 0.0]) if (can_head and not roller_mode) else None,
                            speak=speak, mode=self.mode, state=self.state, walking=False)

            twist = [ROAM_WALK_VX, 0.0, 0.0]
            scan_phase = (now - self.started_at) * 0.9
            head_cmd = self._smooth_head([0.0, 0.0, 0.18 * math.sin(scan_phase), 0.0], alpha=0.22)
            return dict(active=True, twist=twist,
                        head=head_cmd if (can_head and not roller_mode) else None,
                        speak=None, mode=self.mode, state=self.state, walking=True)

    def _status_locked(self):
        return dict(
            mode=self.mode,
            state=self.state,
            reason=self.reason,
            tof=self.navigator.status(),
            doa=self.perception.get('doa'),
            ambient=self.perception.get('ambient'),
            vision=self.perception.get('vision'),
            offline_commands=self.perception.get('offline_commands'),
            cloud_connected=bool(self.perception.get('cloud_connected', False)),
            chat_state=self.perception.get('chat_state'),
            voice_reply_mode=self.perception.get('voice_reply_mode'),
        )

    def status(self):
        with self.lock:
            return self._status_locked()
