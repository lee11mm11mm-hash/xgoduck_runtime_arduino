"""Small product adapter around the production AI Chat Pro SDK."""
import asyncio
import os
from pathlib import Path
import httpx
from app_paths import DATA
from duck_sound import DuckSoundPlayer
from robot_speech import RobotSpeechPlayer

WAKE_CUE = Path(__file__).with_name('assets') / 'wake-duck.wav'


def application_type(base, runtime):
    class DuckApplication(base):
        def __init__(self, config):
            super().__init__(config)
            self.aec_enabled = bool(config.get('enable_aec', False))
            self.duck_sounds = DuckSoundPlayer(self, getattr(runtime, 'config', None), mouth=getattr(runtime, 'mouth', None))
            self.robot_speech = RobotSpeechPlayer(self, getattr(runtime, 'config', None), mouth=getattr(runtime, 'mouth', None))

        def _get_volume(self):
            return runtime.config.get()['volume']

        def _wake_word(self):
            return self.config.get('wake_phrase') or ('Hi Luka' if self._lang() == 'en' else '小鸭小鸭')

        def _play_wake_sound(self):
            mouth = getattr(runtime, 'mouth', None)
            session = getattr(self, '_duck_session', None)
            if mouth is not None and session is not None and self.config.get('tts_mouth_enabled', True):
                mouth.begin(session)
            try:
                self.audio.play_wav(str(WAKE_CUE), mouthless=False)
            except TypeError:
                self.audio.play_wav(str(WAKE_CUE))

        def _handle_tts(self, data):
            if (data.get('state') == 'stop'
                    and getattr(self, '_is_server_tts_interrupt', lambda _: False)(data)):
                # An abort must not wait behind a local Duck.Quack sound or
                # replay its deferred old answer after the interruption.
                self.duck_sounds.cancel('server interrupted')
                self.robot_speech.cancel('server interrupted')
            if self.duck_sounds.defer('tts', dict(data)):
                return
            robotese = self.robot_speech.is_robotese_enabled()
            state = data.get('state', '')
            if robotese and state == 'stop':
                if self.state == 'speaking' and not getattr(self, 'aborted', False):
                    if getattr(self, '_is_server_tts_interrupt', lambda _: False)(data):
                        return super()._handle_tts(data)
                    self.robot_speech.ensure_turn_voiced()
                    gen = getattr(self, '_tts_generation', 0)
                    spawn = getattr(self, '_spawn', None)
                    if callable(spawn):
                        spawn(self._wait_robotese_done(gen))
                    elif getattr(self, 'loop', None) is not None:
                        self.loop.create_task(self._wait_robotese_done(gen))
                return None
            result = super()._handle_tts(data)
            mouth = getattr(runtime, 'mouth', None)
            if (mouth is not None and state in ('start', 'sentence_start') and self.state == 'speaking'
                    and not getattr(self, 'aborted', False) and self.config.get('tts_mouth_enabled', True)
                    and (state == 'start' or getattr(mouth, 'context', None) is None)):
                mouth.begin(self._duck_session)
            if robotese:
                if state == 'start' and not getattr(self, 'aborted', False):
                    self.robot_speech.begin_turn(data.get('emotion'))
                elif state == 'sentence_start' and not getattr(self, 'aborted', False):
                    self.robot_speech.enqueue_sentence(data.get('text', ''), data.get('emotion'))
            return result

        async def _wait_robotese_done(self, generation):
            await self.robot_speech.wait_done(timeout=8.0)
            audio = getattr(self, 'audio', None)
            if audio is not None and hasattr(audio, 'wait_playback_done'):
                await asyncio.to_thread(audio.wait_playback_done, 8.0)
            if (getattr(self, '_closing', False) or self.state != 'speaking'
                    or getattr(self, 'aborted', False)
                    or generation != getattr(self, '_tts_generation', 0)):
                return
            protocol = getattr(self, 'protocol', None)
            if getattr(self, 'keep_listening', False) and protocol and protocol.is_audio_channel_opened():
                await protocol.send_start_listening('auto')
                if (getattr(self, '_closing', False) or self.state != 'speaking'
                        or getattr(self, 'aborted', False)
                        or generation != getattr(self, '_tts_generation', 0)):
                    return
                self._set_state('listening')
            else:
                back = getattr(self, '_back_to_idle', None)
                if callable(back):
                    back()

        def _on_incoming_audio(self, payload, timestamp):
            if self.robot_speech.is_robotese_enabled():
                # Never play human TTS audio in robotese mode; local duck speech replaces it.
                return None
            if not self.duck_sounds.defer('audio', payload, timestamp):
                return super()._on_incoming_audio(payload, timestamp)

        def _on_incoming_json(self, data):
            msg_type = data.get('type')
            if msg_type == 'llm' and isinstance(data.get('emotion'), str):
                self.robot_speech.set_emotion(data['emotion'])
            if msg_type == 'stt' and data.get('text'):
                self.duck_sounds.cancel('new user speech')
                self.robot_speech.cancel('new user speech')
                if self.robot_speech.is_robotese_enabled():
                    # Suppress mechanical send.wav in robotese mode while keeping STT handling.
                    text = data.get('text', '')
                    print(f'[app] >> 用户: {text}')
                    notify = getattr(self, '_notify_status', None)
                    if callable(notify):
                        notify(self.state, text)
                    if self.state == 'speaking' and not getattr(self, 'aborted', False) and getattr(self, 'audio', None):
                        self.audio.clear_play_queue()
                    if self.state == 'listening':
                        emit = getattr(self, '_emit_emotion', None)
                        if callable(emit):
                            emit('thinking')
                    return None
            return super()._on_incoming_json(data)

        def _set_state(self, state):
            if state != self.state and hasattr(self, 'duck_sounds'):
                # Rendering/waiting for the previous answer can span normal
                # LISTENING/SPEAKING transitions. No local PCM is owned yet.
                # Active playback and session-ending transitions still cancel.
                player = self.duck_sounds
                if player.playing or state not in ('listening', 'speaking'):
                    player.cancel('chat state changed')
            if state != self.state and hasattr(self, 'robot_speech') and state != 'speaking':
                self.robot_speech.cancel('chat state changed')
            result = super()._set_state(state)
            if self.state != 'speaking' and getattr(runtime, 'mouth', None) is not None:
                runtime.mouth.stop()
            return result

        async def abort_speaking(self, *args, **kwargs):
            self.duck_sounds.cancel('chat interrupted')
            self.robot_speech.cancel('chat interrupted')
            if getattr(runtime, 'mouth', None) is not None:
                runtime.mouth.stop()
            return await super().abort_speaking(*args, **kwargs)

        async def shutdown(self):
            self.duck_sounds.cancel('chat stopped')
            self.robot_speech.cancel('chat stopped')
            if getattr(runtime, 'mouth', None) is not None:
                runtime.mouth.stop()
            return await super().shutdown()

        def _luwuos_version(self):
            return Path(os.environ['DUCK_APP_VERSION_FILE']).read_text().strip()

        def _device_sn(self):
            return os.environ.get('DUCK_DEVICE_ID', '').replace(':', '').upper()

        def _wifi_info(self):
            socket = os.environ.get('DUCK_GAMEPAD_SOCKET', str(DATA / 'gamepad.sock'))
            try:
                with httpx.Client(transport=httpx.HTTPTransport(uds=socket), base_url='http://gamepad',
                                  timeout=1.5, trust_env=False) as client:
                    response = client.get('/network')
                    response.raise_for_status()
                    return response.json()
            except (OSError, httpx.HTTPError, ValueError):
                return {'type': 'wifi'}

        def mcp_get_system_info(self):
            info = super().mcp_get_system_info()
            info.update(mac_address=os.environ.get('DUCK_DEVICE_ID', ''), chip_model_name='Arduino UNO Q')
            info['application'].update(name='xgoduck-ai', version=self._luwuos_version())
            info['board'] = dict(model='XGO-Duck / Arduino UNO Q', sn=self._device_sn())
            info['screen'] = dict(present=False, width=0, height=0)
            info['audio'] = dict(available=bool(self.config.get('audio_available', True)))
            return info

        def _screen_resolution(self):
            return 0, 0

        def mcp_camera_set_light(self, enabled):
            if enabled is True and not self.mcp_camera_available():
                raise ValueError('摄像头不可用。')
            return runtime.bench.set_camera_light(enabled)

        def mcp_camera_close(self):
            return runtime.bench.camera_stop()

        def mcp_screen_get_info(self):
            return dict(present=False, width=0, height=0, monochrome=False)

        async def start_chat(self, wake_word=None):
            if not self.config.get('audio_available', True):
                runtime.update(state='waiting_audio', message='MCP service running; waiting for USB microphone and speaker.')
                return
            return await super().start_chat(wake_word)

        async def _refresh_credentials(self):
            if self._closing:
                return None
            settings = await runtime.onboarding.refresh_credentials(self.config.get('ota_url', ''))
            if self._closing:
                return None
            self.bound = runtime.onboarding.bound
            return settings

        def mcp_set_volume(self, volume):
            runtime.volume.apply(volume)
            return True

        def mcp_quack(self, kind):
            return self.duck_sounds.call(kind)

        def mcp_set_language(self, language):
            code = {'zh-CN': 'cn', 'en-US': 'en', 'cn': 'cn', 'en': 'en'}.get(language)
            if code is None:
                raise ValueError('language must be zh-CN/en-US')
            runtime.config.update({'language': code})
            # Runtime reopens the session. A preset region keeps its wake phrase.
            return 'Language set to: ' + ('zh-CN' if code == 'cn' else 'en-US')

        def mcp_set_aec(self, enable):
            result = super().mcp_set_aec(enable)
            runtime.config.update({'enable_aec': self.aec_enabled})
            return result

        def mcp_reboot(self):
            return False

    return DuckApplication
