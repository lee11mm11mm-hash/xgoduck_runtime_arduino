"""Seeded pet vocalizations adapted from Pollen Robotics MicroDuck (Apache-2.0).

Translated from sounds/src/{personality,synth,voices}.rs at
d7560ef059c73fab4177eb247c1774013f6feb9d. See NOTICE.md and LICENSE.
Changes: NumPy RNG/DSP, short one-shot wheee, band-limited PCM conversion.
The recipes are local synthesis, with no network, models or audio devices.
"""
from dataclasses import dataclass, replace
import hashlib
import zlib

import numpy as np

SR = 48000
TAGS = ('alarm', 'greet', 'inquire', 'peck', 'chirp', 'coo', 'wheee',
        'trill', 'yawn', 'whimper', 'giggle', 'mumble', 'snicker', 'tada', 'gag')
VARIANTS = dict.fromkeys(TAGS, 10) | {'greet': 12, 'chirp': 12, 'wheee': 6,
                                      'trill': 8, 'yawn': 8, 'whimper': 8,
                                      'giggle': 8, 'mumble': 8, 'snicker': 8,
                                      'tada': 8, 'gag': 8}
MAX_SECONDS = 2.0


def seed_from_id(identity):
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], 'big')


@dataclass(frozen=True)
class Personality:
    seed: int
    pitch: float
    spread: float
    glide: float
    brightness: float
    tilt: float
    nasal: float
    skew: float
    formant: int
    formant_gain: float
    vibrato_rate: float
    vibrato_depth: float
    jitter: float
    breath: float
    quackiness: float
    am_rate: float
    am_depth: float
    warble_rate: float
    warble_depth: float
    sharpness: float
    speed: float

    @classmethod
    def from_seed(cls, seed):
        r = np.random.Generator(np.random.PCG64(seed))
        register = r.choice([-1., 0., 0., 1.]) + r.uniform(-.4, .4)
        pitch = float(np.clip(r.uniform(160, 380) * 2 ** (register * .45), 110, 620))
        return cls(seed, pitch, r.uniform(.4, 1.2), r.uniform(-1, 1),
                   r.uniform(.05, .55), r.uniform(1.4, 2.8), r.uniform(.1, 1),
                   r.uniform(-1, 1), int(r.integers(1, 6)), r.uniform(0, 1.4),
                   r.uniform(3.5, 9.5), r.uniform(0, .7), r.uniform(.03, .35),
                   r.uniform(0, .3), r.uniform(.2, 1), r.uniform(18, 55),
                   r.uniform(.15, .7), r.uniform(7, 18), r.uniform(0, 1.4),
                   r.uniform(0, 1), r.uniform(.82, 1.22))

    def rng(self, tag, variant):
        seed = (self.seed * 1000003) ^ zlib.crc32(tag.encode()) ^ (variant * 2654435761)
        return np.random.Generator(np.random.PCG64(seed & 0xffffffff))

    def harmonics(self):
        weights = []
        for n in range(1, 8):
            base = n ** -self.tilt
            high = self.brightness * (n / 7) ** 1.5
            nasal = self.nasal * (.6 if n in (2, 3) else 0)
            skew = (self.skew * (.4 if n % 2 == 0 else -.2) if self.skew >= 0
                    else -self.skew * (-.3 if n % 2 == 0 else .4))
            formant = self.formant_gain * base * 1.5 if n == self.formant else 0
            weights.append(max(0., base + high + nasal + skew + formant))
        weights[0] = max(.7, weights[0])
        return weights


def _time(duration):
    return np.arange(max(1, round(duration * SR)), dtype=np.float64) / SR


def _curve(t, points):
    x, y = zip(*points)
    return np.interp(t, x, y)


def _attack(p, duration, snappy):
    return max(.001, duration * (.04 - .037 * p.sharpness * snappy))


def _decay(t, attack, decay):
    return np.minimum(t / max(.0001, attack), 1) * np.exp(-np.maximum(0, t - attack) / decay)


def _bell(t, attack, release):
    return np.minimum(np.minimum(t / attack, 1), np.clip((t[-1] - t) / release, 0, 1))


def _vibrato(t, rate, depth, phase):
    return 2 ** (depth * np.sin(2 * np.pi * rate * t + phase) / 12)


def _voice(p, t, freq, r, am=1., breath=1.):
    vib = _vibrato(t, p.vibrato_rate, p.vibrato_depth, r.uniform(0, 2 * np.pi))
    window = round(64 * SR / 22050)
    wobble = np.convolve(r.standard_normal(len(t)), np.ones(window) / window, 'same')
    phase = 2 * np.pi * np.cumsum(freq * vib * 2 ** (p.jitter * wobble / 12)) / SR
    body = sum(w * np.sin(n * phase) for n, w in enumerate(p.harmonics(), 1))
    depth = p.am_depth * am * p.quackiness
    body *= 1 - depth * (.5 + .5 * np.sin(2 * np.pi * p.am_rate * t))
    if p.breath * breath:
        pink = r.standard_normal(len(t))
        pole, leak = .985 ** (22050 / SR), 0.
        for i, value in enumerate(pink):
            leak = pole * leak + value
            pink[i] = leak
        pink /= np.max(np.abs(pink)) + 1e-9
        body += p.breath * breath * pink
    return body


def _greet_syllable(p, r, duration_scale=1., pitch_scale=1.):
    duration = (.32 + .25 * r.random()) * duration_scale / p.speed
    t = _time(duration)
    f = p.pitch * (.9 + .15 * r.random()) * pitch_scale
    bend = .10 + .15 * p.spread
    freq = _curve(t, [(0, f * (1 - p.glide * bend * .5)),
                      (.18 * duration, f * (1 + p.glide * bend)),
                      (duration, f * (1 - p.glide * bend * .3) * (.92 + .08 * r.random()))])
    return _voice(p, t, freq, r) * _decay(t, _attack(p, duration, .5), duration * .7)


def _chirp_syllable(p, r, f, duration, contour):
    t = _time(duration)
    freq = f * _curve(t, contour) * _vibrato(t, p.warble_rate, p.warble_depth, r.uniform(0, 2 * np.pi))
    soft = replace(p, quackiness=p.quackiness * .2, brightness=p.brightness * .5,
                   formant_gain=p.formant_gain * .5)
    return _voice(soft, t, freq, r, breath=.4) * _decay(t, _attack(p, duration, .7), duration * .55)


def render(tag, seed, variant=0):
    """Return bounded float32 mono at 48 kHz; the same inputs reproduce the voice."""
    if not isinstance(tag, str) or tag not in TAGS:
        raise ValueError('kind must be ' + '/'.join(TAGS))
    if isinstance(variant, bool) or not isinstance(variant, int) or not 0 <= variant < VARIANTS[tag]:
        raise ValueError('invalid sound variant')
    p = Personality.from_seed(seed)
    r = p.rng(tag, variant)
    peak_db = -3.
    if tag == 'greet':
        sig = _greet_syllable(p, r)
        if r.random() < .4:
            gap = np.zeros(int((.05 + .06 * r.random()) / p.speed * SR))
            sig = np.concatenate((sig, gap, _greet_syllable(p, r, .8, .95 + .06 * r.random())))
    elif tag == 'chirp':
        f = p.pitch * (.95 + .75 * r.random())
        shape = variant % 4
        duration = ((.22 + .14 * r.random()) if shape == 2 else
                    (.08 + .05 * r.random()) if shape == 3 else (.10 + .10 * r.random())) / p.speed
        if shape == 0:
            contour = [(0, .88), (.5 * duration, 1.12 + .10 * r.random()), (duration, 1.05)]
        elif shape == 1:
            contour = [(0, 1.12 + .10 * r.random()), (.3 * duration, 1), (duration, .78)]
        elif shape == 2:
            p = replace(p, warble_depth=max(.7, p.warble_depth) * 1.6)
            contour = [(0, 1), (.5 * duration, 1.06), (duration, .94)]
        else:
            contour = [(0, .95), (.4 * duration, 1.10), (duration, .88)]
        sig = _chirp_syllable(p, r, f, duration, contour)
        if shape == 3:
            gap = np.zeros(int((.03 + .03 * r.random()) / p.speed * SR))
            d = duration * .9
            sig = np.concatenate((sig, gap, _chirp_syllable(p, r, f * (.92 + .10 * r.random()), d,
                                  [(0, .95), (.4 * d, 1.10), (d, .88)])))
        peak_db = -6.
    elif tag == 'wheee':
        # A bounded joy call; the upstream held-trigger loop is deliberately shorter here.
        start, loop, end = ((.35 + .1 * r.random()) / p.speed,
                           (.45 + .1 * r.random()) / p.speed, (.35 + .1 * r.random()) / p.speed)
        duration = start + loop + end
        t = _time(duration)
        f, top = p.pitch * (.95 + .1 * r.random()), 1.6 + .5 * p.spread + .25 * r.random()
        freq = _curve(t, [(0, f * .85), (.15 * start, f), (start, f * top),
                          (start + loop, f * top), (start + loop + .25 * end, f * top * 1.04),
                          (duration, f * .60)])
        swell = _curve(t, [(0, .15), (start, 1), (duration, 1)])
        freq *= 2 ** (.5 * swell * np.sin(2 * np.pi * (4.5 + 3 * r.random()) * t) / 12)
        env = _curve(t, [(0, 0), (min(.06, .5 * start), 1), (start + loop + .4 * end, 1), (duration, 0)])
        joy = replace(p, vibrato_depth=p.vibrato_depth * .5, quackiness=p.quackiness * .5)
        sig = _voice(joy, t, freq, r, am=.5, breath=.5) * env
        peak_db = -4.
    elif tag == 'trill':
        dur = (.36 + .22 * r.random()) / p.speed
        t = _time(dur)
        f = p.pitch * (.78 + .16 * r.random())
        freq = _curve(t, [(0, f * .96), (.4 * dur, f * 1.06), (dur, f * .98)])
        trill_p = replace(p, warble_rate=max(16., p.warble_rate * 1.4),
                          warble_depth=max(.9, p.warble_depth * 1.3),
                          quackiness=p.quackiness * .35, brightness=p.brightness * .55)
        freq *= _vibrato(t, trill_p.warble_rate, trill_p.warble_depth, r.uniform(0, 2 * np.pi))
        sig = _voice(trill_p, t, freq, r, am=.45, breath=.55) * _bell(t, dur * .14, dur * .24)
        peak_db = -5.
    elif tag == 'yawn':
        dur = (.65 + .35 * r.random()) / p.speed
        t = _time(dur)
        f = p.pitch * (.68 + .14 * r.random())
        freq = _curve(t, [(0, f * 1.15), (.22 * dur, f * 1.24), (.70 * dur, f * .78), (dur, f * .62)])
        yawn_p = replace(p, breath=max(.22, p.breath + .16), quackiness=p.quackiness * .22,
                         brightness=p.brightness * .35, vibrato_depth=p.vibrato_depth * .45)
        sig = _voice(yawn_p, t, freq, r, am=.2, breath=1.1) * _bell(t, dur * .20, dur * .35)
        peak_db = -6.
    elif tag == 'whimper':
        dur = (.28 + .16 * r.random()) / p.speed
        t = _time(dur)
        f = p.pitch * (.86 + .16 * r.random())
        freq = _curve(t, [(0, f * 1.06), (.35 * dur, f * .95), (dur, f * .72)])
        w_p = replace(p, nasal=min(1.0, p.nasal + .25), quackiness=p.quackiness * .45,
                      vibrato_rate=max(6.0, p.vibrato_rate), vibrato_depth=max(.45, p.vibrato_depth))
        sig = _voice(w_p, t, freq, r, am=.35, breath=.6) * _bell(t, dur * .12, dur * .32)
        peak_db = -5.
    elif tag == 'giggle':
        notes = 3 if r.random() < .7 else 4
        parts = []
        base_f = p.pitch * (1.05 + .22 * r.random())
        for k in range(notes):
            d = (.075 + .035 * r.random()) / p.speed
            fk = base_f * (1.0 + .08 * (k % 2) + .05 * r.random())
            parts.append(_chirp_syllable(p, r, fk, d, [(0, .92), (.45 * d, 1.16), (d, .96)]))
            if k < notes - 1:
                parts.append(np.zeros(int((.035 + .025 * r.random()) / p.speed * SR)))
        sig = np.concatenate(parts)
        peak_db = -4.5
    elif tag == 'mumble':
        notes = 2 if r.random() < .6 else 3
        parts = []
        base_f = p.pitch * (.55 + .15 * r.random())
        m_p = replace(p, brightness=p.brightness * .35, quackiness=p.quackiness * .4,
                      breath=max(.10, p.breath))
        for k in range(notes):
            d = (.10 + .06 * r.random()) / p.speed
            tk = _time(d)
            fk = base_f * (.94 + .12 * r.random())
            freq_k = _curve(tk, [(0, fk * .96), (.5 * d, fk * 1.04), (d, fk * .92)])
            parts.append(_voice(m_p, tk, freq_k, r, am=.25, breath=.6) * _bell(tk, d * .18, d * .28))
            if k < notes - 1:
                parts.append(np.zeros(int((.045 + .035 * r.random()) / p.speed * SR)))
        sig = np.concatenate(parts)
        peak_db = -7.
    elif tag == 'snicker':
        notes = 3 if r.random() < .5 else 4
        parts = []
        base_f = p.pitch * (.76 + .16 * r.random())
        steps = (1.00, 1.09, .97, .88)
        snk_p = replace(p, nasal=min(1.0, p.nasal + .35), quackiness=min(1.0, p.quackiness + .25),
                        brightness=p.brightness * .85, breath=max(.14, p.breath + .08))
        for k in range(notes):
            is_last = (k == notes - 1)
            d = ((.12 + .05 * r.random()) if is_last else (.065 + .025 * r.random())) / p.speed
            tk = _time(d)
            fk = base_f * steps[k % len(steps)] * (.96 + .08 * r.random())
            end_mul = .76 if is_last else .92
            freq_k = _curve(tk, [(0, fk * 1.04), (.35 * d, fk * 1.12), (d, fk * end_mul)])
            env_k = _decay(tk, _attack(snk_p, d, .8), d * (.55 if is_last else .42))
            parts.append(_voice(snk_p, tk, freq_k, r, am=.6, breath=1.1 if is_last else .7) * env_k)
            if not is_last:
                parts.append(np.zeros(int((.045 + .03 * r.random()) / p.speed * SR)))
        sig = np.concatenate(parts)
        peak_db = -4.5
    elif tag == 'tada':
        # Reversed two-note fanfare ("ta-da!"): high crisp "ta" followed by a lower steady "da~".
        ta_f = p.pitch * (1.22 + .08 * r.random())
        proud_p = replace(p, brightness=min(.75, p.brightness + .22),
                          quackiness=min(1.0, p.quackiness * .70 + .15),
                          sharpness=max(.65, p.sharpness))
        d1 = (.090 + .02 * r.random()) / p.speed
        t1 = _time(d1)
        f1 = _curve(t1, [(0, ta_f * .98), (.35 * d1, ta_f * 1.03), (d1, ta_f)])
        n1 = _voice(proud_p, t1, f1, r, am=.40, breath=.35) * _decay(t1, _attack(proud_p, d1, .9), d1 * .72)
        gap = np.zeros(int((.045 + .015 * r.random()) / p.speed * SR))
        d2 = (.48 + .10 * r.random()) / p.speed
        t2 = _time(d2)
        da_f = ta_f * 0.64  # lower steady drop for "da~"
        flat_p = replace(proud_p, vibrato_depth=0.0, jitter=proud_p.jitter * .3)
        f2 = np.full_like(t2, da_f)
        n2 = _voice(flat_p, t2, f2, r, am=.40, breath=.30) * _decay(t2, _attack(flat_p, d2, .85), d2 * .75)
        sig = np.concatenate((n1, gap, n2))
        peak_db = -3.5
    elif tag == 'gag':
        # Disgusted / gagging retch ("yue-ugh!"): low nasal throaty wobble + breathy drop.
        dur = (.38 + .14 * r.random()) / p.speed
        t = _time(dur)
        f = p.pitch * (.54 + .10 * r.random())
        freq = _curve(t, [(0, f * 1.18), (.18 * dur, f * 1.32), (.52 * dur, f * .92), (dur, f * .68)])
        gag_p = replace(p, nasal=1.0, quackiness=min(1.0, p.quackiness + .40),
                        brightness=p.brightness * .55, am_rate=max(26., p.am_rate),
                        am_depth=max(.65, p.am_depth), vibrato_rate=max(11., p.vibrato_rate * 1.5),
                        vibrato_depth=max(.75, p.vibrato_depth * 1.4), breath=max(.28, p.breath + .20))
        sig = _voice(gag_p, t, freq, r, am=1.0, breath=1.3) * _bell(t, dur * .08, dur * .26)
        peak_db = -4.0
    else:
        duration = dict(alarm=(.20, .12), inquire=(.42, .25), peck=(.16, .12), coo=(.85, .55))[tag]
        duration = (duration[0] + duration[1] * r.random()) / p.speed
        t = _time(duration)
        if tag == 'alarm':
            f = p.pitch * (1.25 + .35 * p.spread) * (.94 + .12 * r.random())
            freq = _curve(t, [(0, f), (.05 * duration, f * (1.15 + .25 * p.spread + .10 * r.random())),
                              (duration, f * (.75 + .20 * (1 - p.spread)))])
            env = _decay(t, _attack(p, duration, 1), duration * (.40 + .20 * r.random()))
            sig = (_voice(p, t, freq, r, am=.5) + (.04 + .10 * p.brightness) * r.standard_normal(len(t))) * env
        elif tag == 'inquire':
            f = p.pitch * (.88 + .10 * r.random())
            rise = 1.15 + .50 * p.spread + .20 * max(0, p.glide) + .10 * r.random()
            freq = _curve(t, [(0, f * .92), (.30 * duration, f * .95), (duration, f * rise)])
            sig = _voice(p, t, freq, r, am=.6) * _bell(t, duration * (.06 + .10 * (1 - p.sharpness)), duration * .32)
        elif tag == 'peck':
            f = p.pitch * (.45 + .20 * r.random())
            freq = _curve(t, [(0, f * 1.5), (.04 * duration, f), (duration, f * .80)])
            sig = _voice(p, t, freq, r, am=.3, breath=.5) * _decay(t, _attack(p, duration, 1), duration * .35)
            length = int((.003 + .006 * p.sharpness) * SR)
            sig[:length] += (.4 + .4 * p.sharpness) * r.uniform(-1, 1, length) * (1 - np.arange(length) / length) ** 2
        else:
            f = p.pitch * (.42 + .15 * (1 - p.sharpness)) * (.94 + .12 * r.random())
            freq = _curve(t, [(0, f * .94), (.5 * duration, f * (1 + .05 * r.random() + .04 * p.glide)),
                              (duration, f * .90)])
            soft = replace(p, breath=max(.12, p.breath) + .10, quackiness=p.quackiness * .25,
                           am_rate=p.am_rate * .30, vibrato_rate=p.vibrato_rate * .45,
                           vibrato_depth=p.vibrato_depth * .7)
            sig = _voice(soft, t, freq, r) * _bell(t, duration * (.18 + .10 * (1 - p.sharpness)), duration * .30)
            peak_db = -5.
    if len(sig) > MAX_SECONDS * SR or not np.isfinite(sig).all():
        raise ValueError('invalid synthesized audio')
    # Fade both edges to suppress hard cuts (including peck's transient).
    edge = min(round(.003 * SR), len(sig) // 2)
    sig[:edge] *= np.linspace(0, 1, edge)
    sig[-edge:] *= np.linspace(1, 0, edge)
    sig *= 10 ** (peak_db / 20) / (np.max(np.abs(sig)) + 1e-9)
    return sig.astype(np.float32)


def pcm16(samples, rate, headroom_db=0):
    """Low-pass before resampling, then reserve headroom for the product output gain."""
    if rate not in (8000, 16000, 24000, 48000):
        raise ValueError('unsupported sound output rate')
    if not 0 <= headroom_db <= 18:
        raise ValueError('invalid sound headroom')
    if rate != SR:
        n = np.arange(-96, 97)
        cutoff = .45 * rate / SR
        kernel = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(len(n))
        samples = np.convolve(samples, kernel / kernel.sum(), 'same')[::SR // rate]
    # Filtering can overshoot; normalization prevents downstream gain from clipping.
    limit = 10 ** (-3 / 20)
    samples = samples * min(1., limit / (np.max(np.abs(samples)) + 1e-9))
    return np.clip(samples * 10 ** (-headroom_db / 20) * 32767, -32768, 32767).astype('<i2').tobytes()
