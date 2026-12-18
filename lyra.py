#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lyra — an air harp and piano you play with your hands in front of your webcam.

    python lyra.py                  full screen, default camera
    python lyra.py --windowed       run in a window
    python lyra.py --camera 1       use another camera (or a video file path)
    python lyra.py --ratio 9:16     start with a portrait canvas (any a:b works)

Gestures
    Draw a string   pinch thumb + index on BOTH hands, pull apart, release.
                    Longer strings sound lower (half the length = one octave up).
    Play            sweep any fingertip across a string, or touch a piano key.
    Open a piano    make an "L" with thumb + index on BOTH hands to frame a
                    rectangle, and hold still for a moment.
    Clear           close one hand into a fist, then open it again.

Keys
    R record / stop     Space clear     Z undo          T tuning
    1-5 canvas ratio    H guide         F11 full screen D finger dots
    F3 stats            Esc quit

All of the program is in this one file. Third-party packages: requirements.txt.
On first run two small hand / face tracking models are downloaded once into a
"lyra_models" folder next to this file.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import importlib.util
import itertools
import math
import os
import queue
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import wave
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")
os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")


def _require_packages():
    need = (("numpy", "numpy"), ("cv2", "opencv-contrib-python"),
            ("pygame", "pygame-ce"), ("mediapipe", "mediapipe"))
    missing = [pip for mod, pip in need if importlib.util.find_spec(mod) is None]
    if missing:
        print("Lyra needs a few packages that are not installed: " + ", ".join(missing))
        print("Install them with: python -m pip install -r requirements.txt")
        sys.exit(1)


_require_packages()

import numpy as np  # noqa: E402
import cv2          # noqa: E402
import pygame       # noqa: E402


# Settings you may want to tweak
APP_NAME = "Lyra"

# Canvas shapes offered in the top bar: (label, width / height). None = fill the screen.
RATIOS = [("Full", None), ("16:9", 16 / 9), ("9:16", 9 / 16), ("4:3", 4 / 3), ("1:1", 1.0)]

# Harp tunings: pitch classes (0=C) a string may snap to. None = no snapping.
TUNINGS = [
    ("Pentatonic", (0, 2, 4, 7, 9)),
    ("Major", (0, 2, 4, 5, 7, 9, 11)),
    ("Chromatic", tuple(range(12))),
    ("Pure ratio", None),
]

HARP_FULL_FREQ = 110.0          # pitch of a string as long as the canvas diagonal (A2)
HARP_MIN_FRAC = 1.0 / 16.0      # shortest string, as a fraction of the diagonal (A6)
HARP_LO, HARP_HI = 45, 93       # the same range as MIDI note numbers
PIANO_LO, PIANO_HI = 36, 96     # C2..C7
PLAY_FINGERS = (4, 8, 12, 16, 20)  # fingertips that pluck and press

PINCH_ON, PINCH_FIRM, PINCH_OFF = 0.22, 0.25, 0.32  # thumb-index gap / hand size
FRAME_HOLD = 0.9                # seconds to hold the rectangle gesture
PIANO_MIN_NOTE = 0.45           # a key always rings at least this long
PIANO_RELEASE = 0.35            # damper fade once the finger leaves the key

SAMPLE_RATE = 48000
MASTER_GAIN = 0.55

REC_FPS, REC_CRF, REC_PRESET, REC_AUDIO_KBPS = 30, 17, "veryfast", 256
RENDER_SHORT, RENDER_LONG = 1080, 1920  # picture size (short side, cap for long side)

MODEL_URLS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
}

TIPS = (4, 8, 12, 16, 20)
FINGER_CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
HAND_BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
    377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)
NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
WHITE_PC = (0, 2, 4, 5, 7, 9, 11)

SHIFT = 4       # sub-pixel bits used for anti-aliased drawing
ONE = 1 << SHIFT


# Small helpers
def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def lerp(a, b, t):
    return a + (b - a) * t


def ease_out(t):
    t = clamp(t, 0.0, 1.0)
    return 1.0 - (1.0 - t) ** 3


def approach(cur, target, dt, speed):
    """Frame-rate independent exponential smoothing."""
    return target + (cur - target) * math.exp(-dt * speed)


def fx(v):
    return int(round(v * ONE))


def fpt(p):
    return (int(round(float(p[0]) * ONE)), int(round(float(p[1]) * ONE)))


def midi_name(m):
    m = int(m)
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def tune(freq, scale):
    """Snap a frequency to a tuning. Returns (cents relative to A4, label)."""
    freq = clamp(freq, HARP_FULL_FREQ, HARP_FULL_FREQ / HARP_MIN_FRAC)
    mf = 69.0 + 12.0 * math.log2(freq / 440.0)
    if scale is None:
        cents = int(round((mf - 69.0) * 20.0)) * 5
        near = int(round(mf))
        off = cents - (near - 69) * 100
        return cents, midi_name(near) + (f" {off:+d}c" if off else "")
    best = None
    for m in range(int(mf) - 7, int(mf) + 8):
        if m % 12 in scale and HARP_LO <= m <= HARP_HI:
            if best is None or abs(m - mf) < abs(best - mf):
                best = m
    if best is None:
        best = int(clamp(round(mf), HARP_LO, HARP_HI))
    return (best - 69) * 100, midi_name(best)


_PITCH_STOPS = (
    (0.0, (255, 184, 100)),
    (0.36, (255, 230, 180)),
    (0.68, (130, 224, 255)),
    (1.0, (200, 166, 255)),
)


def pitch_color(cents):
    """BGR colour for a pitch: warm gold for low notes, aqua, then lavender for high ones."""
    p = clamp((cents + 3300.0) / 6000.0, 0.0, 1.0)
    for (p0, c0), (p1, c1) in zip(_PITCH_STOPS, _PITCH_STOPS[1:]):
        if p <= p1:
            t = (p - p0) / (p1 - p0)
            return (lerp(c0[2], c1[2], t), lerp(c0[1], c1[1], t), lerp(c0[0], c1[0], t))
    c = _PITCH_STOPS[-1][1]
    return (c[2], c[1], c[0])


def fmt_time(seconds):
    s = int(max(0, seconds))
    return f"{s // 60}:{s % 60:02d}"


def reveal_in_folder(path):
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(Path(path).parent)])
    except Exception:
        pass


# Sound synthesis (no sample files: every note is computed with numpy)
class Synth:
    """Additive synthesis of a plucked harp string and of a piano tone, with a small hall reverb."""

    def __init__(self, sr=SAMPLE_RATE):
        self.sr = sr
        self._lock = threading.Lock()
        self._ir = self._impulse_response()
        self._ir_fft = {}

    def _impulse_response(self):
        sr = self.sr
        n = int(sr * 1.4)
        t = np.arange(n) / sr
        rng = np.random.default_rng(20240501)
        lowpass = 1.0 / (1.0 + (np.fft.rfftfreq(n, 1.0 / sr) / 2400.0) ** 2)
        ir = np.zeros((2, n))
        for c in range(2):
            noise = rng.standard_normal(n)
            dark = np.fft.irfft(np.fft.rfft(noise) * lowpass, n)
            dark /= dark.std() + 1e-12
            tail = 0.5 * noise * np.exp(-t / 0.08) + dark * np.exp(-t / 0.26)
            tail *= np.minimum(1.0, t / 0.025)
            for delay, gain in ((0.011, 0.9), (0.019, -0.7), (0.027, 0.55), (0.037, -0.4)):
                tail[int((delay + 0.0023 * c) * sr)] += gain * 6.0
            ir[c] = tail
        ir /= np.sqrt((ir ** 2).sum(axis=1, keepdims=True))
        return ir

    def _reverb(self, left, right, wet):
        n_ir = self._ir.shape[1]
        n = len(left)
        n_out = n + n_ir - 1
        nfft = 1 << (n_out - 1).bit_length()
        with self._lock:
            ir_f = self._ir_fft.get(nfft)
            if ir_f is None:
                ir_f = np.fft.rfft(self._ir, nfft, axis=1)
                self._ir_fft[nfft] = ir_f
        spectrum = np.fft.rfft(0.5 * (left + right), nfft)
        wet_sig = np.fft.irfft(spectrum[None, :] * ir_f, nfft, axis=1)[:, :n_out]
        out = np.zeros((n_out, 2))
        out[:n, 0] = left
        out[:n, 1] = right
        out += wet * wet_sig.T
        return out

    def _finish(self, out, gain):
        out = out / (np.abs(out).max() + 1e-12)
        loud = np.nonzero(np.abs(out).max(axis=1) > 2e-4)[0]
        end = min(len(out), (int(loud[-1]) if len(loud) else 0) + int(0.02 * self.sr) + 1)
        out = out[:end]
        nf = min(len(out), int(0.03 * self.sr))
        out[-nf:] *= np.linspace(1.0, 0.0, nf)[:, None]
        return np.ascontiguousarray((out * (0.92 * min(1.0, gain) * 32767.0)).astype(np.int16))

    def _noise_burst(self, rng, n, short, long):
        noise = rng.standard_normal(n)
        return (
            np.convolve(noise, np.ones(short) / short, "same")
            - np.convolve(noise, np.ones(long) / long, "same")
        )

    def harp(self, freq):
        """A plucked harp string: mellow 1/k^1.5 spectrum, high partials dying first."""
        sr = self.sr
        tau1 = float(np.clip(1.15 * (261.63 / freq) ** 0.5, 0.35, 1.9))
        n = int(float(np.clip(5.0 * tau1, 1.6, 6.0)) * sr)
        t = np.arange(n) / sr
        x = np.zeros(n)
        rng = np.random.default_rng(int(freq * 100) % (2 ** 31))
        pluck_pos = 0.41
        inharm = 4e-5 * (freq / 220.0)
        for k in range(1, int(min(36, 0.45 * sr / freq)) + 1):
            fk = k * freq * math.sqrt((1.0 + inharm * k * k) / (1.0 + inharm))
            a = math.sin(math.pi * k * pluck_pos) / k ** 1.5 / (1.0 + (fk / 5200.0) ** 2)
            if abs(a) < 2e-4:
                continue
            tau = tau1 / (1.0 + 0.24 * (k - 1) + 0.03 * (k - 1) ** 2)
            nk = min(n, int(tau * 7.5 * sr))
            tt = t[:nk]
            x[:nk] += a * np.exp(-tt / tau) * np.sin(2.0 * math.pi * fk * tt + rng.uniform(0.0, 0.4))
        x /= np.abs(x).max() + 1e-12
        nb = int(0.03 * sr)
        tb = t[:nb]
        x[:nb] += 0.09 * self._noise_burst(rng, nb, 6, 48) * np.exp(-tb / 0.006)  # finger noise
        x[:nb] += 0.06 * np.sin(2.0 * math.pi * 150.0 * tb) * np.exp(-tb / 0.02)  # soundboard
        na = int(0.0015 * sr)
        x[:na] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, na))
        gain = float(np.clip((freq / 440.0) ** -0.18, 0.72, 1.0))
        return self._finish(self._reverb(x, x, 0.30), gain)

    def piano(self, midi):
        """A piano tone: stretched partials, hammer-shaped spectrum, two detuned strings."""
        sr = self.sr
        f0 = 440.0 * 2.0 ** ((midi - 69.0) / 12.0)
        pos = clamp((midi - 36.0) / 60.0, 0.0, 1.0)
        tau1 = 2.0 * 2.0 ** (-(midi - 36.0) / 20.0)
        n = int(float(np.clip(4.6 * tau1 + 0.4, 1.4, 6.0)) * sr)
        t = np.arange(n) / sr
        x = np.zeros(n)
        rng = np.random.default_rng(int(midi * 977) % (2 ** 31))
        inharm = 1.0e-4 * 2.0 ** ((midi - 36.0) / 9.3)
        slope = 0.75 + 0.9 * pos
        cutoff = 2500.0 + 3500.0 * pos
        for k in range(1, 49):
            fk = k * f0 * math.sqrt((1.0 + inharm * k * k) / (1.0 + inharm))  # fundamental stays in tune
            if fk > 0.45 * sr:
                break
            a = (abs(math.sin(math.pi * k / 8.3)) + 0.08) / k ** slope / (1.0 + (fk / cutoff) ** 3)
            if a < 1.5e-4:
                continue
            tau = tau1 / (1.0 + 0.14 * (k - 1) + 0.012 * (k - 1) ** 2)
            nk = min(n, int(tau * 7.5 * sr))
            tt = t[:nk]
            x[:nk] += a * np.exp(-tt / tau) * np.sin(2.0 * math.pi * fk * tt + rng.uniform(0.0, 6.283))
        x *= 1.0 + 0.9 * np.exp(-t / (0.30 * tau1 + 0.03))  # brighter, louder "prompt" sound
        x /= np.abs(x).max() + 1e-12
        idx = np.arange(n)
        second = np.interp(idx * 1.0007, idx, x, right=0.0)  # second string, ~1 cent sharp
        delay = int(0.0011 * sr)
        second = np.concatenate([np.zeros(delay), second[:-delay]])
        left = 0.60 * x + 0.40 * second
        right = 0.40 * x + 0.60 * second
        nb = int(0.06 * sr)
        tb = t[:nb]
        knock = (
            0.09 * self._noise_burst(rng, nb, 10, 90) * np.exp(-tb / 0.010)
            + 0.07 * np.sin(2.0 * math.pi * (95.0 + 60.0 * pos) * tb) * np.exp(-tb / 0.035)
        )
        left[:nb] += knock * (1.0 - 0.5 * pos)
        right[:nb] += knock * (1.0 - 0.5 * pos)
        na = int(0.0025 * sr)
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, na))
        left[:na] *= ramp
        right[:na] *= ramp
        gain = float(np.clip(10.0 ** ((60.0 - midi) * 0.006), 0.75, 1.0))
        return self._finish(self._reverb(left, right, 0.17), gain)


class SampleBank:
    """Synthesises notes on background threads and hands them out as playable sounds."""

    def __init__(self, audio_ok, workers=None):
        self.synth = Synth()
        self.audio_ok = audio_ok
        self._arrays = {}
        self._sounds = {}
        self._pending = set()
        self._queue = queue.PriorityQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._warm = set()
        n = workers or max(2, min(6, (os.cpu_count() or 4) // 2))
        for _ in range(n):
            threading.Thread(target=self._work, daemon=True).start()

    def request(self, kind, cents, priority=5, warm=False):
        key = (kind, int(cents))
        with self._lock:
            if warm:
                self._warm.add(key)
            if key in self._arrays:
                return
            if key in self._pending and priority > 0:
                return
            self._pending.add(key)
            self._queue.put((priority, next(self._seq), key))

    def _work(self):
        while True:
            _, _, key = self._queue.get()
            with self._lock:
                if key in self._arrays:
                    continue
            arr = None
            try:
                kind, cents = key
                if kind == "harp":
                    arr = self.synth.harp(440.0 * 2.0 ** (cents / 1200.0))
                else:
                    arr = self.synth.piano(69.0 + cents / 100.0)
            except Exception:
                traceback.print_exc()
            with self._lock:
                if arr is not None:
                    self._arrays[key] = arr
                self._pending.discard(key)

    def warm_progress(self):
        with self._lock:
            if not self._warm:
                return 1.0
            return sum(1 for k in self._warm if k in self._arrays) / len(self._warm)

    def get(self, kind, cents):
        """Returns (pygame Sound or None, int16 array or None). Main thread only."""
        key = (kind, int(cents))
        arr = self._arrays.get(key)
        if arr is None:
            self.request(kind, cents, priority=0)
            return None, None
        snd = self._sounds.get(key)
        if snd is None and self.audio_ok:
            try:
                snd = pygame.mixer.Sound(buffer=arr)
                self._sounds[key] = snd
            except Exception:
                snd = None
        return snd, arr


# Audio playback (pygame mixer) + a log of every note for the recording
class Voice:
    __slots__ = ("t", "arr", "gl", "gr", "t_off", "fade", "channel", "sound")

    def __init__(self, t, arr, gl, gr):
        self.t, self.arr, self.gl, self.gr = t, arr, gl, gr
        self.t_off = None
        self.fade = 0.0
        self.channel = None
        self.sound = None


class AudioEngine:
    def __init__(self):
        self.ok = False
        self.error = None
        self.voices = collections.deque()
        self.keep_from = None  # while recording: keep every voice since this time
        try:
            pygame.mixer.init(frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512, allowedchanges=0)
            pygame.mixer.set_num_channels(64)
            self.ok = True
        except Exception as exc:
            # no sound device: the app still runs, silently
            self.error = str(exc)

    def play(self, snd, arr, vol, pan=0.0):
        now = time.perf_counter()
        gl = vol * MASTER_GAIN * (1.0 - max(0.0, pan) * 0.55)
        gr = vol * MASTER_GAIN * (1.0 + min(0.0, pan) * 0.55)
        voice = Voice(now, arr, gl, gr)
        if self.ok and snd is not None:
            try:
                ch = pygame.mixer.find_channel(True)
                if ch is not None:
                    ch.play(snd)
                    ch.set_volume(gl, gr)
                    voice.channel, voice.sound = ch, snd
            except Exception:
                pass
        self.voices.append(voice)
        limit = (self.keep_from - 8.0) if self.keep_from is not None else now - 12.0
        while self.voices and self.voices[0].t < limit:
            self.voices.popleft()
        return voice

    def release(self, voice, fade=0.3):
        if voice is None or voice.t_off is not None:
            return
        voice.t_off = time.perf_counter()
        voice.fade = fade
        ch = voice.channel
        try:
            if ch is not None and ch.get_sound() is voice.sound:
                ch.fadeout(int(fade * 1000))
        except Exception:
            pass

    def release_all(self, fade=0.4):
        now = time.perf_counter()
        for v in self.voices:
            if v.t_off is None:
                v.t_off, v.fade = now, fade
        if self.ok:
            try:
                pygame.mixer.fadeout(int(fade * 1000))
            except Exception:
                pass

    def snapshot(self):
        return list(self.voices)


def render_mix(voices, t0, duration, sr=SAMPLE_RATE):
    """Re-create exactly what was played between t0 and t0 + duration as a clean stereo mix."""
    n = int(duration * sr) + 1
    mix = np.zeros((n, 2), np.float32)
    for v in voices:
        if v.arr is None:
            continue
        start = int(round((v.t - t0) * sr))
        a0, s0 = max(0, -start), max(0, start)
        length = min(len(v.arr) - a0, n - s0)
        if length <= 0:
            continue
        seg = v.arr[a0:a0 + length].astype(np.float32)
        seg[:, 0] *= v.gl / 32768.0
        seg[:, 1] *= v.gr / 32768.0
        if v.t_off is not None:
            o = int(round((v.t_off - v.t) * sr)) - a0
            f = max(1, int(v.fade * sr))
            if o < length:
                o = max(0, o)
                e = min(length, o + f)
                if e > o:
                    seg[o:e] *= np.linspace(1.0, 1.0 - (e - o) / f, e - o, dtype=np.float32)[:, None]
                seg[e:] = 0.0
        mix[s0:s0 + length] += seg
    peak = float(np.abs(mix).max()) if n else 0.0
    if peak > 0.89:
        mix *= 0.89 / peak
    return mix


def write_wav(path, mix, sr=SAMPLE_RATE):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(mix, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())


# Recording: H.264 video of the canvas + the rendered audio, muxed into an MP4
def find_ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def default_output_dir():
    home = Path.home()
    for name in ("Videos", "Movies"):
        if (home / name).is_dir():
            return home / name / APP_NAME
    return home / APP_NAME


class Recorder:
    def __init__(self, out_dir, audio):
        self.out_dir = Path(out_dir) if out_dir else default_output_dir()
        self.audio = audio
        self.ffmpeg = find_ffmpeg()
        self.active = False
        self.saving = False
        self.result = None  # (path or None, error text or None) once saved
        self.t0 = 0.0
        self.frames = 0
        self.dropped = 0
        self._thread = None
        self._no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    @property
    def elapsed(self):
        return time.perf_counter() - self.t0 if self.active else 0.0

    def start(self, w, h):
        self.w, self.h = w - (w % 2), h - (h % 2)
        self.tmp = Path(tempfile.mkdtemp(prefix="lyra_rec_"))
        self.tmp_video = self.tmp / "video.mp4"
        self.q = queue.Queue(maxsize=8)
        self.frames = 0
        self.dropped = 0
        self.error = None
        self.proc = None
        self.writer = None
        if self.ffmpeg:
            cmd = [
                self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{self.w}x{self.h}",
                "-r", str(REC_FPS), "-i", "-", "-an",
                "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
                       "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709",
                "-c:v", "libx264", "-preset", REC_PRESET, "-crf", str(REC_CRF),
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart", str(self.tmp_video),
            ]
            self._log = open(self.tmp / "ffmpeg.log", "wb")
            self.proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=self._log, creationflags=self._no_window,
            )
        else:
            # fallback: OpenCV writer (video only) + a separate WAV
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(self.tmp_video), fourcc, REC_FPS, (self.w, self.h))
        self.t0 = time.perf_counter()
        self.audio.keep_from = self.t0
        self.result = None
        self._thread = threading.Thread(target=self._write_loop, daemon=True)
        self.active = True
        self._thread.start()

    def add_frame(self, frame):
        """Called once per rendered picture; keeps the video at a constant frame rate."""
        if not self.active:
            return
        target = int((time.perf_counter() - self.t0) * REC_FPS) + 1
        reps = target - self.frames
        if reps <= 0:
            return
        try:
            self.q.put_nowait((frame[:self.h, :self.w].tobytes(), reps))
        except queue.Full:
            self.dropped += 1
            return
        self.frames = target

    def _write_loop(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    break
                buf, reps = item
                if self.proc is not None:
                    for _ in range(reps):
                        self.proc.stdin.write(buf)
                else:
                    img = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
                    for _ in range(reps):
                        self.writer.write(img)
        except Exception as exc:
            self.error = f"video encoder stopped: {exc}"
            while True:
                # keep draining so the main thread never blocks
                if self.q.get() is None:
                    break

    def stop(self):
        if not self.active:
            return
        self.active = False
        self.saving = True
        duration = self.frames / REC_FPS
        voices = self.audio.snapshot()
        self.audio.keep_from = None
        threading.Thread(target=self._finalize, args=(voices, duration), daemon=True).start()

    def _finalize(self, voices, duration):
        path, error = None, None
        try:
            self.q.put(None)
            self._thread.join()
            if self.proc is not None:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
                self.proc.wait(timeout=300)
                self._log.close()
            elif self.writer is not None:
                self.writer.release()
            if self.error:
                raise RuntimeError(self.error)
            self.out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now().strftime("%Y-%m-%d at %H.%M.%S")
            out = self.out_dir / f"{APP_NAME} {stamp}.mp4"
            wav = self.tmp / "audio.wav"
            write_wav(wav, render_mix(voices, self.t0, duration))
            if self.proc is not None:
                if self.proc.returncode != 0:
                    raise RuntimeError("ffmpeg could not encode the video")
                cmd = [
                    self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(self.tmp_video), "-i", str(wav), "-c:v", "copy",
                    "-c:a", "aac", "-b:a", f"{REC_AUDIO_KBPS}k", "-movflags", "+faststart", str(out),
                ]
                done = subprocess.run(
                    cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    creationflags=self._no_window,
                )
                if done.returncode != 0:
                    raise RuntimeError(done.stderr.decode("utf-8", "replace")[-300:])
            else:
                shutil.move(str(self.tmp_video), str(out))
                shutil.move(str(wav), str(out.with_suffix(".wav")))
            path = out
        except Exception as exc:
            error = str(exc) or exc.__class__.__name__
        finally:
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.result = (path, error)
            self.saving = False


# Camera (its own thread, always holding the newest frame)
class Camera:
    def __init__(self, source="0", width=1280, height=720, fps=30):
        self.source, self.width, self.height, self.fps = str(source), width, height, fps
        self.frame = None
        self.seq = 0
        self.t = 0.0
        self.error = None
        self.info = ""
        self.is_file = not self.source.isdigit()
        self.running = True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _open(self):
        if self.is_file:
            cap = cv2.VideoCapture(self.source)
            if cap.isOpened():
                self.info = "file"
                return cap
            return None
        index = int(self.source)
        if sys.platform == "win32":
            backends = [
                ("DirectShow", getattr(cv2, "CAP_DSHOW", 0)),
                ("Media Foundation", getattr(cv2, "CAP_MSMF", 0)),
                ("default", 0),
            ]
        else:
            backends = [("default", 0)]
        for name, backend in backends:
            for mjpg in (True, False):
                try:
                    cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
                    if not cap.isOpened():
                        cap.release()
                        break
                    if mjpg:
                        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    cap.set(cv2.CAP_PROP_FPS, self.fps)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    ok, frame = False, None
                    for _ in range(4):
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size and frame.max() > 0:
                            break
                    if ok and frame is not None and frame.size:
                        self.info = f"{name} {frame.shape[1]}x{frame.shape[0]}"
                        return cap
                    cap.release()
                except Exception:
                    pass
        return None

    def _run(self):
        cap = self._open()
        if cap is None:
            self.error = (
                "No camera found. Close other apps that use the camera "
                "(Teams, Zoom, browser tabs) and check camera privacy settings."
            )
            return
        file_dt = 1.0 / max(1.0, cap.get(cv2.CAP_PROP_FPS) or 30.0) if self.is_file else 0.0
        fails = 0
        while self.running:
            t_loop = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                if self.is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                fails += 1
                if fails > 90:
                    self.error = "The camera stopped sending pictures."
                    break
                time.sleep(0.01)
                continue
            fails = 0
            with self.cond:
                self.frame, self.t = frame, time.perf_counter()
                self.seq += 1
                self.cond.notify_all()
            if self.is_file:
                time.sleep(max(0.0, file_dt - (time.perf_counter() - t_loop)))
        cap.release()

    def read(self, last_seq, timeout=0.25):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout)
            if self.seq == last_seq or self.frame is None:
                return None, last_seq, 0.0
            return self.frame, self.seq, self.t

    def close(self):
        self.running = False
        self.thread.join(timeout=2.0)


# Hand + face tracking (MediaPipe Tasks), on its own thread
def model_dirs():
    return [Path(__file__).resolve().parent / "lyra_models", Path.home() / ".lyra" / "models"]


def ensure_model(name, status):
    for d in model_dirs():
        p = d / name
        if p.is_file() and p.stat().st_size > 200_000:
            return p
    url, last = MODEL_URLS[name], None
    for d in model_dirs():
        try:
            d.mkdir(parents=True, exist_ok=True)
            part = d / (name + ".part")
            status("Downloading tracking model (first run only)")
            with urllib.request.urlopen(url, timeout=45, context=ssl.create_default_context()) as r, \
                    open(part, "wb") as f:
                shutil.copyfileobj(r, f)
            if part.stat().st_size < 200_000:
                raise IOError("download incomplete")
            os.replace(part, d / name)
            return d / name
        except Exception as exc:
            last = exc
    raise RuntimeError(
        f"Could not download {name} ({last}). Download it from {url} "
        f"and put it in {model_dirs()[0]}"
    )


class TrackResult:
    __slots__ = ("frame", "hands", "face", "t", "seq", "ms", "aspect", "crop_y")


class Tracker:
    def __init__(self, camera, aspect, face=True):
        self.camera = camera
        self.aspect = aspect  # width / height of the visible crop (set by the app)
        self.face_enabled = face
        self.ready = False
        self.error = None
        self.status = "Loading hand tracking"
        self.result = None
        self.seq = 0
        self.running = True
        self.cond = threading.Condition()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _set_status(self, text):
        self.status = text

    def _init(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self._mp = mp
        data = ensure_model("hand_landmarker.task", self._set_status).read_bytes()
        self._hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=data),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.55, min_hand_presence_confidence=0.55,
            min_tracking_confidence=0.5))
        self._face = None
        if self.face_enabled:
            try:
                data = ensure_model("face_landmarker.task", self._set_status).read_bytes()
                self._face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_buffer=data),
                    running_mode=vision.RunningMode.VIDEO, num_faces=1))
            except Exception:
                self._face = None  # the face marker is optional
        self.status = "Ready"

    def _view(self, frame):
        """Mirror the camera picture and crop it to the canvas shape."""
        h, w = frame.shape[:2]
        a = self.aspect
        if w / h > a:
            vw, vh = int(round(h * a)), h
        else:
            vw, vh = w, int(round(w / a))
        vw, vh = max(2, min(w, vw)), max(2, min(h, vh))
        x0, y0 = (w - vw) // 2, (h - vh) // 2
        return cv2.flip(frame[y0:y0 + vh, x0:x0 + vw], 1), a, vh / h

    def _run(self):
        try:
            self._init()
        except Exception as exc:
            self.error = str(exc)
            return
        self.ready = True
        mp = self._mp
        last, last_ts, n = 0, -1, 0
        t0 = time.perf_counter()
        face_pts = None
        try:
            while self.running:
                frame, last, t_cap = self.camera.read(last, 0.25)
                if frame is None:
                    continue
                t1 = time.perf_counter()
                view, aspect, crop_y = self._view(frame)
                small = view
                if view.shape[1] > 1280:
                    s = 1280.0 / view.shape[1]
                    small = cv2.resize(view, (1280, int(view.shape[0] * s)), interpolation=cv2.INTER_AREA)
                rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                ts = max(last_ts + 1, int((t1 - t0) * 1000))
                last_ts = ts
                res = self._hands.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                hands = []
                for i, lms in enumerate(res.hand_landmarks):
                    lm = np.array([(p.x, p.y, p.z) for p in lms], np.float32)
                    world = None
                    if i < len(res.hand_world_landmarks):
                        world = np.array([(p.x, p.y, p.z) for p in res.hand_world_landmarks[i]], np.float32)
                    hands.append((lm, world))
                if self._face is not None and self.face_enabled and n % 2 == 0:
                    fimg = rgb
                    if rgb.shape[1] > 640:
                        s = 640.0 / rgb.shape[1]
                        fimg = np.ascontiguousarray(cv2.resize(rgb, (640, int(rgb.shape[0] * s))))
                    fr = self._face.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=fimg), ts)
                    if fr.face_landmarks:
                        f = fr.face_landmarks[0]
                        face_pts = np.array([(f[i].x, f[i].y) for i in FACE_OVAL], np.float32)
                    else:
                        face_pts = None
                n += 1
                out = TrackResult()
                out.frame, out.hands, out.t = view, hands, t_cap
                out.face = face_pts if self.face_enabled else None
                out.ms = (time.perf_counter() - t1) * 1000.0
                out.aspect, out.crop_y = aspect, crop_y
                with self.cond:
                    self.seq += 1
                    out.seq = self.seq
                    self.result = out
                    self.cond.notify_all()
        except Exception as exc:
            traceback.print_exc()
            self.error = f"Tracking stopped: {exc}"
        finally:
            for task in (self._hands, self._face):
                try:
                    if task is not None:
                        task.close()
                except Exception:
                    pass

    def wait(self, last_seq, timeout):
        with self.cond:
            if self.seq == last_seq:
                self.cond.wait(timeout)
            if self.seq == last_seq:
                return None
            return self.result

    def close(self):
        self.running = False
        self.thread.join(timeout=3.0)


# Hands: smoothing, identity across frames, pose and pinch detection
class OneEuro:
    """One-Euro filter: steady when the hand is still, quick when it moves."""

    def __init__(self, min_cutoff=3.5, beta=14.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None
        self.t = None

    def __call__(self, x, t, unit):
        if self.x is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return self.x
        dt = clamp(t - self.t, 1e-3, 0.25)
        self.t = t
        ad = 1.0 / (1.0 + 1.0 / (2.0 * math.pi * self.d_cutoff * dt))
        self.dx = ad * ((x - self.x) / dt) + (1.0 - ad) * self.dx
        speed = np.linalg.norm(self.dx, axis=1, keepdims=True) / unit
        a = 1.0 / (1.0 + 1.0 / (2.0 * math.pi * (self.min_cutoff + self.beta * speed) * dt))
        self.x = a * x + (1.0 - a) * self.x
        return self.x


def analyse_pose(q):
    """q: (21, 3) hand landmarks in 3-D. Returns (pose, straightness, reach) with one value per finger;
    pose is 'open' | 'fist' | 'frame' | 'other'."""
    def dist(a, b):
        d = q[a] - q[b]
        return math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]))

    straight, reach = [], []
    for a, b, c, d in FINGER_CHAINS:
        straight.append(dist(a, d) / (dist(a, b) + dist(b, c) + dist(c, d) + 1e-9))
        reach.append(dist(0, d) / (dist(0, a) + 1e-9))
    reach[0] = dist(4, 5) / (dist(0, 5) + 1e-9)  # thumb: how far its tip is from the index knuckle
    ext = [straight[i] > 0.80 and reach[i] > 1.30 for i in range(1, 5)]  # index..pinky
    curl = [straight[i] < 0.62 or reach[i] < 1.05 for i in range(1, 5)]
    if sum(ext) >= 3:
        return "open", straight, reach
    if all(curl):
        return "fist", straight, reach
    thumb_out = straight[0] > 0.80 and reach[0] > 0.55
    if ext[0] and thumb_out and not (ext[1] or ext[2] or ext[3]) and straight[2] < 0.80 and straight[3] < 0.80:
        vt, vi = q[4] - q[2], q[8] - q[5]
        cos_angle = float(np.dot(vt, vi)) / (float(np.linalg.norm(vt)) * float(np.linalg.norm(vi)) + 1e-9)
        if cos_angle < 0.78:  # thumb and index clearly apart: an "L"
            return "frame", straight, reach
    return "other", straight, reach


class Hand:
    _ids = itertools.count(1)

    def __init__(self):
        self.id = next(Hand._ids)
        self.filter = OneEuro()
        self.pts = None             # (21, 2) smoothed canvas pixels
        self.prev = None
        self.t = None
        self.dt = 1.0 / 30.0
        self.frames = 0
        self.visible = False
        self.seen = 0.0
        self.scale = 1.0
        self.center = np.zeros(2)
        self.pose = "other"
        self.pose_frames = 0
        self.pinch = False
        self._pin = 0
        self.pinch_pt = np.zeros(2)
        self.firm_pt = np.zeros(2)
        self.last_open = -1e9
        self.fist_t0 = None
        self.fist_armed = False
        self.sides = {}             # (string id, fingertip) -> side of that string
        self.keys = {}              # fingertip -> piano key index
        self.flash = {}             # fingertip -> (time, colour) of its last note
        self.active = [True] * 5    # per finger (thumb..pinky): may this fingertip play?

    @property
    def fresh(self):
        return self.frames < 3

    def update(self, px, depth, world, t, now, unit):
        self.dt = clamp(t - self.t, 1.0 / 240.0, 0.25) if self.t is not None else 1.0 / 30.0
        self.t = t
        self.prev = self.pts
        self.pts = self.filter(px, t, unit)
        self.frames += 1
        self.visible = True
        self.seen = now
        p = self.pts

        def d(a, b):
            return math.hypot(p[a, 0] - p[b, 0], p[a, 1] - p[b, 1])

        self.scale = max(d(0, 9), 1.45 * d(5, 17), 1e-3)
        self.center = p[[0, 5, 9, 13, 17]].mean(axis=0)
        q = world if world is not None else np.column_stack([px, depth])
        pose, straight, reach = analyse_pose(q)
        if pose == self.pose:
            self.pose_frames += 1
        else:
            self.pose, self.pose_frames = pose, 1
        # A fingertip only plays while its finger is uncurled (curl a finger to lift it off).
        for i in range(5):
            if i == 0:
                on, off = reach[0] > 0.55, reach[0] < 0.45
            else:
                on = straight[i] > 0.68 and reach[i] > 1.25
                off = straight[i] < 0.58 or reach[i] < 1.10
            if on:
                self.active[i] = True
            elif off:
                self.active[i] = False
        ratio = d(4, 8) / self.scale
        if not self.pinch:
            ok = ratio < PINCH_ON and pose != "fist" and straight[1] > 0.55
            self._pin = self._pin + 1 if ok else 0
            if self._pin >= 2:
                self.pinch, self._pin = True, 0
        else:
            self._pin = self._pin + 1 if ratio > PINCH_OFF else 0
            if self._pin >= 2:
                self.pinch, self._pin = False, 0
        self.pinch_pt = (p[4] + p[8]) * 0.5
        if ratio < PINCH_FIRM or not self.pinch:
            self.firm_pt = self.pinch_pt.copy()


class HandTracker:
    """Keeps the same Hand object attached to the same real hand from frame to frame."""

    def __init__(self):
        self.hands = []

    def update(self, dets, t, now, unit):
        """dets: [(pixels (21,2), depth (21,), world (21,3) or None)]. Returns hands that left."""
        for h in self.hands:
            h.visible = False
        centers = [px[[0, 5, 9, 13, 17]].mean(axis=0) for px, _, _ in dets]
        pairs = sorted(
            (float(np.hypot(c[0] - h.center[0], c[1] - h.center[1])), hi, di)
            for hi, h in enumerate(self.hands) for di, c in enumerate(centers)
        )
        used_h, used_d = set(), set()
        for dist, hi, di in pairs:
            if hi in used_h or di in used_d or dist > 0.45 * unit:
                continue
            used_h.add(hi)
            used_d.add(di)
            self.hands[hi].update(*dets[di], t, now, unit)
        for di, det in enumerate(dets):
            if di not in used_d:
                h = Hand()
                h.update(*det, t, now, unit)
                self.hands.append(h)
        gone = [h for h in self.hands if not h.visible and now - h.seen > 0.35]
        self.hands = [h for h in self.hands if h not in gone]
        return gone


# Instruments: HarpString and Piano
class HarpString:
    _ids = itertools.count(1)

    def __init__(self, a, b, stage, scale, now):
        self.id = next(HarpString._ids)
        self.ax, self.ay, self.bx, self.by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
        self.length = max(1e-6, math.hypot(self.bx - self.ax, self.by - self.ay))
        self.dx, self.dy = (self.bx - self.ax) / self.length, (self.by - self.ay) / self.length
        self.nx, self.ny = -self.dy, self.dx
        self.born = now
        self.armed_at = now + 0.35  # ignore the hands that just drew it
        self.dying = None
        self.last_pluck = -1e9
        self.amp = 0.0
        self.pluck_u = 0.5
        self.retune(stage, scale)

    def retune(self, stage, scale):
        # Physics of a real string: frequency is inversely proportional to length.
        self.cents, self.name = tune(HARP_FULL_FREQ * stage.diag / self.length, scale)
        p = clamp((self.cents + 2400.0) / 4800.0, 0.0, 1.0)
        self.color = pitch_color(self.cents)
        self.thick = lerp(3.4, 1.5, p) * stage.s
        self.vis_f = lerp(7.0, 13.0, p)
        self.vis_tau = lerp(0.9, 0.35, p)
        self.amp0 = clamp(self.length * 0.018, 4.0 * stage.s, 16.0 * stage.s)

    def pluck(self, now, u, vol):
        self.last_pluck = now
        self.pluck_u = clamp(u, 0.12, 0.88)
        self.amp = self.amp0 * (0.45 + 0.55 * vol)

    def fade(self, now):
        f = clamp((now - self.born) / 0.2, 0.0, 1.0)
        if self.dying is not None:
            f *= clamp(1.0 - (now - self.dying) / 0.4, 0.0, 1.0)
        return f


class PianoKey:
    __slots__ = (
        "midi", "cents", "black", "x0", "y0", "x1", "y1", "lx0", "ly0", "lx1", "ly1",
        "holders", "voice", "t_on", "t_off", "color",
    )

    def __init__(self, midi, black, x0, y0, x1, y1):
        self.midi, self.black = midi, black
        self.cents = (midi - 69) * 100
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.holders = set()
        self.voice = None
        self.t_on = -1e9
        self.t_off = -1e9
        c = np.array(pitch_color(self.cents), np.float32)
        self.color = c.max() * (c / c.max()) ** 1.9  # a more saturated light for pressed keys

    def level(self, now):
        if self.holders:
            return 1.0
        return clamp(1.0 - (now - self.t_off) / 0.28, 0.0, 1.0)


class Piano:
    """A keyboard that fills the rectangle the player framed, with real key proportions."""

    KEY_ASPECT = 5.2  # preferred key length : width

    def __init__(self, rect, stage, now, text_alpha=None):
        x0, y0, x1, y1 = (int(round(v)) for v in rect)
        self.x, self.y, self.w, self.h = x0, y0, x1 - x0, y1 - y0
        self.born = now
        self.armed_at = now + 0.6  # ignore the hands that just framed it
        self.dying = None
        s = stage.s
        pad = int(max(5 * s, 0.014 * self.w))
        lip = int(max(4 * s, 0.7 * pad))
        self.felt = max(2, int(3 * s))
        area_w = self.w - 2 * pad
        max_kh = max(8, self.h - lip - int(max(8 * s, 0.07 * self.h)))
        n_max = max(7, int(area_w / (0.045 * stage.unit)))
        n = int(round(area_w / (max_kh / self.KEY_ASPECT)))
        n = int(clamp(n, 7, min(n_max, 36)))
        kw = area_w / n
        kh = int(min(max_kh, kw * 6.4))
        self.top_h = self.h - lip - kh
        self.kw = kw
        self.kx0, self.ky0 = self.x + pad, self.y + self.top_h
        self.kx1, self.ky1 = self.kx0 + area_w, self.ky0 + kh
        self.hyst = 0.14 * kw
        # Range: centred near middle C and starting on a C or an F, like real keyboards.
        want = 37 - n // 2
        start = min((w for w in range(want - 4, want + 5) if w % 7 in (0, 3)),
                    key=lambda w: (abs(w - want), w % 7))
        self.keys, self.whites, self.blacks = [], [], []
        for i in range(n):
            wi = start + i
            midi = (wi // 7) * 12 + WHITE_PC[wi % 7]
            self.whites.append(len(self.keys))
            self.keys.append(PianoKey(midi, False, self.kx0 + i * kw, self.ky0,
                                      self.kx0 + (i + 1) * kw, self.ky1))
        bw, bh = 0.58 * kw, 0.635 * kh
        offsets = {0: -0.10, 2: 0.10, 5: -0.13, 7: 0.0, 9: 0.13}
        for i in range(n - 1):
            pc = WHITE_PC[(start + i) % 7]
            if pc in offsets:
                cx = self.kx0 + (i + 1) * kw + offsets[pc] * kw
                self.blacks.append(len(self.keys))
                self.keys.append(PianoKey(self.keys[i].midi + 1, True, cx - bw / 2, self.ky0,
                                          cx + bw / 2, self.ky0 + bh))
        for k in self.keys:
            k.lx0, k.ly0 = int(round(k.x0 - self.x)), int(round(k.y0 - self.y))
            k.lx1, k.ly1 = int(round(k.x1 - self.x)), int(round(k.y1 - self.y))
        self.n_white = n
        self._render(s, text_alpha)

    # -- hit testing
    def _black_at(self, x, y, grow):
        for i in self.blacks:
            k = self.keys[i]
            if k.x0 - grow <= x <= k.x1 + grow and k.y0 <= y <= k.y1 + grow:
                return i
        return None

    def key_at(self, x, y, cur=None):
        """Index of the key under a point; cur adds a little stickiness at key borders."""
        if cur is not None:
            k, m = self.keys[cur], self.hyst
            if k.x0 - m <= x <= k.x1 + m and k.y0 <= y <= k.y1 + m:
                if k.black or self._black_at(x, y, -m) is None:
                    return cur
        if not (self.kx0 <= x <= self.kx1 and self.ky0 <= y <= self.ky1):
            return None
        b = self._black_at(x, y, 0.0)
        if b is not None:
            return b
        return self.whites[int(clamp((x - self.kx0) / self.kw, 0, self.n_white - 1))]

    # -- drawing
    def _render(self, s, text_alpha):
        ss = 2  # draw at 2x and shrink: smooth edges
        W, H = self.w * ss, self.h * ss

        def R(v):
            return int(round(v * ss))

        g = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
        body = np.array([46, 42, 40], np.float32) * (1.0 - g) + np.array([20, 18, 17], np.float32) * g
        img = np.ascontiguousarray(np.broadcast_to(body, (H, W, 3)).astype(np.uint8))
        cv2.line(img, (0, R(1.2)), (W, R(1.2)), (74, 70, 68), max(1, ss))
        kx0, ky0 = R(self.kx0 - self.x), R(self.ky0 - self.y)
        kx1, ky1 = R(self.kx1 - self.x), R(self.ky1 - self.y)
        felt = R(self.felt)
        bed = (9, 8, 8)
        cv2.rectangle(img, (kx0 - ss, ky0 - felt), (kx1 + ss, ky1 + ss), bed, -1)
        cv2.rectangle(img, (kx0 - ss, ky0 - felt), (kx1 + ss, ky0 - 1), (36, 26, 134), -1)  # red felt
        kh = ky1 - ky0
        rr = max(ss, R(0.10 * self.kw))
        lip_c = np.array([200, 206, 211], np.float32)
        gy = np.linspace(0.0, 1.0, kh, dtype=np.float32)[:, None, None]
        ivory = np.array([222, 229, 233], np.float32) * (1.0 - gy) + np.array([247, 250, 252], np.float32) * gy
        ivory[kh - max(int(kh * 0.045), 2 * rr + 2):] = lip_c  # the key's front face
        nsh = max(1, int(kh * 0.10))
        ivory[:nsh] *= np.linspace(0.60, 1.0, nsh, dtype=np.float32)[:, None, None]
        ivory = ivory.astype(np.uint8)
        lip_t = tuple(int(v) for v in lip_c)
        for i in self.whites:
            k = self.keys[i]
            xa, xb = R(k.x0 - self.x) + 1, R(k.x1 - self.x) - 1
            if xb - xa < 2:
                continue
            img[ky0:ky1, xa:xb] = ivory
            if xb - xa > 2 * rr + 2:  # round the front corners
                cv2.rectangle(img, (xa, ky1 - rr), (xa + rr, ky1 - 1), bed, -1)
                cv2.circle(img, (xa + rr, ky1 - 1 - rr), rr, lip_t, -1, cv2.LINE_AA)
                cv2.rectangle(img, (xb - 1 - rr, ky1 - rr), (xb - 1, ky1 - 1), bed, -1)
                cv2.circle(img, (xb - 1 - rr, ky1 - 1 - rr), rr, lip_t, -1, cv2.LINE_AA)
        # black keys: soft shadow on the whites, then the keys themselves on a second layer
        shadow = np.zeros((H, W), np.float32)
        for i in self.blacks:
            k = self.keys[i]
            cv2.rectangle(shadow, (R(k.x0 - self.x + 0.05 * self.kw), ky0),
                          (R(k.x1 - self.x + 0.12 * self.kw), R(k.y1 - self.y) + R(0.03 * self.kw)), 1.0, -1)
        shadow = cv2.GaussianBlur(shadow, (0, 0), R(0.07 * self.kw) + 0.5)
        band = img[ky0:ky1, kx0:kx1]
        band[:] = (band * (1.0 - 0.36 * shadow[ky0:ky1, kx0:kx1, None])).astype(np.uint8)
        blk = img.copy()
        bmask = np.zeros((H, W), np.uint8)
        for i in self.blacks:
            k = self.keys[i]
            xa, xb, yb = R(k.x0 - self.x), R(k.x1 - self.x), R(k.y1 - self.y)
            r2 = max(ss, R(0.14 * (k.x1 - k.x0)))
            for target, col in ((blk, (22, 20, 20)), (bmask, 255)):
                cv2.rectangle(target, (xa, ky0), (xb - 1, yb - 1 - r2), col, -1)
                cv2.rectangle(target, (xa + r2, ky0), (xb - 1 - r2, yb - 1), col, -1)
                cv2.circle(target, (xa + r2, yb - 1 - r2), r2, col, -1, cv2.LINE_AA)
                cv2.circle(target, (xb - 1 - r2, yb - 1 - r2), r2, col, -1, cv2.LINE_AA)
            ix = max(ss, R(0.12 * (k.x1 - k.x0)))
            fy1 = yb - R(0.09 * (k.y1 - k.y0))
            if fy1 - ky0 > 2 and xb - xa - 2 * ix > 2:  # the satin top face
                fg = np.linspace(0.0, 1.0, fy1 - ky0, dtype=np.float32)[:, None, None]
                blk[ky0:fy1, xa + ix:xb - ix] = (
                    np.array([56, 52, 50], np.float32) * (1.0 - fg)
                    + np.array([33, 31, 30], np.float32) * fg
                ).astype(np.uint8)
                cv2.line(blk, (xa + ix, fy1), (xb - ix - 1, fy1), (92, 88, 86), max(1, ss // 2))
        size = (self.w, self.h)
        white = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        blk = cv2.resize(blk, size, interpolation=cv2.INTER_AREA)
        ba = cv2.resize(bmask, size, interpolation=cv2.INTER_AREA)
        if text_alpha is not None and self.top_h >= 30 * s:  # engraved wordmark
            a = text_alpha("LYRA", int(clamp(self.top_h * 0.34, 11 * s, 20 * s)))
            if a is not None and a.shape[1] < self.w * 0.8 and a.shape[0] < self.top_h - self.felt:
                ty = (self.top_h - self.felt - a.shape[0]) // 2
                tx = (self.w - a.shape[1]) // 2
                roi = white[ty:ty + a.shape[0], tx:tx + a.shape[1]]
                af = (a.astype(np.float32) / 255.0 * 0.72)[:, :, None]
                roi[:] = (roi * (1.0 - af) + np.array([132, 184, 208], np.float32) * af).astype(np.uint8)
        y0 = self.keys[self.whites[0]].ly0
        y1 = min(self.h, max([self.keys[i].ly1 for i in self.blacks] or [y0 + 1]) + 2)
        x0, x1 = max(0, int(self.kx0 - self.x)), min(self.w, int(math.ceil(self.kx1 - self.x)))
        self.band = (y0, y1, x0, x1)
        self.ba_band = np.ascontiguousarray(ba[y0:y1, x0:x1])
        ba3 = cv2.cvtColor(self.ba_band, cv2.COLOR_GRAY2BGR)
        self.inv_ba3 = 255 - ba3
        self.blk_pm = cv2.multiply(np.ascontiguousarray(blk[y0:y1, x0:x1]), ba3, scale=1.0 / 255.0)
        self.white_layer = white
        self.idle = self._flatten(white.copy(), self.blk_pm)
        radius = int(clamp(10 * s, 3, min(self.w, self.h) / 5))
        self.alpha = (rounded_mask(self.w, self.h, radius).astype(np.float32) * 0.94).astype(np.uint8)
        self.alpha3 = cv2.cvtColor(self.alpha, cv2.COLOR_GRAY2BGR)

    def _flatten(self, cur, blk_pm):
        y0, y1, x0, x1 = self.band
        band = cur[y0:y1, x0:x1]
        band[:] = cv2.add(cv2.multiply(np.ascontiguousarray(band), self.inv_ba3, scale=1.0 / 255.0), blk_pm)
        return cur

    def compose(self, now):
        """The keyboard picture for this instant, with pressed keys lit in their note colour."""
        lit = [(k, k.level(now)) for k in self.keys]
        lit = [(k, lv) for k, lv in lit if lv > 0.01]
        if not lit:
            return self.idle
        cur = self.white_layer.copy()
        y0, y1, x0, x1 = self.band
        blk = self.blk_pm
        for k, lv in lit:
            if not k.black:
                roi = cur[k.ly0:k.ly1, k.lx0:k.lx1]
                tint = (255.0 - (255.0 - k.color) * (0.80 * lv)) / 255.0
                roi[:] = (roi * tint).astype(np.uint8)
        blacks = [(k, lv) for k, lv in lit if k.black]
        if blacks:
            blk = blk.copy()
            for k, lv in blacks:
                sl = (slice(max(0, k.ly0 - y0), max(0, k.ly1 - y0)),
                      slice(max(0, k.lx0 - x0), max(0, k.lx1 - x0)))
                a = self.ba_band[sl][:, :, None].astype(np.float32) / 255.0
                blk[sl] = np.clip(blk[sl] + k.color * (0.62 * lv) * a, 0, 255).astype(np.uint8)
        return self._flatten(cur, blk)


# The stage: the picture everything is drawn into (and what gets recorded)
def rounded_mask(w, h, r, ss=4):
    """Anti-aliased rounded-rectangle mask (uint8, h x w)."""
    w, h = max(1, int(w)), max(1, int(h))
    W, H = w * ss, h * ss
    R = int(max(0, min(r * ss, W // 2, H // 2)))
    m = np.zeros((H, W), np.uint8)
    if R <= 0:
        m[:] = 255
    else:
        cv2.rectangle(m, (R, 0), (W - R - 1, H - 1), 255, -1)
        cv2.rectangle(m, (0, R), (W - 1, H - R - 1), 255, -1)
        for cx, cy in ((R, R), (W - R - 1, R), (R, H - R - 1), (W - R - 1, H - R - 1)):
            cv2.circle(m, (cx, cy), R, 255, -1)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)


def rounded_path(x0, y0, x1, y1, r, step):
    """Evenly spaced points around a rounded rectangle, clockwise from the top-left."""
    pts = []

    def arc(cx, cy, a0, a1):
        for i in range(1, 9):
            a = math.radians(lerp(a0, a1, i / 8.0))
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))

    pts.append((x0 + r, y0))
    pts.append((x1 - r, y0))
    arc(x1 - r, y0 + r, -90, 0)
    pts.append((x1, y1 - r))
    arc(x1 - r, y1 - r, 0, 90)
    pts.append((x0 + r, y1))
    arc(x0 + r, y1 - r, 90, 180)
    pts.append((x0, y0 + r))
    arc(x0 + r, y0 + r, 180, 270)
    p = np.array(pts, np.float64)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))])
    t = np.linspace(0.0, cum[-1], max(8, int(cum[-1] / max(1.0, step))))
    return np.column_stack([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])])


def poly(pts):
    return np.round(np.asarray(pts, np.float64) * ONE).astype(np.int32).reshape(-1, 1, 2)


_STACK_BLUR = getattr(cv2, "stackBlur", None)


def soft_blur(img, sigma):
    """A fast Gaussian-like blur (stack blur where this OpenCV has it)."""
    if _STACK_BLUR is not None:
        k = max(1, int(round(sigma * 2.45))) * 2 + 1
        return _STACK_BLUR(img, (k, k))
    return cv2.GaussianBlur(img, (0, 0), sigma)


def draw_dots(img, pts, diameter, value):
    """Many small anti-aliased dots in one call (zero-length thick lines have round caps)."""
    if len(pts) == 0:
        return
    q = np.round(np.asarray(pts, np.float64) * ONE).astype(np.int32)
    cv2.polylines(img, [np.repeat(p.reshape(1, 1, 2), 2, axis=0) for p in q], False, value,
                  max(1, int(round(diameter))), cv2.LINE_AA, SHIFT)


class Stage:
    GLOW_DIV = 4

    def __init__(self, aspect):
        if aspect >= 1.0:
            h = RENDER_SHORT
            w = int(round(h * aspect))
            if w > RENDER_LONG:
                w, h = RENDER_LONG, int(round(RENDER_LONG / aspect))
        else:
            w = RENDER_SHORT
            h = int(round(w / aspect))
            if h > RENDER_LONG:
                h, w = RENDER_LONG, int(round(RENDER_LONG * aspect))
        self.w, self.h = w - (w % 2), h - (h % 2)
        self.aspect = self.w / self.h
        self.s = min(self.w, self.h) / 1080.0   # drawing scale
        self.diag = math.hypot(self.w, self.h)
        self.unit = float(self.h)               # pixels per full camera-frame height
        self.img = np.zeros((self.h, self.w, 3), np.uint8)
        g = self.GLOW_DIV
        self.glow = np.zeros((self.h // g, self.w // g, 3), np.uint8)
        self._gbox = None

    def set_frame(self, view):
        self.img = cv2.resize(view, (self.w, self.h), dst=self.img, interpolation=cv2.INTER_LINEAR)

    # -- soft light layer (drawn small, blurred, added on top)
    def _gmark(self, x0, y0, x1, y1, margin):
        g = self.GLOW_DIV
        box = [x0 / g - margin, y0 / g - margin, x1 / g + margin, y1 / g + margin]
        b = self._gbox
        if b is None:
            self._gbox = box
        else:
            b[0], b[1], b[2], b[3] = min(b[0], box[0]), min(b[1], box[1]), max(b[2], box[2]), max(b[3], box[3])

    def glow_line(self, pts, color, thick):
        g = self.GLOW_DIV
        pts = np.asarray(pts, np.float64)
        cv2.polylines(self.glow, [poly(pts / g)], False, color, max(1, int(round(thick / g))),
                      cv2.LINE_AA, SHIFT)
        self._gmark(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max(), thick / g + 12)

    def glow_dot(self, x, y, r, color):
        g = self.GLOW_DIV
        cv2.circle(self.glow, fpt((x / g, y / g)), fx(max(0.6, r / g)), color, -1, cv2.LINE_AA, SHIFT)
        self._gmark(x - r, y - r, x + r, y + r, 12)

    def glow_ring(self, x, y, r, color, thick):
        g = self.GLOW_DIV
        cv2.circle(self.glow, fpt((x / g, y / g)), fx(max(0.6, r / g)), color,
                   max(1, int(round(thick / g))), cv2.LINE_AA, SHIFT)
        self._gmark(x - r, y - r, x + r, y + r, 12 + thick / g)

    def flush_glow(self):
        b = self._gbox
        if b is None:
            return
        self._gbox = None
        g = self.GLOW_DIV
        gh, gw = self.glow.shape[:2]
        x0, y0 = int(max(0, b[0])), int(max(0, b[1]))
        x1, y1 = int(min(gw, b[2] + 1)), int(min(gh, b[3] + 1))
        if x1 - x0 < 1 or y1 - y0 < 1:
            self.glow[:] = 0
            return
        roi = self.glow[y0:y1, x0:x1]
        soft = soft_blur(roi, 2.6)
        soft = cv2.addWeighted(soft, 1.0, roi, 0.5, 0)
        up = cv2.resize(soft, ((x1 - x0) * g, (y1 - y0) * g), interpolation=cv2.INTER_LINEAR)
        dst = self.img[y0 * g:y1 * g, x0 * g:x1 * g]
        dst[:] = cv2.add(dst, up[:dst.shape[0], :dst.shape[1]])
        roi[:] = 0

    def _blend_white(self, x0, y0, m, halo_sigma, halo_strength):
        """Paint white where mask m is set, with a soft dark halo so it reads on any background."""
        roi = self.img[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]
        halo = soft_blur(m, halo_sigma)
        dark = cv2.cvtColor(255 - cv2.convertScaleAbs(halo, alpha=halo_strength), cv2.COLOR_GRAY2BGR)
        m3 = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
        out = cv2.multiply(roi, dark, scale=1.0 / 255.0)
        roi[:] = cv2.add(cv2.multiply(out, 255 - m3, scale=1.0 / 255.0), m3)

    def _box(self, pts, pad):
        x0 = int(max(0, math.floor(pts[:, 0].min() - pad)))
        y0 = int(max(0, math.floor(pts[:, 1].min() - pad)))
        x1 = int(min(self.w, math.ceil(pts[:, 0].max() + pad)))
        y1 = int(min(self.h, math.ceil(pts[:, 1].max() + pad)))
        return x0, y0, x1, y1

    # -- strings
    def string_points(self, s, now):
        """Polyline of a string right now (a standing wave while it rings) + vibration level."""
        age = now - s.last_pluck
        amp = s.amp * math.exp(-age / s.vis_tau) if age < 6.0 else 0.0
        if amp < 0.35:
            return np.array([[s.ax, s.ay], [s.bx, s.by]], np.float64), 0.0
        n = int(clamp(s.length / (14.0 * self.s), 8, 56))
        u = np.linspace(0.0, 1.0, n)
        phase = 2.0 * math.pi * s.vis_f * age
        shape = np.zeros(n)
        for m in (1, 2, 3):
            shape += (math.sin(m * math.pi * s.pluck_u) / (m * m)) * np.sin(m * math.pi * u) * math.cos(m * phase)
        disp = amp * shape
        pts = np.empty((n, 2))
        pts[:, 0] = s.ax + (s.bx - s.ax) * u + s.nx * disp
        pts[:, 1] = s.ay + (s.by - s.ay) * u + s.ny * disp
        return pts, min(1.0, amp / max(1e-6, s.amp0))

    def string_glow(self, s, pts, vib, fade):
        k = (0.30 + 0.70 * vib) * fade
        self.glow_line(pts, (s.color[0] * k, s.color[1] * k, s.color[2] * k), s.thick * 3.2 + 2.0 * self.s)
        if fade < 0.98:  # while fading in or out the crisp core is replaced by light
            self.glow_line(pts, (255 * fade, 255 * fade, 255 * fade), s.thick)

    def string_core(self, s, pts, vib, fade):
        if fade < 0.98:
            return
        w = 0.30 + 0.60 * vib  # coloured at rest, white-hot while it rings
        col = (lerp(s.color[0], 255.0, w), lerp(s.color[1], 255.0, w), lerp(s.color[2], 255.0, w))
        th = max(1, int(round(s.thick)))
        q = [poly(pts)]
        cv2.polylines(self.img, q, False, (28, 28, 28), th + 2, cv2.LINE_AA, SHIFT)
        cv2.polylines(self.img, q, False, col, th, cv2.LINE_AA, SHIFT)
        for x, y in ((s.ax, s.ay), (s.bx, s.by)):
            cv2.circle(self.img, fpt((x, y)), fx(5.6 * self.s), (28, 28, 28), -1, cv2.LINE_AA, SHIFT)
            cv2.circle(self.img, fpt((x, y)), fx(4.4 * self.s), (255, 255, 255), -1, cv2.LINE_AA, SHIFT)
            cv2.circle(self.img, fpt((x, y)), fx(2.0 * self.s), s.color, -1, cv2.LINE_AA, SHIFT)

    def ripple(self, x, y, age, color):
        t = age / 0.55
        if t > 1.0:
            return
        k = (1.0 - t) ** 1.5
        r = (0.012 + 0.085 * ease_out(t)) * self.unit
        self.glow_ring(x, y, r, (color[0] * k, color[1] * k, color[2] * k), 5.0 * self.s)

    # -- hands and face
    def hand_glow(self, hand, now):
        p = hand.pts
        rt = clamp(0.085 * hand.scale, 7.0 * self.s, 17.0 * self.s)
        for k, ti in enumerate(TIPS):
            if not hand.active[k]:
                hand.flash.pop(ti, None)
                continue
            col, lvl = (255.0, 226.0, 150.0), 0.0
            fl = hand.flash.get(ti)
            if fl is not None:
                lvl = math.exp(-(now - fl[0]) / 0.22)
                if lvl < 0.03:
                    del hand.flash[ti]
                    lvl = 0.0
                else:
                    col = fl[1]
            k = 0.30 + 0.70 * lvl
            self.glow_dot(p[ti, 0], p[ti, 1], rt * (1.1 + 0.5 * lvl), (col[0] * k, col[1] * k, col[2] * k))

    def draw_hand(self, hand, now):
        """The dotted hand: dots on every joint, dotted bones, ringed fingertips."""
        p = hand.pts
        s = self.s
        rj = clamp(0.034 * hand.scale, 2.4 * s, 6.5 * s)
        rb = rj * 0.52
        rt = clamp(0.085 * hand.scale, 7.0 * s, 17.0 * s)
        x0, y0, x1, y1 = self._box(p, rt + 8)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        off = np.array([x0, y0], np.float64)
        q = p - off
        between = []
        for a, b in HAND_BONES:
            k = max(1, int(math.hypot(q[b, 0] - q[a, 0], q[b, 1] - q[a, 1]) / (rb * 5.5)))
            f = (np.arange(1, k + 1) / (k + 1.0))[:, None]
            between.append(q[a] + (q[b] - q[a]) * f)
        draw_dots(m, np.concatenate(between), 2.0 * rb, 150)
        on = [t for k, t in enumerate(TIPS) if hand.active[k]]  # ringed tips are the ones that play
        draw_dots(m, q[[i for i in range(21) if i not in on]], 2.0 * rj, 235)
        if on:
            draw_dots(m, q[on], 0.8 * rt, 255)
            ring = max(1, int(round(1.8 * s)))
            for i in on:
                cv2.circle(m, fpt(q[i]), fx(rt), 255, ring, cv2.LINE_AA, SHIFT)
        if hand.pinch:
            cv2.circle(m, fpt(hand.pinch_pt - off), fx(rt * 0.62), 255, -1, cv2.LINE_AA, SHIFT)
        self._blend_white(x0, y0, m, max(1.2, rj * 0.9), 0.50)
        for ti in TIPS:
            fl = hand.flash.get(ti)
            if fl is not None and now - fl[0] < 0.30:
                cv2.circle(self.img, fpt(p[ti]), fx(rt * 0.40), fl[1], -1, cv2.LINE_AA, SHIFT)

    def draw_face(self, pts, alpha):
        """A quiet dotted outline around the face."""
        if pts is None or alpha <= 0.03:
            return
        n = len(pts)
        allp = np.empty((2 * n, 2), np.float64)
        allp[0::2] = pts
        allp[1::2] = (pts + np.roll(pts, -1, axis=0)) * 0.5
        r = clamp(0.011 * (pts[:, 0].max() - pts[:, 0].min()), 1.6 * self.s, 3.4 * self.s)
        x0, y0, x1, y1 = self._box(allp, r + 6)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        off = np.array([x0, y0], np.float64)
        draw_dots(m, allp - off, 2.0 * r, int(175 * clamp(alpha, 0.0, 1.0)))
        self._blend_white(x0, y0, m, max(1.2, r), 0.40)

    # -- guides shown while a gesture is in progress
    def ghost_line(self, a, b, now):
        length = float(math.hypot(b[0] - a[0], b[1] - a[1]))
        if length < 2.0:
            return
        d = (b - a) / length
        s = self.s
        dash, gap = 16.0 * s, 11.0 * s
        pos = -((now * 46.0 * s) % (dash + gap))
        th = max(1, int(round(2.0 * s)))
        while pos < length:
            s0, s1 = max(0.0, pos), min(length, pos + dash)
            if s1 > s0:
                p0, p1 = fpt(a + d * s0), fpt(a + d * s1)
                cv2.line(self.img, p0, p1, (28, 28, 28), th + 2, cv2.LINE_AA, SHIFT)
                cv2.line(self.img, p0, p1, (255, 255, 255), th, cv2.LINE_AA, SHIFT)
            pos += dash + gap

    def ghost_rect(self, rect, progress, ok):
        x0, y0, x1, y1 = (float(v) for v in rect)
        s = self.s
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        ix0, iy0 = int(max(0, x0)), int(max(0, y0))
        ix1, iy1 = int(min(self.w, x1)), int(min(self.h, y1))
        if ix1 > ix0 and iy1 > iy0:
            roi = self.img[iy0:iy1, ix0:ix1]
            roi[:] = cv2.convertScaleAbs(roi, alpha=0.88, beta=30.0 if ok else 10.0)
        path = rounded_path(x0, y0, x1, y1, min(18.0 * s, (x1 - x0) / 4.0, (y1 - y0) / 4.0), 7.0 * s)
        th = max(1, int(round(2.0 * s)))
        col = (255, 255, 255) if ok else (170, 170, 170)
        for i in range(0, len(path) - 2, 4):
            seg = [poly(path[i:i + 3])]
            cv2.polylines(self.img, seg, False, (28, 28, 28), th + 2, cv2.LINE_AA, SHIFT)
            cv2.polylines(self.img, seg, False, col, th, cv2.LINE_AA, SHIFT)
        k = int(len(path) * clamp(progress, 0.0, 1.0))
        if ok and k >= 2:
            done = [poly(path[:k + 1])]
            cv2.polylines(self.img, done, False, (28, 28, 28), th + 4, cv2.LINE_AA, SHIFT)
            cv2.polylines(self.img, done, False, (255, 255, 255), th + 2, cv2.LINE_AA, SHIFT)

    # -- piano
    def _hand_mask(self, pn, hands):
        """Where hands cover the piano, so the keys can turn see-through there."""
        ds = 4
        mw, mh = max(1, pn.w // ds), max(1, pn.h // ds)
        m = None
        for hd in hands:
            p = hd.pts
            if (p[:, 0].max() < pn.x - 20 or p[:, 0].min() > pn.x + pn.w + 20
                    or p[:, 1].max() < pn.y - 20 or p[:, 1].min() > pn.y + pn.h + 20):
                continue
            if m is None:
                m = np.zeros((mh, mw), np.uint8)
            q = (p - (pn.x, pn.y)) / ds
            th = max(2, int(hd.scale * 0.20 / ds))
            cv2.fillPoly(m, [np.int32(np.round(q[[0, 1, 2, 5, 9, 13, 17]]))], 255, cv2.LINE_AA)
            for chain in FINGER_CHAINS:
                cv2.polylines(m, [np.int32(np.round(q[list(chain)]))], False, 255, th, cv2.LINE_AA)
            cv2.polylines(m, [np.int32(np.round(q[[0, 1]]))], False, 255, th, cv2.LINE_AA)
        if m is None:
            return None
        return cv2.resize(cv2.GaussianBlur(m, (0, 0), 1.6), (pn.w, pn.h), interpolation=cv2.INTER_LINEAR)

    def blit_piano(self, pn, now, hands):
        op = ease_out((now - pn.born) / 0.35)
        if pn.dying is not None:
            op *= clamp(1.0 - (now - pn.dying) / 0.4, 0.0, 1.0)
        if op < 0.01:
            return
        roi = self.img[pn.y:pn.y + pn.h, pn.x:pn.x + pn.w]
        if roi.shape[0] != pn.h or roi.shape[1] != pn.w:
            return
        cur = pn.compose(now)
        mask = self._hand_mask(pn, hands) if pn.dying is None else None
        a3 = pn.alpha3
        if op < 0.999 or mask is not None:
            a = pn.alpha
            if mask is not None:
                a = cv2.multiply(a, 255 - cv2.convertScaleAbs(mask, alpha=0.62), scale=1.0 / 255.0)
            if op < 0.999:
                a = cv2.convertScaleAbs(a, alpha=op)
            a3 = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
        roi[:] = cv2.add(cv2.multiply(roi, 255 - a3, scale=1.0 / 255.0),
                         cv2.multiply(cur, a3, scale=1.0 / 255.0))


# Interface: frosted-glass panels, buttons, hints
def surface_from_rgba(arr):
    h, w = arr.shape[:2]
    surf = pygame.image.frombuffer(np.ascontiguousarray(arr).tobytes(), (w, h), "RGBA")
    try:
        return surf.convert_alpha()
    except pygame.error:
        return surf


class Fonts:
    def __init__(self, scale):
        self.scale = scale
        self._fonts = {}
        self._text = {}
        self._paths = {}
        win = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        files = {
            "regular": ("segoeui.ttf",),
            "semibold": ("seguisb.ttf", "segoeuib.ttf"),
            "light": ("segoeuil.ttf", "segoeuisl.ttf", "segoeui.ttf"),
        }
        names = "sfprotext,sfnsdisplay,helveticaneue,inter,roboto,notosans,dejavusans,arial"
        for weight, candidates in files.items():
            path = next((os.path.join(win, f) for f in candidates if os.path.isfile(os.path.join(win, f))), None)
            if path is None:
                try:
                    path = pygame.font.match_font(names, bold=(weight == "semibold"))
                except Exception:
                    path = None
            self._paths[weight] = path

    def raw(self, weight, px):
        key = (weight, int(px))
        font = self._fonts.get(key)
        if font is None:
            try:
                font = pygame.font.Font(self._paths.get(weight), int(px))
            except Exception:
                font = pygame.font.Font(None, int(px))
            self._fonts[key] = font
        return font

    def get(self, weight, size):
        return self.raw(weight, max(8, int(round(size * self.scale))))

    def render(self, text, weight="regular", size=14, color=(255, 255, 255)):
        key = (text, weight, size, color)
        surf = self._text.get(key)
        if surf is None:
            if len(self._text) > 500:
                self._text.clear()
            surf = self.get(weight, size).render(text, True, color)
            self._text[key] = surf
        return surf


class Shapes:
    """Cache of small anti-aliased shapes (pills, discs, rings, shadows, hairlines)."""

    def __init__(self):
        self._c = {}

    def _put(self, key, arr):
        if len(self._c) > 700:
            self._c.clear()
        self._c[key] = surface_from_rgba(arr)
        return self._c[key]

    def rect(self, w, h, r, rgba):
        w, h, r = max(1, int(w)), max(1, int(h)), int(r)
        key = ("r", w, h, r, rgba)
        surf = self._c.get(key)
        if surf is None:
            arr = np.zeros((h, w, 4), np.uint8)
            arr[..., 0], arr[..., 1], arr[..., 2] = rgba[0], rgba[1], rgba[2]
            arr[..., 3] = (rounded_mask(w, h, r).astype(np.float32) * (rgba[3] / 255.0)).astype(np.uint8)
            surf = self._put(key, arr)
        return surf

    def ring(self, d, thick, rgba):
        d, thick = max(4, int(d)), max(1, int(thick))
        key = ("o", d, thick, rgba)
        surf = self._c.get(key)
        if surf is None:
            m = rounded_mask(d, d, d // 2).astype(np.float32)
            inner = d - 2 * thick
            if inner > 1:
                m[thick:thick + inner, thick:thick + inner] -= rounded_mask(inner, inner, inner // 2)
            arr = np.zeros((d, d, 4), np.uint8)
            arr[..., 0], arr[..., 1], arr[..., 2] = rgba[0], rgba[1], rgba[2]
            arr[..., 3] = (np.clip(m, 0, 255) * (rgba[3] / 255.0)).astype(np.uint8)
            surf = self._put(key, arr)
        return surf

    def shadow(self, w, h, r, pad):
        key = ("s", w, h, r, pad)
        surf = self._c.get(key)
        if surf is None:
            m = np.zeros((h + 2 * pad, w + 2 * pad), np.uint8)
            m[pad:pad + h, pad:pad + w] = rounded_mask(w, h, r)
            m = cv2.GaussianBlur(m, (0, 0), pad / 2.6)
            arr = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.uint8)
            arr[..., 3] = (m.astype(np.float32) * 0.36).astype(np.uint8)
            surf = self._put(key, arr)
        return surf

    def border(self, w, h, r):
        key = ("b", w, h, r)
        surf = self._c.get(key)
        if surf is None:
            outer = rounded_mask(w, h, r).astype(np.float32)
            inner = np.zeros_like(outer)
            if w > 2 and h > 2:
                inner[1:-1, 1:-1] = rounded_mask(w - 2, h - 2, max(0, r - 1))
            arr = np.zeros((h, w, 4), np.uint8)
            arr[..., :3] = 255
            arr[..., 3] = (np.clip(outer - inner, 0, 255)
                           * np.linspace(0.34, 0.12, h, dtype=np.float32)[:, None]).astype(np.uint8)
            surf = self._put(key, arr)
        return surf


class Glass:
    """Frosted glass: blurs and tints whatever part of the picture lies behind the panel."""

    def __init__(self, shapes):
        self.shapes = shapes
        self.u = 1.0
        self._bufs = {}

    def draw(self, screen, canvas, rect, radius, alpha=1.0, tint=(20, 20, 24), strength=0.50, shadow=True):
        x, y, w, h = (int(v) for v in rect)
        radius = int(radius)
        if w < 4 or h < 4 or alpha <= 0.01:
            return
        a255 = int(255 * clamp(alpha, 0.0, 1.0))
        if shadow:
            pad = max(8, int(20 * self.u))
            sh = self.shapes.shadow(w, h, radius, pad)
            sh.set_alpha(a255)
            screen.blit(sh, (x - pad, y - pad + pad // 4))
        key = (w, h, radius)
        buf = self._bufs.get(key)
        if buf is None:
            if len(self._bufs) > 48:
                self._bufs.clear()
            buf = np.zeros((h, w, 4), np.uint8)
            buf[..., :3] = tint
            buf[..., 3] = rounded_mask(w, h, radius)
            self._bufs[key] = buf
        ch, cw = canvas.shape[:2]
        x0, y0, x1, y1 = max(0, x), max(0, y), min(cw, x + w), min(ch, y + h)
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            region = canvas[y0:y1, x0:x1]
            small = cv2.resize(region, (max(2, (x1 - x0) // 6), max(2, (y1 - y0) // 6)),
                               interpolation=cv2.INTER_AREA)
            small = cv2.GaussianBlur(small, (0, 0), 2.8)
            small = cv2.addWeighted(small, 1.0 - strength, np.full_like(small, tint[::-1]), strength, 0)
            big = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC)
            buf[y0 - y:y1 - y, x0 - x:x1 - x, :3] = big[:, :, ::-1]
        surf = pygame.image.frombuffer(buf, (w, h), "RGBA")
        if a255 < 255:
            surf.set_alpha(a255)
        screen.blit(surf, (x, y))
        edge = self.shapes.border(w, h, radius)
        edge.set_alpha(a255)
        screen.blit(edge, (x, y))


class UI:
    GUIDE = (
        ("string", "Draw a string",
         "Pinch thumb and index finger on both hands, pull apart, "
         "then let go. Longer strings sound lower."),
        ("play", "Play", "Sweep your fingertips across the strings, or touch the piano keys."),
        ("piano", "Open a piano",
         "Make an L with thumb and index finger on both hands to frame "
         "a rectangle, and hold still."),
        ("clear", "Clear", "Close one hand into a fist, then open it again."),
    )

    def __init__(self, app):
        self.app = app
        self.shapes = Shapes()
        self.glass = Glass(self.shapes)
        self.W = self.H = 0
        self.u = 1.0
        self.fonts = None
        self.hit = []
        self.hover = None
        self.pressed = None
        self.mouse = (-1, -1)
        self.last_mouse_t = time.perf_counter()
        self.chrome = 1.0
        self.seg_x = None
        self.rec_morph = 0.0
        self.guide_a = 0.0
        self.tip_text = None
        self.tip_a = 0.0
        self.toast = None
        self.dock_top = 0
        self._t = time.perf_counter()
        self._icons = {}
        self._bg = None
        self._dim = None

    def resize(self, w, h, dpi=1.0):
        self.W, self.H = w, h
        self.u = clamp(max(min(w / 1920.0, h / 1080.0), dpi * 0.8), 0.8, 3.0)
        self.glass.u = self.u
        self.fonts = Fonts(self.u)
        self.seg_x = None
        self._bg = None
        self._dim = None
        self._icons.clear()

    # -- small drawing helpers
    def _blit(self, screen, surf, x, y, alpha=1.0):
        surf.set_alpha(int(255 * clamp(alpha, 0.0, 1.0)))
        screen.blit(surf, (int(round(x)), int(round(y))))

    def text(self, screen, s, x, y, weight="regular", size=14, color=(255, 255, 255), alpha=1.0, anchor="tl"):
        surf = self.fonts.render(s, weight, size, color)
        w, h = surf.get_size()
        if anchor == "c":
            x, y = x - w / 2.0, y - h / 2.0
        elif anchor == "ml":
            y = y - h / 2.0
        elif anchor == "mr":
            x, y = x - w, y - h / 2.0
        self._blit(screen, surf, x, y, alpha)
        return w, h

    def _wrap(self, text, weight, size, max_w):
        font = self.fonts.get(weight, size)
        lines, cur = [], ""
        for word in text.split():
            trial = (cur + " " + word).strip()
            if cur and font.size(trial)[0] > max_w:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        if cur:
            lines.append(cur)
        return lines

    def text_alpha(self, text, px):
        """Text as an alpha mask (used to engrave the wordmark on the piano)."""
        try:
            surf = self.fonts.raw("semibold", px).render(text, True, (255, 255, 255))
            return np.ascontiguousarray(pygame.surfarray.array_alpha(surf).T)
        except Exception:
            return None

    def show_toast(self, text, action=None, label=None, dur=3.2):
        self.toast = {"text": text, "action": action, "label": label, "t0": time.perf_counter(), "dur": dur}

    # -- mouse
    def _at(self, pos):
        for rect, name, arg in reversed(self.hit):
            if rect.collidepoint(pos):
                return (name, arg)
        return None

    def mouse_move(self, pos):
        self.mouse = pos
        self.last_mouse_t = time.perf_counter()
        self.hover = self._at(pos)

    def mouse_down(self, pos):
        self.last_mouse_t = time.perf_counter()
        self.pressed = self._at(pos)

    def mouse_up(self, pos):
        hit = self._at(pos)
        action = hit if hit is not None and hit == self.pressed else None
        self.pressed = None
        return action

    # -- frame
    def draw(self, screen, canvas, now):
        app = self.app
        dt = clamp(now - self._t, 0.0, 0.1)
        self._t = now
        self.hit = []
        busy = app.guide_open or app.countdown is not None or (self.hover is not None and self.hover[0] != "toast")
        show = busy or now - self.last_mouse_t < 4.0 or now - app.t_started < 8.0
        self.chrome = approach(self.chrome, 1.0 if show else 0.0, dt, 7.0)
        self.guide_a = approach(self.guide_a, 1.0 if app.guide_open else 0.0, dt, 10.0)
        self.rec_morph = approach(self.rec_morph, 1.0 if app.recorder.active else 0.0, dt, 12.0)
        a = self.chrome
        self._labels(screen, now)
        if a > 0.02:
            self._status(screen, canvas, a)
            self._ratios(screen, canvas, a, dt)
        self._dock(screen, canvas, a, now)
        self._rec_chip(screen, canvas, now)
        self._tip(screen, canvas, dt, now)
        self._toast(screen, canvas, now)
        if self.guide_a > 0.02:
            self._guide(screen, canvas)
        if app.countdown is not None:
            self._countdown(screen, now)
        if app.debug:
            self._hud(screen)
        self.hover = self._at(self.mouse)

    def _labels(self, screen, now):
        u = self.u
        for x, y, text, a in self.app.labels(now):
            t = self.fonts.render(text, "semibold", 13.5)
            h = int(28 * u)
            w = t.get_width() + int(22 * u)
            bg = self.shapes.rect(w, h, h // 2, (16, 16, 20, 176))
            self._blit(screen, bg, x - w / 2.0, y - h / 2.0, a)
            self._blit(screen, t, x - t.get_width() / 2.0, y - t.get_height() / 2.0, a)

    def _status(self, screen, canvas, a):
        app, u = self.app, self.u
        n = app.hand_count
        parts = ["No hands yet" if n == 0 else "1 hand" if n == 1 else "2 hands"]
        if app.strings:
            parts.append(f"{len(app.strings)} string" + ("s" if len(app.strings) != 1 else ""))
        if app.piano is not None:
            parts.append("piano")
        name = self.fonts.render(APP_NAME, "semibold", 15)
        info = self.fonts.render(" \u00b7 ".join(parts), "regular", 13)
        h, pad, dot, gap = int(40 * u), int(16 * u), max(4, int(7 * u)), int(10 * u)
        w = pad + name.get_width() + gap + dot + gap + info.get_width() + pad
        x, y = int(24 * u), int(22 * u)
        self.glass.draw(screen, canvas, (x, y, w, h), h // 2, a)
        cy = y + h // 2
        self._blit(screen, name, x + pad, cy - name.get_height() / 2.0, a)
        led = self.shapes.rect(dot, dot, dot // 2, (52, 199, 89, 255) if n else (142, 142, 147, 255))
        self._blit(screen, led, x + pad + name.get_width() + gap, cy - dot / 2.0, a)
        self._blit(screen, info, x + pad + name.get_width() + gap + dot + gap, cy - info.get_height() / 2.0, a * 0.72)

    def _ratios(self, screen, canvas, a, dt):
        app, u = self.app, self.u
        n, sw, h, pad = len(RATIOS), int(74 * u), int(40 * u), int(4 * u)
        w = n * sw + 2 * pad
        x, y = (self.W - w) // 2, int(22 * u)
        self.glass.draw(screen, canvas, (x, y, w, h), h // 2, a)
        target = x + pad + app.ratio_index * sw
        self.seg_x = target if self.seg_x is None else approach(self.seg_x, target, dt, 16.0)
        knob = self.shapes.rect(sw, h - 2 * pad, (h - 2 * pad) // 2, (255, 255, 255, 54))
        self._blit(screen, knob, self.seg_x, y + pad, a)
        for i, (label, _) in enumerate(RATIOS):
            level = 1.0 if i == app.ratio_index else 0.86 if self.hover == ("ratio", i) else 0.6
            self.text(screen, label, x + pad + i * sw + sw / 2.0, y + h / 2.0, "semibold", 13.5,
                      alpha=a * level, anchor="c")
            if a > 0.5:
                self.hit.append((pygame.Rect(x + pad + i * sw, y, sw, h), "ratio", i))

    def _button(self, screen, rect, name, label, a, caption=None, enabled=True):
        x, y, w, h = rect
        level = 0.10
        if enabled and self.pressed == (name, None):
            level = 0.26
        elif enabled and self.hover == (name, None):
            level = 0.18
        self._blit(screen, self.shapes.rect(w, h, h // 2, (255, 255, 255, int(255 * level))), x, y, a)
        ta = a * (1.0 if enabled else 0.38)
        if caption:
            self.text(screen, caption, x + w / 2.0, y + h * 0.29, "semibold", 9, alpha=ta * 0.55, anchor="c")
            self.text(screen, label, x + w / 2.0, y + h * 0.64, "semibold", 13.5, alpha=ta, anchor="c")
        else:
            self.text(screen, label, x + w / 2.0, y + h / 2.0, "semibold", 14, alpha=ta, anchor="c")
        if a > 0.5 and enabled:
            self.hit.append((pygame.Rect(x, y, w, h), name, None))

    def _dock(self, screen, canvas, a, now):
        app, u = self.app, self.u
        bh, pad, gap, rd = int(46 * u), int(13 * u), int(10 * u), int(58 * u)
        h = rd + 2 * int(9 * u)
        ws = [int(158 * u), int(92 * u), rd, int(92 * u), int(84 * u)]
        w = sum(ws) + gap * 4 + pad * 2
        x = (self.W - w) // 2
        y = self.H - int(26 * u) - h + int((1.0 - a) * 40 * u)
        self.dock_top = y if a > 0.02 else self.H - int(10 * u)
        if a <= 0.02:
            return
        self.glass.draw(screen, canvas, (x, y, w, h), h // 2, a)
        by, cx = y + (h - bh) // 2, x + pad
        self._button(screen, (cx, by, ws[0], bh), "tuning", TUNINGS[app.tuning_index][0], a, caption="TUNING")
        cx += ws[0] + gap
        self._button(screen, (cx, by, ws[1], bh), "clear", "Clear", a,
                     enabled=bool(app.strings or app.piano is not None))
        cx += ws[1] + gap
        self._record_button(screen, cx, y + (h - rd) // 2, rd, a, now)
        cx += rd + gap
        self._button(screen, (cx, by, ws[3], bh), "guide", "Guide", a)
        cx += ws[3] + gap
        self._button(screen, (cx, by, ws[4], bh), "quit", "Quit", a)

    def _record_button(self, screen, x, y, d, a, now):
        app, u = self.app, self.u
        hov = self.hover == ("record", None)
        self._blit(screen, self.shapes.ring(d, max(2, int(3 * u)), (255, 255, 255, 255 if hov else 224)), x, y, a)
        full = d - 2 * max(4, int(6.5 * u))
        size = int(round(lerp(full, 22 * u, self.rec_morph)))
        rad = int(round(lerp(full / 2.0, 6 * u, self.rec_morph)))
        col = (255, 69, 58, 255)
        if app.recorder.saving:
            col = (142, 142, 147, 255)
        elif app.countdown is not None and int(now * 4) % 2 == 0:
            col = (255, 132, 124, 255)
        self._blit(screen, self.shapes.rect(size, size, rad, col), x + (d - size) / 2.0, y + (d - size) / 2.0, a)
        if a > 0.5:
            self.hit.append((pygame.Rect(x, y, d, d), "record", None))

    def _rec_chip(self, screen, canvas, now):
        rec, u = self.app.recorder, self.u
        if rec.active:
            label, dot = fmt_time(rec.elapsed), (255, 69, 58, 255 if int(now * 2) % 2 == 0 else 96)
            min_w = self.fonts.get("semibold", 14).size("00:00")[0]
        elif rec.saving:
            label, dot = "Saving" + "." * (1 + int(now * 3) % 3), None
            min_w = self.fonts.get("semibold", 14).size("Saving...")[0]
        else:
            return
        t = self.fonts.render(label, "semibold", 14)
        h, pad, ds = int(40 * u), int(16 * u), max(6, int(10 * u))
        lead = ds + int(9 * u) if dot else 0
        w = pad * 2 + lead + max(min_w, t.get_width())
        x, y = self.W - int(24 * u) - w, int(22 * u)
        self.glass.draw(screen, canvas, (x, y, w, h), h // 2, 1.0)
        if dot:
            self._blit(screen, self.shapes.rect(ds, ds, ds // 2, dot), x + pad, y + (h - ds) / 2.0)
        self._blit(screen, t, x + pad + lead, y + (h - t.get_height()) / 2.0)

    def _capsule(self, screen, canvas, text, cx, y, a, bottom=False, extra=None):
        u = self.u
        t = self.fonts.render(text, "regular", 14.5)
        e = self.fonts.render(extra, "semibold", 14.5, (120, 205, 255)) if extra else None
        gap = int(14 * u) if e else 0
        h, pad = int(38 * u), int(18 * u)
        w = pad * 2 + t.get_width() + (gap + e.get_width() if e else 0)
        x = int(cx - w / 2.0)
        y = int((y - h if bottom else y) + (1.0 - a) * 8 * u)
        self.glass.draw(screen, canvas, (x, y, w, h), h // 2, a)
        self._blit(screen, t, x + pad, y + (h - t.get_height()) / 2.0, a)
        if e:
            self._blit(screen, e, x + pad + t.get_width() + gap, y + (h - e.get_height()) / 2.0, a)
        return pygame.Rect(x, y, w, h)

    def _tip(self, screen, canvas, dt, now):
        app = self.app
        want = None if (app.guide_open or app.countdown is not None) else app.coach_text(now)
        if want != self.tip_text:
            self.tip_a = approach(self.tip_a, 0.0, dt, 14.0)
            if self.tip_a < 0.04:
                self.tip_text = want
        elif want is not None:
            self.tip_a = approach(self.tip_a, 1.0, dt, 8.0)
        if self.tip_text and self.tip_a > 0.03:
            self._capsule(screen, canvas, self.tip_text, self.W // 2, self.dock_top - int(16 * self.u),
                          self.tip_a, bottom=True)

    def _toast(self, screen, canvas, now):
        t = self.toast
        if not t:
            return
        age = now - t["t0"]
        if age > t["dur"]:
            self.toast = None
            return
        a = clamp(min(age / 0.18, (t["dur"] - age) / 0.3), 0.0, 1.0)
        y = int(22 * self.u) + int(40 * self.u) + int(12 * self.u)
        rect = self._capsule(screen, canvas, t["text"], self.W // 2, y, a, extra=t["label"])
        if t["action"] and a > 0.5:
            self.hit.append((rect, "toast", None))

    def _icon(self, kind, size):
        key = (kind, size)
        surf = self._icons.get(key)
        if surf is not None:
            return surf
        n = size * 4
        big = pygame.Surface((n, n), pygame.SRCALPHA)
        c, lw = (255, 255, 255, 255), max(2, int(n * 0.075))
        if kind == "string":
            a, b = (n * 0.17, n * 0.80), (n * 0.83, n * 0.20)
            pygame.draw.line(big, c, a, b, lw)
            pygame.draw.circle(big, c, a, n * 0.12)
            pygame.draw.circle(big, c, b, n * 0.12)
        elif kind == "play":
            pts = [(n * (0.06 + 0.88 * i / 48.0), n * (0.5 + 0.20 * math.sin(i / 48.0 * math.pi * 3.0)))
                   for i in range(49)]
            pygame.draw.lines(big, c, False, pts, lw)
            pygame.draw.circle(big, c, (n * 0.5, n * 0.5), n * 0.13)
        elif kind == "piano":
            r = pygame.Rect(int(n * 0.08), int(n * 0.22), int(n * 0.84), int(n * 0.56))
            pygame.draw.rect(big, c, r, lw, border_radius=int(n * 0.10))
            for i in (1, 2, 3):
                x = r.x + r.w * i / 4.0
                pygame.draw.line(big, c, (x, r.y + r.h * 0.5), (x, r.bottom - lw), max(2, lw // 2))
                pygame.draw.rect(big, c, pygame.Rect(int(x - n * 0.05), r.y, int(n * 0.10), int(r.h * 0.52)))
        else:
            # "clear": an opening hand as a burst
            pygame.draw.circle(big, c, (n * 0.5, n * 0.5), n * 0.15, lw)
            for i in range(8):
                ang = i * math.pi / 4.0
                p0 = (n * 0.5 + math.cos(ang) * n * 0.27, n * 0.5 + math.sin(ang) * n * 0.27)
                p1 = (n * 0.5 + math.cos(ang) * n * 0.42, n * 0.5 + math.sin(ang) * n * 0.42)
                pygame.draw.line(big, c, p0, p1, lw)
        surf = pygame.transform.smoothscale(big, (size, size))
        self._icons[key] = surf
        return surf

    def _guide(self, screen, canvas):
        u, a = self.u, self.guide_a
        if self._dim is None:
            self._dim = pygame.Surface((self.W, self.H))
            self._dim.fill((0, 0, 0))
        self._dim.set_alpha(int(96 * a))
        screen.blit(self._dim, (0, 0))
        self.hit.append((pygame.Rect(0, 0, self.W, self.H), "guide_close", None))
        w, h = int(min(880 * u, self.W - 60 * u)), int(456 * u)
        x, y = (self.W - w) // 2, (self.H - h) // 2 + int((1.0 - a) * 14 * u)
        self.hit.append((pygame.Rect(x, y, w, h), "none", None))
        self.glass.draw(screen, canvas, (x, y, w, h), int(30 * u), a, strength=0.64)
        px = x + int(42 * u)
        self.text(screen, "How to play", px, y + int(32 * u), "semibold", 28, alpha=a)
        self.text(screen, "Your hands are the instrument. Nothing to touch.", px, y + int(76 * u),
                  "regular", 15, alpha=a * 0.62)
        col_gap, isz = int(28 * u), int(56 * u)
        cw = (w - int(84 * u) - col_gap) // 2
        top, row_h = y + int(126 * u), int(118 * u)
        for i, (icon, title, desc) in enumerate(self.GUIDE):
            cx, cy = px + (i % 2) * (cw + col_gap), top + (i // 2) * row_h
            self._blit(screen, self.shapes.rect(isz, isz, int(16 * u), (255, 255, 255, 28)), cx, cy, a)
            ic = self._icon(icon, int(30 * u))
            self._blit(screen, ic, cx + (isz - ic.get_width()) / 2.0, cy + (isz - ic.get_height()) / 2.0, a * 0.95)
            tx = cx + isz + int(16 * u)
            self.text(screen, title, tx, cy + int(1 * u), "semibold", 16.5, alpha=a)
            ly = cy + int(28 * u)
            for line in self._wrap(desc, "regular", 13.5, cw - isz - int(16 * u)):
                self.text(screen, line, tx, ly, "regular", 13.5, alpha=a * 0.66)
                ly += int(20 * u)
        fy = y + h - int(66 * u)
        bw, bh = int(156 * u), int(42 * u)
        bx = x + w - int(42 * u) - bw
        keys = "R record   Space clear   Z undo   T tuning   Esc quit"
        if self.fonts.get("regular", 12.5).size(keys)[0] < bx - px - int(16 * u):
            self.text(screen, keys, px, fy + bh / 2.0, "regular", 12.5, alpha=a * 0.5, anchor="ml")
        hov = self.hover == ("guide_close", "button")
        self._blit(screen, self.shapes.rect(bw, bh, bh // 2, (255, 255, 255, 255 if hov else 232)), bx, fy, a)
        self.text(screen, "Start playing", bx + bw / 2.0, fy + bh / 2.0, "semibold", 14.5,
                  color=(20, 20, 24), alpha=a, anchor="c")
        self.hit.append((pygame.Rect(bx, fy, bw, bh), "guide_close", "button"))

    def _countdown(self, screen, now):
        u = self.u
        left = self.app.countdown - now
        if left <= 0.0:
            return
        n = int(math.ceil(left))
        frac = n - left  # 0 -> 1 inside each second
        d = int(300 * u)
        self._blit(screen, self.shapes.rect(d, d, d // 2, (0, 0, 0, 104)),
                   (self.W - d) / 2.0, (self.H - d) / 2.0)
        t = self.fonts.render(str(n), "light", 190)
        scale = 1.0 + 0.10 * (1.0 - ease_out(frac * 3.0))
        if scale > 1.004:
            t = pygame.transform.smoothscale(t, (int(t.get_width() * scale), int(t.get_height() * scale)))
        self._blit(screen, t, (self.W - t.get_width()) / 2.0, (self.H - t.get_height()) / 2.0 - 8 * u,
                   clamp((1.0 - frac) * 4.0, 0.0, 1.0))

    def _hud(self, screen):
        app, u = self.app, self.u
        st = app.stats
        lines = (
            f"{st['fps']:.0f} fps",
            f"tracking {st['track_ms']:.0f} ms",
            f"drawing {st['draw_ms']:.0f} ms",
            f"camera {app.camera.info}",
            f"canvas {app.stage.w}x{app.stage.h}",
        )
        y = int(84 * u)
        for line in lines:
            self.text(screen, line, self.W - int(26 * u), y, "semibold", 12, alpha=0.85, anchor="mr")
            y += int(18 * u)

    def draw_loading(self, screen, progress, status, error=None):
        u = self.u
        if self._bg is None or self._bg.get_size() != (self.W, self.H):
            yy, xx = np.mgrid[0:36, 0:64]
            v = np.clip(1.0 - np.hypot((xx - 32) / 40.0, (yy - 12) / 26.0), 0.0, 1.0) ** 2
            small = np.dstack([8 + 26 * v, 8 + 20 * v, 12 + 30 * v]).astype(np.uint8)
            big = cv2.resize(cv2.resize(small, (256, 144), interpolation=cv2.INTER_CUBIC),
                             (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            self._bg = pygame.image.frombuffer(big.tobytes(), (self.W, self.H), "RGB")
        screen.blit(self._bg, (0, 0))
        cx, cy = self.W / 2.0, self.H / 2.0
        self.text(screen, APP_NAME, cx, cy - 56 * u, "light", 88, anchor="c")
        self.text(screen, "air harp and piano", cx, cy + 14 * u, "regular", 16, alpha=0.55, anchor="c")
        if error:
            y = cy + 74 * u
            for line in self._wrap(error, "regular", 15, min(self.W - 80 * u, 760 * u)):
                self.text(screen, line, cx, y, "regular", 15, color=(255, 168, 158), anchor="c")
                y += 24 * u
            self.text(screen, "Press Esc to quit", cx, y + 16 * u, "regular", 13, alpha=0.5, anchor="c")
            return
        bw, bh = int(220 * u), max(2, int(3 * u))
        bx, by = int(cx - bw / 2.0), int(cy + 72 * u)
        pygame.draw.rect(screen, (46, 46, 54), (bx, by, bw, bh), border_radius=bh)
        pygame.draw.rect(screen, (236, 236, 240),
                         (bx, by, max(bh, int(bw * clamp(progress, 0.0, 1.0))), bh),
                         border_radius=bh)
        self.text(screen, status, cx, by + 26 * u, "regular", 13, alpha=0.5, anchor="c")


# The application
def make_dpi_aware():
    if sys.platform != "win32":
        return 1.0
    import ctypes
    try:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
        return max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96.0)
    except Exception:
        return 1.0


def make_icon():
    surf = pygame.Surface((64, 64), pygame.SRCALPHA)
    pygame.draw.rect(surf, (22, 22, 28), (0, 0, 64, 64), border_radius=14)
    for i, col in enumerate(((255, 190, 110), (255, 232, 186), (140, 228, 255), (198, 168, 255))):
        pygame.draw.line(surf, col, (15 + i * 10, 12), (19 + i * 10, 52 - i * 7), 3)
    return surf


class App:
    def __init__(self, args):
        self.args = args
        self.debug = args.debug
        self.dpi = make_dpi_aware()
        pygame.display.init()
        pygame.font.init()
        self.fullscreen = not args.windowed
        self.t_started = time.perf_counter()
        self.running = True
        self.quitting = False
        self.guide_open = True
        self.countdown = None
        self.dots = True
        self.tuning_index = args.tuning
        self.ratio_index = args.ratio
        self.stage = None
        self.tracker = None
        self.strings, self.piano, self.fading, self.undo_stack = [], None, [], []
        self.ripples, self.releases = [], []
        self.hands = HandTracker()
        self.hand_count = 0
        self.last_hand_t = self.t_started
        self.face, self.face_seen = None, 0.0
        self.draw = None        # two-hand pinch in progress (a new string)
        self.frame = None       # two-hand rectangle in progress (a new piano)
        self.block_until = 0.0
        self.last_res, self.last_seq = None, 0
        self.fade_in_t = self.t_started
        self.coach = {"string": False, "pluck": False, "more": False, "piano": False, "clear": False}
        self.coach_stage, self.coach_since = None, self.t_started
        self.stats = {
            "fps": 0.0, "track_ms": 0.0, "draw_ms": 0.0, "frames": 0,
            "hand_frames": 0, "face_frames": 0, "results": 0, "max_hands": 0,
        }
        self.ui = UI(self)
        self.audio = AudioEngine()
        self.bank = SampleBank(self.audio.ok)
        self.recorder = Recorder(args.out, self.audio)
        self._make_window()
        self.camera = Camera(args.camera, args.cam_res[0], args.cam_res[1])
        self.tracker = Tracker(self.camera, self.stage.aspect, face=not args.no_face)
        self._queue_sounds()

    # -- window and canvas
    def _make_window(self):
        pygame.display.set_caption(APP_NAME)
        try:
            pygame.display.set_icon(make_icon())
        except Exception:
            pass
        if self.fullscreen:
            self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            self.screen = pygame.display.set_mode(self.args.size, pygame.RESIZABLE)
        self._on_resize()

    def _on_resize(self):
        self.screen = pygame.display.get_surface()
        self.win = self.screen.get_size()
        self.ui.resize(self.win[0], self.win[1], self.dpi)
        self.backdrop = None
        self._direct = None
        self.canvas = np.zeros((self.win[1], self.win[0], 3), np.uint8)
        self._apply_ratio(self.ratio_index, announce=False)

    def toggle_fullscreen(self):
        if self.recorder.active or self.countdown is not None:
            return
        self.fullscreen = not self.fullscreen
        self._make_window()

    def _apply_ratio(self, index, announce=True):
        W, H = self.win
        ratio = RATIOS[index][1]
        had = bool(self.strings or self.piano is not None)
        self.ratio_index = index
        if ratio is None:
            self.stage = Stage(W / H)
            self.stage_rect = (0, 0, W, H)  # fill the whole window
        else:
            self.stage = Stage(ratio)
            m = int(18 * self.ui.u)
            sw = int(min(W - 2 * m, (H - 2 * m) * ratio))
            sh = int(sw / ratio)
            self.stage_rect = ((W - sw) // 2, (H - sh) // 2, sw, sh)
        if self.tracker is not None:
            self.tracker.aspect = self.stage.aspect
        if had:
            self.audio.release_all(0.3)
        self.strings, self.piano, self.fading, self.undo_stack = [], None, [], []
        self.ripples, self.releases = [], []
        self.hands = HandTracker()
        self.draw = self.frame = None
        self.face = None
        self.last_res = None
        self.backdrop = None
        self.fade_in_t = time.perf_counter()
        if announce and had:
            self.ui.show_toast("Canvas changed, instruments cleared")

    def to_win(self, x, y):
        sx, sy, sw, sh = self.stage_rect
        return sx + x * sw / self.stage.w, sy + y * sh / self.stage.h

    def _queue_sounds(self):
        scale = TUNINGS[self.tuning_index][1]
        for m in range(HARP_LO, HARP_HI + 1):
            if scale is None or m % 12 in scale:
                self.bank.request("harp", (m - 69) * 100, priority=1, warm=True)
        for m in sorted(range(PIANO_LO, PIANO_HI + 1), key=lambda v: abs(v - 62)):
            self.bank.request("piano", (m - 69) * 100, priority=3)
        for m in range(HARP_LO, HARP_HI + 1):
            self.bank.request("harp", (m - 69) * 100, priority=4)

    # -- input
    def _events(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.request_quit()
            elif e.type == pygame.KEYDOWN:
                self._key(e.key)
            elif e.type == pygame.MOUSEMOTION:
                self.ui.mouse_move(e.pos)
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self.ui.mouse_down(e.pos)
            elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
                act = self.ui.mouse_up(e.pos)
                if act:
                    self.action(*act)
            elif e.type == pygame.VIDEORESIZE and not self.fullscreen:
                self._on_resize()

    def _key(self, key):
        if key in (pygame.K_ESCAPE, pygame.K_q):
            self.request_quit()
            return
        if self.guide_open and key not in (pygame.K_F3, pygame.K_F11):
            self.guide_open = False
            if key in (pygame.K_h, pygame.K_F1, pygame.K_RETURN, pygame.K_SPACE):
                return
        if key == pygame.K_r:
            self.action("record")
        elif key in (pygame.K_SPACE, pygame.K_c, pygame.K_BACKSPACE, pygame.K_DELETE):
            self.action("clear")
        elif key == pygame.K_z:
            self.undo()
        elif key == pygame.K_t:
            self.action("tuning")
        elif key in (pygame.K_h, pygame.K_F1):
            self.action("guide")
        elif key == pygame.K_d:
            self.dots = not self.dots
        elif key == pygame.K_F3:
            self.debug = not self.debug
        elif key in (pygame.K_F11, pygame.K_f):
            self.toggle_fullscreen()
        elif pygame.K_1 <= key <= pygame.K_9 and key - pygame.K_1 < len(RATIOS):
            self.action("ratio", key - pygame.K_1)

    def action(self, name, arg=None):
        if name == "ratio":
            if arg == self.ratio_index:
                return
            if self.recorder.active or self.countdown is not None:
                self.ui.show_toast("Stop recording to change the canvas")
                return
            self._apply_ratio(arg)
        elif name == "tuning":
            self.tuning_index = (self.tuning_index + 1) % len(TUNINGS)
            scale = TUNINGS[self.tuning_index][1]
            for s in self.strings:
                s.retune(self.stage, scale)
                self.bank.request("harp", s.cents, priority=0)
            self.ui.show_toast("Tuning: " + TUNINGS[self.tuning_index][0], dur=1.8)
        elif name == "clear":
            self.clear()
        elif name == "record":
            self.toggle_record()
        elif name == "guide":
            self.guide_open = not self.guide_open
        elif name == "guide_close":
            self.guide_open = False
        elif name == "quit":
            self.request_quit()
        elif name == "toast":
            t = self.ui.toast
            if t and t["action"]:
                t["action"]()

    def request_quit(self):
        if self.recorder.active:
            self.recorder.stop()  # save first, then leave
        self.quitting = True

    def toggle_record(self):
        rec = self.recorder
        if rec.saving:
            return
        if rec.active:
            rec.stop()
        elif self.countdown is not None:
            self.countdown = None
        else:
            self.guide_open = False
            self.countdown = time.perf_counter() + 3.0

    # -- clearing and undo
    def _release_piano(self, pn, now):
        for k in pn.keys:
            if k.holders:
                k.holders.clear()
                k.t_off = now
        for h in self.hands.hands:
            h.keys.clear()

    def clear(self, origin=None):
        now = time.perf_counter()
        if not self.strings and self.piano is None:
            return
        self.undo_stack.append(("clear", list(self.strings), self.piano))
        for s in self.strings:
            s.dying = now
            self.fading.append(s)
        if self.piano is not None:
            self._release_piano(self.piano, now)
            self.piano.dying = now
            self.fading.append(self.piano)
        self.strings, self.piano, self.releases = [], None, []
        self.audio.release_all(0.45)
        self.block_until = now + 0.8
        if origin is not None:
            self.ripples.append((float(origin[0]), float(origin[1]), now, (255.0, 255.0, 255.0)))
        self.coach["clear"] = True
        self.ui.show_toast("Cleared", label="Z to undo", dur=2.6)

    def undo(self):
        if not self.undo_stack:
            return
        now = time.perf_counter()
        kind, a, b = self.undo_stack.pop()
        if kind == "clear":
            for s in a:
                s.dying, s.born, s.armed_at = None, now, now + 0.3
            self.strings = list(a) + self.strings
            if b is not None and self.piano is None:
                b.dying, b.born, b.armed_at = None, now, now + 0.4
                self.piano = b
            self.fading = [o for o in self.fading if o not in a and o is not b]
            self.ui.show_toast("Restored", dur=1.6)
        elif kind == "string":
            if a in self.strings:
                self.strings.remove(a)
                a.dying = now
                self.fading.append(a)
        elif kind == "piano" and self.piano is b:
            self._release_piano(b, now)
            b.dying = now
            self.fading.append(b)
            self.piano = None
            if a is not None:  # a = the piano it replaced (or None)
                a.dying, a.born, a.armed_at = None, now, now + 0.4
                self.piano = a
                self.fading = [o for o in self.fading if o is not a]

    # -- hints
    def coach_text(self, now):
        c = self.coach
        if self.hand_count == 0 and now - self.last_hand_t > 3.0:
            return "Hold your hands up so the camera can see them"
        stage = next((k for k in ("string", "pluck", "more", "piano", "clear") if not c[k]), None)
        if stage != self.coach_stage:
            self.coach_stage, self.coach_since = stage, now
        elif stage not in (None, "string") and now - self.coach_since > 22.0:
            c[stage] = True  # do not nag: move on
        if stage == "string":
            if self.draw is not None:
                return "Let go to place the string"
            return "Pinch thumb and index finger on both hands, then pull apart"
        if stage == "pluck":
            return "Sweep a fingertip across the string to play it"
        if stage == "more":
            return "Draw more strings: longer strings sound lower"
        if stage == "piano":
            return "Frame a rectangle with both hands (thumbs and index fingers) and hold still for a piano"
        if stage == "clear":
            return "Close your fist and open it again to clear everything"
        return None

    def labels(self, now):
        """Small captions attached to things in the picture: (window x, window y, text, alpha)."""
        out, u, st = [], self.ui.u, self.stage
        d = self.draw
        if d is not None:
            x, y = self.to_win((d["a"][0] + d["b"][0]) / 2.0, (d["a"][1] + d["b"][1]) / 2.0)
            out.append((x, y - 30 * u, d["name"], 1.0))
        f = self.frame
        if f is not None and not f["done"]:
            x, y = self.to_win((f["rect"][0] + f["rect"][2]) / 2.0, (f["rect"][1] + f["rect"][3]) / 2.0)
            out.append((x, y, "Hold still" if f["ok"] else "Make it bigger", 1.0))
        if self.strings or self.piano is not None:
            for h in self.hands.hands:
                if h.visible and h.fist_armed:
                    x, y = self.to_win(h.center[0], h.center[1] - h.scale * 0.95)
                    out.append((x, y, "Open to clear", 1.0))
        for s in self.strings:
            age = now - s.born
            if age < 1.3:
                x, y = self.to_win((s.ax + s.bx) / 2.0 + s.nx * 26 * st.s,
                                   (s.ay + s.by) / 2.0 + s.ny * 26 * st.s)
                out.append((x, y, s.name, clamp((1.3 - age) / 0.4, 0.0, 1.0)))
        return out

    # -- gestures
    def _update(self, res, now):
        st = self.stage
        st.unit = st.h / max(1e-6, res.crop_y)
        dets = []
        for lm, world in res.hands:
            px = np.empty((21, 2), np.float64)
            px[:, 0] = lm[:, 0] * st.w
            px[:, 1] = lm[:, 1] * st.h
            dets.append((px, lm[:, 2].astype(np.float64) * st.w, world))
        for h in self.hands.update(dets, res.t, now, st.unit):
            for tip, ki in list(h.keys.items()):
                self._key_up(ki, (h.id, tip), now)
        hands = [h for h in self.hands.hands if h.visible]
        self.hand_count = len(hands)
        if hands:
            self.last_hand_t = now
        if res.face is not None:
            f = res.face.astype(np.float64) * (st.w, st.h)
            self.face = f if self.face is None else self.face * 0.45 + f * 0.55
            self.face_seen = now
        self._gesture_draw(hands, now)
        self._gesture_frame(hands, now)
        self._gesture_fist(hands, now)
        self._triggers(hands, now)
        s = self.stats
        s["results"] += 1
        s["track_ms"] = res.ms if s["track_ms"] == 0.0 else s["track_ms"] * 0.9 + res.ms * 0.1
        s["hand_frames"] += 1 if hands else 0
        s["face_frames"] += 1 if res.face is not None else 0
        s["max_hands"] = max(s["max_hands"], len(hands))

    def _gesture_draw(self, hands, now):
        """Both hands pinching: a string is stretched between them; letting go places it."""
        d = self.draw
        if d is None:
            if not (len(hands) == 2 and hands[0].pinch and hands[1].pinch
                    and self.frame is None and now > self.block_until):
                return
            self.draw = d = {
                "t0": now, "hands": (hands[0], hands[1]), "lost": None, "name": "", "cents": None,
                "a": hands[0].pinch_pt.copy(), "b": hands[1].pinch_pt.copy(),
                "fa": hands[0].firm_pt.copy(), "fb": hands[1].firm_pt.copy(),
            }
            self.guide_open = False
        h0, h1 = d["hands"]
        if h0.visible and h1.visible and h0.pinch and h1.pinch:
            d["a"] = d["a"] + (h0.pinch_pt - d["a"]) * 0.7
            d["b"] = d["b"] + (h1.pinch_pt - d["b"]) * 0.7
            d["fa"], d["fb"], d["lost"] = h0.firm_pt.copy(), h1.firm_pt.copy(), None
        else:
            tracked = h0 in self.hands.hands and h1 in self.hands.hands
            if tracked and not (h0.visible and h1.visible):  # short tracking dropout
                if d["lost"] is None:
                    d["lost"] = now
                if now - d["lost"] < 0.3:
                    return
            self._commit_string(d, now)
            self.draw = None
            return
        length = float(math.hypot(d["b"][0] - d["a"][0], d["b"][1] - d["a"][1]))
        cents, name = tune(HARP_FULL_FREQ * self.stage.diag / max(1.0, length), TUNINGS[self.tuning_index][1])
        if cents != d["cents"]:
            self.bank.request("harp", cents, priority=0)
        d["cents"] = cents
        d["name"] = name if length >= HARP_MIN_FRAC * self.stage.diag else "Pull apart"

    def _commit_string(self, d, now):
        st = self.stage
        lo, hi = np.array([2.0, 2.0]), np.array([st.w - 3.0, st.h - 3.0])
        a, b = np.clip(d["fa"], lo, hi), np.clip(d["fb"], lo, hi)
        if now - d["t0"] < 0.2 or math.hypot(b[0] - a[0], b[1] - a[1]) < HARP_MIN_FRAC * st.diag:
            return
        if len(self.strings) >= 48:
            old = self.strings.pop(0)
            old.dying = now
            self.fading.append(old)
        s = HarpString(a, b, st, TUNINGS[self.tuning_index][1], now)
        self.strings.append(s)
        self.undo_stack.append(("string", s, None))
        self.coach["string"] = True
        if len(self.strings) >= 3:
            self.coach["more"] = True
        self._sound_string(s, 0.5, 0.55, (a + b) * 0.5, now)  # let the new string speak

    def _gesture_frame(self, hands, now):
        """Both hands making an L: they frame a rectangle; holding still opens a piano there."""
        f = self.frame
        st = self.stage
        both = (len(hands) == 2 and self.draw is None and now > self.block_until
                and all(h.pose == "frame" and h.pose_frames >= 2 for h in hands))
        if not both:
            if f is not None and now - f["seen"] > 0.25:
                self.frame = None
            return
        pts = np.array([q for h in hands for q in ((h.pts[2] + h.pts[5]) * 0.5, h.pts[4], h.pts[8])])
        rect = np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])
        rect = np.clip(rect, [4, 4, 4, 4], [st.w - 5, st.h - 5, st.w - 5, st.h - 5])
        if f is None:
            self.frame = f = {"rect": rect, "anchor": rect.copy(), "t0": now, "seen": now, "done": False, "ok": False}
            self.guide_open = False
        else:
            f["rect"] = f["rect"] + (rect - f["rect"]) * 0.4
            f["seen"] = now
        if f["done"]:
            return
        f["ok"] = bool(f["rect"][2] - f["rect"][0] >= 0.40 * st.unit and f["rect"][3] - f["rect"][1] >= 0.11 * st.unit)
        if not f["ok"] or float(np.abs(f["rect"] - f["anchor"]).max()) > 0.07 * st.unit:
            f["anchor"], f["t0"] = f["rect"].copy(), now  # must be big enough and held still
        elif now - f["t0"] >= FRAME_HOLD:
            f["done"] = True
            self._create_piano(f["rect"], now)

    def _create_piano(self, rect, now):
        old = self.piano
        if old is not None:
            self._release_piano(old, now)
            old.dying = now
            self.fading.append(old)
        pn = Piano(rect, self.stage, now, self.ui.text_alpha)
        self.piano = pn
        for k in pn.keys:
            self.bank.request("piano", k.cents, priority=0)
        self.undo_stack.append(("piano", old, pn))
        self.coach["piano"] = True
        self.ripples.append((pn.x + pn.w / 2.0, pn.y + pn.h / 2.0, now, (255.0, 255.0, 255.0)))

    def _gesture_fist(self, hands, now):
        """Close a fist and open it again: everything is cleared."""
        for h in hands:
            if h.pose == "open":
                if (h.fist_armed and h.fist_t0 is not None and now - h.fist_t0 < 3.0
                        and now > self.block_until and self.draw is None):
                    self.clear(origin=h.center)
                h.fist_armed, h.fist_t0, h.last_open = False, None, now
            elif h.pose == "fist":
                if h.fist_t0 is None:
                    if now - h.last_open < 1.2:
                        h.fist_t0 = now
                elif now - h.fist_t0 > 3.0:  # held too long: not the gesture
                    h.fist_armed, h.fist_t0, h.last_open = False, None, -1e9
                elif now - h.fist_t0 > 0.15:
                    h.fist_armed = True

    # -- playing
    def _sound_string(self, s, u, vol, pos, now, hand=None, tip=None):
        snd, arr = self.bank.get("harp", s.cents)
        if arr is not None:
            self.audio.play(snd, arr, vol, clamp(pos[0] / self.stage.w * 2.0 - 1.0, -1.0, 1.0))
        s.pluck(now, u, vol)
        self.ripples.append((float(pos[0]), float(pos[1]), now, s.color))
        if hand is not None:
            hand.flash[tip] = (now, s.color)

    def _key_down(self, pn, ki, holder, speed, now, hand, tip, silent):
        k = pn.keys[ki]
        k.holders.add(holder)
        if silent or now - k.t_on < 0.07:
            return
        k.t_on = now
        snd, arr = self.bank.get("piano", k.cents)
        if arr is not None:
            if k.voice is not None:
                self.audio.release(k.voice, 0.08)
            vol = clamp(0.42 + 0.58 * (speed / 2.0) ** 0.7, 0.42, 1.0)
            pan = clamp((k.x0 + k.x1) * 0.5 / self.stage.w * 2.0 - 1.0, -1.0, 1.0)
            k.voice = self.audio.play(snd, arr, vol, pan)
        hand.flash[tip] = (now, tuple(float(c) for c in k.color))
        self.coach["pluck"] = True

    def _key_up(self, ki, holder, now):
        pn = self.piano
        if pn is None or ki >= len(pn.keys):
            return
        k = pn.keys[ki]
        k.holders.discard(holder)
        if not k.holders:
            k.t_off = now
            if k.voice is not None:
                # the damper falls, but never cuts a note short
                self.releases.append((max(now, k.t_on + PIANO_MIN_NOTE), k.voice))
                k.voice = None

    def _triggers(self, hands, now):
        """Fingertips crossing strings pluck them; fingertips entering piano keys strike them."""
        st = self.stage
        busy = self.draw is not None or (self.frame is not None and not self.frame["done"])
        dead = 0.008 * st.unit  # a small dead zone so jitter cannot re-pluck
        pn = self.piano if (self.piano is not None and self.piano.dying is None) else None
        for h in hands:
            p = h.pts
            q = h.prev if h.prev is not None else p
            inv_dt = 1.0 / max(h.dt, 1e-3)
            if len(h.sides) > 800:
                h.sides.clear()
            for ti in PLAY_FINGERS:
                x, y = float(p[ti, 0]), float(p[ti, 1])
                qx, qy = float(q[ti, 0]), float(q[ti, 1])
                playing = h.active[TIPS.index(ti)]
                for s in self.strings:
                    sd = (x - s.ax) * s.nx + (y - s.ay) * s.ny
                    if -dead <= sd <= dead:
                        continue
                    side = 1 if sd > 0.0 else -1
                    key = (s.id, ti)
                    old = h.sides.get(key, 0)
                    h.sides[key] = side
                    if (old == 0 or old == side or busy or h.fresh or not playing
                            or now < s.armed_at or now - s.last_pluck < 0.09):
                        continue
                    sq = (qx - s.ax) * s.nx + (qy - s.ay) * s.ny
                    if sq * sd < 0.0:
                        t = sq / (sq - sd)
                        cx, cy = qx + (x - qx) * t, qy + (y - qy) * t
                    else:
                        cx, cy = x, y
                    u = ((cx - s.ax) * s.dx + (cy - s.ay) * s.dy) / s.length
                    if -0.03 <= u <= 1.03:
                        speed = abs(sd - sq) * inv_dt / st.unit
                        vol = clamp(0.35 + 0.65 * (speed / 2.2) ** 0.7, 0.35, 1.0)
                        uu = clamp(u, 0.0, 1.0) * s.length
                        self._sound_string(s, u, vol, (s.ax + s.dx * uu, s.ay + s.dy * uu), now, h, ti)
                        self.coach["pluck"] = True
                if pn is not None:
                    cur = h.keys.get(ti)
                    new = pn.key_at(x, y, cur) if playing else None
                    if new != cur:
                        if cur is not None:
                            self._key_up(cur, (h.id, ti), now)
                        if new is None:
                            h.keys.pop(ti, None)
                        else:
                            h.keys[ti] = new
                            speed = math.hypot(x - qx, y - qy) * inv_dt / st.unit
                            self._key_down(pn, new, (h.id, ti), speed, now, h, ti,
                                           silent=busy or h.fresh or now < pn.armed_at)

    # -- every frame
    def _tick(self, now):
        if self.countdown is not None and now >= self.countdown:
            self.countdown = None
            try:
                self.recorder.start(self.stage.w, self.stage.h)
            except Exception as exc:
                self.ui.show_toast(f"Could not start recording: {exc}", dur=6.0)
        result = self.recorder.result
        if result is not None:
            self.recorder.result = None
            path, err = result
            if path is not None:
                self.ui.show_toast(f"Saved to {path.parent.name}: {path.name}",
                                   action=lambda p=path: reveal_in_folder(p), label="Show in folder", dur=8.0)
            else:
                self.ui.show_toast(f"The recording could not be saved: {err}", dur=8.0)
        if self.releases:
            later = []
            for t, voice in self.releases:
                if now >= t:
                    self.audio.release(voice, PIANO_RELEASE)
                else:
                    later.append((t, voice))
            self.releases = later
        if self.fading:
            self.fading = [o for o in self.fading if o.dying is not None and now - o.dying < 0.45]
        if self.ripples:
            self.ripples = [r for r in self.ripples if now - r[2] < 0.6]
        if not self.guide_open:
            self.guide_auto_until = None
        elif self.guide_auto_until is not None and now > self.guide_auto_until:
            self.guide_open = False
        problem = self.camera.error or self.tracker.error
        if problem and not self._err_shown:
            self._err_shown = True
            self.ui.show_toast(problem, dur=30.0)

    def _render(self, now):
        st = self.stage
        if self.last_res is not None:
            st.set_frame(self.last_res.frame)
        else:
            st.img[:] = 0
        hands = [h for h in self.hands.hands if h.visible]
        for o in self.fading:
            if isinstance(o, Piano):
                st.blit_piano(o, now, ())
        if self.piano is not None:
            st.blit_piano(self.piano, now, hands)
        # 1) the soft light layer
        lines = []
        for s in itertools.chain((o for o in self.fading if isinstance(o, HarpString)), self.strings):
            fade = s.fade(now)
            if fade > 0.01:
                pts, vib = st.string_points(s, now)
                st.string_glow(s, pts, vib, fade)
                lines.append((s, pts, vib, fade))
        d = self.draw
        if d is not None:
            col = pitch_color(d["cents"] if d["cents"] is not None else 0)
            k = 0.55 + 0.25 * math.sin(now * 6.0)
            st.glow_line(np.array([d["a"], d["b"]]), (col[0] * k, col[1] * k, col[2] * k), 9.0 * st.s)
        for x, y, t0, col in self.ripples:
            st.ripple(x, y, now - t0, col)
        if self.dots:
            for h in hands:
                st.hand_glow(h, now)
                if h.fist_armed and (self.strings or self.piano is not None):
                    k = 0.6 + 0.3 * math.sin(now * 9.0)
                    st.glow_ring(h.center[0], h.center[1], h.scale * 0.75,
                                 (255 * k, 255 * k, 255 * k), 5.0 * st.s)
        st.flush_glow()
        # 2) the crisp layer
        for s, pts, vib, fade in lines:
            st.string_core(s, pts, vib, fade)
        if d is not None:
            st.ghost_line(d["a"], d["b"], now)
        f = self.frame
        if f is not None and not f["done"]:
            st.ghost_rect(f["rect"], (now - f["t0"]) / FRAME_HOLD, f["ok"])
        if self.dots:
            st.draw_face(self.face, clamp(1.0 - (now - self.face_seen - 0.25) / 0.3, 0.0, 1.0))
            for h in hands:
                st.draw_hand(h, now)
        if self.recorder.active:
            self.recorder.add_frame(st.img)
        self._present(now)

    def _present(self, now):
        """Put the stage in the window (with a blurred backdrop when it does not fill it) + interface."""
        W, H = self.win
        st = self.stage
        x, y, w, h = self.stage_rect
        fade = clamp((now - self.fade_in_t) / 0.3, 0.0, 1.0)
        if (w, h) == (W, H):
            if (st.w, st.h) == (W, H):
                canvas = st.img
            else:
                self.canvas = canvas = cv2.resize(st.img, (W, H), dst=self.canvas,
                                                  interpolation=cv2.INTER_AREA if st.w > W else cv2.INTER_LINEAR)
            if fade < 1.0:
                canvas = cv2.convertScaleAbs(canvas, alpha=fade)
        else:
            canvas = self.canvas
            self._frame_no += 1
            if self.backdrop is None or self._frame_no % 3 == 0:
                src = self.last_res.frame if self.last_res is not None else st.img
                small = cv2.resize(src, (64, max(8, int(64 * H / W))), interpolation=cv2.INTER_AREA)
                small = cv2.convertScaleAbs(cv2.GaussianBlur(small, (0, 0), 5), alpha=0.42, beta=5)
                mid = cv2.resize(small, (256, max(32, int(256 * H / W))), interpolation=cv2.INTER_CUBIC)
                self.backdrop = cv2.resize(mid, (W, H), interpolation=cv2.INTER_LINEAR)
            np.copyto(canvas, self.backdrop)
            view = cv2.resize(st.img, (w, h), interpolation=cv2.INTER_AREA if st.w > w else cv2.INTER_LINEAR)
            roi = canvas[y:y + h, x:x + w]
            if fade < 1.0:
                view = cv2.addWeighted(view, fade, np.ascontiguousarray(roi), 1.0 - fade, 0)
            r = int(min(22 * self.ui.u, w // 4, h // 4))  # rounded corners of the floating canvas
            if r >= 2:
                if self._corner is None or self._corner.shape[0] != 2 * r:
                    self._corner = rounded_mask(2 * r, 2 * r, r).astype(np.float32)[:, :, None] / 255.0
                cm = self._corner
                for sy, sx, my, mx in (
                    (slice(0, r), slice(0, r), slice(0, r), slice(0, r)),
                    (slice(0, r), slice(w - r, w), slice(0, r), slice(r, 2 * r)),
                    (slice(h - r, h), slice(0, r), slice(r, 2 * r), slice(0, r)),
                    (slice(h - r, h), slice(w - r, w), slice(r, 2 * r), slice(r, 2 * r)),
                ):
                    k = cm[my, mx]
                    view[sy, sx] = (view[sy, sx] * k + roi[sy, sx] * (1.0 - k)).astype(np.uint8)
            roi[:] = view
        self._to_window(canvas)
        self.ui.draw(self.screen, canvas, now)
        pygame.display.flip()

    def _to_window(self, canvas):
        """Copy the picture into the window: straight into its pixel memory when the format allows."""
        W, H = self.win
        scr = self.screen
        if self._direct is None:
            masks = tuple(scr.get_masks()[:3])
            self._direct = (scr.get_bytesize() == 4 and scr.get_pitch() == W * 4
                            and masks in ((0xFF0000, 0xFF00, 0xFF), (0xFF, 0xFF00, 0xFF0000)))
            self._direct_code = cv2.COLOR_BGR2BGRA if masks[0] == 0xFF0000 else cv2.COLOR_BGR2RGBA
        if self._direct:
            try:
                view = scr.get_view("0")
                arr = np.frombuffer(view, np.uint8).reshape(H, W, 4)
                cv2.cvtColor(canvas, self._direct_code, dst=arr)
                del arr, view
                return
            except Exception:
                self._direct = False
        scr.blit(pygame.image.frombuffer(canvas, (W, H), "BGR"), (0, 0))

    # -- start-up, main loop, shutdown
    def _loading(self):
        clock = pygame.time.Clock()
        shown, t0 = 0.0, time.perf_counter()
        while True:
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_q)):
                    return False
                if e.type == pygame.VIDEORESIZE and not self.fullscreen:
                    self._on_resize()
            error = self.camera.error or self.tracker.error
            cam = self.camera.frame is not None
            snd = self.bank.warm_progress()
            shown = approach(shown, 0.25 * cam + 0.35 * self.tracker.ready + 0.40 * snd, 1.0 / 60.0, 6.0)
            if not cam:
                status = "Starting the camera"
            elif not self.tracker.ready:
                status = self.tracker.status
            else:
                status = "Tuning the strings"
            self.ui.draw_loading(self.screen, shown, status, error)
            pygame.display.flip()
            clock.tick(60)
            elapsed = time.perf_counter() - t0
            if not error and cam and self.tracker.ready and snd >= 1.0 and elapsed > 0.9:
                return True
            if self.args.autoquit and elapsed > self.args.autoquit + 25.0:
                return False

    def run(self):
        self.guide_auto_until = None
        self._frame_no = 0
        self._corner = None
        self._err_shown = False
        if not self._loading():
            return
        now = time.perf_counter()
        self.t_started = self.fade_in_t = self.ui.last_mouse_t = self.last_hand_t = now
        self.guide_auto_until = now + 15.0
        t_prev, cursor = now, True
        while self.running:
            self._events()
            res = self.tracker.wait(self.last_seq, 0.04)
            now = time.perf_counter()
            if res is not None:
                self.last_seq = res.seq
                if abs(res.aspect - self.stage.aspect) < 1e-6:  # ignore pictures of the old canvas shape
                    self.last_res = res
                    self._update(res, now)
            self._tick(now)
            t0 = time.perf_counter()
            self._render(now)
            t1 = time.perf_counter()
            s = self.stats
            s["frames"] += 1
            s["draw_ms"] = (t1 - t0) * 1000.0 if s["draw_ms"] == 0.0 else s["draw_ms"] * 0.9 + (t1 - t0) * 100.0
            if t1 > t_prev:
                s["fps"] = 1.0 / (t1 - t_prev) if s["fps"] == 0.0 else s["fps"] * 0.92 + 0.08 / (t1 - t_prev)
            t_prev = t1
            want_cursor = (not self.fullscreen) or self.ui.chrome > 0.3
            if want_cursor != cursor:
                pygame.mouse.set_visible(want_cursor)
                cursor = want_cursor
            if self.args.autoquit and now - self.t_started > self.args.autoquit:
                self.request_quit()
            if self.quitting and not self.recorder.saving:
                self.running = False

    def report(self):
        s = self.stats
        print(f"[lyra] window {self.win[0]}x{self.win[1]}, canvas {self.stage.w}x{self.stage.h}, "
              f"camera {self.camera.info or 'not opened'}")
        print(f"[lyra] {s['frames']} frames drawn at {s['fps']:.1f} fps "
              f"(drawing {s['draw_ms']:.1f} ms, tracking {s['track_ms']:.1f} ms)")
        print(f"[lyra] tracking results {s['results']}: hands in {s['hand_frames']} "
              f"(up to {s['max_hands']} at once), face in {s['face_frames']}")
        print(f"[lyra] sound {'on' if self.audio.ok else 'off (' + str(self.audio.error) + ')'}, "
              f"ffmpeg {'found' if self.recorder.ffmpeg else 'missing'}")
        for problem in (self.camera.error, self.tracker.error):
            if problem:
                print(f"[lyra] problem: {problem}")

    def shutdown(self):
        try:
            if self.recorder.active:
                self.recorder.stop()
            t0 = time.perf_counter()
            while self.recorder.saving and time.perf_counter() - t0 < 180.0:
                time.sleep(0.05)
        except Exception:
            pass
        for part in (self.tracker, getattr(self, "camera", None)):
            try:
                if part is not None:
                    part.close()
            except Exception:
                pass
        if self.args.stats:
            try:
                self.report()
            except Exception:
                traceback.print_exc()
        try:
            pygame.mixer.quit()
        except Exception:
            pass
        pygame.quit()


def parse_size(text, default):
    try:
        w, h = str(text).lower().replace(":", "x").split("x")
        return max(320, int(w)), max(240, int(h))
    except Exception:
        return default


def parse_args(argv=None):
    p = argparse.ArgumentParser(prog="lyra", description="Lyra: an air harp and piano you play with your hands.")
    p.add_argument("--camera", default="0", help="camera number (0, 1, ...) or a video file path")
    p.add_argument("--cam-res", default="1280x720", help="camera resolution to ask for, e.g. 1920x1080")
    p.add_argument("--ratio", default="Full", help="starting canvas: Full, 16:9, 9:16, 4:3, 1:1 or any a:b")
    p.add_argument("--tuning", default="pentatonic", help="pentatonic, major, chromatic or pure")
    p.add_argument("--size", default="1280x800", help="window size used with --windowed")
    p.add_argument("--windowed", action="store_true", help="run in a window instead of full screen")
    p.add_argument("--debug", action="store_true", help="show speed numbers (same as F3)")
    p.add_argument("--out", default=None, help="folder for recordings (default: Videos/Lyra)")
    p.add_argument("--no-face", action="store_true", help="turn the face marker off")
    p.add_argument("--stats", action="store_true", help="print a short report when the app closes")
    p.add_argument("--autoquit", type=float, default=0.0, help="close after this many seconds (for testing)")
    a = p.parse_args(argv)
    a.cam_res = parse_size(a.cam_res, (1280, 720))
    a.size = parse_size(a.size, (1280, 800))
    label = a.ratio.strip().lower()
    index = next((i for i, (name, _) in enumerate(RATIOS) if name.lower() == label), None)
    if index is None:
        try:
            w, h = label.replace("x", ":").split(":")  # any custom shape, e.g. --ratio 4:9
            value = float(w) / float(h)
            if not 0.3 <= value <= 3.5:
                raise ValueError(label)
            RATIOS.append((f"{w}:{h}", value))
            index = len(RATIOS) - 1
        except Exception:
            index = 0
    a.ratio = index
    wanted = a.tuning.strip().lower()[:4]
    a.tuning = next((i for i, (name, _) in enumerate(TUNINGS) if name.lower().startswith(wanted)), 0)
    return a


def main(argv=None):
    args = parse_args(argv)
    app = None
    try:
        app = App(args)
        app.run()
    except KeyboardInterrupt:
        pass
    finally:
        if app is not None:
            app.shutdown()
        else:
            pygame.quit()


if __name__ == "__main__":
    main()
