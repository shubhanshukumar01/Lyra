# Lyra

**An air harp and piano you play with your hands in front of your webcam.**

Pinch with both hands and pull them apart to draw a glowing harp string in the air, then sweep a finger across it to pluck it. Frame a rectangle with your fingers and a piano keyboard appears that you can play by touching the keys. No controller, no MIDI keyboard, just a webcam.

<p align="center">
  <a href="assets/lyra_demo.mp4">
    <img src="assets/lyra_preview.gif" alt="Lyra demo: drawing harp strings and playing an air piano with hand gestures" width="640">
  </a>
  <br>
  <sub>Preview at 2× speed. <a href="assets/lyra_demo.mp4"><b>Watch the full demo with sound (35 s, MP4)</b></a></sub>
</p>

---

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running Lyra](#running-lyra)
- [How to play](#how-to-play)
- [Keyboard shortcuts](#keyboard-shortcuts)
- [Command-line options](#command-line-options)
- [Recording your performance](#recording-your-performance)
- [Tunings](#tunings)
- [Tips for good tracking](#tips-for-good-tracking)
- [Troubleshooting](#troubleshooting)
- [How it works](#how-it-works)
- [Project layout](#project-layout)

## Features

- **Air harp.** Draw as many strings as you like, at any angle. Their length sets the pitch: a string half as long sounds one octave higher.
- **Air piano.** Frame a rectangle with both hands to open a playable keyboard (C2 to C7), sized and placed where you framed it.
- **All ten fingers play.** Every fingertip can pluck strings and press keys.
- **Snaps to a scale.** Strings snap to Pentatonic, Major or Chromatic notes, or use pure, unsnapped pitch.
- **Gesture controls.** Clear everything with a fist and undo with a key.
- **Built-in recorder.** Saves an MP4 (H.264 video + AAC audio) of the canvas with clean, studio-rendered sound.
- **Any canvas shape.** Full screen, 16:9, 9:16 (portrait, for phone videos), 4:3, 1:1 or any custom ratio.
- **Synthesised sound.** Notes are generated in real time with low-latency audio. No sample files are needed.
- **One file.** The whole app lives in `lyra.py`.

## Requirements

| | |
|---|---|
| **Python** | 3.10 or newer (tested on 3.12 and 3.13) |
| **OS** | Windows 10/11 (main target). macOS and Linux should work too. |
| **Hardware** | Any webcam. Speakers or headphones. |
| **Internet** | Only on the first run, to download two small hand/face tracking models (about 11 MB). |

Python packages (installed from `requirements.txt`):

- `mediapipe` for hand and face tracking
- `opencv-contrib-python` for camera capture and image processing
- `numpy` for sound synthesis and maths
- `pygame-ce` for the window, fonts and audio
- `imageio-ffmpeg`, which bundles ffmpeg for MP4 recordings

## Installation

### 1. Get the code

```bash
git clone https://github.com/shubhanshukumar01/Lyra.git
cd Lyra
```

Or click **Code → Download ZIP** on GitHub and unzip it.

### 2. Create a virtual environment (recommended)

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

> If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\activate.bat` from Command Prompt.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Running Lyra

```bash
python lyra.py
```

Lyra opens full screen with your default camera. On the **first run** it downloads the hand and face tracking models into a `lyra_models` folder next to `lyra.py` (or `~/.lyra/models` if that folder can't be written to). After that it works offline.

Common ways to start it:

```bash
python lyra.py --windowed          # run in a window instead of full screen
python lyra.py --camera 1          # use a second camera
python lyra.py --ratio 9:16        # portrait canvas, good for phone videos
python lyra.py --tuning major      # start with the Major scale
```

Press **H** at any time to open the in-app guide, and **Esc** to quit.

## How to play

Stand or sit so both hands are visible to the camera, about an arm's length away.

| Gesture | How |
|---|---|
| **Draw a string** | Pinch thumb and index finger on **both** hands, pull your hands apart, then release. Longer strings sound lower; half the length is one octave up. |
| **Play the harp** | Sweep any fingertip across a string to pluck it. |
| **Open a piano** | Make an **"L"** shape with thumb and index finger on **both** hands to frame a rectangle, and hold still for a moment (about 1 second). A keyboard appears inside the frame. Framing a new one replaces the old piano. |
| **Play the piano** | Touch the keys with any fingertip. |
| **Clear everything** | Close one hand into a **fist**, then open it again. (Press **Z** right after to undo.) |

The string colour shows its pitch, from warm gold for low notes through aqua to lavender for high ones.

## Keyboard shortcuts

| Key | Action |
|---|---|
| `R` | Start / stop recording |
| `Space` (or `C`, `Backspace`, `Delete`) | Clear all strings and the piano |
| `Z` | Undo the last string, piano or clear |
| `T` | Cycle the tuning (Pentatonic → Major → Chromatic → Pure ratio) |
| `1`–`5` | Canvas shape: Full, 16:9, 9:16, 4:3, 1:1 |
| `H` or `F1` | Show / hide the guide |
| `D` | Toggle the finger dots |
| `F11` or `F` | Toggle full screen |
| `F3` | Show performance stats |
| `Esc` or `Q` | Quit |

## Command-line options

| Option | Default | Description |
|---|---|---|
| `--camera N\|PATH` | `0` | Camera number (`0`, `1`, …) or a path to a video file to use as input |
| `--cam-res WxH` | `1280x720` | Camera resolution to request, e.g. `1920x1080` |
| `--ratio R` | `Full` | Starting canvas: `Full`, `16:9`, `9:16`, `4:3`, `1:1` or any `a:b` (e.g. `4:5`) |
| `--tuning T` | `pentatonic` | `pentatonic`, `major`, `chromatic` or `pure` |
| `--windowed` | off | Run in a window instead of full screen |
| `--size WxH` | `1280x800` | Window size used with `--windowed` |
| `--out DIR` | `Videos/Lyra` | Folder where recordings are saved |
| `--no-face` | off | Turn the face marker off |
| `--debug` | off | Show speed numbers (same as `F3`) |
| `--stats` | off | Print a short performance report when the app closes |
| `--autoquit SECONDS` | `0` | Close automatically after this many seconds (for testing) |

Run `python lyra.py --help` for the full list.

## Recording your performance

Press **R** to start recording and **R** again to stop. Lyra saves an MP4 named like `Lyra 2026-12-18 at 15.30.00.mp4` to:

- **Windows:** `C:\Users\<you>\Videos\Lyra`
- **macOS:** `~/Movies/Lyra`
- **Other:** `~/Lyra`

Use `--out` to pick another folder. The recording captures the canvas at 30 fps, up to 1080p on the short side. The audio is rendered separately at full quality rather than captured from your speakers, so it's clean and free of room noise. If ffmpeg isn't available, Lyra saves the video and a separate `.wav` file instead.

## Tunings

| Tuning | Notes a string can snap to |
|---|---|
| **Pentatonic** (default) | C D E G A, which always sound good together |
| **Major** | C D E F G A B |
| **Chromatic** | All 12 semitones |
| **Pure ratio** | No snapping. The pitch follows the exact string length. |

Harp strings range from A2 (a string as long as the canvas diagonal) up to A6. Press `T` (or click the **Tuning** button in the top bar) to switch tuning while playing. Strings you've already drawn are retuned instantly.

## Tips for good tracking

- **Light your hands from the front.** Avoid a bright window behind you.
- **Keep both hands in view.** Pinch and "L" gestures need both hands to be seen.
- **Use a plain background** if tracking gets jittery.
- **Close other apps that use the camera** (Teams, Zoom, browser tabs) before starting.
- For lower latency, try `--cam-res 1280x720` on slower machines, or a higher resolution on fast ones.

## Troubleshooting

**"Lyra needs a few packages that are not installed"**
Activate your virtual environment and run `python -m pip install -r requirements.txt`.

**"No camera found"**
Close other apps using the camera and check your OS camera privacy settings (Windows: *Settings → Privacy & security → Camera*, and allow desktop apps). Try `--camera 1` if you have more than one camera.

**The model download fails on first run**
Check your internet connection or proxy. You can also download the two files by hand and put them in a `lyra_models` folder next to `lyra.py`:
- [`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)
- [`face_landmarker.task`](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)

**No sound**
Check that the right output device is selected in your system's sound settings. Lyra still runs without audio, but notes will be silent.

**It feels laggy**
Press `F3` to see the frame rate. Lower the camera resolution with `--cam-res 960x540`, run with `--windowed`, or close heavy background apps.

## How it works

1. **Camera thread.** Captures frames from your webcam (DirectShow / Media Foundation on Windows).
2. **Tracking thread.** Google's MediaPipe Hand Landmarker finds 21 points on each hand, and the Face Landmarker finds an optional face marker. A One-Euro filter smooths the points so they stay steady without lagging.
3. **Gesture recognition.** Hand poses (pinch, "L" frame, fist, open) are worked out from finger angles and distances relative to hand size.
4. **Music.** Each string's length becomes a pitch and snaps to the chosen scale. Plucked strings and piano keys are synthesised with NumPy on background threads and played through pygame's low-latency mixer.
5. **Rendering.** The camera image, glowing strings, piano and glassy UI are composited with OpenCV and drawn with pygame.
6. **Recording.** Frames are streamed to ffmpeg (H.264). On stop, the notes you played are re-rendered into a clean audio track and muxed in as AAC.

## Project layout

```
Lyra/
├── lyra.py              # the whole application
├── requirements.txt     # Python dependencies
├── assets/
│   ├── lyra_demo.mp4    # full demo video
│   └── lyra_preview.gif # README preview
└── lyra_models/         # created on first run (not in the repo)
```
