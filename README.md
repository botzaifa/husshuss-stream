# Dab Tracking (Streamlit)

Streamlit web interface for real-time **dab** and **half-dab** detection using MediaPipe Pose Landmarker and OpenCV. Works both on **Streamlit Community Cloud** (via browser WebRTC webcam) and **locally**.

## Project Structure

- `app.py`: Streamlit UI, sidebar controls, session metrics, WebRTC browser stream, and optional local OpenCV loop.
- `src/dabs.py`: Pure geometric dab/half-dab recognition and `DabDetector` state machine.
- `src/tracking.py`: Pose model loading, frame processing (`DabTrackerSession`, `WebRtcDabProcessor`), HUD overlays, and `HUSS` pop animations.
- `src/audio.py`: Cross-platform HUSS sound loader and non-blocking playback (`afplay`, `pw-play`, `paplay`, `aplay`, `play`, `ffplay`, `winsound`, plus raw WAV bytes for browser playback).
- `sounds/`: WAV clips (`huss1.wav` – `huss6.wav`).
- `packages.txt`: Debian system libraries required by MediaPipe on Streamlit Cloud (`libgl1`, `libglib2.0-0`, `libgles2`, `libegl1`).
- `requirements.txt`: Python dependencies using `opencv-contrib-python-headless` for headless cloud containers.
- `tests/`: Camera-free unit tests (`test_dabs.py`, `test_tracking.py`, `test_audio.py`).

## Run Locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit (typically `http://localhost:8501`), choose **Browser Webcam (WebRTC)** (or **Local OpenCV Camera**), and press **START**.

## Deploy to Streamlit Cloud

Push `husshuss-stream` (including `packages.txt` and `requirements.txt`) to GitHub and deploy `app.py`. Use **Browser Webcam (WebRTC)** and **Browser** audio output on Streamlit Cloud.

## Tests

```bash
python -m unittest discover -s tests -v
```
