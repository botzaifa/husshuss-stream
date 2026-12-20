# Dab Tracking (Streamlit)

Streamlit web interface for real-time **dab** and **half-dab** detection using MediaPipe Pose Landmarker and OpenCV.

## Project Structure

- `app.py`: Streamlit UI, sidebar controls, session metrics, and live webcam loop.
- `src/dabs.py`: Pure geometric dab/half-dab recognition and `DabDetector` state machine.
- `src/tracking.py`: Pose model loading, frame processing (`DabTrackerSession`), HUD overlays, and `HUSS` pop animations.
- `src/audio.py`: Cross-platform HUSS sound loader and non-blocking playback (`afplay`, `pw-play`, `paplay`, `aplay`, `play`, `ffplay`, `winsound`).
- `sounds/`: WAV clips (`huss1.wav` – `huss6.wav`).
- `tests/`: Camera-free unit tests (`test_dabs.py`, `test_tracking.py`, `test_audio.py`).

## Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit (typically `http://localhost:8501`), then toggle **Start Camera** in the sidebar.

## Tests

```bash
python -m unittest discover -s tests -v
```
