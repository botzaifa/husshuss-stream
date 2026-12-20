"""Streamlit web app for real-time Dab & Half-Dab tracking."""
import time

import av
import cv2
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from src.audio import play_huss, read_huss_bytes
from src.tracking import (
    DabTrackerSession,
    WebRtcDabProcessor,
    create_landmarker,
    download_model,
    format_event,
)

MAX_LOG_ITEMS = 12
RTC_CONFIGURATION = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}


@st.cache_resource(show_spinner="Downloading pose model (~9 MB)...")
def get_pose_model():
    """Cache the MediaPipe Pose Landmarker bytes across Streamlit reruns."""
    return download_model()


def init_state():
    """Initialize persistent session counters and event history."""
    defaults = {
        "dabs": 0,
        "halves": 0,
        "best": 0.0,
        "events": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def trigger_audio(sound_index, audio_mode, audio_slot):
    """Play a HUSS clip using the selected audio backend."""
    if sound_index is None or audio_mode == "Muted":
        return
    if audio_mode == "System (Local)":
        play_huss(sound_index)
        return
    wav_bytes = read_huss_bytes(sound_index)
    if wav_bytes is not None:
        audio_slot.audio(wav_bytes, format="audio/wav", autoplay=True)


def render_metrics(cols, dabs, halves, best, status):
    """Render the top telemetry strip inside four st.empty() slots."""
    cols[0].metric("Full Dabs", f"{dabs:02d}")
    cols[1].metric("Half Dabs", f"{halves:02d}")
    cols[2].metric("Best Speed", f"{best:.1f} /s")
    cols[3].metric("Status", status)


def render_event_log(log_slot, events):
    """Render recent detected events in the right-hand panel."""
    with log_slot.container():
        st.subheader("Recent Activity")
        if not events:
            st.caption("No dabs detected yet.")
        else:
            for entry in events:
                st.markdown(f"- {entry}")


def run_webrtc_mode(video_col, metric_slots, log_slot, audio_slot, min_speed, half_min_speed, debug, audio_mode):
    """Stream webcam video from the user's browser via WebRTC (works on Streamlit Cloud & locally)."""
    try:
        model_bytes = get_pose_model()
    except Exception as error:
        video_col.error(f"Could not download pose model: {error}")
        return

    if "webrtc_processor" not in st.session_state:
        st.session_state.webrtc_processor = WebRtcDabProcessor(
            model_bytes,
            min_speed=min_speed,
            half_min_speed=half_min_speed,
            debug=debug,
            max_events=MAX_LOG_ITEMS,
        )
    processor = st.session_state.webrtc_processor
    processor.configure(min_speed=min_speed, half_min_speed=half_min_speed, debug=debug)

    def on_video_frame(frame: av.VideoFrame) -> av.VideoFrame:
        bgr = frame.to_ndarray(format="bgr24")
        annotated = processor.process_bgr(bgr)
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    with video_col:
        ctx = webrtc_streamer(
            key="dab-tracking-webrtc",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": {"width": {"ideal": 1280}, "height": {"ideal": 720}}, "audio": False},
            video_frame_callback=on_video_frame,
            async_processing=True,
        )

    def sync_telemetry():
        snap = processor.snapshot()
        st.session_state.dabs = snap["dabs"]
        st.session_state.halves = snap["halves"]
        st.session_state.best = snap["best"]
        st.session_state.events = snap["events"]
        status = snap["status"] if ctx.state.playing else "IDLE"
        render_metrics(metric_slots, snap["dabs"], snap["halves"], snap["best"], status)
        render_event_log(log_slot, snap["events"])
        if snap["sounds"]:
            if audio_mode == "System (Local)":
                for idx in snap["sounds"]:
                    trigger_audio(idx, audio_mode, audio_slot)
            else:
                trigger_audio(snap["sounds"][-1], audio_mode, audio_slot)

    if ctx.state.playing:
        @st.fragment(run_every=0.3)
        def live_telemetry_poller():
            sync_telemetry()

        live_telemetry_poller()
    else:
        sync_telemetry()


def run_local_opencv_mode(
    video_col, metric_slots, log_slot, audio_slot,
    run_camera, camera_index, min_speed, half_min_speed, debug, audio_mode,
):
    """Capture directly from a locally attached OpenCV camera."""
    video_slot = video_col.empty()
    render_metrics(
        metric_slots,
        st.session_state.dabs,
        st.session_state.halves,
        st.session_state.best,
        "LIVE" if run_camera else "IDLE",
    )
    render_event_log(log_slot, st.session_state.events)

    if not run_camera:
        video_slot.info("Toggle **Start Camera** in the sidebar to begin local OpenCV webcam tracking.")
        return

    try:
        model_bytes = get_pose_model()
    except Exception as error:
        st.error(f"Could not download pose model: {error}")
        return

    camera = cv2.VideoCapture(int(camera_index))
    if not camera.isOpened():
        camera.release()
        st.error(f"Can't open camera {int(camera_index)}. On Streamlit Cloud, use **Browser Webcam (WebRTC)**.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    session = DabTrackerSession(
        min_speed=min_speed,
        half_min_speed=half_min_speed,
        debug=debug,
        dabs=st.session_state.dabs,
        halves=st.session_state.halves,
        best=st.session_state.best,
    )
    last_ui_refresh = 0.0
    last_status = None

    try:
        with create_landmarker(model_bytes) as landmarker:
            while run_camera:
                ok, picture = camera.read()
                if not ok:
                    st.error(f"Lost camera {int(camera_index)}.")
                    break

                update = session.process_frame(picture, landmarker)
                video_slot.image(update.rgb_frame, channels="RGB", width="stretch")

                if update.event is not None:
                    st.session_state.events.insert(0, format_event(update.event))
                    st.session_state.events = st.session_state.events[:MAX_LOG_ITEMS]
                    if update.event.kind != "slow":
                        st.session_state.dabs = update.dabs
                        st.session_state.halves = update.halves
                        st.session_state.best = update.best
                        trigger_audio(update.sound_index, audio_mode, audio_slot)
                    render_event_log(log_slot, st.session_state.events)

                now = time.perf_counter()
                if update.event is not None or update.status != last_status or now - last_ui_refresh >= 0.15:
                    render_metrics(metric_slots, update.dabs, update.halves, update.best, update.status)
                    last_status = update.status
                    last_ui_refresh = now
    finally:
        camera.release()


def main():
    st.set_page_config(page_title="Dab Tracking", page_icon="🕺", layout="wide")
    init_state()

    st.title("Dab Tracking")
    st.caption("Stand back so your head, shoulders, and both arms are in view.")

    with st.sidebar:
        st.header("Controls")
        camera_source = st.selectbox(
            "Camera source",
            ("Browser Webcam (WebRTC)", "Local OpenCV Camera"),
            help="Use Browser Webcam on Streamlit Cloud. Local OpenCV Camera captures directly on your local machine.",
        )
        run_camera = False
        camera_index = 0
        if camera_source == "Local OpenCV Camera":
            run_camera = st.toggle("Start Camera", value=False)
            camera_index = st.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)

        min_speed = st.slider("Full dab min speed (shoulders/s)", 1.0, 8.0, 3.0, 0.1)
        half_min_speed = st.slider("Half dab min speed (shoulders/s)", 0.5, 6.0, 2.0, 0.1)
        debug = st.checkbox("Show sweep debug overlay", value=False)
        audio_mode = st.selectbox("Audio output", ("Browser", "System (Local)", "Muted"))

        col_reset, col_sound = st.columns(2)
        if col_reset.button("Reset Stats", width="stretch"):
            st.session_state.dabs = 0
            st.session_state.halves = 0
            st.session_state.best = 0.0
            st.session_state.events = []
            if "webrtc_processor" in st.session_state:
                st.session_state.webrtc_processor.reset()
            st.rerun()
        test_sound_clicked = col_sound.button("Test Sound", width="stretch")

    metric_slots = [col.empty() for col in st.columns(4)]
    video_col, side_col = st.columns([3, 1], gap="medium")
    log_slot = side_col.empty()
    audio_slot = side_col.empty()

    if test_sound_clicked:
        trigger_audio(0, audio_mode, audio_slot)

    if camera_source == "Browser Webcam (WebRTC)":
        run_webrtc_mode(
            video_col, metric_slots, log_slot, audio_slot,
            min_speed, half_min_speed, debug, audio_mode,
        )
    else:
        run_local_opencv_mode(
            video_col, metric_slots, log_slot, audio_slot,
            run_camera, camera_index, min_speed, half_min_speed, debug, audio_mode,
        )


if __name__ == "__main__":
    main()
