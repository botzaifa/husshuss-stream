"""MediaPipe pose tracking, frame annotation, and HUSS pop animations."""
from dataclasses import dataclass
import random
import threading
import time
import urllib.request

import cv2
import numpy as np

from src.dabs import DabDetector, DabEvent, SHOULDER, WRIST

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)

# Colours are (blue, green, red), as OpenCV expects.
MINT, VIOLET, GOLD, CORAL, SKY = (185, 255, 65), (255, 160, 210), (60, 200, 255), (110, 120, 255), (255, 200, 90)
WHITE, GREY, DARK = (245, 247, 250), (150, 150, 150), (25, 20, 18)
HAND_COLOR = {"Left": MINT, "Right": VIOLET}
HAND_POINTS = {"Left": (15, 17, 19, 21), "Right": (16, 18, 20, 22)}   # wrist, pinky, index, thumb
HUSS_COLORS = (GOLD, MINT, CORAL, VIOLET, SKY)
POP_LIFE = 1.0    # seconds each HUSS stays on screen


# ---------- Model ----------

def download_model():
    """Download Google's pose model straight into memory. Nothing is saved to disk."""
    with urllib.request.urlopen(MODEL_URL, timeout=30) as response:
        return response.read()


def create_landmarker(model):
    """Build a MediaPipe PoseLandmarker in VIDEO running mode from in-memory bytes."""
    import mediapipe as mp
    vision = mp.tasks.vision
    options = vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=model),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.PoseLandmarker.create_from_options(options)


# ---------- Drawing ----------

def label(frame, text, x, y, color=MINT, scale=0.52):
    """Text on a dark box with a coloured edge."""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x = int(np.clip(x, 0, frame.shape[1] - w))
    y = int(np.clip(y, 0, frame.shape[0] - h))
    box = frame[y:y + h, x:x + w]
    box[:] = box * 0.18 + np.array(DARK) * 0.82
    cv2.rectangle(frame, (x, y), (x + 2, y + h - 1), color, -1)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 1, cv2.LINE_AA)


def draw_hands(frame, xy, visibility, dab_side=None):
    """A box with bracketed corners around each hand. The dabbing hand turns gold."""
    height, width = frame.shape[:2]
    shoulder_width = np.linalg.norm(xy[SHOULDER["Left"]] - xy[SHOULDER["Right"]])
    for side, ids in HAND_POINTS.items():
        if visibility[ids[0]] < 0.5:
            continue
        points = xy[list(ids)].astype(float)
        wrist, fingers = points[0], points[1:].mean(axis=0)
        center = wrist + 0.9 * (fingers - wrist)
        half = max(1.4 * np.linalg.norm(points - center, axis=1).max(), 0.22 * shoulder_width, 28)
        x0, y0 = np.maximum(center - half, 0).astype(int)
        x1, y1 = np.minimum(center + half, (width - 1, height - 1)).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        color = GOLD if side == dab_side else HAND_COLOR[side]
        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 1, cv2.LINE_AA)
        for x, y, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(frame, (x, y), (x + 16 * dx, y), color, 3, cv2.LINE_AA)
            cv2.line(frame, (x, y), (x, y + 16 * dy), color, 3, cv2.LINE_AA)
        text = side + ("  /  DAB" if side == dab_side else "")
        label(frame, text, x0, y0 - 42 if y0 >= 100 else y1 + 8, color)


def draw_speed_meter(frame, speed, threshold, x, y, w=240, h=14):
    """Bar showing wrist speed. The white tick in the middle is the speed a dab needs."""
    fill = int(w * min(speed / (2 * max(threshold, 1e-6)), 1))
    cv2.rectangle(frame, (x, y), (x + w, y + h), DARK, -1)
    cv2.rectangle(frame, (x, y), (x + fill, y + h), GOLD if speed >= threshold else MINT, -1)
    cv2.line(frame, (x + w // 2, y - 4), (x + w // 2, y + h + 4), WHITE, 2)


def draw_big_text(frame, text, x, y, scale, color):
    thick = 3
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, DARK, thick + 6, cv2.LINE_AA)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick, cv2.LINE_AA)


@dataclass
class Pop:
    """One HUSS on screen."""
    x: float
    y: float
    angle: float
    size: float
    color: tuple
    born: float


def make_pop(count, hand, width, height, now, others=(), rng=random):
    """A new HUSS near the hand (or the upper middle), away from HUSSes already showing.

    count picks the colour, so two in a row never match.
    """
    if hand is None:
        hand = (rng.uniform(0.3, 0.7) * width, rng.uniform(0.3, 0.55) * height)
    taken = [(p.x, p.y - 50 * (now - p.born)) for p in others]

    def space_around(spot):    # text is wide, so side-by-side gaps count for less
        return min((np.hypot((spot[0] - x) / 2.5, spot[1] - y) for x, y in taken), default=1e9)

    spots = [
        (
            np.clip(hand[0] + rng.uniform(-240, 240), 0.15 * width, 0.85 * width),
            np.clip(hand[1] - 20 + rng.uniform(-130, 130), 0.18 * height, 0.85 * height),
        )
        for _ in range(20)
    ]
    x, y = max(spots, key=space_around)
    return Pop(
        float(x),
        float(y),
        rng.uniform(-18, 18),
        rng.uniform(1.8, 2.6),
        HUSS_COLORS[count % len(HUSS_COLORS)],
        now,
    )


def draw_pop(frame, pop, now):
    """Draw a HUSS: it pops in big, floats up and fades. Returns False once it's gone."""
    age = now - pop.born
    if age >= POP_LIFE:
        return False
    size = pop.size * (1 + 0.6 * max(0, 1 - age / 0.12))   # starts 60% bigger, shrinks fast
    opacity = min(1, (POP_LIFE - age) / 0.4)                 # fades over the last 0.4 s
    thick = max(2, round(3 * size))

    # Draw the word on its own small image, plus a mask of where the word is.
    (tw, th), baseline = cv2.getTextSize("HUSS", cv2.FONT_HERSHEY_DUPLEX, size, thick)
    pad = thick + 8
    w, h = tw + 2 * pad, th + baseline + 2 * pad
    word, mask = np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.uint8)
    for image, outline, fill in ((word, DARK, pop.color), (mask, 255, 255)):
        cv2.putText(image, "HUSS", (pad, pad + th), cv2.FONT_HERSHEY_DUPLEX, size, outline, thick + 6, cv2.LINE_AA)
        cv2.putText(image, "HUSS", (pad, pad + th), cv2.FONT_HERSHEY_DUPLEX, size, fill, thick, cv2.LINE_AA)

    # Tilt it, onto a square big enough that the corners don't get cut off.
    square = int(np.hypot(w, h)) + 2
    tilt = cv2.getRotationMatrix2D((w / 2, h / 2), pop.angle, 1)
    tilt[:, 2] += ((square - w) / 2, (square - h) / 2)
    word = cv2.warpAffine(word, tilt, (square, square))
    mask = cv2.warpAffine(mask, tilt, (square, square))

    # Blend it onto the frame, floating upward as it ages. Skip any part off screen.
    left, top = int(pop.x) - square // 2, int(pop.y - 50 * age) - square // 2
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(frame.shape[1], left + square), min(frame.shape[0], top + square)
    if x1 > x0 and y1 > y0:
        inside = (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))
        weight = mask[inside][..., None] / 255 * opacity
        area = frame[y0:y1, x0:x1]
        area[:] = area * (1 - weight) + word[inside] * weight
    return True


def describe(event):
    """Human-readable summary of a DabEvent."""
    what = "SWIPE" if event.kind == "half" else "ARM"
    return f"{event.side.upper()} {what}  /  {event.speed:.1f} SHOULDERS/S"


# ---------- Stateful Frame Processor ----------

@dataclass
class FrameUpdate:
    """Processed frame and updated session telemetry for Streamlit rendering."""
    frame: np.ndarray
    event: DabEvent | None
    sound_index: int | None
    status: str
    speed: float
    dabs: int
    halves: int
    best: float
    fps: float

    @property
    def rgb_frame(self):
        return self.frame


class DabTrackerSession:
    """Processes webcam frames sequentially and maintains overlays and counters."""

    def __init__(self, min_speed=3.0, half_min_speed=2.0, debug=False, dabs=0, halves=0, best=0.0):
        self.detector = DabDetector(min_speed, half_min_speed)
        self.debug = debug
        self.dabs = dabs
        self.halves = halves
        self.best = best
        self.pops = []
        self.slow_dab = None
        self.last_ms = 0
        self.fps = 0.0
        self.previous = None

    def configure(self, min_speed=None, half_min_speed=None, debug=None):
        """Update detection thresholds and debug overlay flag without resetting state."""
        if min_speed is not None:
            self.detector.min_speed = min_speed
        if half_min_speed is not None:
            self.detector.half_min_speed = half_min_speed
        if debug is not None:
            self.debug = debug

    def reset(self):
        """Reset counters and active overlays."""
        self.dabs = 0
        self.halves = 0
        self.best = 0.0
        self.pops = []
        self.slow_dab = None

    def process_frame(self, picture, landmarker, now=None, output_color="RGB"):
        """Detect pose landmarks, update dab state, draw HUD, and return FrameUpdate."""
        import mediapipe as mp

        now = time.perf_counter() if now is None else now
        if self.previous is None:
            self.previous = now
        height, width = picture.shape[:2]

        rgb = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
        self.last_ms = max(self.last_ms + 1, int(now * 1000))
        result = landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
            self.last_ms,
        )

        frame = cv2.flip(picture, 1)       # mirror, so it moves like a mirror
        hands = None
        visibility = None
        if result.pose_landmarks:
            body = result.pose_landmarks[0]
            position = np.array([(p.x, p.y) for p in body])
            visibility = np.array([p.visibility for p in body])
            event = self.detector.update(position * (width, height), visibility, now)
            hands = np.column_stack((
                (1 - position[:, 0]) * (width - 1),
                position[:, 1] * (height - 1),
            )).round().astype(int)
            draw_hands(frame, hands, visibility, self.detector.pose_side)
        else:
            event = self.detector.update(None, None, now)

        sound_index = None
        if event:
            if event.kind == "slow":
                self.slow_dab = event
            else:
                if event.kind == "dab":
                    self.dabs += 1
                else:
                    self.halves += 1
                self.best = max(self.best, event.speed)
                sound_index = self.dabs + self.halves - 1
                hand = None
                if hands is not None and visibility is not None and visibility[WRIST[event.side]] >= 0.5:
                    hand = hands[WRIST[event.side]]
                self.pops.append(make_pop(self.dabs + self.halves, hand, width, height, now, self.pops))

        self.pops = [pop for pop in self.pops if draw_pop(frame, pop, now)]
        if self.slow_dab and now - self.slow_dab.time < 1.2:
            text = "too slow - snap it!"
            text_width = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.4, 3)[0][0]
            draw_big_text(frame, text, (width - text_width) // 2, height - 180, 1.4, WHITE)
            label(frame, describe(self.slow_dab), width // 2 - 220, height - 155, GREY)

        frame_time = now - self.previous
        self.previous = now
        if frame_time > 0:
            instant_fps = 1.0 / max(frame_time, 1e-6)
            self.fps = 0.9 * self.fps + 0.1 * instant_fps if self.fps else instant_fps

        status = (
            "NO PERSON" if not result.pose_landmarks
            else "DAB POSE" if self.detector.pose_side
            else "READY"
        )
        label(frame, "DAB TRACKING", 20, 20)
        label(frame, f"{self.fps:04.1f} FPS", width - 146, 20, scale=0.48)
        label(frame, f"DABS {self.dabs:02d}  /  HALF {self.halves:02d}  /  BEST {self.best:.1f} SHOULDERS/S",
              20, 70, GOLD, scale=0.48)
        label(frame, "WRIST SPEED", 20, height - 110, scale=0.44)
        draw_speed_meter(frame, self.detector.speed, self.detector.min_speed, 30, height - 66)
        label(frame, status, 290, height - 80, scale=0.44)
        if self.debug and self.detector.sweep_info:
            side, distance, speed = self.detector.sweep_info
            label(
                frame,
                f"SWEEP {side.upper()}  /  DISTANCE {distance:.2f} OF {self.detector.swipe_travel:.2f}"
                f"  /  SPEED {speed:.1f} OF {self.detector.half_min_speed:.1f}",
                width - 560,
                70,
                GREY,
                scale=0.44,
            )

        out = frame if output_color == "BGR" else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return FrameUpdate(
            frame=out,
            event=event,
            sound_index=sound_index,
            status=status,
            speed=self.detector.speed,
            dabs=self.dabs,
            halves=self.halves,
            best=self.best,
            fps=self.fps,
        )


def format_event(event):
    """Format a DabEvent as a Markdown-friendly log entry."""
    summary = describe(event).lower()
    if event.kind == "slow":
        return f"Slow dab: {summary}"
    prefix = "**DAB!**" if event.kind == "dab" else "**HALF DAB!**"
    return f"{prefix} {summary}"


class WebRtcDabProcessor:
    """Thread-safe processor for WebRTC video frames and UI telemetry polling."""

    def __init__(self, model_bytes, min_speed=3.0, half_min_speed=2.0, debug=False, max_events=12):
        self._model_bytes = model_bytes
        self._landmarker = None
        self._lock = threading.Lock()
        self._session = DabTrackerSession(min_speed=min_speed, half_min_speed=half_min_speed, debug=debug)
        self._status = "READY"
        self._events = []
        self._pending_sounds = []
        self._max_events = max_events

    def configure(self, min_speed, half_min_speed, debug):
        with self._lock:
            self._session.configure(min_speed=min_speed, half_min_speed=half_min_speed, debug=debug)

    def reset(self):
        with self._lock:
            self._session.reset()
            self._events.clear()
            self._pending_sounds.clear()

    def process_bgr(self, picture, now=None):
        """Process one BGR frame from a WebRTC video callback and return annotated BGR."""
        with self._lock:
            if self._landmarker is None:
                self._landmarker = create_landmarker(self._model_bytes)
            update = self._session.process_frame(picture, self._landmarker, now=now, output_color="BGR")
            self._status = update.status
            if update.event is not None:
                self._events.insert(0, format_event(update.event))
                del self._events[self._max_events:]
                if update.sound_index is not None:
                    self._pending_sounds.append(update.sound_index)
            return update.frame

    def snapshot(self):
        """Return latest counters/events and pop any queued sound indices."""
        with self._lock:
            sounds = list(self._pending_sounds)
            self._pending_sounds.clear()
            return {
                "dabs": self._session.dabs,
                "halves": self._session.halves,
                "best": self._session.best,
                "status": self._status,
                "events": list(self._events),
                "sounds": sounds,
            }

    def close(self):
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None
