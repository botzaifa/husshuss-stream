"""Cross-platform HUSS sound lookup and non-blocking playback."""
from pathlib import Path
import shutil
import subprocess
import sys

SOUNDS_DIR = Path(__file__).resolve().parents[1] / "sounds"
HUSS_FILES = sorted(SOUNDS_DIR.glob("huss*.wav"))

AUDIO_PLAYERS = (
    ("afplay", ()),
    ("pw-play", ()),
    ("paplay", ()),
    ("aplay", ("-q",)),
    ("play", ("-q",)),
    ("ffplay", ("-nodisp", "-autoexit", "-loglevel", "quiet")),
)
_warned_no_audio = False


def get_huss_file(number, files=None):
    """Return the WAV path for the given 0-based count, cycling through available clips."""
    clips = HUSS_FILES if files is None else list(files)
    if not clips:
        return None
    return clips[number % len(clips)]


def read_huss_bytes(number, files=None):
    """Return raw WAV bytes for browser playback, or None if no clips exist."""
    path = get_huss_file(number, files=files)
    return path.read_bytes() if path is not None and path.is_file() else None


def find_audio_player():
    """Return (executable_path, extra_args) for the first installed CLI player, or None."""
    for name, flags in AUDIO_PLAYERS:
        path = shutil.which(name)
        if path:
            return path, flags
    return None


def play_huss(number, files=None):
    """Play the next HUSS clip without blocking the video loop.

    Returns True if playback was launched, False if no clip or audio backend was available.
    """
    global _warned_no_audio
    sound_path = get_huss_file(number, files=files)
    if sound_path is None:
        return False

    sound = str(sound_path)
    if sys.platform == "win32":
        import winsound
        winsound.PlaySound(sound, winsound.SND_FILENAME | winsound.SND_ASYNC)
        return True

    player = find_audio_player()
    if player is None:
        if not _warned_no_audio:
            print(
                "Dab tracking: no audio player found "
                "(tried afplay, pw-play, paplay, aplay, play, ffplay); running muted.",
                file=sys.stderr,
            )
            _warned_no_audio = True
        return False

    executable, flags = player
    subprocess.Popen([executable, *flags, sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True
