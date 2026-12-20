"""Tests for cross-platform HUSS sound selection and playback."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import audio  # noqa: E402


class AudioTests(unittest.TestCase):
    def test_bundled_huss_wav_files_exist(self):
        self.assertGreaterEqual(len(audio.HUSS_FILES), 6)
        self.assertTrue(all(path.is_file() for path in audio.HUSS_FILES))

    def test_get_huss_file_cycles_through_clips(self):
        first = audio.get_huss_file(0)
        wrapped = audio.get_huss_file(len(audio.HUSS_FILES))
        self.assertEqual(first, wrapped)
        self.assertIsNone(audio.get_huss_file(0, files=[]))

    def test_read_huss_bytes_returns_wav_header(self):
        data = audio.read_huss_bytes(0)
        self.assertIsNotNone(data)
        self.assertTrue(data.startswith(b"RIFF"))

    def test_play_huss_uses_available_linux_player(self):
        which = lambda name: "/usr/bin/pw-play" if name == "pw-play" else None
        with patch.object(audio.sys, "platform", "linux"), \
             patch.object(audio.shutil, "which", side_effect=which), \
             patch.object(audio.subprocess, "Popen") as popen:
            played = audio.play_huss(len(audio.HUSS_FILES) + 1)
        self.assertTrue(played)
        self.assertEqual(popen.call_args.args[0], ["/usr/bin/pw-play", str(audio.HUSS_FILES[1])])

    def test_play_huss_passes_player_flags_for_aplay(self):
        which = lambda name: "/usr/bin/aplay" if name == "aplay" else None
        with patch.object(audio.sys, "platform", "linux"), \
             patch.object(audio.shutil, "which", side_effect=which), \
             patch.object(audio.subprocess, "Popen") as popen:
            played = audio.play_huss(0)
        self.assertTrue(played)
        self.assertEqual(popen.call_args.args[0], ["/usr/bin/aplay", "-q", str(audio.HUSS_FILES[0])])

    def test_play_huss_warns_once_when_no_player_exists(self):
        with patch.object(audio.sys, "platform", "linux"), \
             patch.object(audio, "_warned_no_audio", False), \
             patch.object(audio.shutil, "which", return_value=None), \
             patch("builtins.print") as printed:
            self.assertFalse(audio.play_huss(0))
            self.assertFalse(audio.play_huss(1))
        self.assertEqual(printed.call_count, 1)

    def test_play_huss_uses_winsound_on_windows(self):
        winsound = SimpleNamespace(PlaySound=MagicMock(), SND_FILENAME=1, SND_ASYNC=2)
        with patch.object(audio.sys, "platform", "win32"), \
             patch.dict(sys.modules, {"winsound": winsound}):
            self.assertTrue(audio.play_huss(0))
        winsound.PlaySound.assert_called_once_with(str(audio.HUSS_FILES[0]), 3)


if __name__ == "__main__":
    unittest.main()
