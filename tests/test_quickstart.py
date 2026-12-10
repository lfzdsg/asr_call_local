import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_core import launch, quickstart
from voice_core.protocol import AudioFrame
from voice_core.quickstart import Settings, load_settings, save_settings, voice_args, PRESETS
from voice_core.turns import SpeechTurns


class QuickStartTest(unittest.TestCase):
    def test_config_and_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            self.assertFalse(load_settings(path).agent)
            mode = next(name for name, values in PRESETS.items() if values[0] == 240)
            settings = Settings(agent=True, barge=mode, voice="Serena")
            save_settings(settings, path)
            self.assertEqual(load_settings(path), settings)
            self.assertNotIn("API_KEY", path.read_text(encoding="utf-8"))
            args = voice_args(settings, 57920)
            self.assertEqual(args[args.index("--barge-in-ms") + 1], "240")
            self.assertEqual(args[args.index("--opencode-port") + 1], "57920")
            self.assertNotIn("--agent", voice_args(settings))

    def test_menu_saves_asr_and_command_line_overrides_it_for_one_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text('{"voice": "Serena"}', encoding="utf-8")
            with patch.object(quickstart, "SETTINGS", path), patch.object(quickstart, "prepare_api"), \
                    patch.object(launch, "main", return_value=0) as launch_main:
                with patch("builtins.input", side_effect=("5", "3", "1")), patch("builtins.print"):
                    self.assertEqual(quickstart.main([]), 0)
                args = launch_main.call_args.args[0]
                self.assertEqual(args[args.index("--asr") + 1], "qwen3")
                self.assertEqual(load_settings(path).asr, "qwen3")
                self.assertEqual(load_settings(path).voice, "Serena")

                self.assertEqual(quickstart.main(["--start", "--asr", "nano"]), 0)
                args = launch_main.call_args.args[0]
                self.assertEqual(args[args.index("--asr") + 1], "nano")
                self.assertEqual(load_settings(path).asr, "qwen3")

    def test_barge_gate_is_independent_and_preserves_preroll(self):
        turns = SpeechTurns(onset=4, pre_roll=12, silence=2)
        frames = [AudioFrame(b"\0\0", i, i) for i in range(30)]
        for frame in frames[:3]:
            self.assertIsNone(turns.accept(frame, True))
        for frame in frames[3:14]:
            self.assertIsNone(turns.accept(frame, True, onset=12))
        started = turns.accept(frames[14], True, onset=12)
        self.assertTrue(started.started)
        self.assertEqual(started.frames, tuple(frames[3:15]))
        self.assertFalse(turns.accept(frames[15], False).ended)
        self.assertTrue(turns.accept(frames[16], False).ended)
        for frame in frames[17:20]:
            self.assertIsNone(turns.accept(frame, True))
        self.assertTrue(turns.accept(frames[20], True).started)
