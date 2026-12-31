import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image, PngImagePlugin

if __package__:
    from . import redraw
else:
    import redraw


class RedrawTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.temp = self.root / "temp"
        self.temp.mkdir()
        self.source = self.root / "user-name.jpg"
        self.dest = self.root / "out.png"
        self.prompt = self.root / "prompt.txt"
        self.prompt.write_text("Draw <Picture 1>.", encoding="utf-8")
        self.enterContext(patch.dict(os.environ, COLOR_COMFY_ROOT=str(self.root),
                                     COLOR_REDRAW_ENABLED="1", COLOR_REDRAW_TIMEOUT="10",
                                     COLOR_PROMPT_FILE=str(self.prompt)))
        Image.new("RGB", (640, 480)).save(self.source, comment=b"private")

    def test_prompt_reloaded_metadata_removed_and_only_own_input_cleaned(self):
        prompts = []
        (self.temp / "other.png").touch()

        def fake_generate(graph, deadline):
            self.assertGreater(deadline, time.monotonic())
            self.assertNotIn("user-name", json.dumps(graph))
            self.assertEqual(graph["8"]["class_type"], "SaveImageWebsocket")
            image = graph["11"]["inputs"]["image"]
            self.assertTrue(image.endswith(" [temp]"))
            with Image.open(self.temp / image.removesuffix(" [temp]")) as ref:
                self.assertEqual(ref.info, {})
            settings = graph["4"]["inputs"]
            prompts.append(settings["prompt"])
            size = (settings["width"], settings["height"])
            out = io.BytesIO()
            info = PngImagePlugin.PngInfo()
            info.add_text("prompt", "private")
            Image.new("RGBA", size).save(out, format="PNG", pnginfo=info)
            return out.getvalue()

        with patch.object(redraw, "_generate", fake_generate):
            redraw.redraw(self.source, self.dest)
            self.prompt.write_text("Another prompt", encoding="utf-8-sig")
            redraw.redraw(self.source, self.dest)
        self.assertEqual(prompts, ["Draw <Picture 1>.", "Another prompt"])
        self.assertEqual([p.name for p in self.temp.iterdir()], ["other.png"])
        with Image.open(self.dest) as output:
            self.assertEqual(output.mode, "RGB")
            self.assertEqual(output.info, {})

    def test_timeout_cleans_only_job_temp(self):
        with patch.object(redraw, "_generate", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                redraw.redraw(self.source, self.dest)
        self.assertEqual(list(self.temp.iterdir()), [])
        self.assertFalse(self.dest.exists())
        self.assertTrue(self.source.exists())

    def test_wide_and_tall_inputs_are_bounded_even_before_inference(self):
        for size in ((1600, 1), (1, 1600), (1000, 1000)):
            with self.subTest(size=size):
                Image.new("RGB", size).save(self.source)
                buf = io.BytesIO()
                width, height = redraw._prepare(self.source, buf)
                self.assertEqual((width % 32, height % 32), (0, 0))
                self.assertLessEqual(max(width, height), 1440)
                self.assertLessEqual(width * height, 1024 * 1024)
                with Image.open(buf) as ref:
                    self.assertLessEqual(max(ref.size), 2 * min(ref.size))

    def test_invalid_input_or_disabled_model_does_not_submit(self):
        with patch.object(redraw, "_generate") as submit:
            with patch.dict(os.environ, COLOR_REDRAW_ENABLED="0"):
                with self.assertRaises(RuntimeError):
                    redraw.redraw(self.source, self.dest)
            Image.new("RGB", (1601, 600)).save(self.source)
            with self.assertRaises(ValueError):
                redraw.redraw(self.source, self.dest)
            submit.assert_not_called()
        self.assertEqual(list(self.temp.iterdir()), [])

    def test_only_final_png_for_own_job_is_accepted(self):
        ws = Mock()
        header = bytes.fromhex("00000001 00000002")
        ws.recv.side_effect = [
            '{"type":"executing","data":{"prompt_id":"other","node":"8"}}',
            header + b"other",
            '{"type":"executing","data":{"prompt_id":"mine","node":"6"}}',
            header + b"preview",
            '{"type":"executing","data":{"prompt_id":"mine","node":"8"}}',
            header + b"final",
        ]
        self.assertEqual(redraw._receive(ws, "mine", time.monotonic() + 10), b"final")
        with self.assertRaises(TimeoutError):
            redraw._receive(ws, "mine", time.monotonic() - 1)


if __name__ == "__main__":
    unittest.main()
