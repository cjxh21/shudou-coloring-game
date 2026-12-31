"""Exercise the real H3 graph builder without opening any sockets."""
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tool.svg_s2e import probe_h3_importance as probe


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = self.root / "test_flat.png"
        Image.new("RGB", (48, 80)).save(self.image)
        self.enterContext(patch.object(probe, "TEMP", self.root))
        self.enterContext(patch.dict(os.environ, COLOR_COMFY_URL=probe.URL))
        self.generate = self.enterContext(patch.object(probe.redraw, "_generate"))
        self.http = self.enterContext(patch.object(probe, "HTTPConnection"))
        self.response = self.http.return_value.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = b'{"queue_running": [], "queue_pending": []}'

    def test_modes_and_no_overwrite(self):
        def generate(graph, deadline):
            ref, = self.root.glob("roi_*.png")
            self.assertEqual(graph["11"]["inputs"]["image"], f"{ref.name} [temp]")
            params = graph["4"]["inputs"]
            self.assertEqual(params["prompt"], prompt)
            self.assertEqual((params["width"], params["height"]), (64, 64))
            data = io.BytesIO()
            Image.new("RGB", (64, 64)).save(data, format="PNG")
            return data.getvalue()

        self.generate.side_effect = generate
        for mode, prompt in probe.PROMPTS.items():
            probe.probe(self.image, self.root, mode)
            folder = self.root / mode
            self.assertTrue((folder / "test.png").is_file())
            self.assertGreaterEqual(float((folder / "test.time").read_text()), 0)
            self.assertEqual((folder / "prompt.txt").read_text(), prompt)
            self.assertFalse(list(self.root.glob("roi_*")))
            with self.assertRaises(FileExistsError):
                probe.probe(self.image, self.root, mode)
        self.assertEqual(self.generate.call_count, len(probe.PROMPTS))

    def test_unsafe_input_or_busy_queue_never_submits(self):
        with self.assertRaises(ValueError):
            probe.probe(self.root / "photo.png", self.root, "gray")
        with patch.dict(os.environ, COLOR_COMFY_URL="https://example.invalid"):
            with self.assertRaises(ValueError):
                probe.probe(self.image, self.root, "gray")
        self.http.assert_not_called()
        for queue in (b'{}', b'{"queue_running":[1],"queue_pending":[]}',
                      b'{"queue_running":[],"queue_pending":[1]}'):
            self.response.read.return_value = queue
            with self.assertRaises(RuntimeError):
                probe.probe(self.image, self.root, "gray")
        self.http.return_value.request.assert_called_with("GET", "/queue")
        self.generate.assert_not_called()

    def test_failed_job_cleans_input(self):
        self.generate.side_effect = TimeoutError
        with self.assertRaises(TimeoutError):
            probe.probe(self.image, self.root, "mask")
        self.assertEqual(list(self.root.iterdir()), [self.image])


if __name__ == "__main__":
    unittest.main()
