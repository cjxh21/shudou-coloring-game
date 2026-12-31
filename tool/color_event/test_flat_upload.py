"""The real upload queue with the paid image request replaced by a fixture."""
import asyncio
from copy import deepcopy
from io import BytesIO
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from tool.color_event import build_samples, server, vectorizer, vibetoken_image as cloud
from tool.svg_s2e.paint_level import SAMPLE_WIDTH

import cairosvg
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image


def _palette_areas(level):
    # Numbering includes automatic details, which are absent from regions[].
    # Render the color IDs as blue values at the game's sampling resolution.
    root = ET.fromstring(level["svg"])
    for path in root.find("./*[@id='fills']"):
        path.set("fill", f"#{int(path.get('data-color-id', '0')):06x}")
        path.set("shape-rendering", "crispEdges")
    png = cairosvg.svg2png(bytestring=ET.tostring(root), output_width=SAMPLE_WIDTH,
                           output_height=round(SAMPLE_WIDTH * level["height"] / level["width"]))
    with Image.open(BytesIO(png)) as image:
        return image.getchannel("B").histogram()[1:1 + len(level["palette"])]


class FlatUploadTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, COLOR_ALLOW_CLOUD="1", COLOR_CLOUD_LIMIT="2",
                                     COLOR_EVENT_REDRAW="vibetoken_image:redraw", COLOR_REDRAW_ENABLED="1",
                                     COLOR_TITLE_ENABLED="0"))
        for name in ("COLOR_EVENT_VECTORIZER", "COLOR_PROMPT_FILE", "COLOR_EVENT_LOG"):
            os.environ.pop(name, None)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.photo = build_samples.INPUT / "p04_original.jpg"
        self.art = build_samples.FLAT / "p04.png"
        prompt_path = build_samples.ROOT / "tool/svg_s2e/prompt_coloring_general.txt"
        self.prompt = prompt_path.read_text(encoding="utf-8-sig").strip()
        for module, name in ((cloud, "_request"), (server, "summarize_image_title")):
            guard = self.enterContext(patch.object(module, name, side_effect=AssertionError("offline only")))
            self.addCleanup(guard.assert_not_called)

        def replay(*, dest, **opts):
            shutil.copyfile(self.art, dest)

        self.generate = self.enterContext(patch.object(cloud, "generate", side_effect=replay))

    def test_preset_and_explicit_rollback(self):
        options = cloud.redraw_options(self.photo)
        self.assertEqual(options["prompt"].strip(), self.prompt)
        self.assertIn("无描边", options["prompt"])
        self.assertNotIn("金毛", options["prompt"])
        self.assertLessEqual(len(options["prompt"]), 2000)
        with patch.dict(os.environ, COLOR_EVENT_VECTORIZER=vectorizer._DEFAULT_ENGINE):
            self.assertFalse(cloud.outline_free())
            self.assertNotEqual(options["prompt"], cloud.redraw_options(self.photo)["prompt"])
        custom = self.root / "custom.txt"
        custom.write_text("art", encoding="utf8")
        with patch.dict(os.environ, COLOR_PROMPT_FILE=str(custom)):
            self.assertFalse(cloud.outline_free())
            self.assertEqual(cloud.redraw_options(self.photo)["prompt"], "art")

    async def _upload(self, workers, *, legacy=False):
        self.generate.reset_mock()
        app = server.create_app(public_url="https://booth.test/", vectorize_concurrency=workers,
                                quota_path=self.root/"quota.db", community_db=self.root/"posts.db",
                                feedback_db=self.root/"feedback.db", feedback_images=self.root/"img")
        async with TestClient(TestServer(app), headers={"Host": "booth.test"}) as client:
            self.assertEqual(app[server.BOOTH]._use_process_pool, workers > 1)
            if not legacy:
                config = await (await client.get("/api/config")).json()
                self.assertEqual(config["vectorizer"], "svg_s2e.fidelity")
            response = await client.post("/api/jobs", data=self.photo.read_bytes(),
                                         headers={"Content-Type": "image/jpeg",
                                                  "X-Cloud-Consent": "seedream-v1"})
            self.assertEqual(response.status, 202)
            url = "/api/jobs/" + (await response.json())["id"]
            async with asyncio.timeout(90):
                while True:
                    data = await (await client.get(url)).json()
                    if data["status"] == "ready":
                        break
                    self.assertNotEqual(data["status"], "error", data)
                    await asyncio.sleep(.05)
        self.generate.assert_called_once()
        prompt = self.generate.call_args.kwargs["prompt"].strip()
        if legacy:
            self.assertIn("无描边", prompt)
        else:
            self.assertEqual(prompt, self.prompt)
        vectorizer.validate_level(data)
        self.assertEqual(data["meta"]["redrawModel"], cloud.MODEL)
        self.assertEqual(len(data["palette"]), 48)
        self.assertTrue(data["regions"])
        self.assertEqual(data["meta"]["crossings"], 0)
        return data

    async def test_default_fidelity_in_both_executors(self):
        local = await self._upload(1)
        pooled = await self._upload(6)
        for data in (local, pooled):
            self.assertEqual(data["meta"]["engine"], "svg_s2e.fidelity")
            self.assertNotIn("fallbackFrom", data["meta"])
            self.assertEqual(data["meta"]["excludedRegionIds"], [])
        for key in ("svg", "regions", "autoRegions", "palette"):
            self.assertEqual(local[key], pooled[key], key)
        areas = await asyncio.to_thread(_palette_areas, local)
        self.assertGreater(min(areas), 0)
        self.assertEqual(areas, sorted(areas, reverse=True))

    async def test_fidelity_failure_reuses_the_one_redraw(self):
        with patch.object(vectorizer, "_fidelity_level", side_effect=ValueError("failed fit")) as fit:
            data = await self._upload(1)
        fit.assert_called_once_with(self.generate.call_args.kwargs["dest"])
        self.assertEqual(data["meta"]["engine"], "svg_s2e.flat_game")
        self.assertEqual(data["meta"]["fallbackFrom"], "svg_s2e.fidelity")
        self.assertEqual(len(data["regions"]) + len(data["autoRegions"]), 531)

    def test_oversize_fidelity_falls_back_before_sharing(self):
        with patch.object(vectorizer, "_fidelity_level", return_value={"svg": "x" * 1024}), \
                patch.object(vectorizer, "SHARED_LEVEL_MAX_BYTES", 1024), \
                patch.object(vectorizer, "vectorize_flat", return_value={"meta": {}}) as fallback:
            result = vectorizer.vectorize_fidelity(self.art)
        fallback.assert_called_once_with(self.art)
        self.assertEqual(result["meta"]["fallbackFrom"], "svg_s2e.fidelity")
        self.generate.assert_not_called()

    async def test_existing_endpoint_both_executors_and_gallery_saves(self):
        self.enterContext(patch.dict(os.environ, COLOR_EVENT_VECTORIZER="tool.svg_s2e.flat_game:build_level"))
        first = None
        for workers in (1, 6):
            data = await self._upload(workers, legacy=True)
            self.assertEqual(data["meta"]["engine"], "svg_s2e.flat_game")
            self.assertNotIn("fallbackFrom", data["meta"])
            self.assertEqual(len(data["regions"]) + len(data["autoRegions"]), 531)
            if first is not None:
                self.assertEqual(data["svg"], first["svg"])
                self.assertEqual(data["regions"], first["regions"])
            first = data

        level = await asyncio.to_thread(build_samples.vectorize_flat, self.art)
        self.assertEqual(level["svg"], first["svg"])
        one = build_samples._isolate_progress(deepcopy(level))
        two = build_samples._isolate_progress(level)
        self.assertEqual(one, two)
        ids = {r["id"] for r in one["regions"]} | set(one["autoRegions"])
        self.assertTrue(all(65536 <= i < 2**53 for i in ids))
