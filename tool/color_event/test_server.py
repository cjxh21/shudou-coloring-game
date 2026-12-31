"""Exercise the public HTTP contract without contacting ComfyUI."""
import asyncio
import base64
import io
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

if __package__:
    from . import server
else:
    import server

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image


def photo(fmt="JPEG", size=(160, 100)):
    data = io.BytesIO()
    image = Image.new("RGB", size, "#cd6633")
    exif = image.getexif()
    exif[274] = 6
    exif[270] = "private caption"
    image.save(data, format=fmt, exif=exif)
    return data.getvalue()


class BoothTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "index.html").write_text("<main>Color</main>")
        (root / "p03.json").write_text('{"sample":3}')
        (root / "private.txt").write_text("not public")
        self.paths = []
        self.redraw_go, self.vector_go = threading.Event(), threading.Event()
        self.redraw_go.set()
        self.vector_go.set()

        def redraw(source, dest):
            self.paths.append(source.parent)
            self.redraw_go.wait(5)
            with Image.open(source) as original:
                self.input_info = original.format, original.size, dict(original.getexif())
                original.save(dest, format="PNG")

        def vectorize(path):
            self.vector_go.wait(5)
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
            return {
                "version": 2,
                "width": 100,
                "height": 100,
                "hasInk": False,
                "svg": "<svg/>",
                "sourceSvg": '<svg id="source"/>',
                "palette": [{"id": 1, "hex": "#aa3333", "count": 2}],
                "regions": [
                    {"id": 1, "colorId": 1, "x": 25.0, "y": 25.0, "r": 10.0, "area": 400.0},
                    {"id": 2, "colorId": 1, "x": 75.0, "y": 75.0, "r": 10.0, "area": 400.0},
                ],
                "autoRegions": [],
                "meta": {"engine": "test"},
                "secret": "server only",
            }

        app = server.create_app(redraw=redraw, vectorize=vectorize, samples=root, static=root,
                                public_url="https://booth.test/")
        self.booth = app[server.BOOTH]
        self.client = TestClient(TestServer(app), headers={"Host": "booth.test"})
        await self.client.start_server()

    async def asyncTearDown(self):
        self.redraw_go.set()
        self.vector_go.set()
        await self.client.close()

    async def upload(self, data=None, kind="image/jpeg"):
        response = await self.client.post("/api/jobs", data=data or photo(),
                                          headers={"Content-Type": kind, "Origin": "https://booth.test"})
        payload = await response.json()
        self.assertEqual(response.status, 202, payload)
        self.assertRegex(payload["id"], r"^[a-zA-Z0-9_-]{32}$")
        return "/api/jobs/" + payload["id"]

    async def wait(self, url, status):
        async with asyncio.timeout(5):
            while True:
                response = await self.client.get(url)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                data = await response.json()
                self.assertEqual(response.status, 200, data)
                if data["status"] == status:
                    return data
                self.assertNotIn(data["status"], ("error", "ready"), data)
                await asyncio.sleep(0.015)

    async def test_job_lifecycle(self):
        self.vector_go.clear()
        url = await self.upload(photo(size=(2400, 1200)))
        await self.wait(url, "vectorizing")
        self.assertEqual(self.input_info, ("JPEG", (800, 1600), {}))
        preview = await self.client.get(url + "/preview.jpg")
        self.assertEqual(preview.status, 200)
        self.assertEqual(preview.headers["Cache-Control"], "no-store")
        with Image.open(io.BytesIO(await preview.read())) as image:
            self.assertEqual((image.format, image.size), ("JPEG", (400, 800)))
        self.vector_go.set()
        self.assertEqual(await self.wait(url, "ready"), {
            "status": "ready",
            "ahead": 0,
            "version": 2,
            "width": 100,
            "height": 100,
            "hasInk": False,
            "svg": "<svg/>",
            "sourceSvg": '<svg id="source"/>',
            "palette": [{"id": 1, "hex": "#aa3333", "count": 2}],
            "regions": [
                {"id": 1, "colorId": 1, "x": 25.0, "y": 25.0, "r": 10.0, "area": 400.0},
                {"id": 2, "colorId": 1, "x": 75.0, "y": 75.0, "r": 10.0, "area": 400.0},
            ],
            "autoRegions": [],
            "meta": {"engine": "test"},
        })
        self.assertFalse(self.paths[0].exists())
        self.assertEqual((await self.client.get(url + "/preview.jpg")).status, 200)
        self.assertEqual((await self.client.delete(url)).status, 200)
        self.assertEqual((await self.client.get(url)).status, 404)
        self.assertEqual((await self.client.get(url + "/preview.jpg")).status, 404)

    async def test_queue_and_cancellation(self):
        self.redraw_go.clear()
        first = await self.upload()
        await self.wait(first, "redrawing")
        second = await self.upload(photo("PNG"), "image/png")
        third = await self.upload(photo("WEBP"), "image/webp")
        self.assertEqual((await self.wait(third, "queued"))["ahead"], 2)
        self.assertEqual((await self.client.delete(second)).status, 200)
        self.assertEqual((await self.wait(third, "queued"))["ahead"], 1)
        self.assertEqual((await self.client.delete(first)).status, 200)
        self.assertEqual(len(self.paths), 1)
        self.redraw_go.set()
        await self.wait(third, "ready")
        self.assertEqual(len(self.paths), 2)
        self.assertFalse(any(p.exists() for p in self.paths))
        self.assertEqual((await self.client.get(first)).status, 404)
        key = third.rsplit("/", 1)[1]
        self.booth.jobs[key].expires = time.monotonic() - 1
        self.assertEqual((await self.client.get(third)).status, 404)

    async def test_private_failure_and_worker_recovery(self):
        def fail(*args):
            raise RuntimeError("private backend details")

        with patch.object(self.booth, "redraw", fail):
            failed = await self.upload()
            data = await self.wait(failed, "error")
            self.assertIn("重绘", data["error"])
            self.assertNotIn("private", str(data))
        with patch.object(self.booth, "vectorize", fail):
            failed = await self.upload()
            data = await self.wait(failed, "error")
            self.assertIn("关卡", data["error"])
            self.assertEqual((await self.client.get(failed + "/preview.jpg")).status, 404)
        await self.wait(await self.upload(), "ready")

    async def test_limits(self):
        for data, kind, expected in [
            (b"<svg/>", "image/svg+xml", 415),
            (b"none", "image/jpeg", 400),
            (photo("PNG"), "image/jpeg", 400),
            (photo(size=(6001, 4000)), "image/jpeg", 413),
            (io.BytesIO(b"x" * (server.MAX_UPLOAD + 1)), "image/png", 413),
        ]:
            response = await self.client.post("/api/jobs", data=data, headers={"Content-Type": kind})
            self.assertEqual(response.status, expected)
            self.assertIn("error", await response.json())
        self.assertFalse(self.paths)

    async def test_rate_limit(self):
        # Invalid requests hit the separate bad-request guard without poisoning valid upload quota.
        for i in range(server.IP_BAD_REQUESTS_PER_MIN + 1):
            response = await self.client.post("/api/jobs", data=b"no")
            self.assertEqual(response.status, 415 if i < server.IP_BAD_REQUESTS_PER_MIN else 429)
        # Clear bad-request guard and verify valid uploads still work cleanly.
        self.booth.bad_attempts.clear()
        url = await self.upload()
        await self.wait(url, "ready")

    async def test_invalid_requests_do_not_poison_valid_upload_quota(self):
        for _ in range(15):
            r = await self.client.post("/api/jobs", data=b"bad", headers={"Content-Type": "text/plain"})
            self.assertEqual(r.status, 415)
        self.assertEqual(len(self.booth.attempts), 0)
        url = await self.upload()
        await self.wait(url, "ready")

    async def test_finished_jobs_lru_eviction_never_locks_out_uploads(self):
        now = time.monotonic()
        for idx in range(server.MAX_FINISHED + 5):
            self.booth.jobs[f"done-{idx}"] = server.Job(
                b"", status="ready", result=b'{"ok":true}', result_gzip=b"gz",
                finished_at=now - (200 - idx), expires=now + 900,
            )
        url = await self.upload()
        await self.wait(url, "ready")
        self.assertLessEqual(
            sum(j.status in ("ready", "error") for j in self.booth.jobs.values()),
            server.MAX_FINISHED,
        )

    async def test_two_stage_concurrent_redraw_pipeline(self):
        barrier = threading.Barrier(2, timeout=5)
        overlap = []

        def concurrent_redraw(source, dest):
            barrier.wait()
            overlap.append(threading.get_ident())
            with Image.open(source) as original:
                original.save(dest, format="PNG")

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "index.html").write_text("<main>ok</main>")
        app2 = server.create_app(
            redraw=concurrent_redraw,
            vectorize=self.booth.vectorize,
            samples=root,
            static=root,
            public_url="https://booth2.test/",
            redraw_concurrency=2,
            vectorize_concurrency=2,
        )
        c2 = TestClient(TestServer(app2), headers={"Host": "booth2.test"})
        await c2.start_server()
        self.addAsyncCleanup(c2.close)
        r1, r2 = await asyncio.gather(
            c2.post("/api/jobs", data=photo(), headers={"Content-Type": "image/jpeg", "Origin": "https://booth2.test"}),
            c2.post("/api/jobs", data=photo(), headers={"Content-Type": "image/jpeg", "Origin": "https://booth2.test"}),
        )
        self.assertEqual((r1.status, r2.status), (202, 202))
        id1, id2 = (await r1.json())["id"], (await r2.json())["id"]
        async with asyncio.timeout(5):
            while True:
                s1 = (await (await c2.get("/api/jobs/" + id1)).json())["status"]
                s2 = (await (await c2.get("/api/jobs/" + id2)).json())["status"]
                if s1 == "ready" and s2 == "ready":
                    break
                await asyncio.sleep(0.02)
        self.assertEqual(len(overlap), 2)

    async def test_allowlist_and_origin(self):
        cfg = await (await self.client.get("/api/config")).json()
        self.assertEqual(cfg["cloud"], False)
        self.assertEqual(cfg["provider"], "h3")
        self.assertIs(cfg["allowOriginalPreview"], False)
        self.assertRegex(cfg["buildId"], r"^[0-9a-f]{12}$")
        home = await self.client.get("/")
        self.assertEqual(await home.text(), "<main>Color</main>")
        self.assertIn("script-src 'self';", home.headers["Content-Security-Policy"])
        self.assertEqual(home.headers["Cache-Control"], "no-store, no-cache, must-revalidate, no-transform")
        self.assertIn("Content-Encoding", home.headers)
        self.assertEqual(await (await self.client.get("/samples/p03.json")).json(), {"sample": 3})
        self.assertEqual(await (await self.client.get("/health")).json(), {"ok": True})
        self.assertEqual((await self.client.get("/qr.png")).content_type, "image/png")
        for path in ("/private.txt", "/samples/private.txt", "/server.py", "/samples/"):
            self.assertEqual((await self.client.get(path)).status, 404)
        response = await self.client.get("/qr.png", headers={"Host": "invalid.test"})
        self.assertEqual(response.status, 400)
        response = await self.client.post("/api/jobs", headers={"Origin": "https://invalid.test"})
        self.assertEqual(response.status, 403)
        self.assertFalse(self.booth.jobs)


class CacheBustTests(unittest.IsolatedAsyncioTestCase):
    async def test_build_id_fingerprint_changes_with_content(self):
        self.assertRegex(server.BUILD_ID, r"^[0-9a-f]{8,12}$")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "index.html").write_text("<head></head>", encoding="utf-8")
            (root / "style.css").write_text("body{color:red}", encoding="utf-8")
            (root / "app.js").write_text('import {x} from "./game.js";', encoding="utf-8")
            (root / "game.js").write_text("export const x = 1;", encoding="utf-8")
            (root / "icon.svg").write_text("<svg/>", encoding="utf-8")
            id1 = server.compute_build_id(root)
            id2 = server.compute_build_id(root)
            self.assertEqual(id1, id2)
            self.assertRegex(id1, r"^[0-9a-f]{8,12}$")
            (root / "game.js").write_text("export const x = 2;", encoding="utf-8")
            id3 = server.compute_build_id(root)
            self.assertNotEqual(id1, id3)

    async def test_index_rewrite_app_js_rewrite_etag_and_apis(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "index.html").write_text(
            '<!doctype html><html><head>'
            '<link rel="icon" href="/icon.svg">'
            '<link rel="stylesheet" href="/style.css">'
            '<script type="module" src="/app.js"></script>'
            '</head><body><img src="/icon.svg"></body></html>',
            encoding="utf-8",
        )
        (root / "style.css").write_text("body { margin: 0; }", encoding="utf-8")
        (root / "app.js").write_text('import {drawing} from "./game.js";\nconsole.log(drawing);\n', encoding="utf-8")
        (root / "game.js").write_text("export const drawing = 42;\n", encoding="utf-8")
        (root / "icon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"/>', encoding="utf-8")

        app = server.create_app(
            redraw=lambda s, d: None,
            vectorize=lambda p: {},
            samples=root,
            static=root,
            public_url="https://cache.test/",
        )
        expected_id = app[server.BUILD_ID_KEY]
        self.assertEqual(expected_id, server.compute_build_id(root))

        client = TestClient(TestServer(app), headers={"Host": "cache.test"})
        await client.start_server()
        self.addAsyncCleanup(client.close)

        # /api/config and /api/status expose buildId
        cfg = await (await client.get("/api/config")).json()
        st = await (await client.get("/api/status")).json()
        self.assertEqual(cfg["buildId"], expected_id)
        self.assertEqual(st["buildId"], expected_id)

        # index.html has no-store, no-cache, must-revalidate, no-transform (keeps Cloudflare from injecting beacon scripts), meta app-build, and ?v=<buildId> rewrites
        home = await client.get("/")
        self.assertEqual(home.status, 200)
        self.assertEqual(home.headers["Cache-Control"], "no-store, no-cache, must-revalidate, no-transform")
        html = await home.text()
        self.assertIn(f'<meta name="app-build" content="{expected_id}">', html)
        self.assertIn(f'href="/icon.svg?v={expected_id}"', html)
        self.assertIn(f'src="/icon.svg?v={expected_id}"', html)
        self.assertIn(f'href="/style.css?v={expected_id}"', html)
        self.assertIn(f'src="/app.js?v={expected_id}"', html)

        # app.js rewrites ./game.js -> ./game.js?v=<buildId> and returns strong ETag + 304
        app_js = await client.get(f"/app.js?v={expected_id}")
        self.assertEqual(app_js.status, 200)
        js_body = await app_js.text()
        self.assertIn(f'"./game.js?v={expected_id}"', js_body)
        etag = app_js.headers.get("ETag", "")
        self.assertTrue(etag.startswith('"') and etag.endswith('"') and not etag.startswith("W/"))
        self.assertIn("immutable", app_js.headers["Cache-Control"])

        app_js_304 = await client.get(f"/app.js?v={expected_id}", headers={"If-None-Match": etag})
        self.assertEqual(app_js_304.status, 304)
        self.assertEqual(app_js_304.headers.get("ETag"), etag)

        app_js_miss = await client.get(f"/app.js?v={expected_id}", headers={"If-None-Match": '"deadbeef"'})
        self.assertEqual(app_js_miss.status, 200)

        # style.css with ?v=<buildId> also supports strong ETag and 304
        css_resp = await client.get(f"/style.css?v={expected_id}")
        self.assertEqual(css_resp.status, 200)
        css_etag = css_resp.headers.get("ETag", "")
        self.assertTrue(css_etag.startswith('"') and css_etag.endswith('"'))
        css_304 = await client.get(f"/style.css?v={expected_id}", headers={"If-None-Match": css_etag})
        self.assertEqual(css_304.status, 304)

    async def test_theme_assets_routing_security_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            (assets / "buttons" / "edamame").mkdir(parents=True)
            (assets / "mascot").mkdir(parents=True)
            (root / "index.html").write_text(
                '<head>'
                '<link rel="stylesheet" href="/assets/theme.css">'
                '<link rel="stylesheet" href="/style.css">'
                '<script type="module" src="/app.js"></script>'
                '</head><body>'
                '<img src="/assets/mascot/stage1-ai-draw.gif">'
                '<img src="/assets/buttons/edamame/eda-2-yijian.svg">'
                '</body>',
                encoding="utf-8",
            )
            (root / "style.css").write_text("body{}", encoding="utf-8")
            (root / "app.js").write_text(
                'import {x} from "./game.js";\nimport {y} from "./ui_kit.js";\n',
                encoding="utf-8",
            )
            (root / "game.js").write_text("export const x = 1;", encoding="utf-8")
            (root / "ui_kit.js").write_text("export const y = 2;", encoding="utf-8")
            (root / "icon.svg").write_text("<svg/>", encoding="utf-8")
            (assets / "theme.css").write_text(":root{--paper:#fef9f3;}", encoding="utf-8")
            (assets / "buttons" / "edamame" / "eda-2-yijian.svg").write_text("<svg id='btn'/>", encoding="utf-8")
            (assets / "mascot" / "stage1-ai-draw.gif").write_bytes(b"GIF89a\x01\x00\x01\x00\x00\x00\x00;")

            id1 = server.compute_build_id(root)
            (assets / "theme.css").write_text(":root{--paper:#fffdf9;}", encoding="utf-8")
            id2 = server.compute_build_id(root)
            self.assertNotEqual(id1, id2)

            app = server.create_app(
                redraw=lambda s, d: None,
                vectorize=lambda p: {},
                samples=root,
                static=root,
                public_url="https://assets.test/",
            )
            expected_id = app[server.BUILD_ID_KEY]
            self.assertEqual(expected_id, id2)

            client = TestClient(TestServer(app), headers={"Host": "assets.test"})
            await client.start_server()
            self.addAsyncCleanup(client.close)

            # index.html injects ?v=<BUILD_ID> into /assets/... href and src
            html = await (await client.get("/")).text()
            self.assertIn(f'href="/assets/theme.css?v={expected_id}"', html)
            self.assertIn(f'src="/assets/mascot/stage1-ai-draw.gif?v={expected_id}"', html)
            self.assertIn(f'src="/assets/buttons/edamame/eda-2-yijian.svg?v={expected_id}"', html)

            # app.js rewrites both ./game.js and ./ui_kit.js
            js_body = await (await client.get(f"/app.js?v={expected_id}")).text()
            self.assertIn(f'"./game.js?v={expected_id}"', js_body)
            self.assertIn(f'"./ui_kit.js?v={expected_id}"', js_body)

            # /assets/... returns 200, correct Content-Type, ETag + 304
            for url, expected_ct in (
                (f"/assets/theme.css?v={expected_id}", "text/css"),
                (f"/assets/buttons/edamame/eda-2-yijian.svg?v={expected_id}", "image/svg+xml"),
                (f"/assets/mascot/stage1-ai-draw.gif?v={expected_id}", "image/gif"),
            ):
                resp = await client.get(url)
                self.assertEqual(resp.status, 200, url)
                self.assertEqual(resp.content_type, expected_ct, url)
                etag = resp.headers.get("ETag", "")
                self.assertTrue(etag.startswith('"') and etag.endswith('"'))
                resp_304 = await client.get(url, headers={"If-None-Match": etag})
                self.assertEqual(resp_304.status, 304, url)

            # Path traversal rejected
            for bad in (
                "/assets/../server.py",
                "/assets/%2e%2e/server.py",
                "/assets/buttons/../../server.py",
                "/assets/not-allowed.txt",
            ):
                resp = await client.get(bad)
                self.assertIn(resp.status, (400, 404), bad)

    async def test_real_static_theme_assets_served(self):
        real_static = Path(server.HERE) / "static"
        app = server.create_app(
            redraw=lambda s, d: None,
            vectorize=lambda p: {},
            samples=real_static,
            static=real_static,
            public_url="https://real-assets.test/",
        )
        client = TestClient(TestServer(app), headers={"Host": "real-assets.test"})
        await client.start_server()
        self.addAsyncCleanup(client.close)

        for url, expected_ct in (
            ("/assets/theme.css", "text/css"),
            ("/assets/buttons/edamame/eda-2-yijian.svg", "image/svg+xml"),
            ("/assets/mascot/stage1-ai-draw.gif", "image/gif"),
            ("/assets/mascot/stage2-svg-slice.gif", "image/gif"),
            ("/assets/mascot/shudou.svg", "image/svg+xml"),
            ("/assets/manifest.json", "application/json"),
            ("/icon.svg", "image/svg+xml"),
        ):
            resp = await client.get(url)
            self.assertEqual(resp.status, 200, url)
            self.assertEqual(resp.content_type, expected_ct, url)


class CloudTests(unittest.IsolatedAsyncioTestCase):
    async def test_cloud_provider_requires_explicit_consent_and_preserves_limit(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "quota.sqlite3"
        self.enterContext(patch.dict(os.environ, COLOR_ALLOW_CLOUD="1", COLOR_CLOUD_LIMIT="1",
                                     COLOR_EVENT_REDRAW="vibetoken_image:redraw"))
        app = server.create_app(quota_path=path)
        booth = app[server.BOOTH]
        client = TestClient(TestServer(app), headers={"Host": "localhost:17637"})
        await client.start_server()
        self.addAsyncCleanup(client.close)
        cfg = await (await client.get("/api/config")).json()
        self.assertEqual(cfg["cloud"], True)
        self.assertEqual(cfg["provider"], "bytedance/seedream-5.0-flash")
        self.assertEqual(cfg["buildId"], server.BUILD_ID)
        self.assertEqual(cfg["modelSwitchAllowed"], False)
        self.assertEqual(cfg["activeModel"], "seedream")
        self.assertEqual([m["id"] for m in cfg["models"]], ["seedream", "h3"])
        headers = {"Content-Type": "image/jpeg"}
        with patch.object(booth, "redraw", side_effect=TimeoutError()) as render:
            for token in ("", "obsolete"):
                headers["X-Cloud-Consent"] = token
                refused = await client.post("/api/jobs", data=photo(), headers=headers)
                self.assertEqual(refused.status, 403)
            self.assertFalse(booth.jobs)
            render.assert_not_called()
            headers["X-Cloud-Consent"] = "seedream-v1"
            bad = await client.post("/api/jobs", data=b"invalid", headers=headers)
            self.assertEqual(bad.status, 400)
            self.assertEqual(booth.cloud_quota.remaining(), 1)
            accepted = await client.post("/api/jobs", data=photo(), headers=headers)
            self.assertEqual(accepted.status, 202)
            key = (await accepted.json())["id"]
            async with asyncio.timeout(5):
                while booth.jobs[key].status != "error":
                    await asyncio.sleep(.02)
            render.assert_called_once()
            self.assertEqual(server.CloudQuota(path, 1).remaining(), 0)
            refused = await client.post("/api/jobs", data=photo(), headers=headers)
            self.assertEqual(refused.status, 429)
            render.assert_called_once()

    async def test_missing_cloud_limit_fails_closed(self):
        with patch.dict(os.environ, COLOR_ALLOW_CLOUD="1", COLOR_CLOUD_LIMIT="0",
                        COLOR_EVENT_REDRAW="vibetoken_image:redraw"):
            with self.assertRaisesRegex(ValueError, "COLOR_CLOUD_LIMIT"):
                server.create_app()

    async def test_worker_reservations_cannot_overspend(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "trial.db"
        quota = server.CloudQuota(path, 3)
        results = await asyncio.gather(*(asyncio.to_thread(quota.reserve) for _ in range(8)))
        self.assertEqual(sum(results), 3)
        self.assertEqual(quota.remaining(), 0)


class TimingTrackerTests(unittest.IsolatedAsyncioTestCase):
    def test_cold_start_defaults_and_env_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COLOR_ETA_REDRAW_PRIOR", None)
            os.environ.pop("COLOR_ETA_H3_PRIOR", None)
            os.environ.pop("COLOR_ETA_VEC_PRIOR", None)
            tracker = server.TimingTracker()
            self.assertEqual(
                tracker.snapshot(),
                {
                    "redrawSec": 22.0,
                    "h3Sec": 45.0,
                    "vectorizeSec": 12.0,
                    "redrawSamples": 0,
                    "h3Samples": 0,
                    "vectorizeSamples": 0,
                },
            )
        with patch.dict(
            os.environ,
            {"COLOR_ETA_REDRAW_PRIOR": "18.5", "COLOR_ETA_H3_PRIOR": "37.5",
             "COLOR_ETA_VEC_PRIOR": "4.2"},
            clear=False,
        ):
            tracker = server.TimingTracker()
            self.assertEqual(
                tracker.snapshot(),
                {
                    "redrawSec": 18.5,
                    "h3Sec": 37.5,
                    "vectorizeSec": 4.2,
                    "redrawSamples": 0,
                    "h3Samples": 0,
                    "vectorizeSamples": 0,
                },
            )
        # Invalid/non-positive env vars fall back to defaults.
        with patch.dict(
            os.environ,
            {"COLOR_ETA_REDRAW_PRIOR": "-5", "COLOR_ETA_H3_PRIOR": "0",
             "COLOR_ETA_VEC_PRIOR": "abc"},
            clear=False,
        ):
            tracker = server.TimingTracker()
            self.assertEqual(tracker.snapshot()["redrawSec"], 22.0)
            self.assertEqual(tracker.snapshot()["h3Sec"], 45.0)
            self.assertEqual(tracker.snapshot()["vectorizeSec"], 12.0)

    def test_sliding_window_updates_and_outlier_robustness(self):
        tracker = server.TimingTracker(window=20)
        for v in (20.0, 22.0, 21.0, 23.0, 999.0):
            tracker.record_redraw(v)
        for v in (3.0, 3.2, 2.8, 3.4, 300.0):
            tracker.record_vectorize(v)
        # Invalid values are ignored
        tracker.record_redraw(0)
        tracker.record_redraw(-1.0)
        tracker.record_vectorize(float("nan"))
        snap = tracker.snapshot()
        self.assertEqual(snap["redrawSamples"], 5)
        self.assertEqual(snap["vectorizeSamples"], 5)
        # Median ignores the 999s / 300s spikes
        self.assertEqual(snap["redrawSec"], 22.0)
        self.assertEqual(snap["vectorizeSec"], 3.2)

        # Window caps at 20 samples
        for _ in range(25):
            tracker.record_redraw(15.0)
            tracker.record_vectorize(2.5)
        snap2 = tracker.snapshot()
        self.assertEqual(snap2["redrawSamples"], 20)
        self.assertEqual(snap2["vectorizeSamples"], 20)
        self.assertEqual(snap2["redrawSec"], 15.0)
        self.assertEqual(snap2["vectorizeSec"], 2.5)

    def test_ops_log_warmup_keeps_latest_20(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "ops.log"
            lines = []
            # 25 older/newer redraw lines using both elapsed_s and redraw_s formats
            for i in range(1, 26):
                key = "redraw_s" if i % 2 == 0 else "elapsed_s"
                lines.append(f"2026-12-30 12:00:{i:02d} [INFO] REDRAW_DONE job=abc{i:05d} {key}={float(i):.1f}")
            for i in range(1, 24):
                lines.append(f"2026-12-30 12:01:{i:02d} [INFO] VEC_DONE job=xyz{i:05d} vec_s={float(i) * 0.5:.1f} total_s=30.0")
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            tracker = server.TimingTracker(ops_log_path=log_path)
            snap = tracker.snapshot()
            self.assertEqual(snap["redrawSamples"], 20)
            self.assertEqual(snap["vectorizeSamples"], 20)
            # Latest 20 redraws are 6..25 -> median is 15.5
            self.assertEqual(snap["redrawSec"], 15.5)
            # Latest 20 vectorizes are 4..23 * 0.5 = 2.0..11.5 -> median is 6.8 (6.75 rounded to 1 decimal)
            self.assertEqual(snap["vectorizeSec"], round((6.5 + 7.0) / 2, 1))

    async def test_api_status_and_jobs_include_eta_and_update_on_completion(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "index.html").write_text("<main>eta</main>", encoding="utf-8")

        vec_go = threading.Event()

        def redraw(source, dest):
            time.sleep(0.12)
            with Image.open(source) as original:
                original.save(dest, format="PNG")

        def vectorize(path):
            vec_go.wait(5)
            time.sleep(0.12)
            return {
                "version": 2,
                "width": 100,
                "height": 100,
                "hasInk": False,
                "svg": "<svg/>",
                "palette": [{"id": 1, "hex": "#aa3333", "count": 1}],
                "regions": [{"id": 1, "colorId": 1, "x": 50.0, "y": 50.0, "r": 10.0, "area": 100.0}],
                "autoRegions": [],
                "meta": {"engine": "test"},
            }

        with patch.dict(os.environ, {"COLOR_EVENT_LOG": "", "COLOR_OPS_LOG": ""}, clear=False):
            for stage in ("REDRAW", "H3", "VEC"):
                os.environ.pop(f"COLOR_ETA_{stage}_PRIOR", None)
            app = server.create_app(
                redraw=redraw,
                vectorize=vectorize,
                samples=root,
                static=root,
                public_url="https://eta.test/",
            )
        client = TestClient(TestServer(app), headers={"Host": "eta.test"})
        await client.start_server()
        self.addAsyncCleanup(client.close)

        # Initial /api/status has cold-start eta
        st0 = await (await client.get("/api/status")).json()
        self.assertEqual(
            st0["eta"],
            {
                "redrawSec": 22.0,
                "h3Sec": 45.0,
                "vectorizeSec": 12.0,
                "redrawSamples": 0,
                "h3Samples": 0,
                "vectorizeSamples": 0,
            },
        )

        # Upload a job and poll during vectorizing stage
        up = await client.post(
            "/api/jobs",
            data=photo(),
            headers={"Content-Type": "image/jpeg", "Origin": "https://eta.test"},
        )
        self.assertEqual(up.status, 202)
        job_url = "/api/jobs/" + (await up.json())["id"]

        async with asyncio.timeout(5):
            while True:
                polled = await (await client.get(job_url)).json()
                if polled["status"] == "vectorizing":
                    break
                await asyncio.sleep(0.015)

        self.assertIn("eta", polled)
        self.assertEqual(polled["eta"]["redrawSamples"], 1)
        self.assertEqual(polled["eta"]["vectorizeSamples"], 0)
        self.assertGreater(polled["eta"]["redrawSec"], 0.0)

        # Let vectorize finish
        vec_go.set()
        async with asyncio.timeout(5):
            while True:
                done = await (await client.get(job_url)).json()
                if done["status"] == "ready":
                    break
                await asyncio.sleep(0.015)

        st1 = await (await client.get("/api/status")).json()
        self.assertEqual(st1["eta"]["redrawSamples"], 1)
        self.assertEqual(st1["eta"]["h3Samples"], 0)
        self.assertEqual(st1["eta"]["vectorizeSamples"], 1)
        self.assertGreater(st1["eta"]["vectorizeSec"], 0.0)


class ModelSwitchTests(unittest.IsolatedAsyncioTestCase):
    def _close_ops_handlers(self):
        ops_logger = server.logging.getLogger("color_event.ops")
        for h in list(ops_logger.handlers):
            h.flush()
            h.close()
            ops_logger.removeHandler(h)

    async def test_model_switch_locked_by_default_and_admin_key_override(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(self._close_ops_handlers)
        quota_path = tmp / "quota.sqlite3"
        log_path = tmp / "ops.log"
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "COLOR_ALLOW_CLOUD": "1",
                    "COLOR_CLOUD_LIMIT": "2",
                    "COLOR_ALLOW_MODEL_SWITCH": "0",
                    "COLOR_ADMIN_KEY": "secret-switch-key",
                    "COLOR_EVENT_LOG": str(log_path),
                },
                clear=False,
            )
        )

        def mock_redraw(source, dest):
            with Image.open(source) as im:
                im.save(dest, format="PNG")

        app = server.create_app(
            redraw=mock_redraw,
            vectorize=lambda p: {},
            quota_path=quota_path,
        )
        # Simulate initialized cloud quota store on a booth with custom mock
        booth = app[server.BOOTH]
        booth._cloud_quota_store = server.CloudQuota(quota_path, 2)

        client = TestClient(TestServer(app), headers={"Host": "localhost:17637"})
        await client.start_server()
        self.addAsyncCleanup(client.close)

        cfg = await (await client.get("/api/config")).json()
        self.assertFalse(cfg["modelSwitchAllowed"])
        self.assertEqual(cfg["activeModel"], "h3")

        # Without X-Admin-Key -> 403 even on loopback
        denied = await client.post("/api/model", json={"model": "seedream"})
        self.assertEqual(denied.status, 403)
        wrong_key = await client.post(
            "/api/model",
            json={"model": "seedream"},
            headers={"X-Admin-Key": "wrong"},
        )
        self.assertEqual(wrong_key.status, 403)

        # With valid X-Admin-Key -> 200 and preserves custom mock redraw
        allowed = await client.post(
            "/api/model",
            json={"model": "seedream"},
            headers={"X-Admin-Key": "secret-switch-key"},
        )
        self.assertEqual(allowed.status, 200)
        body = await allowed.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["activeModel"], "seedream")
        self.assertTrue(body["cloud"])
        self.assertIs(booth.redraw, mock_redraw)

    async def test_model_switch_enabled_whitelist_and_cloud_unavailable(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.addCleanup(self._close_ops_handlers)
        quota_path = tmp / "quota.sqlite3"
        log_path = tmp / "ops.log"
        # First test with cloud disabled
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "COLOR_ALLOW_CLOUD": "0",
                    "COLOR_ALLOW_MODEL_SWITCH": "1",
                    "COLOR_EVENT_LOG": str(log_path),
                },
                clear=False,
            )
        )
        app = server.create_app(
            redraw=lambda s, d: None,
            vectorize=lambda p: {},
            quota_path=quota_path,
        )
        client = TestClient(TestServer(app), headers={"Host": "localhost:17637"})
        await client.start_server()
        self.addAsyncCleanup(client.close)

        cfg = await (await client.get("/api/config")).json()
        self.assertTrue(cfg["modelSwitchAllowed"])
        models_by_id = {m["id"]: m for m in cfg["models"]}
        self.assertTrue(models_by_id["h3"]["available"])
        self.assertFalse(models_by_id["seedream"]["available"])

        # Unknown model -> 400
        self.assertEqual((await client.post("/api/model", json={"model": "gpt-image"})).status, 400)
        # Missing/invalid model -> 400
        self.assertEqual((await client.post("/api/model", json={})).status, 400)
        # Cloud unavailable -> 400
        self.assertEqual((await client.post("/api/model", json={"model": "seedream"})).status, 400)
        # Switching to h3 -> 200
        ok_h3 = await client.post("/api/model", json={"model": "h3"})
        self.assertEqual(ok_h3.status, 200)
        self.assertEqual((await ok_h3.json())["activeModel"], "h3")

    async def test_model_switch_between_seedream_and_h3_updates_quota_and_logs(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        quota_path = tmp / "quota.sqlite3"
        log_path = tmp / "ops.log"
        # Clear existing handlers on color_event.ops so log_path captures lines cleanly
        ops_logger = server.logging.getLogger("color_event.ops")
        for h in list(ops_logger.handlers):
            h.close()
            ops_logger.removeHandler(h)

        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "COLOR_ALLOW_CLOUD": "1",
                    "COLOR_CLOUD_LIMIT": "3",
                    "COLOR_ALLOW_MODEL_SWITCH": "1",
                    "COLOR_EVENT_REDRAW": "vibetoken_image:redraw",
                    "COLOR_EVENT_LOG": str(log_path),
                },
                clear=False,
            )
        )
        app = server.create_app(quota_path=quota_path)
        booth = app[server.BOOTH]
        client = TestClient(TestServer(app), headers={"Host": "localhost:17637"})
        await client.start_server()
        self.addAsyncCleanup(client.close)

        cfg0 = await (await client.get("/api/config")).json()
        self.assertEqual(cfg0["activeModel"], "seedream")
        self.assertTrue(cfg0["cloud"])
        self.assertIsNotNone(booth.cloud_quota)

        # Switch to h3 -> cloud=False, cloud_quota disabled
        r_h3 = await client.post("/api/model", json={"model": "h3"})
        self.assertEqual(r_h3.status, 200)
        d_h3 = await r_h3.json()
        self.assertEqual(d_h3, {"ok": True, "activeModel": "h3", "cloud": False, "provider": "h3"})
        self.assertIsNone(booth.cloud_quota)

        # Config reflects h3
        cfg1 = await (await client.get("/api/config")).json()
        self.assertEqual(cfg1["activeModel"], "h3")
        self.assertFalse(cfg1["cloud"])

        # Switch back to seedream -> cloud=True, cloud_quota restored
        r_sd = await client.post("/api/model", json={"model": "seedream"})
        self.assertEqual(r_sd.status, 200)
        d_sd = await r_sd.json()
        self.assertEqual(d_sd["activeModel"], "seedream")
        self.assertTrue(d_sd["cloud"])
        self.assertIsNotNone(booth.cloud_quota)

        for h in list(ops_logger.handlers):
            h.flush()
            h.close()
            ops_logger.removeHandler(h)
        log_text = log_path.read_text(encoding="utf-8")
        self.assertIn("MODEL_SWITCH", log_text)
        self.assertIn("MODEL_SWITCH_API", log_text)


class OriginalPreviewConfigTests(unittest.IsolatedAsyncioTestCase):
    async def test_allow_original_preview_env_flag(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / "index.html").write_text("<main>ok</main>", encoding="utf-8")

        with patch.dict(os.environ, {"COLOR_TEST_SHOW_ORIGINAL": "0"}, clear=False):
            app_pub = server.create_app(
                redraw=lambda s, d: None,
                vectorize=lambda p: {},
                samples=tmp,
                static=tmp,
                public_url="https://pub.test/",
                community_db=tmp / "pub_c.sqlite3",
                feedback_db=tmp / "pub_f.sqlite3",
                feedback_images=tmp / "pub_imgs",
            )
        c_pub = TestClient(TestServer(app_pub), headers={"Host": "pub.test"})
        await c_pub.start_server()
        self.addAsyncCleanup(c_pub.close)
        cfg_pub = await (await c_pub.get("/api/config")).json()
        self.assertIs(cfg_pub["allowOriginalPreview"], False)

        with patch.dict(os.environ, {"COLOR_TEST_SHOW_ORIGINAL": "1"}, clear=False):
            app_ts = server.create_app(
                redraw=lambda s, d: None,
                vectorize=lambda p: {},
                samples=tmp,
                static=tmp,
                public_url="https://ts.test/",
                community_db=tmp / "ts_c.sqlite3",
                feedback_db=tmp / "ts_f.sqlite3",
                feedback_images=tmp / "ts_imgs",
            )
        c_ts = TestClient(TestServer(app_ts), headers={"Host": "ts.test"})
        await c_ts.start_server()
        self.addAsyncCleanup(c_ts.close)
        cfg_ts = await (await c_ts.get("/api/config")).json()
        self.assertIs(cfg_ts["allowOriginalPreview"], True)


class AutoTitleTests(unittest.IsolatedAsyncioTestCase):
    def _mock_response(self, content: str | None, reasoning: str = "thinking..."):
        body = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "reasoning_content": reasoning,
                        "content": content,
                    }
                }
            ]
        }
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        resp.read.return_value = json.dumps(body, ensure_ascii=False).encode("utf-8")
        return resp

    def test_summarize_image_title_cleans_truncates_and_checks_payload(self):
        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return self._mock_response("  「阳光下的小猫咪，在打盹！」\n哈哈 ")

        big_photo = photo(size=(1200, 900))
        with patch.object(server.urllib.request, "urlopen", side_effect=fake_urlopen):
            title = server.summarize_image_title(big_photo)

        self.assertEqual(title, "阳光下的小猫咪在打盹")
        self.assertLessEqual(len(title), 10)
        self.assertEqual(captured["url"], "http://127.0.0.1:3425/v1/chat/completions")
        self.assertEqual(captured["timeout"], 12.0)
        body = captured["body"]
        self.assertEqual(body["model"], "group/deepseek-v4.1-flash")
        self.assertEqual(body["max_tokens"], 512)
        self.assertEqual(body["temperature"], 0.2)
        content_parts = body["messages"][0]["content"]
        self.assertEqual(content_parts[0]["text"], server.TITLE_PROMPT)
        img_url = content_parts[1]["image_url"]["url"]
        self.assertTrue(img_url.startswith("data:image/jpeg;base64,"))
        thumb_bytes = base64.b64decode(img_url.split(",", 1)[1])
        with Image.open(io.BytesIO(thumb_bytes)) as thumb:
            self.assertLessEqual(max(thumb.size), 512)

    def test_summarize_image_title_silent_fallback_on_errors_and_empty(self):
        sample = photo()
        for err in (TimeoutError("timed out"), OSError("connection refused"), ValueError("bad")):
            with patch.object(server.urllib.request, "urlopen", side_effect=err):
                self.assertEqual(server.summarize_image_title(sample), "")

        for bad_content in ("", "   \n ", "《》""''！？", None):
            with patch.object(server.urllib.request, "urlopen", return_value=self._mock_response(bad_content)):
                self.assertEqual(server.summarize_image_title(sample), "")

        self.assertEqual(server.summarize_image_title(b""), "")

    def test_serialize_level_auto_title_optional(self):
        level = {
            "version": 2,
            "width": 100,
            "height": 100,
            "hasInk": False,
            "svg": "<svg/>",
            "palette": [{"id": 1, "hex": "#aa3333", "count": 1}],
            "regions": [{"id": 1, "colorId": 1, "x": 50.0, "y": 50.0, "r": 10.0, "area": 100.0}],
            "autoRegions": [],
            "meta": {"engine": "test"},
        }
        raw_no_title, _ = server._serialize_level(level, cloud_provider=None)
        self.assertNotIn("autoTitle", json.loads(raw_no_title.decode("utf-8")))
        raw_with_title, _ = server._serialize_level(level, cloud_provider=None, auto_title="春日小猫")
        self.assertEqual(json.loads(raw_with_title.decode("utf-8"))["autoTitle"], "春日小猫")

    async def _make_booth_client(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (tmp / "index.html").write_text("<main>ok</main>", encoding="utf-8")

        def redraw(source, dest):
            with Image.open(source) as original:
                original.save(dest, format="PNG")

        def vectorize(path):
            return {
                "version": 2,
                "width": 100,
                "height": 100,
                "hasInk": False,
                "svg": "<svg/>",
                "palette": [{"id": 1, "hex": "#aa3333", "count": 1}],
                "regions": [{"id": 1, "colorId": 1, "x": 50.0, "y": 50.0, "r": 10.0, "area": 100.0}],
                "autoRegions": [],
                "meta": {"engine": "test"},
            }

        app = server.create_app(
            redraw=redraw,
            vectorize=vectorize,
            samples=tmp,
            static=tmp,
            public_url="https://title.test/",
            community_db=tmp / "c.sqlite3",
            feedback_db=tmp / "f.sqlite3",
            feedback_images=tmp / "imgs",
        )
        booth = app[server.BOOTH]
        client = TestClient(TestServer(app), headers={"Host": "title.test"})
        await client.start_server()
        self.addAsyncCleanup(client.close)
        return booth, client

    async def _run_job_to_ready(self, client):
        resp = await client.post(
            "/api/jobs",
            data=photo(),
            headers={"Content-Type": "image/jpeg", "Origin": "https://title.test"},
        )
        self.assertEqual(resp.status, 202)
        job_id = (await resp.json())["id"]
        async with asyncio.timeout(5):
            while True:
                data = await (await client.get(f"/api/jobs/{job_id}")).json()
                if data["status"] == "ready":
                    return job_id, data
                self.assertNotEqual(data["status"], "error", data)
                await asyncio.sleep(0.015)

    async def test_booth_ready_json_includes_auto_title_and_survives_error(self):
        booth, client = await self._make_booth_client()
        booth._custom_redraw = False

        with patch.dict(os.environ, {"COLOR_TITLE_ENABLED": "1"}, clear=False), \
             patch.object(server, "summarize_image_title", return_value="「春日小猫散步记！」超级可爱"):
            job_id, data = await self._run_job_to_ready(client)
            self.assertEqual(data["autoTitle"], "春日小猫散步记超级可")
            self.assertLessEqual(len(data["autoTitle"]), 10)
            self.assertEqual(booth.jobs[job_id].auto_title, "春日小猫散步记超级可")

        with patch.dict(os.environ, {"COLOR_TITLE_ENABLED": "1"}, clear=False), \
             patch.object(server, "summarize_image_title", side_effect=TimeoutError("timeout")):
            job_id2, data2 = await self._run_job_to_ready(client)
            self.assertEqual(data2["status"], "ready")
            self.assertNotIn("autoTitle", data2)
            self.assertEqual(booth.jobs[job_id2].auto_title, "")

        with patch.dict(os.environ, {"COLOR_TITLE_ENABLED": "0"}, clear=False), \
             patch.object(server, "summarize_image_title", side_effect=AssertionError("should not be called")):
            _, data3 = await self._run_job_to_ready(client)
            self.assertEqual(data3["status"], "ready")
            self.assertNotIn("autoTitle", data3)


if __name__ == "__main__":
    unittest.main()
