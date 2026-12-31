"""Regression tests for protected single-serial local H3 fallback on cloud redraw failure."""
from __future__ import annotations

import asyncio
import io
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import server
import vibetoken_image


def _make_jpeg_bytes(color=(120, 180, 220)) -> bytes:
    im = Image.new("RGB", (240, 240), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _make_dummy_level(_path: Path) -> dict:
    return {
        "version": 2,
        "width": 100,
        "height": 100,
        "hasInk": True,
        "svg": '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
               '<g id="fills"><path data-region-idx="0" data-color-id="1" fill="#aabbcc" d="M0 0h100v100H0z"/></g>'
               '<g id="ink"><path fill="none" stroke="#222222" d="M0 0h100v100H0z"/></g></svg>',
        "palette": [{"id": 1, "hex": "#aabbcc", "count": 1}],
        "regions": [{"id": 0, "colorId": 1, "x": 50.0, "y": 50.0, "r": 30.0, "area": 10000.0}],
        "autoRegions": [],
        "meta": {"engine": "test-h3-vec"},
    }


def _fake_h3_art(src: Path, dst: Path) -> None:
    im = Image.new("RGB", (128, 128), (220, 190, 140))
    im.save(dst, format="PNG")


class H3FallbackProtectionTest(AioHTTPTestCase):
    async def get_application(self) -> web.Application:
        self._tmp = tempfile.TemporaryDirectory(prefix="test_h3_fb_")
        tmp = Path(self._tmp.name)
        self._orig_env = {
            k: os.environ.get(k)
            for k in (
                "COLOR_ALLOW_CLOUD",
                "COLOR_CLOUD_LIMIT",
                "COLOR_H3_FALLBACK_ENABLED",
                "COLOR_H3_FALLBACK_MAX_PENDING",
                "COLOR_H3_FALLBACK_PER_IP_MAX",
                "COLOR_H3_FALLBACK_GLOBAL_MAX",
                "COLOR_TITLE_ENABLED",
            )
        }
        os.environ["COLOR_ALLOW_CLOUD"] = "1"
        os.environ["COLOR_CLOUD_LIMIT"] = "100"
        os.environ["COLOR_H3_FALLBACK_ENABLED"] = "1"
        os.environ["COLOR_H3_FALLBACK_MAX_PENDING"] = "3"
        os.environ["COLOR_H3_FALLBACK_PER_IP_MAX"] = "2"
        os.environ["COLOR_H3_FALLBACK_GLOBAL_MAX"] = "6"
        os.environ["COLOR_TITLE_ENABLED"] = "0"

        self._lock = threading.Lock()
        self.h3_running = 0
        self.h3_max_concurrent = 0
        self.h3_calls = 0
        self.h3_delay = 0.35

        def failing_cloud_redraw(src: Path, dst: Path) -> None:
            time.sleep(0.05)
            raise vibetoken_image.VibeError(
                "Generation did not succeed (status=failed, detail=content safety policy)."
            )

        failing_cloud_redraw.__module__ = "vibetoken_image"

        def serial_h3_redraw(src: Path, dst: Path) -> None:
            with self._lock:
                self.h3_running += 1
                self.h3_calls += 1
                if self.h3_running > self.h3_max_concurrent:
                    self.h3_max_concurrent = self.h3_running
            try:
                time.sleep(self.h3_delay)
                _fake_h3_art(src, dst)
            finally:
                with self._lock:
                    self.h3_running -= 1

        self.app_inst = server.create_app(
            host="127.0.0.1",
            port=17655,
            public_url="http://127.0.0.1:17655/",
            redraw=failing_cloud_redraw,
            vectorize=_make_dummy_level,
            quota_path=tmp / "quota.sqlite3",
            community_db=tmp / "community.sqlite3",
            feedback_db=tmp / "feedback.sqlite3",
            feedback_images=tmp / "fb_imgs",
            redraw_concurrency=4,
            vectorize_concurrency=2,
            h3_fallback_redraw=serial_h3_redraw,
            h3_fallback_enabled=True,
            h3_lock_path=tmp / "h3.lock",
        )
        return self.app_inst

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        for k, v in self._orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    async def _upload(self) -> str:
        resp = await self.client.post(
            "/api/jobs",
            data=_make_jpeg_bytes(),
            headers={
                "Host": "127.0.0.1:17655",
                "Content-Type": "image/jpeg",
                "X-Cloud-Consent": "seedream-v1",
            },
        )
        self.assertEqual(resp.status, 202, await resp.text())
        body = await resp.json()
        return body["id"]

    async def _wait_terminal(self, job_id: str, timeout: float = 10.0) -> tuple[dict, list[dict]]:
        seen = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            r = await self.client.get(f"/api/jobs/{job_id}", headers={"Host": "127.0.0.1:17655"})
            self.assertEqual(r.status, 200)
            data = await r.json()
            seen.append(data)
            if data.get("status") in ("ready", "error"):
                return data, seen
            await asyncio.sleep(0.05)
        self.fail(f"Job {job_id} timed out; last={seen[-1] if seen else None}")

    async def test_audit_fail_hands_off_serially_and_enforces_ip_cap(self) -> None:
        # 1) Fire 2 concurrent uploads that both fail cloud audit -> both fall back to H3,
        #    MUST execute strictly 1 at a time (h3_max_concurrent == 1), and both succeed!
        id1 = await self._upload()
        id2 = await self._upload()
        (res1, seen1), (res2, seen2) = await asyncio.gather(
            self._wait_terminal(id1),
            self._wait_terminal(id2),
        )
        self.assertEqual(res1["status"], "ready")
        self.assertEqual(res2["status"], "ready")
        self.assertEqual(self.h3_calls, 2)
        self.assertEqual(self.h3_max_concurrent, 1, "Local H3 MUST run strictly serially!")
        # Verify fallback metadata was surfaced to client while in flight.
        self.assertTrue(
            any(s.get("fallback") == "h3" and s.get("fallbackReason") == "audit" for s in seen1 + seen2),
            f"Expected fallback='h3' telemetry in polls; got {[s.get('fallback') for s in seen1 + seen2]}",
        )
        # Verify cloud_provider was cleared (H3 output should NOT claim Seedream model).
        self.assertNotIn("redrawModel", res1.get("meta") or {})

        # 2) 3rd upload from same IP within 5 min MUST be protected by per-IP cap (max 2)
        #    and return a clear polite rejection instead of flooding local H3.
        id3 = await self._upload()
        res3, _ = await self._wait_terminal(id3)
        self.assertEqual(res3["status"], "error")
        self.assertIn("本地 H3", res3["error"])
        self.assertEqual(self.h3_calls, 2, "Per-IP guard should block 3rd H3 fallback!")

    async def test_cancel_while_queued_skips_h3_gpu(self) -> None:
        self.h3_delay = 0.6
        id1 = await self._upload()
        id2 = await self._upload()
        # Wait until id1 is running H3 and id2 is queued in H3, then cancel id2.
        await asyncio.sleep(0.18)
        del_r = await self.client.delete(f"/api/jobs/{id2}", headers={"Host": "127.0.0.1:17655"})
        self.assertEqual(del_r.status, 200)
        res1, _ = await self._wait_terminal(id1)
        self.assertEqual(res1["status"], "ready")
        await asyncio.sleep(0.2)
        self.assertEqual(self.h3_calls, 1, "Cancelled queued H3 job must NOT consume GPU!")


if __name__ == "__main__":
    unittest.main()
