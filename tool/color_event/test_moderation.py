"""Offline checks for the review boundary. Only connect to a disposable test server."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "build" / "color_event_deps"))

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

if __package__:
    from . import moderation
else:
    import moderation


def _jpeg():
    output = io.BytesIO()
    photo = Image.new("RGB", (1024, 768), "skyblue")
    exif = photo.getexif()
    exif[270] = "private"
    photo.save(output, format="JPEG", exif=exif)
    return output.getvalue()


def _svg(fill="#123456"):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="8192" height="4096" '
            'viewBox="0 0 8192 4096"><g id="fills">'
            f'<path data-region-idx="0" fill="{fill}" d="M0 0H8192V4096H0Z" />'
            '</g></svg>')


def _api_result(content, finish="stop"):
    return json.dumps({"choices": [{"finish_reason": finish, "message": {"content": content}}]})


class ModeratorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []
        self.reply = _api_result('{"decision":"allow","title":"蓝天！"}')
        self.status = 200

        async def gateway(request):
            self.requests.append(await request.json())
            return web.Response(text=self.reply, status=self.status,
                                headers={"Location": "/unexpected"} if self.status == 307 else None)

        app = web.Application()
        app.router.add_post("/review", gateway)
        app.router.add_post("/unexpected", gateway)
        server = TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        with patch.dict(os.environ, COLOR_TITLE_API_URL=str(server.make_url("/review")),
                        COLOR_TITLE_MODEL="review-fixture"):
            self.reviewer = moderation.Moderator()

    async def comment(self):
        return await self.reviewer.review_public(
            kind="comment", texts=["玩家", "真漂亮！"], images=[], level=None,
        )

    async def test_upload_reencodes_one_thumbnail_without_metadata_and_returns_title(self):
        verdict = await self.reviewer.review_upload(_jpeg())
        self.assertEqual(verdict, ("allow", "蓝天"))
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(request["model"], "review-fixture")
        self.assertEqual(request["response_format"], {"type": "json_object"})
        content = request["messages"][1]["content"]
        self.assertEqual(len(content), 2)
        url = content[1]["image_url"]["url"]
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (512, 384))
            self.assertEqual(dict(image.getexif()), {})

    async def test_gallery_checks_actual_art_and_reference_and_both_previews(self):
        preview = "data:image/jpeg;base64," + base64.b64encode(_jpeg()).decode()
        level = {"svg": _svg(), "sourceSvg": _svg("#ff0000"), "meta": {"private": "unrelated"}}
        result = await self.reviewer.review_public(
            kind="share", texts=["蓝天", "访客"], images=[preview, preview], level=level,
        )
        self.assertEqual(result, "allow")
        content = self.requests[0]["messages"][1]["content"]
        self.assertEqual(json.loads(content[0]["text"])["待审文字"], ["蓝天", "访客"])
        self.assertEqual(len(content), 5)
        self.assertNotIn("unrelated", str(content))
        for part, expected in zip(content[1:3], [(18, 52, 86), (255, 0, 0)]):
            url = part["image_url"]["url"]
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                self.assertEqual(image.size, (512, 256))
                self.assertEqual(image.convert("RGB").getpixel((100, 100)), expected)

    async def test_deny_propagates_and_drops_any_title(self):
        self.reply = _api_result('{"decision":"deny","title":"不公开"}')
        self.assertEqual(await self.reviewer.review_upload(_jpeg()), ("deny", ""))
        self.assertEqual(await self.comment(), "deny")
        self.assertEqual(len(self.requests[1]["messages"][1]["content"]), 1)
        self.assertEqual(await self.reviewer.review_public(
            kind="share", texts=["风景"], images=[], level={"svg": _svg()},
        ), "deny")

    async def test_invalid_input_never_sent_to_model(self):
        for svg in ("", _svg().replace("<g ", "<image "), _svg().replace("M0", "M0" + " " * 270000)):
            with self.subTest(size=len(svg)):
                self.assertEqual(await self.reviewer.review_public(
                    kind="share", texts=["test"], images=[], level={"svg": svg},
                ), "unavailable")
        self.assertEqual(await self.reviewer.review_upload(b"non-image"), ("unavailable", ""))
        for kind in ("share", "other", "comment"):
            self.assertEqual(await self.reviewer.review_public(
                kind=kind, texts=[], images=[], level=None,
            ), "unavailable")
        self.assertFalse(self.requests)

    async def test_malformed_incomplete_or_oversized_response_fails_closed(self):
        for bad_reply in (
            "not json", " " * 65537 + self.reply,
            _api_result('{"decision":"allow","title":""}', finish="length"),
            _api_result("allow"),
            _api_result('{"decision":"allow","decision":"deny","title":""}'),
            _api_result('{"decision":"allow","title":"","extra":true}'),
            _api_result('{"decision":"allow","title":null}'),
            _api_result('{"decision":"allowed","title":""}'),
        ):
            with self.subTest(body=bad_reply[-80:]):
                self.reply = bad_reply
                self.assertEqual(await self.comment(), "unavailable")

    async def test_no_redirect_or_retry_on_gateway_failure(self):
        for status in (307, 429, 503):
            self.status = status
            self.assertEqual(await self.comment(), "unavailable")
        self.assertEqual(len(self.requests), 3)

    async def test_limits_concurrency_cancellation_and_timeout(self):
        release = asyncio.Event()
        full = asyncio.Event()

        async def wait_for_release(*_):
            if stub.await_count == 4:
                full.set()
            await release.wait()
            return "allow", ""

        stub = AsyncMock(side_effect=wait_for_release)
        with patch.object(self.reviewer, "_ask", stub):
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(self.comment()) for _ in range(5)]
                await asyncio.wait_for(full.wait(), 1)
                with patch.dict(moderation._REVIEW_TIMEOUT, comment=0.02):
                    self.assertEqual(await self.comment(), "unavailable")
                self.assertEqual(stub.await_count, 4)
                tasks[0].cancel()
                release.set()
            self.assertTrue(tasks[0].cancelled())
            self.assertEqual([task.result() for task in tasks[1:]], ["allow"] * 4)
            release.clear()
            with patch.dict(moderation._REVIEW_TIMEOUT, comment=0.02):
                self.assertEqual(await self.comment(), "unavailable")


if __name__ == "__main__":
    unittest.main()
