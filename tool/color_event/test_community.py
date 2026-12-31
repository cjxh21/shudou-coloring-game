"""Unit tests for the shared gallery and anytime feedback HTTP APIs."""
from __future__ import annotations

import base64
import io
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import AsyncMock, patch

if __package__:
    from . import community
    from .test_support import FixtureReview, isolated_app
else:
    import community
    from test_support import FixtureReview, isolated_app

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image


def _sample_level(*, extra_top: dict | None = None, extra_meta: dict | None = None) -> dict:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">'
        '<g id="fills">'
        '<path data-region-idx="1" fill="#aa3333" d="M0 0 H50 V100 H0 Z"/>'
        '<path data-region-idx="2" fill="#336699" d="M50 0 H100 V100 H50 Z"/>'
        "</g></svg>"
    )
    meta = {"engine": "test"}
    if extra_meta:
        meta.update(extra_meta)
    level = {
        "version": 2,
        "width": 100,
        "height": 100,
        "hasInk": False,
        "svg": svg,
        "palette": [
            {"id": 1, "hex": "#aa3333", "count": 1},
            {"id": 2, "hex": "#336699", "count": 1},
        ],
        "regions": [
            {"id": 1, "colorId": 1, "x": 25.0, "y": 50.0, "r": 20.0, "area": 5000.0},
            {"id": 2, "colorId": 2, "x": 75.0, "y": 50.0, "r": 20.0, "area": 5000.0},
        ],
        "autoRegions": [],
        "meta": meta,
    }
    if extra_top:
        level.update(extra_top)
    return level


def _image_data_url(fmt: str = "PNG", size: tuple[int, int] = (800, 400), mime: str | None = None) -> str:
    img = Image.new("RGBA" if fmt == "PNG" else "RGB", size, (210, 90, 50, 180) if fmt == "PNG" else (210, 90, 50))
    buf = io.BytesIO()
    exif = img.getexif()
    exif[270] = "secret gps note"
    if fmt == "JPEG":
        img.save(buf, format="JPEG", exif=exif)
    else:
        img.save(buf, format=fmt)
    actual_mime = mime or f"image/{fmt.lower()}"
    return f"data:{actual_mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class CommunityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        (root / "index.html").write_text("<main>ok</main>")
        self.community_db = root / "community" / "community.sqlite3"
        self.feedback_db = root / "feedback" / "feedback.sqlite3"
        self.feedback_images = root / "feedback" / "images"

        def noop_redraw(source, dest):
            with Image.open(source) as im:
                im.save(dest, format="PNG")

        def noop_vec(path):
            return _sample_level()

        self.moderator = FixtureReview()
        self.review = AsyncMock(return_value="allow")
        self.moderator.review_public = self.review
        self.app = isolated_app(
            redraw=noop_redraw,
            vectorize=noop_vec,
            static=root,
            samples=root,
            public_url="https://booth.test/",
            community_db=self.community_db,
            feedback_db=self.feedback_db,
            feedback_images=self.feedback_images,
            moderator=self.moderator,
        )
        self.store: community.CommunityStore = self.app[community.COMMUNITY_STORE]
        self.client = TestClient(TestServer(self.app), headers={"Host": "booth.test"})
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    def _journal_mode(self, db_path: Path) -> str:
        with closing(sqlite3.connect(db_path)) as db:
            return db.execute("PRAGMA journal_mode").fetchone()[0].lower()

    async def test_shared_gallery_crud_and_privacy(self):
        self.assertEqual(self._journal_mode(self.community_db), "wal")
        self.assertEqual(self._journal_mode(self.feedback_db), "wal")

        r0 = await self.client.get("/api/shared")
        self.assertEqual(r0.status, 200)
        self.assertEqual(await r0.json(), {"items": []})

        thumb = _image_data_url("PNG", size=(960, 480))
        payload = {
            "title": "  海边小屋  ",
            "author": "  小明  ",
            "thumbDataUrl": thumb,
            "photoDataUrl": "data:image/jpeg;base64,SHOULD_NOT_BE_SAVED",
            "level": _sample_level(
                extra_top={"photoDataUrl": "secret-top"},
                extra_meta={"photoDataUrl": "secret-meta"},
            ),
        }
        res = await self.client.post(
            "/api/shared",
            json=payload,
            headers={"Origin": "https://booth.test"},
        )
        self.assertEqual(res.status, 201)
        created = await res.json()
        self.assertEqual(
            set(created.keys()),
            {"id", "title", "author", "regionCount", "colorCount", "createdAt"},
        )
        self.assertTrue(created["id"].startswith("sh-"))
        self.assertEqual(created["title"], "海边小屋")
        self.assertEqual(created["author"], "小明")
        self.assertEqual(created["regionCount"], 2)
        self.assertEqual(created["colorCount"], 2)

        listed = await (await self.client.get("/api/shared")).json()
        self.assertEqual(len(listed["items"]), 1)
        item = listed["items"][0]
        self.assertEqual(
            set(item.keys()),
            {
                "id",
                "title",
                "author",
                "thumbDataUrl",
                "regionCount",
                "colorCount",
                "createdAt",
                "likesCount",
                "commentsCount",
                "likedByMe",
            },
        )
        self.assertEqual(item["likesCount"], 0)
        self.assertEqual(item["commentsCount"], 0)
        self.assertFalse(item["likedByMe"])
        self.assertTrue(item["thumbDataUrl"].startswith("data:image/jpeg;base64,"))
        raw_thumb = base64.b64decode(item["thumbDataUrl"].split(",", 1)[1])
        with Image.open(io.BytesIO(raw_thumb)) as im:
            self.assertEqual(im.format, "JPEG")
            self.assertLessEqual(max(im.size), 480)
            self.assertEqual(dict(im.getexif()), {})

        detail_resp = await self.client.get(f"/api/shared/{created['id']}")
        self.assertEqual(detail_resp.status, 200)
        detail = await detail_resp.json()
        self.assertEqual(set(detail.keys()), {"id", "title", "author", "thumbDataUrl", "redrawDataUrl", "level"})
        self.assertEqual(detail["redrawDataUrl"], "")
        self.assertNotIn("originalDataUrl", detail)
        self.assertNotIn("photoDataUrl", detail["level"])
        self.assertNotIn("photoDataUrl", detail["level"]["meta"])
        self.assertNotIn("SHOULD_NOT_BE_SAVED", str(detail))

        # Raw DB row also must not contain photoDataUrl.
        with closing(sqlite3.connect(self.community_db)) as db:
            raw_row = db.execute("SELECT level_json FROM shared_levels WHERE id=?", (created["id"],)).fetchone()[0]
        self.assertNotIn("photoDataUrl", raw_row)
        self.assertNotIn("secret-top", raw_row)
        self.assertNotIn("secret-meta", raw_row)

        # Missing item -> 404
        self.assertEqual((await self.client.get("/api/shared/sh-doesnotexist")).status, 404)

        # Delete blocked when proxied external IP without matching X-Admin-Key
        with patch.dict(os.environ, {"COLOR_ADMIN_KEY": "s3cr3t-key"}):
            deny = await self.client.delete(
                f"/api/shared/{created['id']}",
                headers={"CF-Connecting-IP": "203.0.113.10"},
            )
            self.assertEqual(deny.status, 403)
            wrong = await self.client.delete(
                f"/api/shared/{created['id']}",
                headers={"CF-Connecting-IP": "203.0.113.10", "X-Admin-Key": "wrong"},
            )
            self.assertEqual(wrong.status, 403)
            allow = await self.client.delete(
                f"/api/shared/{created['id']}",
                headers={"CF-Connecting-IP": "203.0.113.10", "X-Admin-Key": "s3cr3t-key"},
            )
            self.assertEqual(allow.status, 200)
            self.assertEqual(await allow.json(), {"deleted": True})
        self.assertEqual((await self.client.get(f"/api/shared/{created['id']}")).status, 404)

    async def test_shared_list_orders_desc_and_caps_at_60(self):
        lvl_json = '{"version":2}'
        for i in range(65):
            self.store.save_shared(
                title=f"画作{i}",
                author="",
                thumb_data_url="",
                level_json=lvl_json,
                region_count=2,
                color_count=2,
            )
        resp = await self.client.get("/api/shared")
        self.assertEqual(resp.status, 200)
        items = (await resp.json())["items"]
        self.assertEqual(len(items), 60)
        # Most recent created should be first
        self.assertEqual(items[0]["title"], "画作64")

    async def test_shared_validation_and_rate_limit(self):
        # Empty title
        r = await self.client.post("/api/shared", json={"title": "   ", "level": _sample_level()})
        self.assertEqual(r.status, 400)
        # Too long title
        r = await self.client.post("/api/shared", json={"title": "字" * 31, "level": _sample_level()})
        self.assertEqual(r.status, 400)
        # Too long author
        r = await self.client.post("/api/shared", json={"title": "ok", "author": "a" * 21, "level": _sample_level()})
        self.assertEqual(r.status, 400)
        # Unsafe SVG rejected by vectorizer.validate_level
        bad_lvl = _sample_level()
        bad_lvl["svg"] = bad_lvl["svg"].replace("</g>", "<script>alert(1)</script></g>")
        r = await self.client.post("/api/shared", json={"title": "bad svg", "level": bad_lvl})
        self.assertEqual(r.status, 400)
        # Bad thumbnail
        r = await self.client.post(
            "/api/shared",
            json={"title": "bad thumb", "thumbDataUrl": "data:image/svg+xml;base64,PHN2Zy8+", "level": _sample_level()},
        )
        self.assertEqual(r.status, 400)
        # Oversized level > 6MB
        huge_lvl = _sample_level()
        huge_lvl["meta"]["pad"] = "x" * (6 * 1024 * 1024 + 100)
        r = await self.client.post("/api/shared", json={"title": "huge", "level": huge_lvl})
        self.assertEqual(r.status, 413)
        self.review.assert_not_awaited()

        # Reset limiter and verify 10/min rate limit
        self.store.shared_limiter._hits.clear()
        for idx in range(community.SHARED_IP_PER_MIN):
            ok = await self.client.post("/api/shared", json={"title": f"t{idx}", "level": _sample_level()})
            self.assertEqual(ok.status, 201)
        blocked = await self.client.post("/api/shared", json={"title": "over", "level": _sample_level()})
        self.assertEqual(blocked.status, 429)

    async def test_review_receives_only_public_text_images_and_validated_level(self):
        level = _sample_level(extra_meta={"other": [{"photoDataUrl": "private-photo"}]})
        level["regions"][0]["originalDataUrl"] = "private-original"
        res = await self.client.post("/api/shared", json={
            "title": "  小花  ",
            "author": "  小\x00明  ",
            "thumbDataUrl": _image_data_url("PNG", size=(540, 300)),
            "redrawDataUrl": _image_data_url("JPEG", size=(1400, 900)),
            "originalDataUrl": "ignored-without-decoding",
            "level": level,
        })
        self.assertEqual(res.status, 201)
        sid = (await res.json())["id"]
        detail = await (await self.client.get(f"/api/shared/{sid}")).json()
        self.assertNotIn("private-", str(detail))
        self.review.assert_awaited_once_with(
            kind="share", texts=["小花", "小明"],
            images=[detail["thumbDataUrl"], detail["redrawDataUrl"]],
            level=detail["level"],
        )
        for url in self.review.await_args.kwargs["images"]:
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as im:
                self.assertEqual(dict(im.getexif()), {})

        self.review.reset_mock()
        comment = await self.client.post(f"/api/shared/{sid}/comments", json={
            "text": "  很\x00好  ", "author": "私密昵称", "anonymous": True,
        })
        self.assertEqual(comment.status, 201)
        self.review.assert_awaited_once_with(
            kind="comment", texts=["很好", community.ANONYMOUS_AUTHOR], images=[], level=None,
        )
        self.review.reset_mock()
        feedback = await self.client.post("/api/feedback", json={"text": "私密反馈"})
        self.assertEqual(feedback.status, 201)
        self.review.assert_not_awaited()

    async def test_public_writes_require_explicit_approval(self):
        payload = {"title": "已发布", "level": _sample_level()}
        res = await self.client.post("/api/shared", json=payload)
        self.assertEqual(res.status, 201)
        sid = (await res.json())["id"]
        self.review.assert_awaited_once_with(
            kind="share", texts=["已发布", community.ANONYMOUS_AUTHOR], images=[], level=_sample_level(),
        )
        self.review.reset_mock()
        paths = [
            ("/api/shared", {"title": "待审", "level": _sample_level()}),
            (f"/api/shared/{sid}/comments", {"text": "待审", "author": "昵称"}),
        ]
        for verdict, status in (
            ("deny", 403), ("unavailable", 503), ("unknown", 503), (TimeoutError("private detail"), 503),
        ):
            for path, data in paths:
                with self.subTest(path=path, verdict=verdict):
                    self.review.side_effect = [verdict]
                    response = await self.client.post(path, json=data)
                    self.assertEqual(response.status, status)
                    body = (await response.json())["error"]
                    self.assertIn("审核", body)
                    self.assertNotIn("private detail", body)
        self.assertEqual(self.review.await_count, 8)
        self.review.assert_awaited_with(kind="comment", texts=["待审", "昵称"], images=[], level=None)
        self.assertEqual([item["id"] for item in self.store.list_shared()], [sid])
        self.assertEqual(self.store.list_comments(sid), [])

    async def test_unconfigured_review_keeps_gallery_read_only(self):
        payload = {"title": "已发布", "level": _sample_level()}
        res = await self.client.post("/api/shared", json=payload)
        self.assertEqual(res.status, 201)
        sid = (await res.json())["id"]
        app = web.Application()
        community.mount(
            app,
            client_ip=lambda request: "127.0.0.1",
            mask_ip=lambda ip: "",
            error=lambda status, message: web.json_response({"error": message}, status=status),
            community_db=self.community_db,
            feedback_db=self.feedback_db,
            feedback_images=self.feedback_images,
        )
        async with TestClient(TestServer(app)) as client:
            self.assertEqual((await client.get(f"/api/shared/{sid}")).status, 200)
            self.assertEqual((await client.post("/api/shared", json=payload)).status, 503)
            response = await client.post(f"/api/shared/{sid}/comments", json={"text": "待审"})
            self.assertEqual(response.status, 503)
        self.assertEqual(len(self.store.list_shared()), 1)
        self.assertEqual(self.store.list_comments(sid), [])

    async def test_feedback_flow_html_image_and_auth(self):
        # Empty text and image -> 400
        self.assertEqual((await self.client.post("/api/feedback", json={"category": "other", "text": "  "})).status, 400)
        # Invalid category -> 400
        self.assertEqual((await self.client.post("/api/feedback", json={"category": "nope", "text": "hi"})).status, 400)
        # Text > 2000 -> 400
        self.assertEqual((await self.client.post("/api/feedback", json={"category": "ui_bug", "text": "x" * 2001})).status, 400)

        # Valid text + image (JPEG with EXIF)
        img_url = _image_data_url("JPEG", size=(640, 480))
        res = await self.client.post(
            "/api/feedback",
            json={
                "category": "bad_art",
                "text": "<b>颜色有点偏</b>",
                "imageDataUrl": img_url,
                "page": "/play",
                "jobId": "job-123",
                "title": "测试画作",
            },
            headers={"User-Agent": "TestBrowser/1.0"},
        )
        self.assertEqual(res.status, 201)
        body = await res.json()
        self.assertTrue(body["ok"])
        self.assertTrue(body["id"].startswith("fb-"))
        self.assertIn("savedAt", body)

        # Image saved on disk as EXIF-stripped JPEG
        saved_img_path = self.feedback_images / f"{body['id']}.jpg"
        self.assertTrue(saved_img_path.is_file())
        with Image.open(saved_img_path) as im:
            self.assertEqual(im.format, "JPEG")
            self.assertEqual(dict(im.getexif()), {})

        # External IP blocked without admin key
        with patch.dict(os.environ, {"COLOR_ADMIN_KEY": "adm-xyz"}):
            self.assertEqual(
                (await self.client.get("/api/feedback", headers={"CF-Connecting-IP": "203.0.113.20"})).status,
                403,
            )
            self.assertEqual(
                (await self.client.get(f"/api/feedback/{body['id']}/image.jpg", headers={"CF-Connecting-IP": "203.0.113.20"})).status,
                403,
            )
            # Admin key allowed
            ok_list = await self.client.get(
                "/api/feedback",
                headers={"CF-Connecting-IP": "203.0.113.20", "X-Admin-Key": "adm-xyz"},
            )
            self.assertEqual(ok_list.status, 200)
            items = (await ok_list.json())["items"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["id"], body["id"])
            self.assertEqual(items[0]["category"], "bad_art")
            self.assertTrue(items[0]["hasImage"])
            self.assertEqual(items[0]["uaSummary"], "TestBrowser/1.0")

            ok_img = await self.client.get(
                f"/api/feedback/{body['id']}/image.jpg",
                headers={"CF-Connecting-IP": "203.0.113.20", "X-Admin-Key": "adm-xyz"},
            )
            self.assertEqual(ok_img.status, 200)
            self.assertEqual(ok_img.content_type, "image/jpeg")

        # Loopback HTML view escapes untrusted HTML tags (requires direct loopback Host)
        local_hdr = {"Host": "127.0.0.1:17637"}
        html_resp = await self.client.get("/api/feedback?format=html", headers=local_hdr)
        self.assertEqual(html_resp.status, 200)
        self.assertEqual(html_resp.content_type, "text/html")
        html_text = await html_resp.text()
        self.assertIn("&lt;b&gt;颜色有点偏&lt;/b&gt;", html_text)
        self.assertNotIn("<b>颜色有点偏</b>", html_text)
        self.assertIn(f"/api/feedback/{body['id']}/image.jpg", html_text)

        # Path traversal blocked
        self.assertEqual((await self.client.get("/api/feedback/..%2Fsecret/image.jpg", headers=local_hdr)).status, 404)

        # Legacy message/workTitle alias compatibility
        alias_resp = await self.client.post(
            "/api/feedback",
            json={"category": "wait_issue", "message": "排队有点久", "workTitle": "旧版字段测试"},
        )
        self.assertEqual(alias_resp.status, 201)
        items_after = (await (await self.client.get("/api/feedback", headers=local_hdr)).json())["items"]
        self.assertEqual(items_after[0]["text"], "排队有点久")
        self.assertEqual(items_after[0]["title"], "旧版字段测试")

    async def test_feedback_rate_limit(self):
        self.store.feedback_limiter._hits.clear()
        for idx in range(community.FEEDBACK_IP_PER_MIN):
            r = await self.client.post("/api/feedback", json={"category": "other", "text": f"msg {idx}"})
            self.assertEqual(r.status, 201)
        over = await self.client.post("/api/feedback", json={"category": "other", "text": "too fast"})
        self.assertEqual(over.status, 429)

    async def test_shared_anonymous_author_and_validation(self):
        # Explicit anonymous=true overrides provided author
        r1 = await self.client.post(
            "/api/shared",
            json={"title": "匿名画作", "author": "真实名字", "anonymous": True, "level": _sample_level()},
        )
        self.assertEqual(r1.status, 201)
        self.assertEqual((await r1.json())["author"], community.ANONYMOUS_AUTHOR)

        # Empty author defaults to anonymous label
        r2 = await self.client.post(
            "/api/shared",
            json={"title": "无名画作", "author": "   ", "level": _sample_level()},
        )
        self.assertEqual(r2.status, 201)
        self.assertEqual((await r2.json())["author"], community.ANONYMOUS_AUTHOR)

        # Invalid anonymous type -> 400
        r3 = await self.client.post(
            "/api/shared",
            json={"title": "bad", "anonymous": "yes", "level": _sample_level()},
        )
        self.assertEqual(r3.status, 400)

    async def test_likes_voter_hash_hot_sort_and_rate_limit(self):
        # Create 3 artworks: a (oldest), b (middle), c (newest)
        ids = []
        for idx in range(3):
            r = await self.client.post(
                "/api/shared",
                json={"title": f"w{idx}", "author": "画师", "level": _sample_level()},
            )
            self.assertEqual(r.status, 201)
            ids.append((await r.json())["id"])
        id_a, id_b, id_c = ids

        # Missing artwork -> 404
        self.assertEqual((await self.client.post("/api/shared/sh-missing000/like")).status, 404)

        # Issue two distinct server-signed HttpOnly voter cookies (simulating two browsers on same Wi-Fi)
        self.client.session.cookie_jar.clear()
        c1 = community._sign_voter_id(self.store.voter_secret, "voter_cookie_alpha01")
        c2 = community._sign_voter_id(self.store.voter_secret, "voter_cookie_beta002")
        v1 = {community.VOTER_COOKIE_NAME: c1}
        v2 = {community.VOTER_COOKIE_NAME: c2}
        like_a1 = await (await self.client.post(f"/api/shared/{id_a}/like", cookies=v1)).json()
        self.assertEqual(like_a1, {"liked": True, "likesCount": 1})
        like_a2 = await (await self.client.post(f"/api/shared/{id_a}/like", cookies=v2)).json()
        self.assertEqual(like_a2, {"liked": True, "likesCount": 2})
        like_b1 = await (await self.client.post(f"/api/shared/{id_b}/like", cookies=v1)).json()
        self.assertEqual(like_b1, {"liked": True, "likesCount": 1})

        # Ensure voter_hash is hashed sha256 (no plaintext IP or cookie stored in shared_likes)
        with closing(sqlite3.connect(self.community_db)) as db:
            rows = db.execute("SELECT voter_hash FROM shared_likes").fetchall()
        self.assertEqual(len(rows), 3)
        for (vh,) in rows:
            self.assertEqual(len(vh), 64)
            self.assertNotIn("127.0.0.1", vh)
            self.assertNotIn("voter_cookie_", vh)

        # Latest sort: c, b, a
        self.client.session.cookie_jar.clear()
        latest_items = (await (await self.client.get("/api/shared", cookies=v1)).json())["items"]
        self.assertEqual([it["id"] for it in latest_items], [id_c, id_b, id_a])
        by_id_v1 = {it["id"]: it for it in latest_items}
        self.assertTrue(by_id_v1[id_a]["likedByMe"])
        self.assertTrue(by_id_v1[id_b]["likedByMe"])
        self.assertFalse(by_id_v1[id_c]["likedByMe"])

        # Voter 2 only liked a
        self.client.session.cookie_jar.clear()
        v2_items = (await (await self.client.get("/api/shared", cookies=v2)).json())["items"]
        by_id_v2 = {it["id"]: it for it in v2_items}
        self.assertTrue(by_id_v2[id_a]["likedByMe"])
        self.assertFalse(by_id_v2[id_b]["likedByMe"])

        # Hot sort: a (2 likes), b (1 like), c (0 likes)
        self.client.session.cookie_jar.clear()
        hot_items = (await (await self.client.get("/api/shared?sort=hot", cookies=v1)).json())["items"]
        self.assertEqual([it["id"] for it in hot_items], [id_a, id_b, id_c])
        self.assertEqual(hot_items[0]["likesCount"], 2)

        # Toggle unlike on a for v1
        self.client.session.cookie_jar.clear()
        unlike_a1 = await (await self.client.post(f"/api/shared/{id_a}/like", cookies=v1)).json()
        self.assertEqual(unlike_a1, {"liked": False, "likesCount": 1})

        # Add a comment to b so tie-breaker (1 like, 1 comment vs 1 like, 0 comments) puts b before a
        cm = await self.client.post(
            f"/api/shared/{id_b}/comments",
            json={"author": "粉丝", "text": "配色真好看"},
        )
        self.assertEqual(cm.status, 201)
        hot_tie = (await (await self.client.get("/api/shared?sort=hot")).json())["items"]
        self.assertEqual([it["id"] for it in hot_tie], [id_b, id_a, id_c])
        self.assertEqual(hot_tie[0]["commentsCount"], 1)

        # Rate limit on likes
        self.store.like_limiter._hits.clear()
        self.client.session.cookie_jar.clear()
        for _ in range(community.LIKE_IP_PER_MIN):
            ok = await self.client.post(f"/api/shared/{id_c}/like", cookies=v1)
            self.assertEqual(ok.status, 200)
        over = await self.client.post(f"/api/shared/{id_c}/like", cookies=v1)
        self.assertEqual(over.status, 429)

    async def test_comments_xss_validation_rate_limit_admin_delete_and_cascade(self):
        r = await self.client.post(
            "/api/shared",
            json={"title": "评论测试", "author": "作者", "level": _sample_level()},
        )
        self.assertEqual(r.status, 201)
        sid = (await r.json())["id"]

        # Missing artwork -> 404
        self.assertEqual((await self.client.get("/api/shared/sh-missing000/comments")).status, 404)
        self.assertEqual(
            (await self.client.post("/api/shared/sh-missing000/comments", json={"text": "hi"})).status,
            404,
        )
        self.assertEqual(self.review.await_count, 1)  # Existing share only.

        # Validation: empty text, >120 chars, author >16 chars
        self.assertEqual(
            (await self.client.post(f"/api/shared/{sid}/comments", json={"text": "   "})).status,
            400,
        )
        self.assertEqual(
            (await self.client.post(f"/api/shared/{sid}/comments", json={"text": "a" * 121})).status,
            400,
        )
        self.assertEqual(
            (await self.client.post(f"/api/shared/{sid}/comments", json={"author": "名" * 17, "text": "ok"})).status,
            400,
        )

        # Reset limiter after validation calls
        self.store.comment_limiter._hits.clear()

        # XSS payload stored as plain text; control chars stripped from author
        xss_text = '<script>alert("xss")</script>'
        c1_resp = await self.client.post(
            f"/api/shared/{sid}/comments",
            json={"author": "小\x00明\n", "anonymous": False, "text": xss_text},
        )
        self.assertEqual(c1_resp.status, 201)
        c1 = await c1_resp.json()
        self.assertEqual(set(c1.keys()), {"id", "author", "isAnonymous", "text", "createdAt"})
        self.assertTrue(c1["id"].startswith("cm-"))
        self.assertEqual(c1["author"], "小明")
        self.assertFalse(c1["isAnonymous"])
        self.assertEqual(c1["text"], xss_text)

        # Anonymous comment
        c2_resp = await self.client.post(
            f"/api/shared/{sid}/comments",
            json={"author": "秘密", "anonymous": True, "text": "很好看"},
        )
        self.assertEqual(c2_resp.status, 201)
        c2 = await c2_resp.json()
        self.assertEqual(c2["author"], community.ANONYMOUS_AUTHOR)
        self.assertTrue(c2["isAnonymous"])

        # Add 3 more -> hits 5/min limit; 6th -> 429
        for idx in range(3):
            ok = await self.client.post(f"/api/shared/{sid}/comments", json={"text": f"留言{idx}"})
            self.assertEqual(ok.status, 201)
        blocked = await self.client.post(f"/api/shared/{sid}/comments", json={"text": "第6条"})
        self.assertEqual(blocked.status, 429)

        # List returns latest 50 ordered newest-first
        listed = (await (await self.client.get(f"/api/shared/{sid}/comments")).json())["items"]
        self.assertEqual(len(listed), 5)
        self.assertEqual(listed[0]["text"], "留言2")

        # Admin-only comment delete
        with patch.dict(os.environ, {"COLOR_ADMIN_KEY": "adm-key"}):
            deny = await self.client.delete(
                f"/api/shared/{sid}/comments/{c1['id']}",
                headers={"CF-Connecting-IP": "203.0.113.5"},
            )
            self.assertEqual(deny.status, 403)
            allow = await self.client.delete(
                f"/api/shared/{sid}/comments/{c1['id']}",
                headers={"CF-Connecting-IP": "203.0.113.5", "X-Admin-Key": "adm-key"},
            )
            self.assertEqual(allow.status, 200)
            self.assertEqual(await allow.json(), {"deleted": True})
        self.assertEqual(len((await (await self.client.get(f"/api/shared/{sid}/comments")).json())["items"]), 4)

        # Like the artwork, then delete the artwork -> verify cascade delete cleans likes & comments
        await self.client.post(f"/api/shared/{sid}/like")
        del_art = await self.client.delete(f"/api/shared/{sid}", headers={"Host": "127.0.0.1:17637"})
        self.assertEqual(del_art.status, 200)
        with closing(sqlite3.connect(self.community_db)) as db:
            like_cnt = db.execute("SELECT COUNT(*) FROM shared_likes WHERE shared_id=?", (sid,)).fetchone()[0]
            cm_cnt = db.execute("SELECT COUNT(*) FROM shared_comments WHERE shared_id=?", (sid,)).fetchone()[0]
        self.assertEqual(like_cnt, 0)
        self.assertEqual(cm_cnt, 0)

    def test_legacy_db_auto_migration(self):
        legacy_dir = Path(self.tmp.name) / "legacy"
        legacy_dir.mkdir()
        legacy_db = legacy_dir / "community.sqlite3"
        with closing(sqlite3.connect(legacy_db)) as db:
            db.execute(
                """
                CREATE TABLE shared_levels (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    author TEXT NOT NULL,
                    thumb_data_url TEXT NOT NULL,
                    region_count INTEGER NOT NULL,
                    color_count INTEGER NOT NULL,
                    level_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_ts REAL NOT NULL
                )
                """
            )
            db.execute(
                "INSERT INTO shared_levels VALUES ('sh-legacy01', '旧作品', '老朋友', '', 2, 2, '{}', '2026-01-01T00:00:00Z', 1.0)"
            )
            db.commit()

        migrated = community.CommunityStore(
            legacy_db,
            legacy_dir / "feedback.sqlite3",
            legacy_dir / "fb_imgs",
        )
        items = migrated.list_shared()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["id"], "sh-legacy01")
        self.assertEqual(items[0]["likesCount"], 0)
        self.assertEqual(items[0]["commentsCount"], 0)
        self.assertFalse(items[0]["likedByMe"])
        # New columns added via ALTER TABLE migration with '' defaults
        detail_pub = migrated.get_shared("sh-legacy01", include_original=False)
        self.assertEqual(detail_pub["redrawDataUrl"], "")
        self.assertNotIn("originalDataUrl", detail_pub)
        detail_ts = migrated.get_shared("sh-legacy01", include_original=True)
        self.assertEqual(detail_ts["redrawDataUrl"], "")
        self.assertEqual(detail_ts["originalDataUrl"], "")

    async def test_public_mode_saves_redraw_and_strictly_blocks_original(self):
        # Default client has COLOR_TEST_SHOW_ORIGINAL unset (0 / public mode)
        cfg = await (await self.client.get("/api/config")).json()
        self.assertIs(cfg["allowOriginalPreview"], False)

        redraw = _image_data_url("PNG", size=(1600, 1000))
        original = _image_data_url("JPEG", size=(1400, 900))
        payload = {
            "title": "公网重绘测试",
            "author": "访客",
            "redrawDataUrl": redraw,
            "originalDataUrl": original,
            "photoDataUrl": original,
            "level": _sample_level(
                extra_top={"originalDataUrl": "secret-orig-top", "photoDataUrl": "secret-photo-top"},
                extra_meta={"originalDataUrl": "secret-orig-meta", "photoDataUrl": "secret-photo-meta"},
            ),
        }
        res = await self.client.post("/api/shared", json=payload)
        self.assertEqual(res.status, 201)
        sid = (await res.json())["id"]

        # GET /api/shared list must never expose originalDataUrl
        list_body = await (await self.client.get("/api/shared")).json()
        self.assertEqual(len(list_body["items"]), 1)
        self.assertNotIn("originalDataUrl", list_body["items"][0])

        # GET /api/shared/{id} returns sanitized redrawDataUrl and NEVER has originalDataUrl key
        detail = await (await self.client.get(f"/api/shared/{sid}")).json()
        self.assertIn("redrawDataUrl", detail)
        self.assertNotIn("originalDataUrl", detail)
        self.assertTrue(detail["redrawDataUrl"].startswith("data:image/jpeg;base64,"))
        raw_redraw = base64.b64decode(detail["redrawDataUrl"].split(",", 1)[1])
        with Image.open(io.BytesIO(raw_redraw)) as im:
            self.assertEqual(im.format, "JPEG")
            self.assertLessEqual(max(im.size), 1280)
            self.assertEqual(dict(im.getexif()), {})

        # The legacy column stays empty even for old clients that send a photo.
        with closing(sqlite3.connect(self.community_db)) as db:
            row = db.execute(
                "SELECT redraw_data_url, original_data_url, level_json FROM shared_levels WHERE id=?",
                (sid,),
            ).fetchone()
        self.assertTrue(row[0].startswith("data:image/jpeg;base64,"))
        self.assertEqual(row[1], "")
        self.assertNotIn(original, str(self.review.await_args))
        self.assertNotIn(original, row[2])
        self.assertNotIn("originalDataUrl", row[2])
        self.assertNotIn("photoDataUrl", row[2])
        self.assertNotIn("secret-orig-top", row[2])
        self.assertNotIn("secret-orig-meta", row[2])

        # Simulate a legacy row; startup must neither erase it nor make it public.
        with closing(sqlite3.connect(self.community_db)) as db, db:
            db.execute("UPDATE shared_levels SET original_data_url=? WHERE id=?", (original, sid))
        ts_root = Path(self.tmp.name) / "shared_ts_static"
        ts_root.mkdir()
        (ts_root / "index.html").write_text("<main>ts</main>")
        with patch.dict(os.environ, {"COLOR_TEST_SHOW_ORIGINAL": "1"}, clear=False):
            ts_shared_app = isolated_app(
                redraw=lambda s, d: None,
                vectorize=lambda p: _sample_level(),
                static=ts_root,
                samples=ts_root,
                public_url="https://ts-shared.test/",
                community_db=self.community_db,
                feedback_db=self.feedback_db,
                feedback_images=self.feedback_images,
            )
        ts_shared_client = TestClient(TestServer(ts_shared_app), headers={"Host": "ts-shared.test"})
        await ts_shared_client.start_server()
        self.addAsyncCleanup(ts_shared_client.close)
        ts_detail = await (await ts_shared_client.get(f"/api/shared/{sid}")).json()
        self.assertIn("originalDataUrl", ts_detail)
        self.assertIn("redrawDataUrl", ts_detail)
        self.assertEqual(ts_detail["originalDataUrl"], original)
        self.assertEqual(ts_detail["redrawDataUrl"], row[0])

        public_detail = await (await self.client.get(f"/api/shared/{sid}")).json()
        self.assertEqual(public_detail, detail)
        self.assertEqual(await (await self.client.get("/api/shared")).json(), list_body)

        # Validation on redrawDataUrl (bad format -> 400, >4MB -> 413)
        bad_redraw = await self.client.post(
            "/api/shared",
            json={"title": "bad", "redrawDataUrl": "data:image/svg+xml;base64,PHN2Zy8+", "level": _sample_level()},
        )
        self.assertEqual(bad_redraw.status, 400)
        huge_b64 = base64.b64encode(b"x" * (community.SHARED_REDRAW_MAX_BYTES + 16)).decode("ascii")
        huge_redraw = await self.client.post(
            "/api/shared",
            json={"title": "huge", "redrawDataUrl": f"data:image/jpeg;base64,{huge_b64}", "level": _sample_level()},
        )
        self.assertEqual(huge_redraw.status, 413)

    async def test_preview_mode_does_not_store_new_photos(self):
        root = Path(self.tmp.name) / "ts_test"
        root.mkdir()
        (root / "index.html").write_text("<main>ts</main>")
        with patch.dict(os.environ, {"COLOR_TEST_SHOW_ORIGINAL": "1"}, clear=False):
            ts_app = isolated_app(
                redraw=lambda s, d: None,
                vectorize=lambda p: _sample_level(),
                static=root,
                samples=root,
                public_url="https://ts.test/",
                community_db=root / "community.sqlite3",
                feedback_db=root / "feedback.sqlite3",
                feedback_images=root / "fb_imgs",
                moderator=self.moderator,
            )
        ts_client = TestClient(TestServer(ts_app), headers={"Host": "ts.test"})
        await ts_client.start_server()
        self.addAsyncCleanup(ts_client.close)

        cfg = await (await ts_client.get("/api/config")).json()
        self.assertIs(cfg["allowOriginalPreview"], True)

        redraw = _image_data_url("PNG", size=(1500, 900))
        original = _image_data_url("JPEG", size=(1600, 1200))
        res = await ts_client.post(
            "/api/shared",
            json={
                "title": "内网对比测试",
                "author": "测试员",
                "redrawDataUrl": redraw,
                "originalDataUrl": original,
                "level": _sample_level(extra_meta={"photoDataUrl": "never-in-meta"}),
            },
        )
        self.assertEqual(res.status, 201)
        sid = (await res.json())["id"]

        detail = await (await ts_client.get(f"/api/shared/{sid}")).json()
        self.assertEqual(
            set(detail.keys()),
            {"id", "title", "author", "thumbDataUrl", "redrawDataUrl", "originalDataUrl", "level"},
        )
        self.assertEqual(detail["originalDataUrl"], "")
        self.assertTrue(detail["redrawDataUrl"].startswith("data:image/jpeg;base64,"))
        self.assertNotIn("photoDataUrl", detail["level"]["meta"])
        self.review.assert_awaited_once_with(
            kind="share", texts=["内网对比测试", "测试员"],
            images=[detail["redrawDataUrl"]], level=_sample_level(),
        )
        with closing(sqlite3.connect(root / "community.sqlite3")) as db:
            row = db.execute("SELECT original_data_url, level_json FROM shared_levels WHERE id=?", (sid,)).fetchone()
        self.assertEqual(row[0], "")
        self.assertNotIn(original, row[1])

    async def test_redteam_spoofed_client_token_and_ip_cap_prevent_like_spam(self):
        r = await self.client.post(
            "/api/shared",
            json={"title": "防刷测试", "author": "作者", "level": _sample_level()},
        )
        self.assertEqual(r.status, 201)
        sid = (await r.json())["id"]

        # 1) Rotating arbitrary X-Client-Token headers without a server-signed cookie
        #    cannot inflate likes past 1 (only toggles the single IP voter).
        self.client.session.cookie_jar.clear()
        for idx in range(6):
            resp = await self.client.post(
                f"/api/shared/{sid}/like",
                headers={"X-Client-Token": f"spoofed-{idx}"},
            )
            self.assertEqual(resp.status, 200)
            body = await resp.json()
            self.assertLessEqual(body["likesCount"], 1)

        # 6 toggles (odd=1, even=0) leaves likesCount == 0 cleanly.
        # 2) Even with distinct valid server-signed cookies from the same IP,
        #    MAX_LIKES_PER_IP_PER_WORK caps likes on one work.
        for idx in range(community.MAX_LIKES_PER_IP_PER_WORK):
            self.client.session.cookie_jar.clear()
            signed = community._sign_voter_id(self.store.voter_secret, f"real_browser_id_{idx:02d}")
            ok = await self.client.post(
                f"/api/shared/{sid}/like",
                cookies={community.VOTER_COOKIE_NAME: signed},
            )
            self.assertEqual(ok.status, 200)
            self.assertEqual((await ok.json())["likesCount"], idx + 1)

        self.client.session.cookie_jar.clear()
        extra_signed = community._sign_voter_id(self.store.voter_secret, "real_browser_id_99")
        blocked = await self.client.post(
            f"/api/shared/{sid}/like",
            cookies={community.VOTER_COOKIE_NAME: extra_signed},
        )
        self.assertEqual(blocked.status, 429)

    async def test_redteam_admin_rejects_public_host_loopback_without_cf_header(self):
        r = await self.client.post(
            "/api/shared",
            json={"title": "越权测试", "author": "作者", "level": _sample_level()},
        )
        self.assertEqual(r.status, 201)
        sid = (await r.json())["id"]

        with patch.dict(os.environ, {"COLOR_ADMIN_KEY": "real-secret"}):
            # Proxied request with public Host (booth.test) and empty/missing CF-Connecting-IP must NOT get loopback admin
            resp1 = await self.client.delete(
                f"/api/shared/{sid}",
                headers={"Host": "booth.test"},
            )
            self.assertEqual(resp1.status, 403)
            resp2 = await self.client.get(
                "/api/feedback",
                headers={"Host": "booth.test", "X-Forwarded-For": "127.0.0.1"},
            )
            self.assertEqual(resp2.status, 403)
            # With valid X-Admin-Key, admin access succeeds
            resp3 = await self.client.delete(
                f"/api/shared/{sid}",
                headers={"Host": "booth.test", "X-Admin-Key": "real-secret"},
            )
            self.assertEqual(resp3.status, 200)


if __name__ == "__main__":
    unittest.main()
