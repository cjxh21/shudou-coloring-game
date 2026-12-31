"""Offline tests for the optional VibeToken image client. No billable calls."""
import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from tool.color_event import vibetoken_image as v


MODEL = "bytedance/seedream-5.0-flash"
API = "https://vibetoken.cn/v1"
JOBS = API + "/images/generations"
CDN = "https://media.vibetoken.cn/media/art.png"
REQUEST_ID = "6f15753f-e022-46b7-94cc-46f99567cd94"
KEY = "fake-key-for-unit-tests"


def encoded(**fields):
    return json.dumps(fields).encode()


def catalog(price="0.1200", unit="generation", model=MODEL):
    return encoded(data=[{"id": model, "pricing": {"unit": unit, "per_generation": price}}])


def completed(url=CDN):
    return encoded(id="job-123", status="success", usage={"cost": 0.084}, data=[{"url": url}])


PENDING = encoded(id="job-123", status="pending", usage={"cost": None})


class VibeTokenImageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.root / "output.png"
        self.enterContext(patch.object(os, "environ", {"VIBETOKEN_API_KEY": KEY}))
        self.enterContext(patch.object(v.time, "sleep"))
        self.request = self.enterContext(patch.object(v, "_request", side_effect=[]))
        buf = io.BytesIO()
        Image.new("RGB", (512, 512), "#476712").save(buf, format="PNG")
        self.png = buf.getvalue()

    def test_text_generation_polls_once_per_status_and_downloads_without_credentials(self):
        self.request.side_effect = [catalog(), PENDING, PENDING, completed(), self.png]
        result = v.generate("画一只猫", self.dest, request_id=REQUEST_ID)
        self.assertEqual(result.request_id, REQUEST_ID)
        self.assertEqual(result.cost, Decimal("0.084"))
        with Image.open(self.dest) as image:
            self.assertEqual(image.format, "PNG")
            self.assertEqual(image.getpixel((12, 12))[:3], (71, 103, 18))
        calls = self.request.call_args_list
        self.assertEqual([call.args[0] for call in calls],
                         [API + "/models", JOBS, JOBS + "/job-123", JOBS + "/job-123", CDN])
        for idx, call in enumerate(calls):
            self.assertGreater(call.kwargs["timeout"], 0)
            self.assertGreater(call.kwargs["limit"], 0)
            if idx != 1:
                self.assertIsNone(call.kwargs.get("body"))
        post = calls[1].kwargs
        headers = {key.lower(): value for key, value in post["headers"].items()}
        self.assertEqual(headers["authorization"], "Bearer " + KEY)
        self.assertEqual(headers["idempotency-key"], REQUEST_ID)
        self.assertEqual(json.loads(post["body"]), {
            "model": MODEL, "prompt": "画一只猫", "size": "2K",
            "aspect_ratio": "auto", "output_format": "png",
        })
        self.assertNotIn("authorization", [h.lower() for h in calls[-1].kwargs["headers"]])
        self.assertNotIn(KEY, repr(calls[-1]))

    def test_reference_is_one_inline_image_and_never_a_filename(self):
        source = self.root / "private-name.jpg"
        picture = Image.new("RGB", (640, 480))
        exif = picture.getexif()
        exif[270] = "private-caption"
        exif[274] = 6
        picture.save(source, exif=exif)
        self.request.side_effect = [catalog(), PENDING, completed(), self.png]
        result = v.generate("redraw", self.dest, reference=source, aspect_ratio="4:3")
        post = self.request.call_args_list[1].kwargs
        payload = json.loads(post["body"])
        self.assertEqual(payload["model"], MODEL)
        self.assertEqual(payload["aspect_ratio"], "4:3")
        self.assertNotIn("n", payload)
        self.assertNotIn(source.name, str(payload))
        self.assertTrue(result.request_id)
        self.assertIn(result.request_id, post["headers"].values())
        uri, = payload["image_urls"]
        mime, data = uri.split(",", 1)
        self.assertIn(mime, ("data:image/jpeg;base64", "data:image/png;base64"))
        with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as image:
            self.assertEqual(image.size, (480, 640))
            self.assertFalse(image.getexif())
            self.assertNotIn(b"private-caption", base64.b64decode(data))

    def test_recover_original_request_with_production_oss_and_no_new_post(self):
        oss = "https://vibetoken-media.oss-cn-beijing.aliyuncs.com/files/1.png?signature=private"
        self.request.side_effect = [completed(oss), self.png]
        result = v.generate("", self.dest, resume=True, request_id=REQUEST_ID)
        self.assertTrue(self.dest.is_file())
        self.assertEqual(result.dimensions, (512, 512))
        lookup, download = self.request.call_args_list
        self.assertEqual(lookup.args[0], JOBS + "?client_request_id=" + REQUEST_ID)
        self.assertIsNone(lookup.kwargs.get("body"))
        self.assertIsNone(download.kwargs.get("body"))
        self.assertEqual(download.kwargs["headers"], {})
        self.assertNotIn("private", repr(result))

    def test_gallery_and_cloud_upload_share_seedream_profile(self):
        src = self.root / "photo.jpg"
        Image.new("RGB", (800, 1200)).save(src)
        options = v.redraw_options(src)
        self.assertEqual(options["size"], "1K")
        self.assertEqual(options["aspect_ratio"], "2:3")
        self.assertIn("闭合", options["prompt"])
        self.assertNotIn("<Picture 1>", options["prompt"])
        with patch.dict(os.environ, COLOR_ALLOW_CLOUD="1"), patch.object(v, "generate") as generate:
            v.redraw(src, self.dest)
            generate.assert_called_once_with(dest=self.dest, **options)

    def test_cloud_adapter_is_off_by_default_and_never_overwrites_output(self):
        with self.assertRaises(v.VibeError):
            v.redraw(self.root / "photo.jpg", self.dest)
        self.dest.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            v.generate("test", self.dest)
        self.assertEqual(self.dest.read_bytes(), b"keep")
        self.request.assert_not_called()

    def test_pending_job_times_out_without_resubmitting(self):
        self.request.side_effect = [catalog(), PENDING]
        with patch.object(v.time, "monotonic", side_effect=[0, 0, 0, 1.1]):
            with self.assertRaises(v.VibeError):
                v.generate("test", self.dest, timeout=1)
        self.assertEqual(self.request.call_count, 2)

    def test_missing_key_or_blank_prompt_stops_before_any_request(self):
        with self.assertRaises((v.VibeError, ValueError)):
            v.generate("  ", self.dest)
        with patch.object(os, "environ", {}):
            with self.assertRaises((v.VibeError, ValueError)):
                v.generate("draw", self.dest)
        self.request.assert_not_called()
        self.assertFalse(self.dest.exists())

    def test_unverified_or_over_budget_price_blocks_post(self):
        for models in (catalog("0.1201"), catalog("NaN"), catalog(unit="token"),
                       catalog(model="unrelated"), encoded(data=[{"id": MODEL}])):
            with self.subTest(models=models):
                self.request.reset_mock()
                self.request.side_effect = [models]
                with self.assertRaises((v.VibeError, ValueError)):
                    v.generate("draw", self.dest)
                self.request.assert_called_once()
                self.assertIsNone(self.request.call_args.kwargs.get("body"))
                self.assertFalse(self.dest.exists())

    def test_failures_do_not_disclose_content_or_write_output(self):
        private = "PRIVATE-RESPONSE"
        failed = encoded(id="job-123", status="failed", error={"message": private + KEY})
        for replies in ([failed], [completed("https://media.vibetoken.cn.example/" + private)],
                        [completed("http://media.vibetoken.cn/" + private)],
                        [completed(), private.encode()]):
            with self.subTest(response=replies[0]):
                self.request.reset_mock()
                self.request.side_effect = [catalog(), PENDING, *replies]
                with self.assertRaises((v.VibeError, ValueError)) as error:
                    v.generate("draw", self.dest)
                self.assertEqual(self.request.call_count, 2 + len(replies))
                self.assertNotIn(private, str(error.exception))
                self.assertNotIn(KEY, str(error.exception))
                self.assertEqual(list(self.root.iterdir()), [])

    def test_generation_failure_only_reports_known_status_and_reason(self):
        cases = [
            ({"status": "failed", "error": {"code": "SafetyViolation", "message": KEY}},
             "status=failed, reason=content_policy"),
            ({"status": "rejected", "fail_reason": "未通过审核 " + KEY},
             "status=rejected, reason=content_policy"),
            ({"status": "failed", "message": "rate limit " + KEY},
             "status=failed, reason=rate_limit"),
            ({"status": KEY, "extra": {"prompt": KEY}}, "status=unknown"),
            ({"status": "failed", "reason": KEY}, "status=failed"),
        ]
        for fields, expected in cases:
            with self.subTest(expected=expected):
                self.request.side_effect = [catalog(), encoded(id="job-123", **fields)]
                with self.assertRaises(v.VibeError) as error:
                    v.generate("draw", self.dest)
                self.assertEqual(str(error.exception), f"Generation did not succeed ({expected}).")
                self.assertFalse(self.dest.exists())

    def test_price_cache_avoids_redundant_catalog_fetches_when_enabled(self):
        v._clear_caches()
        self.addCleanup(v._clear_caches)
        with patch.dict(os.environ, {"VIBETOKEN_API_KEY": KEY, "COLOR_PRICE_CACHE_TTL": "600"}):
            self.request.side_effect = [
                catalog(), completed(), self.png,
                completed(), self.png,
            ]
            v.generate("first", self.root / "out1.png")
            v.generate("second", self.root / "out2.png")
        urls = [c.args[0] for c in self.request.call_args_list]
        self.assertEqual(urls.count(API + "/models"), 1)


class VibeTokenRetryTests(unittest.TestCase):
    def test_http_429_retries_with_backoff_inside_request(self):
        from urllib.error import HTTPError
        v._clear_caches()
        self.addCleanup(v._clear_caches)
        calls = 0

        class FakeResp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self, _n): return b'{"ok":true}'

        def fake_open(_req, timeout=None):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise HTTPError(JOBS, 429, "Too Many Requests", {"Retry-After": "1"}, None)
            return FakeResp()

        with patch.object(v.time, "sleep"), patch.object(v._OPENER, "open", side_effect=fake_open):
            data = v._request(JOBS, headers={}, timeout=10, limit=1024)
        self.assertEqual(data, b'{"ok":true}')
        self.assertEqual(calls, 2)


@unittest.skipUnless(os.name == "nt" and shutil.which("pwsh"), "PowerShell 7 on Windows")
class WindowsKeyTest(unittest.TestCase):
    def test_read_temporary_powershell_protected_key(self):
        encrypted = subprocess.check_output([
            "pwsh", "-NoProfile", "-NonInteractive", "-Command",
            "ConvertTo-SecureString 'offline-test-key' -AsPlainText -Force | ConvertFrom-SecureString",
        ], timeout=15)
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "sample.dpapi"
            store.write_bytes(encrypted)
            self.assertEqual(v._windows_key(store), "offline-test-key")


if __name__ == "__main__":
    unittest.main()
