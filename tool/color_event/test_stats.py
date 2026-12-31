"""Unit tests for public studio stats, gameplay event tracking, and 4xx scan guard."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from aiohttp.test_utils import AioHTTPTestCase

from tool.color_event.test_support import isolated_app


class StatsAndSecurityTests(AioHTTPTestCase):
    async def get_application(self):
        return isolated_app(public_url="https://shudou-test.example")

    async def test_visit_play_events_and_public_stats(self):
        hdr = {"Host": "localhost:17637"}
        r = await self.client.get("/", headers=hdr)
        self.assertEqual(r.status, 200)
        html = await r.text()
        self.assertIn('id="studioStats"', html)

        ev1 = await self.client.post(
            "/api/event",
            json={"event": "play_start", "kind": "sample", "levelId": "p04"},
            headers=hdr,
        )
        self.assertEqual(ev1.status, 200)

        ev2 = await self.client.post(
            "/api/event",
            json={"event": "play_finish", "kind": "sample", "levelId": "p04"},
            headers=hdr,
        )
        self.assertEqual(ev2.status, 200)

        bad = await self.client.post(
            "/api/event",
            json={"event": "hack", "kind": "sample", "levelId": "p04"},
            headers=hdr,
        )
        self.assertEqual(bad.status, 400)

        st = await self.client.get("/api/stats", headers=hdr)
        self.assertEqual(st.status, 200)
        data = await st.json()
        self.assertTrue(data["ok"])
        self.assertGreaterEqual(data["totalVisits"], 1)
        self.assertGreaterEqual(data["uniqueVisitors"], 1)
        self.assertEqual(data["totalPlays"], 1)
        self.assertEqual(data["totalFinishes"], 1)

    async def test_admin_stats_auth_and_scan_404_guard(self):
        pub_hdr = {"Host": "shudou-test.example", "CF-Connecting-IP": "203.0.113.9"}
        denied = await self.client.get("/api/admin/stats", headers=pub_hdr)
        self.assertEqual(denied.status, 403)

        # Simulate directory scan from a remote IP
        for i in range(41):
            resp = await self.client.get(f"/wp-login-{i}.php", headers=pub_hdr)
            if i < 40:
                self.assertEqual(resp.status, 404)
            else:
                self.assertEqual(resp.status, 429)

        with patch.dict(os.environ, {"COLOR_ADMIN_KEY": "adm-test-secret"}):
            ok = await self.client.get(
                "/api/admin/stats",
                headers={**pub_hdr, "X-Admin-Key": "adm-test-secret"},
            )
            self.assertEqual(ok.status, 200)
            body = await ok.json()
            self.assertTrue(body["ok"])
            self.assertIn("404", body["security24h"]["byStatus"])
            self.assertIn("429", body["security24h"]["byStatus"])
            self.assertTrue(body["security24h"]["top404Paths"])


if __name__ == "__main__":
    unittest.main()
