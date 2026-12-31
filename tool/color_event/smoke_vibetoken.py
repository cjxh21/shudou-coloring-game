"""Replay one downloaded result through the real coloring UI without a second API charge."""
import argparse
import asyncio
import json
import os
import socket
import tempfile
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import server, smoke, vibetoken_image as vibe
else:
    import server
    import smoke
    import vibetoken_image as vibe

from aiohttp import web


async def run(reference: Path, result: Path, out: Path, driver=None):
    host = "127.0.0.1"
    data = result.read_bytes()
    requests = []

    def replay(url, *, headers, body=None, **kwargs):
        requests.append(url)
        if url == vibe.API + "/models":
            return json.dumps({"data": [{"id": vibe.MODEL, "pricing": {
                "unit": "generation", "per_generation": "0.1200"}}]}).encode()
        if url == vibe.JOBS:
            payload = json.loads(body)
            assert payload["model"] == vibe.MODEL and payload["image_urls"][0].startswith("data:image/")
            assert headers["Idempotency-Key"]
            return b'{"status":"success","id":"sample","data":[{"url":"https://media.vibetoken.cn/result.png"}]}'
        assert url == "https://media.vibetoken.cn/result.png" and not headers
        return data

    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock, patch.object(vibe, "_request", replay), patch.dict(
        os.environ, COLOR_REDRAW_ENABLED="1", COLOR_ALLOW_CLOUD="1", COLOR_CLOUD_LIMIT="1",
        VIBETOKEN_API_KEY="offline"
    ):
        sock.bind((host, 0))
        port = sock.getsockname()[1]
        url = f"http://{host}:{port}"
        app = server.create_app(host=host, port=port, public_url=url, redraw=vibe.redraw,
                                quota_path=Path(tmp) / "offline.sqlite3")
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            await web.SockSite(runner, sock).start()
            await asyncio.to_thread(smoke.run, url, driver=driver, out=out, upload=reference,
                                    allow_cloud=True)
            assert requests == [vibe.API + "/models", vibe.JOBS, "https://media.vibetoken.cn/result.png"]
            print("OK VibeToken adapter replay, no external image calls")
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--driver")
    asyncio.run(run(**vars(parser.parse_args())))
