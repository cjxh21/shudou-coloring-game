"""Two-stage concurrent coloring booth. Only workers ever see the AI backend."""
from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import gzip
import hashlib
import importlib
import io
import ipaddress
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
import re
import secrets
import shutil
import sqlite3
import statistics
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "build"
sys.path.insert(0, str(BUILD / "color_event_deps"))

import qrcode
from aiohttp import web
from PIL import Image, ImageOps

if __package__:
    from . import community, moderation, stats
else:
    import community
    import moderation
    import stats


MAX_UPLOAD = 8 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_SIDE = 12_000
MAX_RECEIVING = 16
MAX_PENDING = 24
MAX_FINISHED = 100
MAX_FINISHED_BYTES = 160 * 1024 * 1024
KEEP_SECONDS = 15 * 60
READ_CHUNK_TIMEOUT = 5.0
READ_TOTAL_TIMEOUT = 20.0
GLOBAL_UPLOADS_PER_MIN = 120
IP_UPLOADS_PER_MIN = 60
IP_BAD_REQUESTS_PER_MIN = 30
FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
STATIC = ("index.html", "style.css", "app.js", "game.js", "ui_kit.js", "photo_editor.js", "onboarding.js", "icon.svg")
TYPES = {"html": "text/html", "css": "text/css", "js": "text/javascript",
         "svg": "image/svg+xml", "jpg": "image/jpeg", "png": "image/png",
         "gif": "image/gif", "webp": "image/webp", "json": "application/json"}
_ASSET_REF_RE = re.compile(
    r'(href|src)="/(style\.css|app\.js|icon\.svg|assets/[a-zA-Z0-9_/-]+\.(?:svg|gif|png|webp|css|json))"'
)
_REDRAW_DONE_RE = re.compile(r"\bREDRAW_DONE\b.*?\b(?:redraw_s|elapsed_s)=([0-9]+(?:\.[0-9]+)?)")
_H3_DONE_RE = re.compile(r"\bH3_REDRAW_DONE\b.*?\bh3_s=([0-9]+(?:\.[0-9]+)?)")
_VEC_DONE_RE = re.compile(r"\bVEC_DONE\b.*?\bvec_s=([0-9]+(?:\.[0-9]+)?)")

DEFAULT_REDRAW_PRIOR = 22.0
DEFAULT_H3_PRIOR = 45.0
DEFAULT_VEC_PRIOR = 12.0

H3_FALLBACK_MAX_PENDING = max(1, int(os.getenv("COLOR_H3_FALLBACK_MAX_PENDING", "4")))
H3_FALLBACK_PER_IP_WINDOW = 300.0
H3_FALLBACK_PER_IP_MAX = max(1, int(os.getenv("COLOR_H3_FALLBACK_PER_IP_MAX", "2")))
H3_FALLBACK_GLOBAL_WINDOW = 180.0
H3_FALLBACK_GLOBAL_MAX = max(1, int(os.getenv("COLOR_H3_FALLBACK_GLOBAL_MAX", "6")))
H3_LOCK_WAIT_TIMEOUT = 180.0

DEFAULT_TITLE_API_URL = "http://127.0.0.1:3425/v1/chat/completions"
DEFAULT_TITLE_MODEL = "group/deepseek-v4.1-flash"
TITLE_PROMPT = "用简洁可爱的中文给这张图起一个画作标题，不要标点引号，不超过10个字，只输出标题。"
TITLE_MAX_LEN = 10
TITLE_WAIT_TIMEOUT = 4.0

MODEL_REGISTRY: dict[str, dict] = {
    "seedream": {
        "label": "Seedream 5.0 Flash（云端）",
        "adapter": "vibetoken_image:redraw",
        "cloud": True,
    },
    "h3": {
        "label": "ComfyUI H3（本机）",
        "adapter": "redraw:redraw",
        "cloud": False,
    },
}


def _has_valid_admin_key(request: web.Request) -> bool:
    admin_key = os.getenv("COLOR_ADMIN_KEY", "")
    provided = request.headers.get("X-Admin-Key", "")
    return bool(admin_key and provided and secrets.compare_digest(provided, admin_key))


def _read_prior_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or value <= 0:
        return default
    return value


class TimingTracker:
    """Thread-safe sliding window tracker for per-stage elapsed time ETA."""

    def __init__(
        self,
        *,
        window: int = 20,
        redraw_prior: float | None = None,
        vec_prior: float | None = None,
        ops_log_path: Path | None = None,
    ):
        self.window = max(1, int(window))
        self.redraw_prior = (
            _read_prior_env("COLOR_ETA_REDRAW_PRIOR", DEFAULT_REDRAW_PRIOR)
            if redraw_prior is None
            else float(redraw_prior)
        )
        self.vec_prior = (
            _read_prior_env("COLOR_ETA_VEC_PRIOR", DEFAULT_VEC_PRIOR)
            if vec_prior is None
            else float(vec_prior)
        )
        self.h3_prior = _read_prior_env("COLOR_ETA_H3_PRIOR", DEFAULT_H3_PRIOR)
        self._lock = threading.Lock()
        self._redraw_samples: deque[float] = deque(maxlen=self.window)
        self._h3_samples: deque[float] = deque(maxlen=self.window)
        self._vec_samples: deque[float] = deque(maxlen=self.window)
        if ops_log_path is not None:
            self.warm_from_log(Path(ops_log_path))

    def _valid(self, elapsed: float) -> float | None:
        try:
            value = float(elapsed)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        return value

    def record_redraw(self, elapsed: float) -> None:
        value = self._valid(elapsed)
        if value is None:
            return
        with self._lock:
            self._redraw_samples.append(value)

    def record_h3(self, elapsed: float) -> None:
        value = self._valid(elapsed)
        if value is None:
            return
        with self._lock:
            self._h3_samples.append(value)

    def record_vectorize(self, elapsed: float) -> None:
        value = self._valid(elapsed)
        if value is None:
            return
        with self._lock:
            self._vec_samples.append(value)

    def warm_from_log(self, log_path: Path) -> None:
        if not log_path.is_file():
            return
        redraw_hits: deque[float] = deque(maxlen=self.window)
        h3_hits: deque[float] = deque(maxlen=self.window)
        vec_hits: deque[float] = deque(maxlen=self.window)
        try:
            with log_path.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    m_h3 = _H3_DONE_RE.search(line)
                    if m_h3:
                        val = self._valid(m_h3.group(1))
                        if val is not None:
                            h3_hits.append(val)
                        continue
                    m_red = _REDRAW_DONE_RE.search(line)
                    if m_red:
                        val = self._valid(m_red.group(1))
                        if val is not None:
                            redraw_hits.append(val)
                        continue
                    m_vec = _VEC_DONE_RE.search(line)
                    if m_vec:
                        val = self._valid(m_vec.group(1))
                        if val is not None:
                            vec_hits.append(val)
        except OSError:
            return
        with self._lock:
            if redraw_hits:
                self._redraw_samples.extend(redraw_hits)
            if h3_hits:
                self._h3_samples.extend(h3_hits)
            if vec_hits:
                self._vec_samples.extend(vec_hits)

    @staticmethod
    def _estimate(samples: deque[float], prior: float) -> float:
        if not samples:
            return round(prior, 1)
        return round(float(statistics.median(samples)), 1)

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "redrawSec": self._estimate(self._redraw_samples, self.redraw_prior),
                "h3Sec": self._estimate(self._h3_samples, self.h3_prior),
                "vectorizeSec": self._estimate(self._vec_samples, self.vec_prior),
                "redrawSamples": len(self._redraw_samples),
                "h3Samples": len(self._h3_samples),
                "vectorizeSamples": len(self._vec_samples),
            }


def compute_build_id(static_dir: Path) -> str:
    """Compute a stable 12-hex content hash across core static assets and static/assets/."""
    digest = hashlib.sha256()
    for name in STATIC:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        target = static_dir / name
        if target.is_file() and not target.is_symlink():
            digest.update(target.read_bytes())
        digest.update(b"\0")
    assets_dir = static_dir / "assets"
    if assets_dir.is_dir() and not assets_dir.is_symlink():
        entries = sorted(
            (p.relative_to(assets_dir).as_posix(), p)
            for p in assets_dir.rglob("*")
            if p.is_file() and not p.is_symlink()
        )
        for rel_name, target in entries:
            digest.update(b"assets/")
            digest.update(rel_name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(target.read_bytes())
            digest.update(b"\0")
    return digest.hexdigest()[:12]


BUILD_ID = compute_build_id(HERE / "static")
CSP = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; font-src 'self'; connect-src 'self' blob:; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")

Image.MAX_IMAGE_PIXELS = MAX_PIXELS

_TRUSTED_PROXY_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale CGNAT (NAS cloudflared tunnel)
)


def _is_trusted_proxy(remote: str | None) -> bool:
    if not remote:
        return False
    try:
        addr = ipaddress.ip_address(remote)
    except ValueError:
        return False
    return any(addr in net for net in _TRUSTED_PROXY_NETS)


def _client_ip(request: web.Request) -> str:
    remote = request.remote or "unknown"
    if (request.host.lower() == request.app[PUBLIC_HOST]
            and _is_trusted_proxy(request.remote)):
        raw_cf = request.headers.get("CF-Connecting-IP", "").strip()
        if raw_cf:
            try:
                return str(ipaddress.ip_address(raw_cf))
            except ValueError:
                pass
    return remote


def error(status, message):
    return web.json_response({"error": message}, status=status)


def jpeg(photo, side, quality):
    photo.thumbnail((side, side), Image.Resampling.LANCZOS)
    image = ImageOps.exif_transpose(photo)
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.new("RGB", rgba.size, "white")
        image.paste(rgba, mask=rgba.getchannel("A"))
    image = image.convert("RGB")
    image.info.clear()
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=quality)
    return data.getvalue()


def normalize(data, content_type):
    with Image.open(io.BytesIO(data), formats=[FORMATS[content_type]]) as photo:
        if photo.width * photo.height > MAX_PIXELS or max(photo.width, photo.height) > MAX_SIDE:
            raise web.HTTPRequestEntityTooLarge(MAX_PIXELS, photo.width * photo.height)
        if getattr(photo, "is_animated", False):
            raise ValueError("Animated images are not supported")
        return jpeg(photo, 1600, 92)


def render_preview(path):
    with Image.open(path, formats=["PNG"]) as photo:
        return jpeg(photo, 800, 82)


def _clean_title(text: str, max_len: int = TITLE_MAX_LEN) -> str:
    if not isinstance(text, str):
        return ""
    stripped = text.strip()
    if not stripped:
        return ""
    cleaned = [
        ch for ch in stripped
        if unicodedata.category(ch)[0] not in ("P", "C", "Z", "S")
    ]
    return "".join(cleaned)[:max_len]


def _make_title_thumbnail(jpeg_bytes: bytes, max_side: int = 512, quality: int = 80) -> bytes:
    with Image.open(io.BytesIO(jpeg_bytes)) as photo:
        return jpeg(photo, max_side, quality)


def summarize_image_title(
    jpeg_bytes: bytes,
    *,
    api_url: str | None = None,
    model: str | None = None,
    timeout: float = 12.0,
) -> str:
    """Summarize a concise <=10-char Chinese painting title via local Magpie gateway."""
    if not jpeg_bytes:
        return ""
    url = (api_url or os.getenv("COLOR_TITLE_API_URL", "")).strip() or DEFAULT_TITLE_API_URL
    model_name = (model or os.getenv("COLOR_TITLE_MODEL", "")).strip() or DEFAULT_TITLE_MODEL
    try:
        thumb = _make_title_thumbnail(jpeg_bytes, 512, 80)
        b64 = base64.b64encode(thumb).decode("ascii")
        payload = {
            "model": model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": TITLE_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            "max_tokens": 512,
            "temperature": 0.2,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return ""
        message = choices[0].get("message") or {}
        if not isinstance(message, dict):
            return ""
        content = message.get("content")
        return _clean_title(content if isinstance(content, str) else "")
    except Exception:
        return ""


def adapter(spec):
    module, name = spec.split(":")
    if __package__ and module in {"redraw", "vibetoken_image", "vectorizer"}:
        module = f"{__package__}.{module}"
    return getattr(importlib.import_module(module), name)


def _init_vec_worker() -> None:
    """Pin per-process native math/OpenCV threads to 1 to avoid N*16 oversubscription."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    repo_root = str(HERE.parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass


def _serialize_level(level: dict, *, cloud_provider: str | None, auto_title: str = "") -> tuple[bytes, bytes]:
    """Validate minimal contract and serialize + pre-compress off the event loop."""
    if (level.get("version") != 2 or not level.get("svg")
            or not level.get("palette") or not level.get("regions")):
        raise ValueError("Invalid level payload")
    public_level = {
        "status": "ready",
        "ahead": 0,
        "version": 2,
        "width": level["width"],
        "height": level["height"],
        "hasInk": bool(level.get("hasInk", False)),
        "svg": level["svg"],
        "palette": level["palette"],
        "regions": level["regions"],
        "autoRegions": level.get("autoRegions", []),
        "meta": level.get("meta", {}),
    }
    if "sourceSvg" in level:
        public_level["sourceSvg"] = level["sourceSvg"]
    if cloud_provider:
        public_level["meta"] = {**public_level["meta"], "redrawModel": cloud_provider}
    if auto_title:
        public_level["autoTitle"] = auto_title
    raw = json.dumps(public_level, separators=(",", ":")).encode("utf-8")
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Oversized level")
    return raw, gzip.compress(raw, compresslevel=5)


def _attach_auto_title(raw: bytes, gz: bytes, auto_title: str) -> tuple[bytes, bytes]:
    if not auto_title:
        return raw, gz
    payload = json.loads(raw.decode("utf-8"))
    payload["autoTitle"] = auto_title
    updated = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(updated) > 8 * 1024 * 1024:
        return raw, gz
    return updated, gzip.compress(updated, compresslevel=5)


def _vectorize_in_worker(art_path_str: str, vec_spec: str, cloud_provider: str | None) -> tuple[bytes, bytes]:
    """Top-level picklable worker entry point for ProcessPoolExecutor."""
    fn = adapter(vec_spec)
    level = fn(Path(art_path_str))
    return _serialize_level(level, cloud_provider=cloud_provider)


_CLOUD_ENGINES = {
    "vectorizer:vectorize_fidelity": "svg_s2e.fidelity",
    "vectorizer:vectorize_flat": "svg_s2e.flat_game",
}


def _vectorizer_name(spec, cloud):
    if spec is None:
        return "custom"
    if cloud and spec in _CLOUD_ENGINES:
        return _CLOUD_ENGINES[spec]
    return "custom" if os.getenv("COLOR_EVENT_VECTORIZER") else "svg_s2e.paint_level"


@contextmanager
def _h3_process_lock(lock_path: Path, timeout: float = H3_LOCK_WAIT_TIMEOUT):
    """Cross-process exclusive file lock so 17637 and 17638 never hit ComfyUI H3 concurrently."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    locked = False
    deadline = time.monotonic() + timeout
    try:
        fh.seek(0, os.SEEK_END)
        if fh.tell() == 0:
            fh.write(b"0")
            fh.flush()
        while True:
            try:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for local H3 serial lock")
                time.sleep(0.25)
        yield
    finally:
        if locked:
            try:
                fh.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def _probe_local_comfyui(max_external_pending: int = 4) -> bool:
    """Fast direct (no-proxy) health check that local ComfyUI H3 is reachable and not clogged."""
    url = urlsplit(os.getenv("COLOR_COMFY_URL", "http://127.0.0.1:8188"))
    if url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost"):
        return False
    port = url.port or 80
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/queue", timeout=1.5) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read(65536).decode("utf-8"))
        pending = data.get("queue_pending") or []
        return len(pending) < max_external_pending
    except Exception:
        return False


def _is_cloud_audit_error(err_text: str) -> bool:
    low = (err_text or "").lower()
    return (
        "status=failed" in low
        or any(
            k in low
            for k in (
                "safety", "policy", "audit", "sensitive", "copyright",
                "nsfw", "violat", "review", "blocked", "审核", "敏感", "违规", "版权",
            )
        )
    )


@dataclass
class Job:
    photo: bytes
    status: str = "queued"
    preview: bytes | None = None
    result: bytes | None = None
    result_gzip: bytes | None = None
    error: str | None = None
    expires: float = float("inf")
    finished_at: float = 0.0
    created_at: float = 0.0
    stage_started_at: float = 0.0
    delivered: bool = False
    workdir: str | None = None
    art_path: str | None = None
    auto_title: str = ""
    cloud_provider: str | None = None
    client_ip: str = ""
    fallback: str = ""
    fallback_reason: str = ""


def _setup_ops_logger(log_path: Path | None) -> logging.Logger:
    logger = logging.getLogger("color_event.ops")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        return logger
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(log_path, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    else:
        logger.addHandler(logging.NullHandler())
    return logger


def _mask_ip(ip: str) -> str:
    if "." in ip:
        parts = ip.split(".")
        if len(parts) == 4:
            return f"{parts[0]}.{parts[1]}.*.*"
    if ":" in ip:
        return ip.split(":", 2)[0] + "::*"
    return "local"


class CloudQuota:
    """Lifetime trial cap. Reserve before calling the provider, including timeouts."""
    def __init__(self, path, limit):
        self.path = Path(path)
        self.limit = int(limit)
        self._lock = threading.Lock()
        if self.limit <= 0:
            raise ValueError("Set COLOR_CLOUD_LIMIT to a positive total request limit.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("CREATE TABLE IF NOT EXISTS quota (id INTEGER PRIMARY KEY, used INTEGER NOT NULL)")
            db.execute("INSERT OR IGNORE INTO quota VALUES (1, 0)")

    @contextmanager
    def _open(self):
        with self._lock, closing(sqlite3.connect(self.path, timeout=5.0)) as db, db:
            db.execute("PRAGMA busy_timeout=5000")
            yield db

    def remaining(self):
        with self._open() as db:
            used, = db.execute("SELECT used FROM quota WHERE id=1").fetchone()
        return max(0, self.limit - used)

    def reserve(self):
        with self._open() as db:
            updated = db.execute("UPDATE quota SET used=used+1 WHERE id=1 AND used < ?", (self.limit,))
            return updated.rowcount == 1


LIMIT_NOTICE = "本轮云端重绘名额已用完，可以继续试玩下方画册。"


class Booth:
    def __init__(
        self,
        redraw,
        vectorize,
        *,
        cloud_quota=None,
        cloud_quota_store=None,
        cloud: bool | None = None,
        active_model: str | None = None,
        custom_redraw: bool = False,
        provider="h3",
        redraw_concurrency: int | None = None,
        vectorize_concurrency: int | None = None,
        vectorize_spec: str | None = None,
        ops_logger: logging.Logger | None = None,
        timing_tracker: TimingTracker | None = None,
        h3_fallback_redraw=None,
        h3_fallback_enabled: bool | None = None,
        h3_lock_path: Path | None = None,
        stats_store: stats.StatsStore | None = None,
    ):
        self.redraw, self.vectorize = redraw, vectorize
        self._model_lock = threading.Lock()
        self.cloud_quota = cloud_quota
        self._cloud_quota_store = cloud_quota_store if cloud_quota_store is not None else cloud_quota
        self.cloud = bool(cloud) if cloud is not None else (cloud_quota is not None)
        self.active_model = (
            active_model
            if active_model in MODEL_REGISTRY
            else ("seedream" if self.cloud else "h3")
        )
        self._custom_redraw = bool(custom_redraw)
        self._custom_h3_fallback = h3_fallback_redraw is not None
        self._h3_fallback_redraw = h3_fallback_redraw
        if h3_fallback_enabled is not None:
            self.h3_fallback_enabled = bool(h3_fallback_enabled)
        else:
            env_h3 = os.getenv("COLOR_H3_FALLBACK_ENABLED", "1")
            self.h3_fallback_enabled = (env_h3 != "0") and (self.cloud or self._custom_h3_fallback) and (not self._custom_redraw or self._custom_h3_fallback)
        self._h3_lock_path = Path(h3_lock_path) if h3_lock_path is not None else Path(
            os.getenv("COLOR_H3_LOCK_PATH", str(BUILD / "color_event_h3.lock"))
        )
        self.provider = provider
        self.vectorize_spec = vectorize_spec
        self.log = ops_logger or logging.getLogger("color_event.ops")
        self.timing_tracker = timing_tracker or TimingTracker()
        self.stats = stats_store
        self.redraw_concurrency = max(
            1,
            redraw_concurrency
            if redraw_concurrency is not None
            else (int(os.getenv("COLOR_CLOUD_CONCURRENCY", "6")) if cloud_quota else 1),
        )
        default_vec = min(6, max(1, (os.cpu_count() or 2) // 2))
        self.vectorize_concurrency = max(
            1,
            vectorize_concurrency
            if vectorize_concurrency is not None
            else int(os.getenv("COLOR_VECTORIZE_WORKERS", str(default_vec))),
        )
        self.jobs: dict[str, Job] = {}
        self.redraw_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.h3_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.vec_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._enqueue_lock = asyncio.Lock()
        self._h3_guard_lock = asyncio.Lock()
        self._h3_attempts: deque[tuple[float, str]] = deque()
        self.receiving = 0
        self.attempts: deque[tuple[float, str]] = deque()
        self.bad_attempts: deque[tuple[float, str]] = deque()
        self.stopping = False
        self._redraw_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._h3_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._normalize_pool: concurrent.futures.ThreadPoolExecutor | None = None
        self._vec_pool: concurrent.futures.Executor | None = None
        self._use_process_pool = False
        self._title_tasks: dict[str, asyncio.Task[str]] = {}

    def _title_enabled(self) -> bool:
        return os.getenv("COLOR_TITLE_ENABLED", "1") != "0" and not self._custom_redraw

    def _cancel_title_task(self, key: str) -> None:
        task = self._title_tasks.pop(key, None)
        if task is not None and not task.done():
            task.cancel()

    def available_models(self) -> list[dict]:
        cloud_ready = (
            os.getenv("COLOR_ALLOW_CLOUD") == "1"
            and self._cloud_quota_store is not None
        )
        return [
            {
                "id": model_id,
                "label": entry["label"],
                "cloud": bool(entry["cloud"]),
                "available": cloud_ready if entry["cloud"] else True,
            }
            for model_id, entry in MODEL_REGISTRY.items()
        ]

    def switch_model(self, model_id: str) -> dict:
        entry = MODEL_REGISTRY.get(model_id)
        if entry is None:
            raise ValueError("不支持的模型。")
        want_cloud = bool(entry["cloud"])
        if want_cloud:
            if os.getenv("COLOR_ALLOW_CLOUD") != "1" or self._cloud_quota_store is None:
                raise ValueError("当前环境未开启云端模型或配额未初始化。")
        new_redraw = None
        new_provider = "h3"
        if want_cloud:
            mod_name = entry["adapter"].split(":", 1)[0]
            if __package__ and mod_name in {"redraw", "vibetoken_image", "vectorizer"}:
                mod_name = f"{__package__}.{mod_name}"
            backend = importlib.import_module(mod_name)
            new_provider = getattr(backend, "MODEL", model_id)
        if not self._custom_redraw:
            new_redraw = adapter(entry["adapter"])
        with self._model_lock:
            old_model = self.active_model
            if new_redraw is not None:
                self.redraw = new_redraw
            self.active_model = model_id
            self.provider = new_provider
            self.cloud = want_cloud
            self.cloud_quota = self._cloud_quota_store if want_cloud else None
        self.log.info(
            "MODEL_SWITCH from=%s to=%s cloud=%s provider=%s",
            old_model,
            model_id,
            want_cloud,
            new_provider,
        )
        return {
            "ok": True,
            "activeModel": model_id,
            "cloud": want_cloud,
            "provider": new_provider,
        }

    def _cleanup_workdir(self, job: Job) -> None:
        if job.workdir:
            shutil.rmtree(job.workdir, ignore_errors=True)
            job.workdir = None
            job.art_path = None

    def _active_count(self) -> int:
        return sum(j.status in ("queued", "redrawing", "vectorizing") for j in self.jobs.values())

    def studio_stats(self) -> dict[str, int]:
        queued = redrawing = vectorizing = 0
        for j in self.jobs.values():
            if j.status == "queued":
                queued += 1
            elif j.status == "redrawing":
                redrawing += 1
            elif j.status == "vectorizing":
                vectorizing += 1
        return {
            "active": queued + redrawing + vectorizing,
            "queued": queued,
            "redrawing": redrawing,
            "vectorizing": vectorizing,
            "receiving": self.receiving,
        }

    def _evict_finished_if_needed(self) -> None:
        """Keep finished results bounded via LRU without ever blocking new uploads."""
        finished = [
            (j.finished_at, j.status == "ready", k, j)
            for k, j in self.jobs.items()
            if j.status in ("ready", "error")
        ]
        if not finished:
            return
        total_bytes = sum(len(j.result or b"") + len(j.result_gzip or b"") for _, _, _, j in finished)
        if len(finished) <= MAX_FINISHED and total_bytes <= MAX_FINISHED_BYTES:
            return
        # Evict errors first, then oldest completed jobs.
        finished.sort(key=lambda item: (item[1], item[0]))
        count = len(finished)
        for _, _, key, job in finished:
            if count <= MAX_FINISHED and total_bytes <= MAX_FINISHED_BYTES:
                break
            total_bytes -= len(job.result or b"") + len(job.result_gzip or b"")
            count -= 1
            self._cleanup_workdir(job)
            self.jobs.pop(key, None)

    def expire(self):
        now = time.monotonic()
        for key in list(self.jobs):
            job = self.jobs[key]
            if job.expires <= now:
                self._cancel_title_task(key)
                self._cleanup_workdir(job)
                del self.jobs[key]
        self._evict_finished_if_needed()

    def _record_bad(self, now: float, ip: str) -> bool:
        while self.bad_attempts and now - self.bad_attempts[0][0] > 60:
            self.bad_attempts.popleft()
        if sum(addr == ip for _, addr in self.bad_attempts) >= IP_BAD_REQUESTS_PER_MIN:
            return False
        self.bad_attempts.append((now, ip))
        return True

    async def _read_body(self, request: web.Request) -> bytes:
        chunks = bytearray()
        deadline = time.monotonic() + READ_TOTAL_TIMEOUT
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Total upload timeout")
            async with asyncio.timeout(min(READ_CHUNK_TIMEOUT, rem)):
                chunk = await request.content.read(65536)
            if not chunk:
                break
            chunks.extend(chunk)
            if len(chunks) > MAX_UPLOAD:
                raise web.HTTPRequestEntityTooLarge(MAX_UPLOAD, len(chunks))
        return bytes(chunks)

    async def upload(self, request):
        t0 = time.monotonic()
        ip = _client_ip(request)
        mip = _mask_ip(ip)
        now = t0
        while self.attempts and now - self.attempts[0][0] > 60:
            self.attempts.popleft()
        while self.bad_attempts and now - self.bad_attempts[0][0] > 60:
            self.bad_attempts.popleft()

        # Check invalid-request flood guard first (separate from valid upload quota).
        if sum(addr == ip for _, addr in self.bad_attempts) >= IP_BAD_REQUESTS_PER_MIN:
            self.log.warning("UPLOAD_REJECT status=429 reason=bad_flood ip=%s", mip)
            return error(429, "请求较多，请稍等一分钟再试。")

        if self.cloud_quota and request.headers.get("X-Cloud-Consent") != "seedream-v1":
            self._record_bad(now, ip)
            self.log.info("UPLOAD_REJECT status=403 reason=no_consent ip=%s", mip)
            return error(403, "请刷新页面，阅读并同意云端重绘说明后再上传。")
        if request.content_type not in FORMATS or "Content-Encoding" in request.headers:
            self._record_bad(now, ip)
            self.log.info("UPLOAD_REJECT status=415 reason=bad_type ct=%s ip=%s", request.content_type, mip)
            return error(415, "请上传 JPG、PNG 或 WebP 图片。")
        if (request.content_length or 0) > MAX_UPLOAD:
            self._record_bad(now, ip)
            self.log.info("UPLOAD_REJECT status=413 reason=len_limit bytes=%s ip=%s", request.content_length, mip)
            return error(413, "图片超过 8 MB，请压缩后重试。")

        # Valid-upload rate limit (only counts accepted 202 uploads, never poisoned by 415/429).
        if (len(self.attempts) >= GLOBAL_UPLOADS_PER_MIN
                or sum(addr == ip for _, addr in self.attempts) >= IP_UPLOADS_PER_MIN):
            self.log.warning("UPLOAD_REJECT status=429 reason=rate_limit ip=%s", mip)
            return error(429, "请求较多，请稍等一分钟再试。")

        self.expire()
        pending = self._active_count()
        if self.receiving >= MAX_RECEIVING or self.receiving + pending >= MAX_PENDING:
            self.log.warning("UPLOAD_REJECT status=429 reason=busy recv=%d active=%d ip=%s", self.receiving, pending, mip)
            return error(429, "画室正忙，请稍后重试或先试玩一幅。")

        self.receiving += 1
        try:
            data = await self._read_body(request)
            loop = asyncio.get_running_loop()
            photo = await loop.run_in_executor(self._normalize_pool, normalize, data, request.content_type)
        except TimeoutError:
            self._record_bad(time.monotonic(), ip)
            self.log.warning("UPLOAD_REJECT status=408 reason=read_timeout ms=%.0f ip=%s", (time.monotonic() - t0) * 1000, mip)
            return error(408, "上传超时，请检查网络后重试。")
        except (web.HTTPRequestEntityTooLarge, Image.DecompressionBombError):
            self._record_bad(time.monotonic(), ip)
            self.log.info("UPLOAD_REJECT status=413 reason=pixel_or_body_limit ip=%s", mip)
            return error(413, "请将图片缩小到 8 MB 和 2400 万像素以内。")
        except (OSError, ValueError, SyntaxError, TypeError, OverflowError) as exc:
            self._record_bad(time.monotonic(), ip)
            self.log.info("UPLOAD_REJECT status=400 reason=decode_fail err=%s ip=%s", type(exc).__name__, mip)
            return error(400, "无法读取这张图片，请换一张再试。")
        finally:
            self.receiving -= 1

        async with self._enqueue_lock:
            now = time.monotonic()
            while self.attempts and now - self.attempts[0][0] > 60:
                self.attempts.popleft()
            if (len(self.attempts) >= GLOBAL_UPLOADS_PER_MIN
                    or sum(addr == ip for _, addr in self.attempts) >= IP_UPLOADS_PER_MIN):
                self.log.warning("UPLOAD_REJECT status=429 reason=rate_limit_race ip=%s", mip)
                return error(429, "请求较多，请稍等一分钟再试。")
            if self._active_count() >= MAX_PENDING:
                self.log.warning("UPLOAD_REJECT status=429 reason=pending_race ip=%s", mip)
                return error(429, "画室正忙，请稍后重试或先试玩一幅。")
            if self.cloud_quota:
                remaining = await asyncio.to_thread(self.cloud_quota.remaining)
                queued_count = sum(j.status == "queued" for j in self.jobs.values())
                if remaining <= queued_count:
                    self.log.warning("UPLOAD_REJECT status=429 reason=cloud_quota_exhausted rem=%d queued=%d ip=%s", remaining, queued_count, mip)
                    return error(429, LIMIT_NOTICE)
            key = secrets.token_urlsafe(24)
            self.jobs[key] = Job(photo, created_at=now, stage_started_at=now, client_ip=ip)
            self.attempts.append((now, ip))
            self.redraw_queue.put_nowait(key)
            stats = self.studio_stats()
            self.log.info(
                "UPLOAD_QUEUED job=%s norm_kb=%.1f recv_ms=%.0f active=%d queued=%d redrawing=%d vec=%d ip=%s",
                key[:8], len(photo) / 1024, (now - t0) * 1000,
                stats["active"], stats["queued"], stats["redrawing"], stats["vectorizing"], mip,
            )
            if self.stats is not None:
                self.stats.record_metric("upload_start")
        return web.json_response({"id": key}, status=202)

    async def lookup(self, request):
        key = request.match_info["id"]
        job = self.jobs.get(key)
        if job and job.expires <= time.monotonic():
            self._cleanup_workdir(job)
            self.jobs.pop(key, None)
            job = None
        if not job:
            return error(404, "这幅画已过期或已删除，请重新上传。")
        if request.method == "DELETE":
            self._cancel_title_task(key)
            if job.status not in ("redrawing", "vectorizing"):
                self._cleanup_workdir(job)
            self.log.info("JOB_DELETED job=%s prev_status=%s", key[:8], job.status)
            del self.jobs[key]
            return web.json_response({"deleted": True})
        if request.path.endswith("/preview.jpg"):
            if job.preview is None:
                return error(404, "重绘预览尚未就绪。")
            return web.Response(body=job.preview, content_type="image/jpeg")
        if job.result:
            if not job.delivered:
                job.delivered = True
                self.log.info("JOB_DELIVERED job=%s total_s=%.1f", key[:8], max(0.0, time.monotonic() - job.created_at))
            accepts_gzip = "gzip" in request.headers.get("Accept-Encoding", "").lower()
            if accepts_gzip and job.result_gzip is not None:
                return web.Response(
                    body=job.result_gzip,
                    content_type="application/json",
                    headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"},
                )
            return web.Response(body=job.result, content_type="application/json")
        ahead = 0
        if job.status == "queued":
            for other in self.jobs.values():
                if other is job:
                    break
                if job.fallback == "h3":
                    if other.fallback == "h3" and other.status in ("queued", "redrawing"):
                        ahead += 1
                elif other.status not in ("ready", "error"):
                    ahead += 1
        now = time.monotonic()
        eta_snap = self.timing_tracker.snapshot()
        payload = {
            "status": job.status,
            "ahead": ahead,
            "elapsed": round(max(0.0, now - job.created_at), 1) if job.created_at else 0.0,
            "stageElapsed": round(max(0.0, now - job.stage_started_at), 1) if job.stage_started_at else 0.0,
            "studio": self.studio_stats(),
            "eta": eta_snap,
        }
        if job.fallback:
            payload["fallback"] = job.fallback
            payload["fallbackReason"] = job.fallback_reason
            payload["h3Ahead"] = ahead if job.status == "queued" else 0
            payload["h3EtaSec"] = eta_snap.get("h3Sec", DEFAULT_H3_PRIOR)
        if job.error:
            payload["error"] = job.error
        return web.json_response(payload)

    def _fail_job(self, job: Job, message: str) -> None:
        self._cleanup_workdir(job)
        job.photo = b""
        job.preview = None
        job.error = message
        job.status = "error"
        now = time.monotonic()
        job.finished_at = now
        job.expires = now + KEEP_SECONDS
        self._evict_finished_if_needed()

    async def _run_redraw_stage(self, key: str) -> None:
        job = self.jobs.get(key)
        if not job or self.stopping or job.status != "queued":
            return
        t0 = time.monotonic()
        job.status = "redrawing"
        job.stage_started_at = t0
        loop = asyncio.get_running_loop()
        workdir = tempfile.mkdtemp(prefix="color_event_")
        job.workdir = workdir
        source = Path(workdir) / "photo.jpg"
        dest = Path(workdir) / "art.png"
        handed_off = False
        try:
            title_photo = job.photo
            source.write_bytes(title_photo)
            job.photo = b""
            if self._title_enabled() and title_photo:
                self._title_tasks[key] = asyncio.create_task(
                    asyncio.to_thread(summarize_image_title, title_photo)
                )
            with self._model_lock:
                redraw_fn = self.redraw
                active_provider = self.provider
                active_quota = self.cloud_quota
                job.cloud_provider = active_provider if active_quota else None
            if active_quota:
                reserved = await loop.run_in_executor(self._normalize_pool, active_quota.reserve)
                if not reserved:
                    self.log.warning("REDRAW_QUOTA_EMPTY job=%s", key[:8])
                    self._fail_job(job, LIMIT_NOTICE)
                    return
                if key not in self.jobs or self.stopping:
                    return
            self.log.info("REDRAW_START job=%s provider=%s", key[:8], active_provider)
            await loop.run_in_executor(self._redraw_pool, redraw_fn, source, dest)
            if key not in self.jobs or self.stopping:
                self.log.info("REDRAW_CANCELLED job=%s elapsed_s=%.1f", key[:8], time.monotonic() - t0)
                return
            source.unlink(missing_ok=True)
            job.preview = await loop.run_in_executor(self._normalize_pool, render_preview, dest)
            if key not in self.jobs or self.stopping:
                return
            job.art_path = str(dest)
            job.status = "vectorizing"
            redraw_done_at = time.monotonic()
            job.stage_started_at = redraw_done_at
            handed_off = True
            redraw_elapsed = max(0.0, redraw_done_at - t0)
            self.timing_tracker.record_redraw(redraw_elapsed)
            self.log.info("REDRAW_DONE job=%s redraw_s=%.1f elapsed_s=%.1f", key[:8], redraw_elapsed, redraw_elapsed)
            self.vec_queue.put_nowait(key)
        except Exception as exc:
            err_text = str(exc)
            self.log.error("REDRAW_FAIL job=%s elapsed_s=%.1f err=%s: %s",
                           key[:8], time.monotonic() - t0, type(exc).__name__, err_text[:240])
            is_audit = _is_cloud_audit_error(err_text)
            if job.cloud_provider and key in self.jobs and not self.stopping:
                handed_off, reject_msg = await self._try_enqueue_h3_fallback(
                    key, job, is_audit=is_audit
                )
                if handed_off:
                    return
                if reject_msg:
                    self._fail_job(job, reject_msg)
                    return
            if is_audit:
                self._fail_job(job, "这张照片未通过云端内容审核（常见于版权动漫角色或敏感画面），请换一张实拍照片试试。")
            else:
                self._fail_job(job, "AI 重绘暂时失败，请稍后重试；若反复失败可换一张实拍照片试试。")
        finally:
            if not handed_off:
                self._cancel_title_task(key)
                shutil.rmtree(workdir, ignore_errors=True)
                if job.workdir == workdir:
                    job.workdir = None
                    job.art_path = None

    async def _try_enqueue_h3_fallback(self, key: str, job: Job, *, is_audit: bool) -> tuple[bool, str | None]:
        """Protected handoff from failed cloud redraw to single-serial local H3 GPU."""
        if not self.h3_fallback_enabled:
            return False, None
        reason = "audit" if is_audit else "cloud_error"
        lead = (
            "这张照片未通过云端内容审核（常见于版权动漫角色或敏感画面）"
            if is_audit
            else "云端重绘暂时失败"
        )
        max_pending = max(1, int(os.getenv("COLOR_H3_FALLBACK_MAX_PENDING", str(H3_FALLBACK_MAX_PENDING))))
        per_ip_max = max(1, int(os.getenv("COLOR_H3_FALLBACK_PER_IP_MAX", str(H3_FALLBACK_PER_IP_MAX))))
        global_max = max(1, int(os.getenv("COLOR_H3_FALLBACK_GLOBAL_MAX", str(H3_FALLBACK_GLOBAL_MAX))))
        async with self._h3_guard_lock:
            if key not in self.jobs or self.stopping or not job.workdir:
                return False, None
            now = time.monotonic()
            max_win = max(H3_FALLBACK_PER_IP_WINDOW, H3_FALLBACK_GLOBAL_WINDOW)
            while self._h3_attempts and now - self._h3_attempts[0][0] > max_win:
                self._h3_attempts.popleft()
            h3_pending = sum(
                1 for other in self.jobs.values()
                if other is not job and other.fallback == "h3" and other.status in ("queued", "redrawing")
            )
            if h3_pending >= max_pending:
                self.log.warning("H3_FALLBACK_REJECT job=%s reason=queue_full pending=%d ip=%s",
                                 key[:8], h3_pending, _mask_ip(job.client_ip))
                return False, f"{lead}，且当前本地 H3 单通道排队已满（串行较慢），请换一张实拍照片或稍后再试。"
            ip = job.client_ip or "local"
            ip_recent = sum(
                1 for ts, addr in self._h3_attempts
                if addr == ip and now - ts <= H3_FALLBACK_PER_IP_WINDOW
            )
            if ip_recent >= per_ip_max:
                self.log.warning("H3_FALLBACK_REJECT job=%s reason=ip_limit count=%d ip=%s",
                                 key[:8], ip_recent, _mask_ip(ip))
                return False, f"{lead}，且您近期已多次使用本地 H3 通道（单张串行资源有限），请换一张实拍照片或几分钟后再试。"
            global_recent = sum(
                1 for ts, _ in self._h3_attempts
                if now - ts <= H3_FALLBACK_GLOBAL_WINDOW
            )
            if global_recent >= global_max:
                self.log.warning("H3_FALLBACK_REJECT job=%s reason=global_limit count=%d ip=%s",
                                 key[:8], global_recent, _mask_ip(ip))
                return False, f"{lead}，且当前本地 H3 使用较多（仅支持单张串行），请换一张实拍照片或稍后再试。"
            if not self._custom_h3_fallback:
                h3_ok = await asyncio.to_thread(_probe_local_comfyui, max_pending)
                if not h3_ok:
                    self.log.warning("H3_FALLBACK_REJECT job=%s reason=comfy_unavailable ip=%s",
                                     key[:8], _mask_ip(ip))
                    return False, f"{lead}，请换一张实拍照片试试。"
            # Commit handoff to single-serial local H3 queue.
            job.fallback = "h3"
            job.fallback_reason = reason
            job.cloud_provider = None
            job.status = "queued"
            job.stage_started_at = now
            self._h3_attempts.append((now, ip))
            self.h3_queue.put_nowait(key)
            self.log.info(
                "H3_FALLBACK_QUEUED job=%s reason=%s h3_ahead=%d ip=%s",
                key[:8], reason, h3_pending, _mask_ip(ip),
            )
            return True, None

    def _run_h3_redraw_sync(self, source: Path, dest: Path) -> None:
        h3_fn = self._h3_fallback_redraw or adapter("redraw:redraw")
        with _h3_process_lock(self._h3_lock_path):
            h3_fn(source, dest)

    async def _run_h3_stage(self, key: str) -> None:
        job = self.jobs.get(key)
        if not job or self.stopping or job.status != "queued" or job.fallback != "h3" or not job.workdir:
            if job and job.fallback == "h3":
                self._cleanup_workdir(job)
            return
        workdir = job.workdir
        source = Path(workdir) / "photo.jpg"
        dest = Path(workdir) / "art.png"
        if not source.is_file():
            self._fail_job(job, "本地 H3 准备照片失败，请重新上传。")
            return
        t0 = time.monotonic()
        job.status = "redrawing"
        job.stage_started_at = t0
        job.cloud_provider = None
        loop = asyncio.get_running_loop()
        handed_off = False
        self.log.info("H3_REDRAW_START job=%s reason=%s", key[:8], job.fallback_reason)
        try:
            await loop.run_in_executor(self._h3_pool, self._run_h3_redraw_sync, source, dest)
            if key not in self.jobs or self.stopping:
                self.log.info("H3_REDRAW_CANCELLED job=%s elapsed_s=%.1f", key[:8], time.monotonic() - t0)
                return
            source.unlink(missing_ok=True)
            job.preview = await loop.run_in_executor(self._normalize_pool, render_preview, dest)
            if key not in self.jobs or self.stopping:
                return
            job.art_path = str(dest)
            job.status = "vectorizing"
            done_at = time.monotonic()
            job.stage_started_at = done_at
            handed_off = True
            h3_elapsed = max(0.0, done_at - t0)
            self.timing_tracker.record_h3(h3_elapsed)
            self.log.info("H3_REDRAW_DONE job=%s h3_s=%.1f total_s=%.1f",
                          key[:8], h3_elapsed, max(0.0, done_at - job.created_at))
            self.vec_queue.put_nowait(key)
        except Exception as exc:
            self.log.error("H3_REDRAW_FAIL job=%s elapsed_s=%.1f err=%s: %s",
                           key[:8], time.monotonic() - t0, type(exc).__name__, str(exc)[:200])
            self._fail_job(job, "云端审核未通过，且本地 H3 模型重绘也暂时失败，请换一张实拍照片重试。")
        finally:
            if not handed_off:
                self._cancel_title_task(key)
                shutil.rmtree(workdir, ignore_errors=True)
                if job.workdir == workdir:
                    job.workdir = None
                    job.art_path = None

    async def _run_vectorize_stage(self, key: str) -> None:
        job = self.jobs.get(key)
        if not job or self.stopping or job.status != "vectorizing" or not job.art_path:
            if job:
                self._cleanup_workdir(job)
            return
        t0 = time.monotonic()
        workdir = job.workdir
        loop = asyncio.get_running_loop()
        # An administrator can switch models while another job is rendering.
        # Keep the vectorizer paired with the provider that made this PNG.
        cloud_provider = job.cloud_provider
        spec = self.vectorize_spec
        if not cloud_provider and spec in _CLOUD_ENGINES:
            spec = "vectorizer:vectorize"
        self.log.info("VEC_START job=%s pool=%s", key[:8], "proc" if self._use_process_pool else "thread")
        try:
            if self._use_process_pool and spec:
                raw, gz = await loop.run_in_executor(
                    self._vec_pool,
                    _vectorize_in_worker,
                    job.art_path,
                    spec,
                    cloud_provider,
                )
                title_task = self._title_tasks.pop(key, None)
                auto_title = ""
                if title_task is not None:
                    try:
                        auto_title = await asyncio.wait_for(title_task, timeout=TITLE_WAIT_TIMEOUT)
                    except Exception:
                        auto_title = ""
                auto_title = _clean_title(auto_title)
                job.auto_title = auto_title
                if auto_title:
                    raw, gz = _attach_auto_title(raw, gz, auto_title)
            else:
                def _run_local(path_str: str):
                    fn = self.vectorize if spec == self.vectorize_spec else adapter(spec)
                    return fn(Path(path_str))
                lvl = await loop.run_in_executor(self._vec_pool, _run_local, job.art_path)
                title_task = self._title_tasks.pop(key, None)
                auto_title = ""
                if title_task is not None:
                    try:
                        auto_title = await asyncio.wait_for(title_task, timeout=TITLE_WAIT_TIMEOUT)
                    except Exception:
                        auto_title = ""
                auto_title = _clean_title(auto_title)
                job.auto_title = auto_title
                raw, gz = await loop.run_in_executor(
                    self._vec_pool,
                    lambda: _serialize_level(lvl, cloud_provider=cloud_provider, auto_title=auto_title),
                )
            if key not in self.jobs or self.stopping:
                self.log.info("VEC_CANCELLED job=%s elapsed_s=%.1f", key[:8], time.monotonic() - t0)
                return
            job.result = raw
            job.result_gzip = gz
            job.status = "ready"
            now = time.monotonic()
            job.finished_at = now
            job.expires = now + KEEP_SECONDS
            self._evict_finished_if_needed()
            vec_elapsed = max(0.0, now - t0)
            self.timing_tracker.record_vectorize(vec_elapsed)
            self.log.info(
                "VEC_DONE job=%s vec_s=%.1f total_s=%.1f raw_kb=%.1f gz_kb=%.1f",
                key[:8], vec_elapsed, max(0.0, now - job.created_at), len(raw) / 1024, len(gz) / 1024,
            )
            if self.stats is not None:
                self.stats.record_metric("upload_ok")
        except Exception as exc:
            self.log.error("VEC_FAIL job=%s elapsed_s=%.1f err=%s: %s",
                           key[:8], time.monotonic() - t0, type(exc).__name__, str(exc)[:120])
            if self.stats is not None:
                self.stats.record_metric("upload_fail")
            self._fail_job(job, "这张画暂时无法生成关卡，请换一张主体清晰的图片。")
        finally:
            self._cancel_title_task(key)
            if workdir:
                shutil.rmtree(workdir, ignore_errors=True)
            job.workdir = None
            job.art_path = None
            job.photo = b""

    async def _redraw_worker(self):
        while not self.stopping:
            key = await self.redraw_queue.get()
            if key is None:
                break
            await self._run_redraw_stage(key)

    async def _h3_worker(self):
        while not self.stopping:
            key = await self.h3_queue.get()
            if key is None:
                break
            await self._run_h3_stage(key)

    async def _vec_worker(self):
        while not self.stopping:
            key = await self.vec_queue.get()
            if key is None:
                break
            await self._run_vectorize_stage(key)

    async def sweep(self):
        while True:
            await asyncio.sleep(30)
            self.expire()

    async def lifecycle(self, app):
        self._redraw_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.redraw_concurrency, thread_name_prefix="redraw"
        )
        # Strict single-serial executor for local ComfyUI H3 GPU protection.
        self._h3_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="h3"
        )
        self._normalize_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="norm"
        )
        # Use a persistent ProcessPoolExecutor for real multi-core SVG vectorization
        # when using an importable vectorizer spec (not a local test mock closure).
        if self.vectorize_spec and self.vectorize_concurrency > 1:
            self._vec_pool = concurrent.futures.ProcessPoolExecutor(
                max_workers=self.vectorize_concurrency,
                initializer=_init_vec_worker,
            )
            self._use_process_pool = True
        else:
            self._vec_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=self.vectorize_concurrency, thread_name_prefix="vec"
            )
            self._use_process_pool = False

        redraw_tasks = [asyncio.create_task(self._redraw_worker()) for _ in range(self.redraw_concurrency)]
        h3_task = asyncio.create_task(self._h3_worker())
        vec_tasks = [asyncio.create_task(self._vec_worker()) for _ in range(self.vectorize_concurrency)]
        sweeper = asyncio.create_task(self.sweep())
        yield
        self.stopping = True
        for key in list(self._title_tasks):
            self._cancel_title_task(key)
        for job in list(self.jobs.values()):
            self._cleanup_workdir(job)
        self.jobs.clear()
        for _ in redraw_tasks:
            self.redraw_queue.put_nowait(None)
        self.h3_queue.put_nowait(None)
        for _ in vec_tasks:
            self.vec_queue.put_nowait(None)
        sweeper.cancel()
        await asyncio.gather(sweeper, h3_task, *redraw_tasks, *vec_tasks, return_exceptions=True)
        for pool in (self._redraw_pool, self._h3_pool, self._normalize_pool, self._vec_pool):
            if pool is not None:
                pool.shutdown(wait=False, cancel_futures=True)


PUBLIC_HOST = web.AppKey("public_host", str)
BOOTH = web.AppKey("booth", Booth)
BUILD_ID_KEY = web.AppKey("build_id", str)


def _count_sqlite_rows(db_path: Path, query: str) -> int:
    if not db_path.is_file():
        return 0
    try:
        with closing(sqlite3.connect(db_path, timeout=2.0)) as con:
            row = con.execute(query).fetchone()
            return int(row[0] or 0) if row else 0
    except Exception:
        return 0


def create_app(*, host="127.0.0.1", port=17637, public_url=None, redraw=None, vectorize=None,
               static=HERE / "static", samples=BUILD / "color_event_samples",
               quota_path=BUILD / "color_event_cloud.sqlite3",
               community_db=None, feedback_db=None, feedback_images=None,
               stats_db=None, security_log=None,
               redraw_concurrency=None, vectorize_concurrency=None,
               h3_fallback_redraw=None, h3_fallback_enabled=None, h3_lock_path=None,
               review_public=None, moderator=None, browser_guard=None):
    build_id = compute_build_id(Path(static))
    community_db_path = Path(community_db) if community_db is not None else BUILD / "color_event_community" / "community.sqlite3"
    quota_db_path = Path(quota_path)
    if stats_db is not None:
        stats_db_path = Path(stats_db)
        sec_log_path = Path(security_log) if security_log is not None else None
    else:
        stats_db_path = BUILD / "color_event_stats.sqlite3"
        sec_log_env = os.getenv("COLOR_SECURITY_LOG", "").strip()
        sec_log_path = Path(security_log) if security_log is not None else (
            Path(sec_log_env) if sec_log_env else BUILD / "color_event_security.log"
        )
    stats_store = stats.StatsStore(stats_db_path, security_log_path=sec_log_path)
    public_url = public_url or os.getenv("PUBLIC_URL") or f"http://localhost:{port}/"
    url = urlsplit(public_url)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
            or url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("PUBLIC_URL must be an origin without credentials, path or query")
    public = url.netloc.lower()
    allowed = {public, *(f"{h}:{port}" for h in ("localhost", "127.0.0.1", host.lower()))}
    qr = io.BytesIO()
    qrcode.make(public_url.rstrip("/") + "/").save(qr, format="PNG")
    qr_bytes = qr.getvalue()

    @web.middleware
    async def policy(request, handler):
        authority = request.host.lower()
        origin = request.headers.get("Origin")
        scheme = url.scheme if authority == public else "http"
        if authority not in allowed:
            response = error(400, "访问地址无效。")
        elif request.method not in ("GET", "HEAD") and (
            (origin and origin.lower() != f"{scheme}://{authority}")
            or request.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            response = error(403, "请从本网站上传图片。")
        else:
            try:
                response = await handler(request)
            except web.HTTPException as exc:
                response = error(exc.status, "请求地址或方法无效。")
            except Exception:
                response = error(500, "画室暂时不可用，请稍后重试。")
        client_ip = _client_ip(request)
        if response.status == 404 and stats_store.is_404_throttled(client_ip):
            response = error(429, "请求过于频繁，请稍后再试。")
        if response.status >= 400:
            stats_store.record_security(
                client_ip,
                _mask_ip(client_ip),
                request.method,
                request.path,
                response.status,
                request.headers.get("User-Agent", ""),
            )
        elif response.status in (200, 201):
            req_path = request.path
            if request.method == "GET":
                if req_path == "/":
                    stats_store.record_visit(client_ip)
                elif req_path.startswith("/samples/") and req_path.endswith(".json"):
                    stats_store.record_level_open("sample", Path(req_path).stem)
                elif req_path.startswith("/api/shared/") and req_path.count("/") == 3:
                    stats_store.record_level_open("shared", req_path.rsplit("/", 1)[-1])
            elif request.method == "POST":
                if req_path == "/api/shared":
                    stats_store.record_metric("share_ok")
                elif req_path.startswith("/api/shared/") and req_path.endswith("/like"):
                    stats_store.record_metric("like")
                elif req_path.startswith("/api/shared/") and req_path.endswith("/comments"):
                    stats_store.record_metric("comment")
        response.headers.update({
            "Content-Security-Policy": CSP,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "X-Robots-Tag": "noindex, nofollow, noarchive",
            "Cross-Origin-Resource-Policy": "same-origin",
        })
        # Keep the HTML as shipped. Edge analytics injection would violate
        # our same-origin script policy on the public site.
        response.headers.setdefault(
            "Cache-Control",
            ("no-store" if request.path.startswith("/api/")
             else "public, no-transform, no-cache"),
        )
        if (response.status not in (204, 304)
                and "Content-Encoding" not in response.headers
                and (not response.content_type.startswith("image/")
                     or response.content_type == "image/svg+xml")):
            response.enable_compression()
            response.headers["Vary"] = "Accept-Encoding"
        return response

    async def asset(request):
        if request.path == "/qr.png":
            return web.Response(body=qr_bytes, content_type="image/png")
        if request.path == "/health":
            return web.json_response({"ok": True})
        if "sample" in request.match_info:
            path = samples / request.match_info["sample"]
            rel = ""
        elif "asset" in request.match_info:
            assets_root = (static / "assets").resolve()
            candidate = static / "assets" / request.match_info["asset"]
            if candidate.is_symlink() or any(
                p.is_symlink() for p in candidate.parents
                if p != static and p.is_relative_to(static)
            ):
                return error(404, "资源不存在。")
            try:
                resolved = candidate.resolve()
            except OSError:
                return error(404, "资源不存在。")
            if not resolved.is_relative_to(assets_root) or not resolved.is_file():
                return error(404, "资源不存在。")
            path = resolved
            rel = "assets/" + request.match_info["asset"]
        else:
            rel = request.path.lstrip("/") or "index.html"
            path = static / rel
        if path.is_symlink() or not path.is_file():
            return error(404, "资源不存在。")
        raw = await asyncio.to_thread(path.read_bytes)
        headers: dict[str, str] = {}
        if rel == "index.html":
            text = raw.decode("utf-8")
            text = _ASSET_REF_RE.sub(rf'\1="/\2?v={build_id}"', text)
            if 'name="app-build"' not in text and "</head>" in text:
                text = text.replace(
                    "</head>",
                    f'<meta name="app-build" content="{build_id}">\n</head>',
                    1,
                )
            raw = text.encode("utf-8")
            headers["Cache-Control"] = "no-store, no-cache, must-revalidate, no-transform"
        else:
            if rel == "app.js":
                text = raw.decode("utf-8")
                text = text.replace('"./game.js"', f'"./game.js?v={build_id}"')
                text = text.replace('"./ui_kit.js"', f'"./ui_kit.js?v={build_id}"')
                text = text.replace('"./photo_editor.js"', f'"./photo_editor.js?v={build_id}"')
                text = text.replace('"./onboarding.js"', f'"./onboarding.js?v={build_id}"')
                raw = text.encode("utf-8")
            if request.query.get("v") == build_id:
                etag = f'"{hashlib.sha256(raw).hexdigest()[:16]}"'
                headers["ETag"] = etag
                headers["Cache-Control"] = "public, max-age=31536000, immutable"
                inm = request.headers.get("If-None-Match", "")
                if inm and any(tag.strip() in (etag, "*") for tag in inm.split(",")):
                    return web.Response(status=304, headers=headers)
        return web.Response(body=raw,
                            content_type=TYPES[path.suffix[1:]],
                            headers=headers,
                            zlib_executor_size=65536)

    allowed_cloud = os.getenv("COLOR_ALLOW_CLOUD") == "1"
    model_switch_allowed = os.getenv("COLOR_ALLOW_MODEL_SWITCH", "0") == "1"
    allow_original_preview = os.getenv("COLOR_TEST_SHOW_ORIGINAL", "0") == "1"
    default = "vibetoken_image:redraw" if allowed_cloud else "redraw:redraw"
    renderer = redraw or adapter(os.getenv("COLOR_EVENT_REDRAW", default))
    cloud = renderer.__module__.split(".")[-1] == "vibetoken_image"
    quota = None
    provider = "h3"
    default_vec = "vectorizer:vectorize"
    if cloud:
        if not allowed_cloud:
            raise ValueError("Cloud redraw requires COLOR_ALLOW_CLOUD=1")
        backend = importlib.import_module(renderer.__module__)
        provider = backend.MODEL
        if backend.fidelity_upload():
            default_vec = "vectorizer:vectorize_fidelity"
        elif backend.outline_free():
            default_vec = "vectorizer:vectorize_flat"
        quota = CloudQuota(quota_path, os.getenv("COLOR_CLOUD_LIMIT", "0"))
        # Cache VibeToken's /v1/models price catalog for 10 min in server mode.
        os.environ.setdefault("COLOR_PRICE_CACHE_TTL", "600")
    # Select one adapter for both the local executor and spawned processes.
    vec_spec = None if vectorize is not None else default_vec
    vec_fn = vectorize or adapter(default_vec)
    log_path_env = os.getenv("COLOR_EVENT_LOG", "") or os.getenv("COLOR_OPS_LOG", "")
    log_path = Path(log_path_env) if log_path_env else None
    ops_log = _setup_ops_logger(log_path)
    timing_tracker = TimingTracker(ops_log_path=log_path)
    moderation_enabled = os.getenv("COLOR_MODERATION_ENABLED", "1") != "0"
    if review_public is None:
        if moderator is not None:
            review_public = moderator.review_public
        elif moderation_enabled:
            review_public = moderation.Moderator().review_public
    booth = Booth(
        renderer,
        vec_fn,
        cloud_quota=quota,
        cloud_quota_store=quota,
        cloud=cloud,
        active_model="seedream" if cloud else "h3",
        custom_redraw=redraw is not None,
        provider=provider,
        redraw_concurrency=redraw_concurrency,
        vectorize_concurrency=vectorize_concurrency,
        vectorize_spec=vec_spec,
        ops_logger=ops_log,
        timing_tracker=timing_tracker,
        h3_fallback_redraw=h3_fallback_redraw,
        h3_fallback_enabled=h3_fallback_enabled,
        h3_lock_path=h3_lock_path,
        stats_store=stats_store,
    )
    ops_log.info(
        "SERVER_INIT host=%s port=%s public=%s cloud=%s provider=%s model_switch=%s show_orig=%s redraw_w=%d vec_w=%d quota_rem=%s",
        host, port, public, cloud, provider, model_switch_allowed, allow_original_preview, booth.redraw_concurrency, booth.vectorize_concurrency,
        quota.remaining() if quota else "n/a",
    )

    async def config(request):
        with booth._model_lock:
            cur_cloud = booth.cloud
            cur_provider = booth.provider
            cur_model = booth.active_model
        return web.json_response({
            "cloud": cur_cloud,
            "provider": cur_provider,
            "buildId": build_id,
            "modelSwitchAllowed": model_switch_allowed,
            "allowOriginalPreview": bool(allow_original_preview),
            "moderationEnabled": bool(review_public is not None),
            "activeModel": cur_model,
            "vectorizer": _vectorizer_name(vec_spec, cur_cloud),
            "models": booth.available_models(),
        })

    async def switch_model_view(request):
        if not model_switch_allowed and not _has_valid_admin_key(request):
            return error(403, "当前服务未开放模型切换权限。")
        if request.content_type != "application/json":
            return error(415, "请提交 JSON 数据。")
        try:
            payload = await request.json()
        except Exception:
            return error(400, "JSON 格式无效。")
        if not isinstance(payload, dict):
            return error(400, "JSON 顶层必须是对象。")
        model_id = payload.get("model")
        if not isinstance(model_id, str) or not model_id.strip():
            return error(400, "请指定要切换的模型。")
        try:
            result = await asyncio.to_thread(booth.switch_model, model_id.strip())
        except ValueError as exc:
            return error(400, str(exc))
        ops_log.info(
            "MODEL_SWITCH_API model=%s ip=%s admin_key=%s",
            result["activeModel"],
            _mask_ip(_client_ip(request)),
            _has_valid_admin_key(request),
        )
        return web.json_response(result)

    async def status_view(request):
        return web.json_response({
            "ok": True,
            "studio": booth.studio_stats(),
            "eta": booth.timing_tracker.snapshot(),
            "buildId": build_id,
        })

    def _live_counts() -> tuple[int, int]:
        cloud_used = _count_sqlite_rows(quota_db_path, "SELECT used FROM quota WHERE id = 1")
        shared_works = _count_sqlite_rows(community_db_path, "SELECT COUNT(*) FROM shared_levels")
        return cloud_used, shared_works

    async def public_stats_view(request):
        cloud_used, shared_works = await asyncio.to_thread(_live_counts)
        data = await asyncio.to_thread(
            stats_store.public_summary, cloud_used=cloud_used, shared_works=shared_works
        )
        return web.json_response({"ok": True, **data})

    async def record_event_view(request):
        ip = _client_ip(request)
        if not stats_store.allow_client_event(ip):
            return error(429, "请求过于频繁，请稍后再试。")
        if request.content_type != "application/json":
            return error(415, "请提交 JSON 数据。")
        try:
            payload = await request.json()
        except Exception:
            return error(400, "JSON 格式无效。")
        if not isinstance(payload, dict):
            return error(400, "JSON 顶层必须是对象。")
        event = str(payload.get("event", "")).strip()
        kind = str(payload.get("kind", "")).strip()
        level_id = str(payload.get("levelId", "custom")).strip()[:64]
        ok = await asyncio.to_thread(stats_store.record_play_event, event, kind, level_id)
        if not ok:
            return error(400, "无效的统计事件。")
        return web.json_response({"ok": True})

    async def admin_stats_view(request):
        is_local = (request.host.lower() != public) and _is_trusted_proxy(request.remote)
        if not _has_valid_admin_key(request) and not is_local:
            return error(403, "需要管理员权限。")
        cloud_used, shared_works = await asyncio.to_thread(_live_counts)
        data = await asyncio.to_thread(
            stats_store.admin_summary, cloud_used=cloud_used, shared_works=shared_works
        )
        return web.json_response({"ok": True, **data})

    quiet = logging.Logger("color_event", logging.CRITICAL + 1)
    app = web.Application(client_max_size=MAX_UPLOAD, middlewares=[policy], logger=quiet,
                          handler_args={"auto_decompress": False, "logger": quiet})
    app[BOOTH] = booth
    app[PUBLIC_HOST] = public
    app[BUILD_ID_KEY] = build_id
    app.cleanup_ctx.append(booth.lifecycle)
    for path in ("", "qr.png", "health", *STATIC):
        app.router.add_get("/" + path, asset)
    app.router.add_get(r"/assets/{asset:[a-zA-Z0-9_/-]+\.(?:svg|gif|png|webp|css|json)}", asset)
    app.router.add_get(r"/samples/{sample:[a-zA-Z0-9_-]+\.(?:json|webp|jpg)}", asset)
    app.router.add_get("/api/config", config)
    app.router.add_post("/api/model", switch_model_view)
    app.router.add_get("/api/status", status_view)
    app.router.add_get("/api/stats", public_stats_view)
    app.router.add_post("/api/event", record_event_view)
    app.router.add_get("/api/admin/stats", admin_stats_view)
    app.router.add_post("/api/jobs", booth.upload)
    app.router.add_get("/api/jobs/{id}", booth.lookup)
    app.router.add_delete("/api/jobs/{id}", booth.lookup)
    app.router.add_get("/api/jobs/{id}/preview.jpg", booth.lookup)
    community.mount(
        app,
        client_ip=_client_ip,
        mask_ip=_mask_ip,
        error=error,
        community_db=community_db_path,
        feedback_db=Path(feedback_db) if feedback_db is not None else BUILD / "color_event_feedback" / "feedback.sqlite3",
        feedback_images=Path(feedback_images) if feedback_images is not None else BUILD / "color_event_feedback" / "images",
        allow_original_preview=allow_original_preview,
        review_public=review_public,
    )
    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=17637)
    args = parser.parse_args()
    web.run_app(create_app(host=args.host, port=args.port), host=args.host, port=args.port,
                access_log=None, print=None)
