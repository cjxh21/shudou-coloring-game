"""One-image VibeToken client and opt-in COLOR_EVENT_REDRAW adapter."""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import random
import re
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image, ImageOps

API = "https://vibetoken.cn/v1"
JOBS = API + "/images/generations"
MODEL = "bytedance/seedream-5.0-flash"
MAX_PRICE = Decimal("0.1200")
MEDIA_HOSTS = {"media.vibetoken.cn", "vibetoken-media.oss-cn-beijing.aliyuncs.com"}
SIZES = ("1K", "1.5K", "2K")
RATIOS = ("1:1", "4:3", "3:4", "16:9", "9:16", "3:2", "2:3", "21:9")

# Stay safely under VibeToken's default 20 req / 10s rate limit across concurrent workers.
_RATE_MAX_CALLS = 16
_RATE_WINDOW = 10.0
_RATE_LOCK = threading.Lock()
_RATE_TIMESTAMPS: deque[float] = deque()

# Optional price-catalog cache (enabled by server via COLOR_PRICE_CACHE_TTL=600).
_PRICE_LOCK = threading.Lock()
_PRICE_CACHE: dict[tuple[str, str], tuple[float, Decimal]] = {}


class VibeError(RuntimeError):
    """Safe to report without disclosing provider payloads."""


def _generation_failure(job: dict) -> VibeError:
    """Only fixed labels may reach the CLI or the upload service log."""
    state = job.get("status")
    if state not in ("failed", "cancelled", "canceled", "expired", "rejected", "timeout"):
        state = "unknown"
    fields = ("error", "message", "fail_reason", "reason", "code")
    text = " ".join(str(job.get(k, "")) for k in fields).lower()
    for label, markers in (
        ("content_policy", ("safety", "policy", "audit", "sensitive", "copyright", "nsfw",
                            "violat", "review", "blocked", "审核", "敏感", "违规", "版权")),
        ("rate_limit", ("rate limit", "rate_limit", "too many requests", "限流")),
        ("timeout", ("timeout", "timed out", "超时")),
        ("unavailable", ("unavailable", "overloaded", "繁忙")),
    ):
        if any(word in text for word in markers):
            return VibeError(f"Generation did not succeed (status={state}, reason={label}).")
    return VibeError(f"Generation did not succeed (status={state}).")


@dataclass(frozen=True)
class Result:
    request_id: str
    cost: Decimal | None
    dimensions: tuple[int, int]


def _clear_caches() -> None:
    with _PRICE_LOCK:
        _PRICE_CACHE.clear()
    with _RATE_LOCK:
        _RATE_TIMESTAMPS.clear()


def _wait_rate_slot(deadline: float) -> None:
    """Global sliding-window limiter: at most _RATE_MAX_CALLS per _RATE_WINDOW seconds."""
    while True:
        wait_for = 0.0
        with _RATE_LOCK:
            now = time.monotonic()
            while _RATE_TIMESTAMPS and now - _RATE_TIMESTAMPS[0] >= _RATE_WINDOW:
                _RATE_TIMESTAMPS.popleft()
            if len(_RATE_TIMESTAMPS) < _RATE_MAX_CALLS:
                _RATE_TIMESTAMPS.append(now)
                return
            wait_for = _RATE_WINDOW - (now - _RATE_TIMESTAMPS[0]) + 0.05
        remaining = deadline - time.monotonic()
        if remaining <= 0 or wait_for >= remaining:
            raise VibeError("Timed out waiting for VibeToken rate limit slot.")
        time.sleep(min(wait_for, remaining))


def _windows_key(store: Path) -> str:
    """Read the current user's ConvertFrom-SecureString (DPAPI) format."""
    import ctypes as ct

    class Blob(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("data", ct.c_void_p)]

    raw = bytes.fromhex(store.read_text(encoding="ascii").strip())
    buffer = ct.create_string_buffer(raw)
    source = Blob(len(raw), ct.addressof(buffer))
    result = Blob()
    # CRYPTPROTECT_UI_FORBIDDEN prevents prompts in a background process.
    if not ct.windll.crypt32.CryptUnprotectData(
        ct.byref(source), None, None, None, None, 1, ct.byref(result)
    ):
        raise VibeError("Cannot open Windows key. Run set_vibetoken_key.ps1 again.")
    try:
        return ct.string_at(result.data, result.size).decode("utf-16-le").strip()
    finally:
        ct.memset(result.data, 0, result.size)
        ct.windll.kernel32.LocalFree(ct.c_void_p(result.data))


def _key() -> str:
    key = os.getenv("VIBETOKEN_API_KEY", "").strip()
    if not key and os.name == "nt" and os.getenv("LOCALAPPDATA"):
        store = Path(os.environ["LOCALAPPDATA"]) / "minigame-ios/vibetoken.dpapi"
        if store.is_file():
            key = _windows_key(store)
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise VibeError("Set VIBETOKEN_API_KEY or run set_vibetoken_key.ps1.")
    return key


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = build_opener(_NoRedirect)


def _retry_delay(exc: HTTPError, attempt: int) -> float:
    retry_after = exc.headers.get("Retry-After") if exc.headers else None
    if retry_after:
        try:
            return max(1.0, min(15.0, float(retry_after.strip())))
        except ValueError:
            pass
    return min(12.0, (2.0 ** attempt) + random.uniform(0.2, 0.8))


def _request(url, *, headers, body=None, timeout, limit):
    deadline = time.monotonic() + timeout
    is_api = url.startswith(API)
    for attempt in range(4):
        if is_api:
            _wait_rate_slot(deadline)
        rem = deadline - time.monotonic()
        if rem <= 0:
            raise VibeError("Timed out. Recover with the original request ID.")
        req = Request(url, data=body, headers=headers)
        try:
            with _OPENER.open(req, timeout=rem) as response:
                data = response.read(limit + 1)
        except HTTPError as exc:
            if exc.code == 429 and attempt < 3:
                delay = _retry_delay(exc, attempt)
                rem_after = deadline - time.monotonic()
                if rem_after > delay + 0.5:
                    time.sleep(delay)
                    continue
            raise VibeError(f"VibeToken HTTP {exc.code}") from None
        except (URLError, OSError):
            raise VibeError("Network error. Check the original request ID before retrying.") from None
        if len(data) > limit:
            raise VibeError("Response too large.")
        return data
    raise VibeError("VibeToken HTTP 429")


def _price(catalog: dict) -> Decimal:
    for row in catalog.get("data") or []:
        if row.get("id") == MODEL:
            pricing = row.get("pricing") or {}
            try:
                price = Decimal(str(pricing.get("per_generation")))
            except InvalidOperation:
                break
            if pricing.get("unit") == "generation" and price.is_finite() and 0 <= price <= MAX_PRICE:
                return price
    raise VibeError(f"Price unavailable or above CNY {MAX_PRICE} per image. No job submitted.")


def _reference(path: Path) -> str:
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Reference exceeds 8 MiB.")
    with Image.open(path, formats=["JPEG", "PNG", "WEBP"]) as photo:
        if photo.width * photo.height > 24_000_000:
            raise ValueError("Reference exceeds 24 MP.")
        image = ImageOps.exif_transpose(photo)
        image.thumbnail((2048, 2048))
        # Omit filename, camera metadata and GPS. Prefer compact JPEG for opaque photos.
        has_alpha = image.has_transparency_data
        image = image.convert("RGBA" if has_alpha else "RGB")
        image.info.clear()
        buffer = io.BytesIO()
        if has_alpha:
            image.save(buffer, format="PNG")
            mime = "image/png"
        else:
            image.save(buffer, format="JPEG", quality=92)
            mime = "image/jpeg"
    if buffer.tell() > 6 * 1024 * 1024:
        raise ValueError("Reference too large for inline upload. Use a smaller image.")
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _save(data: bytes, dest: Path) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as picture:
            if picture.width * picture.height > 16_000_000 or picture.is_animated:
                raise VibeError("Unexpected output image.")
            image = picture.convert("RGB")
            image.info.clear()
    except (OSError, Image.DecompressionBombError):
        raise VibeError("Invalid generated image.") from None
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as temp:
        image.save(temp, format="PNG")
        temp.close()
        Path(temp.name).replace(dest)
    return image.size


def _verify_media_url(url: str) -> None:
    if not isinstance(url, str):
        raise VibeError("Unexpected image origin.")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in MEDIA_HOSTS
            or parsed.port is not None or parsed.username is not None or parsed.password is not None):
        raise VibeError("Unexpected image origin.")


def generate(prompt: str, dest: Path, *, reference: Path | None = None, size="2K",
             aspect_ratio="auto", timeout=240, request_id=None, resume=False) -> Result:
    """Submit once or recover an existing job. Never retry with a different ID."""
    if not resume and not 1 <= len(prompt.strip()) <= 2000:
        raise ValueError("Prompt must contain 1–2000 characters.")
    if size not in SIZES or aspect_ratio not in ("auto", *RATIOS) or not 1 <= timeout <= 600:
        raise ValueError("Invalid size, aspect ratio or timeout.")
    if resume and not request_id:
        raise ValueError("Recovery needs the original request ID.")
    request_id = str(uuid.UUID(request_id)) if request_id else str(uuid.uuid4())
    if dest.suffix.lower() != ".png" or dest.exists():
        raise ValueError("Choose a new .png output path.")
    auth = {"Authorization": "Bearer " + _key()}
    dest.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    poll_interval = max(1.0, min(10.0, float(os.getenv("COLOR_VIBETOKEN_POLL_SECONDS", "3.5"))))
    price_cache_ttl = max(0.0, float(os.getenv("COLOR_PRICE_CACHE_TTL", "0")))

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise VibeError("Timed out. Recover with the original request ID.")
        return seconds

    def api(url, *, headers=auth, body=None):
        raw = _request(url, headers=headers, body=body, timeout=remaining(), limit=4 * 1024 * 1024)
        try:
            reply = json.loads(raw, parse_float=Decimal)
        except (ValueError, UnicodeError):
            raise VibeError("Invalid VibeToken response.") from None
        if not isinstance(reply, dict):
            raise VibeError("Unexpected VibeToken response.")
        return reply

    def ensure_price() -> Decimal:
        cache_key = (API, MODEL)
        if price_cache_ttl > 0:
            with _PRICE_LOCK:
                cached = _PRICE_CACHE.get(cache_key)
                if cached and time.monotonic() < cached[0]:
                    return cached[1]
            # Lock around catalog fetch to prevent thundering herd on cache expiry.
            with _PRICE_LOCK:
                cached = _PRICE_CACHE.get(cache_key)
                if cached and time.monotonic() < cached[0]:
                    return cached[1]
                price = _price(api(API + "/models", headers={}))
                _PRICE_CACHE[cache_key] = (time.monotonic() + price_cache_ttl, price)
                return price
        return _price(api(API + "/models", headers={}))

    if resume:
        job = api(f"{JOBS}?client_request_id={request_id}")
    else:
        payload = {"model": MODEL, "prompt": prompt.strip(), "size": size,
                   "aspect_ratio": aspect_ratio, "output_format": "png"}
        if reference is not None:
            payload["image_urls"] = [_reference(reference)]
        ensure_price()
        job = api(JOBS, body=json.dumps(payload).encode(),
                  headers={**auth, "Content-Type": "application/json", "Idempotency-Key": request_id})
    job_id = job.get("id")
    if not isinstance(job_id, str) or not re.fullmatch(r"[\w-]{1,128}", job_id, re.ASCII):
        raise VibeError("Missing or invalid generation ID.")
    while job.get("status") in ("pending", "queued", "processing", "running"):
        time.sleep(min(poll_interval, remaining()))
        job = api(f"{JOBS}/{job_id}")
    if job.get("status") != "success" or job.get("id") != job_id:
        raise _generation_failure(job)
    items = job.get("data")
    if not isinstance(items, list) or len(items) != 1 or not isinstance(items[0], dict):
        raise VibeError("Expected one generated image.")
    url = items[0].get("url", "")
    _verify_media_url(url)
    cost = (job.get("usage") or {}).get("cost")
    data = _request(url, headers={}, timeout=remaining(), limit=24 * 1024 * 1024)
    return Result(request_id, Decimal(str(cost)) if cost is not None else None, _save(data, dest))


def fidelity_upload() -> bool:
    """Keep explicit legacy engines and custom prompts on their existing routes."""
    explicit = os.getenv("COLOR_EVENT_VECTORIZER")
    if explicit:
        return explicit == "tool.svg_s2e.fidelity_game:build_level"
    return "COLOR_PROMPT_FILE" not in os.environ


def outline_free() -> bool:
    """Both Seedream presets produce closed, outline-free shapes."""
    explicit = os.getenv("COLOR_EVENT_VECTORIZER")
    return fidelity_upload() or explicit == "tool.svg_s2e.flat_game:build_level"


def redraw_options(source: Path) -> dict:
    """Read the prompt matched to this upload engine without changing the gallery."""
    default = "prompt_seedream_flat.txt" if outline_free() else "prompt_seedream.txt"
    if fidelity_upload():
        default = "prompt_seedream_fidelity.txt"
    prompt_path = Path(os.getenv("COLOR_PROMPT_FILE", Path(__file__).with_name(default)))
    prompt = prompt_path.read_text(encoding="utf-8-sig").replace("<Picture 1>", "the reference photo")
    with Image.open(source) as photo:
        def distance(ratio):
            w, h = map(int, ratio.split(":"))
            return abs(math.log(photo.width * h / (photo.height * w)))
        aspect = min(RATIOS, key=distance)
    return dict(prompt=prompt, reference=source, aspect_ratio=aspect,
                size=os.getenv("COLOR_SEEDREAM_SIZE", "1K"),
                timeout=int(os.getenv("COLOR_REDRAW_TIMEOUT", "240")))


def redraw(source: Path, dest: Path) -> None:
    """Only send photos that the uploader has approved for cloud processing."""
    if os.getenv("COLOR_REDRAW_ENABLED", "1") != "1" or os.getenv("COLOR_ALLOW_CLOUD") != "1":
        raise VibeError("Cloud redraw disabled.")
    generate(dest=dest, **redraw_options(source))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt")
    mode.add_argument("--prompt-file", type=Path)
    mode.add_argument("--resume", metavar="REQUEST_ID", help="Retrieve a prior job without a POST")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--size", choices=SIZES, default="2K")
    parser.add_argument("--aspect-ratio", choices=("auto", *RATIOS), default="auto")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    try:
        prompt = args.prompt_file.read_text(encoding="utf-8-sig") if args.prompt_file else args.prompt
        rid = str(uuid.UUID(args.resume)) if args.resume else str(uuid.uuid4())
        print(f"request_id={rid}", flush=True)
        start = time.monotonic()
        result = generate(prompt or "", args.out, reference=args.reference, size=args.size,
                          aspect_ratio=args.aspect_ratio, timeout=args.timeout, request_id=rid,
                          resume=args.resume is not None)
        w, h = result.dimensions
        cost = f"{result.cost:.4f}" if result.cost is not None else "pending"
        print(f"{MODEL} {w}x{h} cost_CNY={cost} elapsed={time.monotonic()-start:.1f}s")
        print(args.out)
        return 0
    except (ValueError, VibeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
