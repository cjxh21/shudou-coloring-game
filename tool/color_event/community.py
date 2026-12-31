"""Persistent public shared gallery and anytime feedback collector.

New shares discard source photographs before review and storage. Only test
servers with allow_original_preview=True can read the legacy photo column.
Public shares and comments require approval. Private feedback stays local.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import html
import io
import json
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
from collections import deque
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

_DEPS_DIR = Path(__file__).resolve().parents[2] / "build" / "color_event_deps"
if str(_DEPS_DIR) not in sys.path:
    sys.path.insert(0, str(_DEPS_DIR))

from aiohttp import web
from PIL import Image, ImageOps

if __package__:
    from . import vectorizer
else:
    import vectorizer


SHARED_LIST_LIMIT = 60
SHARED_TITLE_MIN = 1
SHARED_TITLE_MAX = 30
SHARED_AUTHOR_MAX = 20
ANONYMOUS_AUTHOR = "匿名小伙伴"
SHARED_LEVEL_MAX_BYTES = vectorizer.SHARED_LEVEL_MAX_BYTES
SHARED_THUMB_MAX_SIDE = 480
SHARED_THUMB_MAX_BYTES = 6 * 1024 * 1024
SHARED_REDRAW_MAX_SIDE = 1280
SHARED_REDRAW_MAX_BYTES = 4 * 1024 * 1024
SHARED_IP_PER_MIN = 10

LIKE_IP_PER_MIN = 60
MAX_LIKES_PER_IP_PER_WORK = 5
VOTER_COOKIE_NAME = "shudou_vid"
COMMENT_LIST_LIMIT = 50
COMMENT_AUTHOR_MAX = 16
COMMENT_TEXT_MIN = 1
COMMENT_TEXT_MAX = 120
COMMENT_IP_PER_MIN = 5
COMMENT_ID_RE = re.compile(r"^cm-[a-zA-Z0-9_-]{8,64}$")

FEEDBACK_TEXT_MAX = 2000
FEEDBACK_IMAGE_MAX_BYTES = 6 * 1024 * 1024
FEEDBACK_IMAGE_MAX_SIDE = 1600
FEEDBACK_IP_PER_MIN = 20
FEEDBACK_CATEGORIES = frozenset({"bad_art", "ui_bug", "wait_issue", "other"})
FEEDBACK_LIST_LIMIT = 500
FEEDBACK_ID_RE = re.compile(r"^fb-[a-zA-Z0-9_-]{8,64}$")
SHARED_ID_RE = re.compile(r"^sh-[a-zA-Z0-9_-]{8,64}$")

MAX_PIXELS = 24_000_000
MAX_SIDE = 12_000
DATA_URL_RE = re.compile(r"^data:image/(jpeg|jpg|png|webp);base64,([A-Za-z0-9+/=\s]+)$", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_TEXT_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+")

_PUBLIC_LEVEL_KEYS = (
    "version",
    "width",
    "height",
    "hasInk",
    "svg",
    "palette",
    "regions",
    "autoRegions",
    "meta",
)

COMMUNITY_STORE = web.AppKey("community_store", "CommunityStore")


def _utc_now() -> tuple[str, float]:
    ts = time.time()
    iso = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return iso, ts


def _clean_text(value: object, *, max_len: int) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Expected string")
    return value.strip()[:max_len]


def _ua_summary(request: web.Request) -> str:
    raw = request.headers.get("User-Agent", "")
    cleaned = _CONTROL_RE.sub(" ", raw).strip()
    return cleaned[:160]


def _decode_data_url(data_url: str, *, max_bytes: int) -> tuple[bytes, str]:
    if not isinstance(data_url, str):
        raise ValueError("Invalid image data URL")
    match = DATA_URL_RE.match(data_url.strip())
    if not match:
        raise ValueError("Only JPEG, PNG, or WebP base64 data URLs are supported")
    fmt_raw = match.group(1).lower()
    fmt = "JPEG" if fmt_raw in ("jpg", "jpeg") else fmt_raw.upper()
    b64_payload = "".join(match.group(2).split())
    # Quick upper-bound check before allocating decoded bytes.
    if (len(b64_payload) * 3) // 4 > max_bytes + 4:
        raise web.HTTPRequestEntityTooLarge(max_bytes, (len(b64_payload) * 3) // 4)
    try:
        raw = base64.b64decode(b64_payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload") from exc
    if not raw:
        raise ValueError("Empty image payload")
    if len(raw) > max_bytes:
        raise web.HTTPRequestEntityTooLarge(max_bytes, len(raw))
    return raw, fmt


def _reencode_jpeg(data_url: str, *, max_bytes: int, max_side: int, quality: int) -> bytes:
    raw, expected_fmt = _decode_data_url(data_url, max_bytes=max_bytes)
    with Image.open(io.BytesIO(raw), formats=[expected_fmt]) as img:
        if img.width * img.height > MAX_PIXELS or max(img.width, img.height) > MAX_SIDE:
            raise web.HTTPRequestEntityTooLarge(MAX_PIXELS, img.width * img.height)
        if getattr(img, "is_animated", False):
            raise ValueError("Animated images are not supported")
        img = ImageOps.exif_transpose(img)
        if "A" in img.getbands() or "transparency" in img.info:
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, "white")
            bg.paste(rgba, mask=rgba.getchannel("A"))
            img = bg
        else:
            img = img.convert("RGB")
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        img.info.clear()
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=quality)
        return out.getvalue()


def _sanitize_thumb_data_url(data_url: str) -> str:
    jpg = _reencode_jpeg(
        data_url,
        max_bytes=SHARED_THUMB_MAX_BYTES,
        max_side=SHARED_THUMB_MAX_SIDE,
        quality=80,
    )
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def _sanitize_redraw_data_url(data_url: str) -> str:
    jpg = _reencode_jpeg(
        data_url,
        max_bytes=SHARED_REDRAW_MAX_BYTES,
        max_side=SHARED_REDRAW_MAX_SIDE,
        quality=85,
    )
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")


def _without_photos(fields: dict) -> dict:
    """JSON object hook: discard legacy photo fields at every nesting depth."""
    for key in tuple(fields):
        if key.lower() in ("photodataurl", "originaldataurl", "photo_data_url", "original_data_url"):
            del fields[key]
    return fields


def _load_share(raw: str) -> object:
    return json.loads(raw, object_hook=_without_photos)


def _sanitize_level(level: object) -> tuple[dict, bytes]:
    if not isinstance(level, dict):
        raise ValueError("Expected level object")
    public_level: dict = {}
    for key in _PUBLIC_LEVEL_KEYS:
        if key == "autoRegions":
            public_level[key] = level.get(key, [])
        elif key == "meta":
            raw_meta = level.get("meta")
            public_level[key] = raw_meta if isinstance(raw_meta, dict) else {}
        elif key == "hasInk":
            public_level[key] = bool(level.get(key, False))
        elif key in level:
            public_level[key] = level[key]
    if "sourceSvg" in level and level["sourceSvg"] is not None:
        public_level["sourceSvg"] = level["sourceSvg"]

    # Reject oversized payloads before running XML/contract validation.
    pre_raw = json.dumps(public_level, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(pre_raw) > SHARED_LEVEL_MAX_BYTES:
        raise web.HTTPRequestEntityTooLarge(SHARED_LEVEL_MAX_BYTES, len(pre_raw))

    validated = vectorizer.validate_level(public_level)
    raw = json.dumps(validated, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > SHARED_LEVEL_MAX_BYTES:
        raise web.HTTPRequestEntityTooLarge(SHARED_LEVEL_MAX_BYTES, len(raw))
    return validated, raw


class _RateLimiter:
    def __init__(self, limit_per_min: int):
        self.limit = limit_per_min
        self._hits: deque[tuple[float, str]] = deque()

    def allow(self, ip: str) -> bool:
        now = time.monotonic()
        while self._hits and now - self._hits[0][0] > 60.0:
            self._hits.popleft()
        if sum(addr == ip for _, addr in self._hits) >= self.limit:
            return False
        self._hits.append((now, ip))
        return True


def _load_or_create_voter_secret(secret_path: Path) -> bytes:
    env_secret = os.getenv("COLOR_VOTER_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    try:
        if secret_path.is_file():
            data = secret_path.read_bytes().strip()
            if len(data) >= 32:
                return data
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        generated = secrets.token_hex(32).encode("ascii")
        secret_path.write_bytes(generated)
        return generated
    except OSError:
        return secrets.token_bytes(32)


def _sign_voter_id(secret: bytes, voter_id: str) -> str:
    sig = hmac.new(secret, voter_id.encode("ascii"), hashlib.sha256).hexdigest()[:32]
    return f"{voter_id}.{sig}"


def _verify_voter_cookie(secret: bytes, cookie_val: str) -> str | None:
    if not cookie_val or "." not in cookie_val:
        return None
    voter_id, sig = cookie_val.split(".", 1)
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,48}", voter_id):
        return None
    expected = hmac.new(secret, voter_id.encode("ascii"), hashlib.sha256).hexdigest()[:32]
    if not secrets.compare_digest(sig, expected):
        return None
    return voter_id


def _hash_with_secret(secret: bytes, namespace: str, value: str) -> str:
    return hmac.new(secret, f"{namespace}|{value}".encode("utf-8"), hashlib.sha256).hexdigest()


def _voter_hash(client_ip: str, client_token: str = "") -> str:
    tok = _CONTROL_RE.sub("", (client_token or "")).strip()[:128]
    raw = f"{client_ip}|{tok}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_voter(request: web.Request, *, store: "CommunityStore", client_ip_fn) -> tuple[str, str, bool]:
    """Return (voter_hash, ip_hash, has_valid_cookie).

    Never trusts client-supplied X-Client-Token for voter uniqueness: only a
    server-signed HttpOnly cookie (shudou_vid) differentiates multiple devices
    behind the same IP; cookieless requests fall back to the salted IP hash.
    """
    ip = client_ip_fn(request)
    ip_hash = _hash_with_secret(store.voter_secret, "ip", ip)
    raw_cookie = request.cookies.get(VOTER_COOKIE_NAME, "")
    vid = _verify_voter_cookie(store.voter_secret, raw_cookie)
    if vid:
        return _hash_with_secret(store.voter_secret, "vid", vid), ip_hash, True
    return ip_hash, ip_hash, False


def _set_voter_cookie(request: web.Request, response: web.StreamResponse, secret: bytes) -> str:
    voter_id = secrets.token_urlsafe(18)
    signed = _sign_voter_id(secret, voter_id)
    is_https = request.scheme == "https" or request.headers.get("X-Forwarded-Proto", "").lower() == "https"
    response.set_cookie(
        VOTER_COOKIE_NAME,
        signed,
        max_age=365 * 24 * 3600,
        path="/api/shared",
        httponly=True,
        samesite="Lax",
        secure=is_https,
    )
    return signed


class CommunityStore:
    """Thread-safe SQLite (WAL) persistence for shared gallery & feedback."""

    def __init__(self, community_db: Path, feedback_db: Path, feedback_images_dir: Path):
        self.community_db = Path(community_db)
        self.feedback_db = Path(feedback_db)
        self.feedback_images_dir = Path(feedback_images_dir)
        self.voter_secret = _load_or_create_voter_secret(self.community_db.parent / ".voter_secret")
        self._community_lock = threading.Lock()
        self._feedback_lock = threading.Lock()
        self.shared_limiter = _RateLimiter(SHARED_IP_PER_MIN)
        self.like_limiter = _RateLimiter(LIKE_IP_PER_MIN)
        self.comment_limiter = _RateLimiter(COMMENT_IP_PER_MIN)
        self.feedback_limiter = _RateLimiter(FEEDBACK_IP_PER_MIN)
        self._init_dbs()

    def _init_dbs(self) -> None:
        self.community_db.parent.mkdir(parents=True, exist_ok=True)
        with self._open_community() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS shared_levels (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    author TEXT NOT NULL,
                    thumb_data_url TEXT NOT NULL,
                    redraw_data_url TEXT NOT NULL DEFAULT '',
                    original_data_url TEXT NOT NULL DEFAULT '',
                    region_count INTEGER NOT NULL,
                    color_count INTEGER NOT NULL,
                    level_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    is_anonymous INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cols = {
                row["name"]
                for row in db.execute("PRAGMA table_info(shared_levels)").fetchall()
            }
            if "is_anonymous" not in cols:
                db.execute(
                    "ALTER TABLE shared_levels ADD COLUMN is_anonymous INTEGER NOT NULL DEFAULT 0"
                )
            if "redraw_data_url" not in cols:
                db.execute(
                    "ALTER TABLE shared_levels ADD COLUMN redraw_data_url TEXT NOT NULL DEFAULT ''"
                )
            if "original_data_url" not in cols:
                db.execute(
                    "ALTER TABLE shared_levels ADD COLUMN original_data_url TEXT NOT NULL DEFAULT ''"
                )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_shared_created ON shared_levels (created_ts DESC, id DESC)"
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS shared_likes (
                    shared_id TEXT NOT NULL,
                    voter_hash TEXT NOT NULL,
                    ip_hash TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL,
                    PRIMARY KEY (shared_id, voter_hash)
                )
                """
            )
            like_cols = {
                row["name"]
                for row in db.execute("PRAGMA table_info(shared_likes)").fetchall()
            }
            if "ip_hash" not in like_cols:
                db.execute(
                    "ALTER TABLE shared_likes ADD COLUMN ip_hash TEXT NOT NULL DEFAULT ''"
                )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_shared_likes_shared ON shared_likes (shared_id)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_shared_likes_ip ON shared_likes (shared_id, ip_hash)"
            )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS shared_comments (
                    id TEXT PRIMARY KEY,
                    shared_id TEXT NOT NULL,
                    author TEXT NOT NULL,
                    is_anonymous INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    ip_masked TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    created_ts REAL NOT NULL
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_shared_comments_shared ON shared_comments (shared_id, created_ts DESC, id DESC)"
            )

        self.feedback_db.parent.mkdir(parents=True, exist_ok=True)
        self.feedback_images_dir.mkdir(parents=True, exist_ok=True)
        with self._open_feedback() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    text TEXT NOT NULL,
                    has_image INTEGER NOT NULL,
                    page TEXT NOT NULL,
                    job_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    ip_masked TEXT NOT NULL,
                    ua_summary TEXT NOT NULL,
                    saved_at TEXT NOT NULL,
                    saved_ts REAL NOT NULL
                )
                """
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_saved ON feedback (saved_ts DESC, id DESC)"
            )

    @contextmanager
    def _open_community(self):
        with self._community_lock, closing(sqlite3.connect(self.community_db, timeout=5.0)) as db, db:
            db.execute("PRAGMA busy_timeout=5000")
            db.row_factory = sqlite3.Row
            yield db

    @contextmanager
    def _open_feedback(self):
        with self._feedback_lock, closing(sqlite3.connect(self.feedback_db, timeout=5.0)) as db, db:
            db.execute("PRAGMA busy_timeout=5000")
            db.row_factory = sqlite3.Row
            yield db

    def list_shared(
        self,
        limit: int = SHARED_LIST_LIMIT,
        *,
        sort: str = "latest",
        voter_hash: str = "",
    ) -> list[dict]:
        order_sql = (
            "likes_count DESC, comments_count DESC, s.created_ts DESC, s.id DESC"
            if sort == "hot"
            else "s.created_ts DESC, s.id DESC"
        )
        with self._open_community() as db:
            rows = db.execute(
                f"""
                SELECT
                    s.id,
                    s.title,
                    s.author,
                    s.thumb_data_url,
                    s.region_count,
                    s.color_count,
                    s.created_at,
                    COALESCE(l.cnt, 0) AS likes_count,
                    COALESCE(c.cnt, 0) AS comments_count,
                    CASE WHEN me.voter_hash IS NOT NULL THEN 1 ELSE 0 END AS liked_by_me
                FROM shared_levels s
                LEFT JOIN (
                    SELECT shared_id, COUNT(*) AS cnt
                    FROM shared_likes
                    GROUP BY shared_id
                ) l ON l.shared_id = s.id
                LEFT JOIN (
                    SELECT shared_id, COUNT(*) AS cnt
                    FROM shared_comments
                    GROUP BY shared_id
                ) c ON c.shared_id = s.id
                LEFT JOIN shared_likes me
                    ON me.shared_id = s.id AND me.voter_hash = ?
                ORDER BY {order_sql}
                LIMIT ?
                """,
                (voter_hash, min(max(1, int(limit)), SHARED_LIST_LIMIT)),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "author": row["author"],
                "thumbDataUrl": row["thumb_data_url"],
                "regionCount": row["region_count"],
                "colorCount": row["color_count"],
                "createdAt": row["created_at"],
                "likesCount": int(row["likes_count"]),
                "commentsCount": int(row["comments_count"]),
                "likedByMe": bool(row["liked_by_me"]),
            }
            for row in rows
        ]

    def get_shared(self, item_id: str, *, include_original: bool = False) -> dict | None:
        with self._open_community() as db:
            if include_original:
                row = db.execute(
                    """
                    SELECT id, title, author, thumb_data_url, redraw_data_url, original_data_url, level_json
                    FROM shared_levels
                    WHERE id = ?
                    """,
                    (item_id,),
                ).fetchone()
            else:
                row = db.execute(
                    """
                    SELECT id, title, author, thumb_data_url, redraw_data_url, level_json
                    FROM shared_levels
                    WHERE id = ?
                    """,
                    (item_id,),
                ).fetchone()
        if not row:
            return None
        result = {
            "id": row["id"],
            "title": row["title"],
            "author": row["author"],
            "thumbDataUrl": row["thumb_data_url"],
            "redrawDataUrl": row["redraw_data_url"] or "",
            "level": _load_share(row["level_json"]),
        }
        if include_original:
            result["originalDataUrl"] = row["original_data_url"] or ""
        return result

    def save_shared(
        self,
        *,
        title: str,
        author: str,
        thumb_data_url: str,
        level_json: str,
        region_count: int,
        color_count: int,
        is_anonymous: bool = False,
        redraw_data_url: str = "",
    ) -> dict:
        item_id = f"sh-{secrets.token_urlsafe(12)}"
        created_at, created_ts = _utc_now()
        with self._open_community() as db:
            db.execute(
                """
                INSERT INTO shared_levels (
                    id, title, author, thumb_data_url, redraw_data_url,
                    region_count, color_count, level_json, created_at, created_ts, is_anonymous
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    title,
                    author,
                    thumb_data_url,
                    redraw_data_url,
                    region_count,
                    color_count,
                    level_json,
                    created_at,
                    created_ts,
                    1 if is_anonymous else 0,
                ),
            )
        return {
            "id": item_id,
            "title": title,
            "author": author,
            "regionCount": region_count,
            "colorCount": color_count,
            "createdAt": created_at,
        }

    def has_shared(self, item_id: str) -> bool:
        with self._open_community() as db:
            return db.execute("SELECT 1 FROM shared_levels WHERE id = ?", (item_id,)).fetchone() is not None

    def delete_shared(self, item_id: str) -> bool:
        with self._open_community() as db:
            cur = db.execute("DELETE FROM shared_levels WHERE id = ?", (item_id,))
            if cur.rowcount == 1:
                db.execute("DELETE FROM shared_likes WHERE shared_id = ?", (item_id,))
                db.execute("DELETE FROM shared_comments WHERE shared_id = ?", (item_id,))
                return True
            return False

    def toggle_like(
        self,
        item_id: str,
        voter_hash: str,
        *,
        ip_hash: str = "",
        max_likes_per_ip: int = MAX_LIKES_PER_IP_PER_WORK,
    ) -> dict | None:
        _, created_ts = _utc_now()
        with self._open_community() as db:
            exists = db.execute(
                "SELECT 1 FROM shared_levels WHERE id = ?", (item_id,)
            ).fetchone()
            if not exists:
                return None
            existing = db.execute(
                "SELECT 1 FROM shared_likes WHERE shared_id = ? AND voter_hash = ?",
                (item_id, voter_hash),
            ).fetchone()
            if existing:
                db.execute(
                    "DELETE FROM shared_likes WHERE shared_id = ? AND voter_hash = ?",
                    (item_id, voter_hash),
                )
                liked = False
            else:
                if ip_hash and max_likes_per_ip > 0:
                    (ip_count,) = db.execute(
                        "SELECT COUNT(*) FROM shared_likes WHERE shared_id = ? AND ip_hash = ?",
                        (item_id, ip_hash),
                    ).fetchone()
                    if int(ip_count) >= max_likes_per_ip:
                        return {"ipLimitExceeded": True}
                db.execute(
                    "INSERT OR IGNORE INTO shared_likes (shared_id, voter_hash, ip_hash, created_ts) VALUES (?, ?, ?, ?)",
                    (item_id, voter_hash, ip_hash, created_ts),
                )
                liked = True
            (count,) = db.execute(
                "SELECT COUNT(*) FROM shared_likes WHERE shared_id = ?",
                (item_id,),
            ).fetchone()
        return {"liked": liked, "likesCount": int(count)}

    def list_comments(
        self,
        item_id: str,
        limit: int = COMMENT_LIST_LIMIT,
        *,
        with_total: bool = False,
    ) -> list[dict] | tuple[list[dict], int] | None:
        with self._open_community() as db:
            exists = db.execute(
                "SELECT 1 FROM shared_levels WHERE id = ?", (item_id,)
            ).fetchone()
            if not exists:
                return None
            (total_count,) = db.execute(
                "SELECT COUNT(*) FROM shared_comments WHERE shared_id = ?",
                (item_id,),
            ).fetchone()
            rows = db.execute(
                """
                SELECT id, author, is_anonymous, text, created_at
                FROM shared_comments
                WHERE shared_id = ?
                ORDER BY created_ts DESC, id DESC
                LIMIT ?
                """,
                (item_id, min(max(1, int(limit)), COMMENT_LIST_LIMIT)),
            ).fetchall()
        items = [
            {
                "id": row["id"],
                "author": row["author"],
                "isAnonymous": bool(row["is_anonymous"]),
                "text": row["text"],
                "createdAt": row["created_at"],
            }
            for row in rows
        ]
        if with_total:
            return items, int(total_count)
        return items

    def add_comment(
        self,
        *,
        item_id: str,
        author: str,
        is_anonymous: bool,
        text: str,
        ip_masked: str,
    ) -> dict | None:
        cid = f"cm-{secrets.token_urlsafe(12)}"
        created_at, created_ts = _utc_now()
        with self._open_community() as db:
            exists = db.execute(
                "SELECT 1 FROM shared_levels WHERE id = ?", (item_id,)
            ).fetchone()
            if not exists:
                return None
            db.execute(
                """
                INSERT INTO shared_comments (
                    id, shared_id, author, is_anonymous, text, ip_masked, created_at, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid,
                    item_id,
                    author,
                    1 if is_anonymous else 0,
                    text,
                    ip_masked,
                    created_at,
                    created_ts,
                ),
            )
        return {
            "id": cid,
            "author": author,
            "isAnonymous": bool(is_anonymous),
            "text": text,
            "createdAt": created_at,
        }

    def delete_comment(self, item_id: str, cid: str) -> bool:
        with self._open_community() as db:
            cur = db.execute(
                "DELETE FROM shared_comments WHERE id = ? AND shared_id = ?",
                (cid, item_id),
            )
            return cur.rowcount == 1

    def save_feedback(
        self,
        *,
        category: str,
        text: str,
        image_bytes: bytes | None,
        page: str,
        job_id: str,
        title: str,
        ip_masked: str,
        ua_summary: str,
    ) -> dict:
        fb_id = f"fb-{secrets.token_urlsafe(12)}"
        saved_at, saved_ts = _utc_now()
        has_image = 0
        image_path = self.feedback_images_dir / f"{fb_id}.jpg"
        if image_bytes is not None:
            self.feedback_images_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = self.feedback_images_dir / f".{fb_id}.tmp"
            tmp_path.write_bytes(image_bytes)
            tmp_path.replace(image_path)
            has_image = 1
        try:
            with self._open_feedback() as db:
                db.execute(
                    """
                    INSERT INTO feedback (
                        id, category, text, has_image, page, job_id, title,
                        ip_masked, ua_summary, saved_at, saved_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fb_id,
                        category,
                        text,
                        has_image,
                        page,
                        job_id,
                        title,
                        ip_masked,
                        ua_summary,
                        saved_at,
                        saved_ts,
                    ),
                )
        except Exception:
            if has_image:
                image_path.unlink(missing_ok=True)
            raise
        return {"ok": True, "id": fb_id, "savedAt": saved_at}

    def list_feedback(self, limit: int = FEEDBACK_LIST_LIMIT) -> list[dict]:
        with self._open_feedback() as db:
            rows = db.execute(
                """
                SELECT id, category, text, has_image, page, job_id, title,
                       ip_masked, ua_summary, saved_at
                FROM feedback
                ORDER BY saved_ts DESC, id DESC
                LIMIT ?
                """,
                (min(max(1, int(limit)), FEEDBACK_LIST_LIMIT),),
            ).fetchall()
        items = []
        for row in rows:
            has_image = bool(row["has_image"])
            items.append(
                {
                    "id": row["id"],
                    "category": row["category"],
                    "text": row["text"],
                    "hasImage": has_image,
                    "imageUrl": f"/api/feedback/{row['id']}/image.jpg" if has_image else "",
                    "page": row["page"],
                    "jobId": row["job_id"],
                    "title": row["title"],
                    "ipMasked": row["ip_masked"],
                    "uaSummary": row["ua_summary"],
                    "savedAt": row["saved_at"],
                }
            )
        return items

    def read_feedback_image(self, fb_id: str) -> bytes | None:
        if not FEEDBACK_ID_RE.fullmatch(fb_id):
            return None
        base = self.feedback_images_dir.resolve()
        target = (base / f"{fb_id}.jpg").resolve()
        if target.parent != base or target.is_symlink() or not target.is_file():
            return None
        return target.read_bytes()


def _is_loopback_host(host_header: str) -> bool:
    host = (host_header or "").strip().lower()
    if not host:
        return False
    if host.startswith("["):
        end = host.find("]")
        hostname = host[1:end] if end != -1 else host
    else:
        hostname = host.split(":", 1)[0]
    return hostname in ("127.0.0.1", "localhost", "::1")


def _is_admin(request: web.Request, *, client_ip_fn) -> bool:
    admin_key = os.getenv("COLOR_ADMIN_KEY", "")
    provided = request.headers.get("X-Admin-Key", "")
    if admin_key and provided and secrets.compare_digest(provided, admin_key):
        return True
    # Only allow passwordless local loopback access when directly hitting a
    # loopback Host without any reverse-proxy forwarding headers.
    remote = request.remote or ""
    ip = client_ip_fn(request)
    if remote in ("127.0.0.1", "::1") and ip in ("127.0.0.1", "::1"):
        if _is_loopback_host(request.host) and not any(
            request.headers.get(h)
            for h in ("CF-Connecting-IP", "X-Forwarded-For", "Forwarded")
        ):
            return True
    return False


def _render_feedback_html(items: list[dict]) -> str:
    rows_html = []
    for item in items:
        cat = html.escape(item["category"])
        fb_id = html.escape(item["id"])
        saved_at = html.escape(item["savedAt"])
        text = html.escape(item["text"]).replace("\n", "<br>")
        meta_parts = []
        if item.get("title"):
            meta_parts.append(f"标题: {html.escape(item['title'])}")
        if item.get("page"):
            meta_parts.append(f"页面: {html.escape(item['page'])}")
        if item.get("jobId"):
            meta_parts.append(f"任务: {html.escape(item['jobId'])}")
        meta_parts.append(f"IP: {html.escape(item['ipMasked'])}")
        if item.get("uaSummary"):
            meta_parts.append(f"UA: {html.escape(item['uaSummary'])}")
        meta_str = " · ".join(meta_parts)
        img_html = ""
        if item.get("hasImage"):
            img_url = html.escape(item["imageUrl"])
            img_html = f'<div class="shot"><a href="{img_url}" target="_blank" rel="noopener"><img src="{img_url}" alt="feedback screenshot"></a></div>'
        rows_html.append(
            f'<article class="card">'
            f'<div class="head"><span class="badge">{cat}</span><strong>{fb_id}</strong><span class="time">{saved_at}</span></div>'
            f'<div class="body">{text or "<em>（无文字说明）</em>"}</div>'
            f'{img_html}'
            f'<div class="meta">{meta_str}</div>'
            f'</article>'
        )
    body = "\n".join(rows_html) if rows_html else '<p class="empty">暂无反馈记录。</p>'
    return (
        "<!doctype html>"
        '<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>现场反馈列表</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;background:#f7f5f0;color:#222}"
        "h1{font-size:20px;margin:0 0 16px}"
        ".card{background:#fff;border:1px solid #e2ddd3;border-radius:10px;padding:14px 16px;margin-bottom:12px}"
        ".head{display:flex;gap:10px;align-items:center;font-size:13px;margin-bottom:8px;flex-wrap:wrap}"
        ".badge{background:#eee7d9;padding:2px 8px;border-radius:99px;font-weight:600}"
        ".time{color:#666;margin-left:auto}"
        ".body{font-size:14px;line-height:1.5;white-space:normal;word-break:break-word}"
        ".shot{margin-top:10px}.shot img{max-width:100%;max-height:360px;border-radius:6px;border:1px solid #e5e5e5}"
        ".meta{margin-top:8px;font-size:12px;color:#666;word-break:break-all}"
        ".empty{color:#666}"
        "</style></head><body>"
        f"<h1>现场反馈（共 {len(items)} 条）</h1>"
        f"{body}"
        "</body></html>"
    )


def mount(
    app: web.Application,
    *,
    client_ip,
    mask_ip,
    error,
    community_db: Path,
    feedback_db: Path,
    feedback_images: Path,
    allow_original_preview: bool = False,
    review_public=None,
) -> CommunityStore:
    allow_original = bool(allow_original_preview)
    store = CommunityStore(community_db, feedback_db, feedback_images)
    app[COMMUNITY_STORE] = store

    async def review_error(
        *, kind: str, texts: list[str], images: list[str], level: dict | None
    ) -> web.Response | None:
        try:
            verdict = (
                await review_public(kind=kind, texts=texts, images=images, level=level)
                if review_public is not None else "unavailable"
            )
        except Exception:
            # Never return provider diagnostics or publish on a failed review.
            verdict = "unavailable"
        if verdict == "allow":
            return None
        if verdict == "deny":
            return error(403, "内容未通过审核，请调整后再试。")
        return error(503, "内容审核暂时不可用，请稍后再试。")

    async def list_shared(request: web.Request) -> web.Response:
        sort_raw = request.query.get("sort", "latest").lower()
        sort = sort_raw if sort_raw in ("hot", "latest") else "latest"
        vhash, _, has_cookie = _resolve_voter(request, store=store, client_ip_fn=client_ip)
        items = await asyncio.to_thread(
            store.list_shared,
            SHARED_LIST_LIMIT,
            sort=sort,
            voter_hash=vhash,
        )
        resp = web.json_response({"items": items})
        if not has_cookie:
            _set_voter_cookie(request, resp, store.voter_secret)
        return resp

    async def get_shared(request: web.Request) -> web.Response:
        item_id = request.match_info["id"]
        if not SHARED_ID_RE.fullmatch(item_id):
            return error(404, "未找到这幅共享作品。")
        item = await asyncio.to_thread(store.get_shared, item_id, include_original=allow_original)
        if not item:
            return error(404, "未找到这幅共享作品。")
        return web.json_response(item)

    async def create_shared(request: web.Request) -> web.Response:
        ip = client_ip(request)
        if not store.shared_limiter.allow(ip):
            return error(429, "分享太频繁，请稍等一分钟再试。")
        if request.content_type != "application/json":
            return error(415, "请提交 JSON 数据。")
        try:
            payload = await request.json(loads=_load_share)
        except Exception:
            return error(400, "JSON 格式无效。")
        if not isinstance(payload, dict):
            return error(400, "JSON 顶层必须是对象。")

        raw_title = payload.get("title")
        if not isinstance(raw_title, str):
            return error(400, "请填写作品标题（1-30 字）。")
        title = raw_title.strip()
        if not (SHARED_TITLE_MIN <= len(title) <= SHARED_TITLE_MAX):
            return error(400, "作品标题长度需为 1-30 个字。")

        raw_anonymous = payload.get("anonymous", False)
        if raw_anonymous is None:
            raw_anonymous = False
        if not isinstance(raw_anonymous, bool):
            return error(400, "anonymous 字段必须是布尔值。")

        raw_author = payload.get("author", "")
        if raw_author is None:
            raw_author = ""
        if not isinstance(raw_author, str):
            return error(400, "作者名格式无效。")
        cleaned_author = _CONTROL_RE.sub("", raw_author).strip()
        if len(cleaned_author) > SHARED_AUTHOR_MAX:
            return error(400, "作者名长度不能超过 20 个字。")
        is_anonymous = raw_anonymous or not cleaned_author
        author = ANONYMOUS_AUTHOR if is_anonymous else cleaned_author

        thumb_data_url = ""
        raw_thumb = payload.get("thumbDataUrl", "")
        if raw_thumb is not None and raw_thumb != "":
            if not isinstance(raw_thumb, str):
                return error(400, "缩略图格式无效。")
            try:
                thumb_data_url = await asyncio.to_thread(_sanitize_thumb_data_url, raw_thumb)
            except web.HTTPRequestEntityTooLarge:
                return error(413, "缩略图过大，请压缩后重试。")
            except (OSError, ValueError, SyntaxError, TypeError, Image.DecompressionBombError):
                return error(400, "缩略图无法解析，请使用 JPG/PNG/WebP 图片。")

        redraw_data_url = ""
        raw_redraw = payload.get("redrawDataUrl", "")
        if raw_redraw is not None and raw_redraw != "":
            if not isinstance(raw_redraw, str):
                return error(400, "重绘图格式无效。")
            try:
                redraw_data_url = await asyncio.to_thread(_sanitize_redraw_data_url, raw_redraw)
            except web.HTTPRequestEntityTooLarge:
                return error(413, "重绘图过大，请压缩后重试。")
            except (OSError, ValueError, SyntaxError, TypeError, Image.DecompressionBombError):
                return error(400, "重绘图无法解析，请使用 JPG/PNG/WebP 图片。")

        level = payload.get("level")
        try:
            validated, raw_level = await asyncio.to_thread(_sanitize_level, level)
        except web.HTTPRequestEntityTooLarge:
            return error(413, "关卡数据超过 6 MB 上限。")
        except (ValueError, TypeError, KeyError) as exc:
            return error(400, f"关卡数据未通过校验：{exc}")

        denied = await review_error(
            kind="share",
            texts=[title, author],
            images=[url for url in (thumb_data_url, redraw_data_url) if url],
            level=validated,
        )
        if denied is not None:
            return denied

        result = await asyncio.to_thread(
            store.save_shared,
            title=title,
            author=author,
            thumb_data_url=thumb_data_url,
            redraw_data_url=redraw_data_url,
            level_json=raw_level.decode("utf-8"),
            region_count=len(validated["regions"]),
            color_count=len(validated["palette"]),
            is_anonymous=is_anonymous,
        )
        return web.json_response(result, status=201)

    async def delete_shared(request: web.Request) -> web.Response:
        if not _is_admin(request, client_ip_fn=client_ip):
            return error(403, "仅限管理员或本机删除共享作品。")
        item_id = request.match_info["id"]
        if not SHARED_ID_RE.fullmatch(item_id):
            return error(404, "未找到这幅共享作品。")
        deleted = await asyncio.to_thread(store.delete_shared, item_id)
        if not deleted:
            return error(404, "未找到这幅共享作品。")
        return web.json_response({"deleted": True})

    async def toggle_like(request: web.Request) -> web.Response:
        ip = client_ip(request)
        if not store.like_limiter.allow(ip):
            return error(429, "点赞太频繁，请稍后再试。")
        item_id = request.match_info["id"]
        if not SHARED_ID_RE.fullmatch(item_id):
            return error(404, "未找到这幅共享作品。")
        vhash, ip_hash, _ = _resolve_voter(request, store=store, client_ip_fn=client_ip)
        result = await asyncio.to_thread(
            store.toggle_like,
            item_id,
            vhash,
            ip_hash=ip_hash,
        )
        if result is None:
            return error(404, "未找到这幅共享作品。")
        if result.get("ipLimitExceeded"):
            return error(429, "同一网络下这幅画点赞太频繁啦，休息一下吧。")
        return web.json_response(result)

    async def list_comments(request: web.Request) -> web.Response:
        item_id = request.match_info["id"]
        if not SHARED_ID_RE.fullmatch(item_id):
            return error(404, "未找到这幅共享作品。")
        result = await asyncio.to_thread(
            store.list_comments,
            item_id,
            COMMENT_LIST_LIMIT,
            with_total=True,
        )
        if result is None:
            return error(404, "未找到这幅共享作品。")
        items, total_count = result
        return web.json_response({"items": items, "totalCount": total_count})

    async def create_comment(request: web.Request) -> web.Response:
        ip = client_ip(request)
        if not store.comment_limiter.allow(ip):
            return error(429, "留言太频繁，请稍等一分钟再试。")
        item_id = request.match_info["id"]
        if not SHARED_ID_RE.fullmatch(item_id):
            return error(404, "未找到这幅共享作品。")
        if request.content_type != "application/json":
            return error(415, "请提交 JSON 数据。")
        try:
            payload = await request.json()
        except Exception:
            return error(400, "JSON 格式无效。")
        if not isinstance(payload, dict):
            return error(400, "JSON 顶层必须是对象。")

        raw_text = payload.get("text")
        if not isinstance(raw_text, str):
            return error(400, "请填写留言内容（1-120 字）。")
        text = _TEXT_CONTROL_RE.sub("", raw_text).strip()
        if not (COMMENT_TEXT_MIN <= len(text) <= COMMENT_TEXT_MAX):
            return error(400, "留言内容长度需为 1-120 个字。")

        raw_anonymous = payload.get("anonymous", False)
        if raw_anonymous is None:
            raw_anonymous = False
        if not isinstance(raw_anonymous, bool):
            return error(400, "anonymous 字段必须是布尔值。")

        raw_author = payload.get("author", "")
        if raw_author is None:
            raw_author = ""
        if not isinstance(raw_author, str):
            return error(400, "昵称格式无效。")
        cleaned_author = _CONTROL_RE.sub("", raw_author).strip()
        if len(cleaned_author) > COMMENT_AUTHOR_MAX:
            return error(400, "昵称长度不能超过 16 个字。")
        is_anonymous = raw_anonymous or not cleaned_author
        author = ANONYMOUS_AUTHOR if is_anonymous else cleaned_author

        # Avoid reviewing comments for missing works. The write checks again
        # because a moderator may delete the work while this awaits approval.
        if not await asyncio.to_thread(store.has_shared, item_id):
            return error(404, "未找到这幅共享作品。")
        denied = await review_error(kind="comment", texts=[text, author], images=[], level=None)
        if denied is not None:
            return denied

        result = await asyncio.to_thread(
            store.add_comment,
            item_id=item_id,
            author=author,
            is_anonymous=is_anonymous,
            text=text,
            ip_masked=mask_ip(ip),
        )
        if result is None:
            return error(404, "未找到这幅共享作品。")
        return web.json_response(result, status=201)

    async def delete_comment(request: web.Request) -> web.Response:
        if not _is_admin(request, client_ip_fn=client_ip):
            return error(403, "仅限管理员或本机删除留言。")
        item_id = request.match_info["id"]
        cid = request.match_info["cid"]
        if not SHARED_ID_RE.fullmatch(item_id) or not COMMENT_ID_RE.fullmatch(cid):
            return error(404, "未找到这条留言。")
        deleted = await asyncio.to_thread(store.delete_comment, item_id, cid)
        if not deleted:
            return error(404, "未找到这条留言。")
        return web.json_response({"deleted": True})

    async def create_feedback(request: web.Request) -> web.Response:
        ip = client_ip(request)
        if not store.feedback_limiter.allow(ip):
            return error(429, "反馈提交太频繁，请稍等一分钟再试。")
        if request.content_type != "application/json":
            return error(415, "请提交 JSON 数据。")
        try:
            payload = await request.json()
        except Exception:
            return error(400, "JSON 格式无效。")
        if not isinstance(payload, dict):
            return error(400, "JSON 顶层必须是对象。")

        category = payload.get("category", "other")
        if not isinstance(category, str) or category not in FEEDBACK_CATEGORIES:
            return error(400, "反馈分类无效。")

        raw_text = payload.get("text")
        if raw_text is None:
            raw_text = payload.get("message", "")
        if raw_text is None:
            raw_text = ""
        if not isinstance(raw_text, str):
            return error(400, "反馈内容格式无效。")
        text = raw_text.strip()
        if len(text) > FEEDBACK_TEXT_MAX:
            return error(400, "反馈内容不能超过 2000 字。")

        raw_image = payload.get("imageDataUrl", "")
        if raw_image is None:
            raw_image = ""
        if not isinstance(raw_image, str):
            return error(400, "反馈截图格式无效。")
        raw_image = raw_image.strip()

        if not text and not raw_image:
            return error(400, "请填写反馈文字或附上截图。")

        image_bytes = None
        if raw_image:
            try:
                image_bytes = await asyncio.to_thread(
                    _reencode_jpeg,
                    raw_image,
                    max_bytes=FEEDBACK_IMAGE_MAX_BYTES,
                    max_side=FEEDBACK_IMAGE_MAX_SIDE,
                    quality=85,
                )
            except web.HTTPRequestEntityTooLarge:
                return error(413, "反馈截图超过 6 MB 上限。")
            except (OSError, ValueError, SyntaxError, TypeError, Image.DecompressionBombError):
                return error(400, "反馈截图无法解析，请使用 JPG/PNG/WebP 图片。")

        try:
            page = _clean_text(payload.get("page", ""), max_len=200)
            job_id = _clean_text(payload.get("jobId", ""), max_len=120)
            title = _clean_text(
                payload.get("title") if payload.get("title") is not None else payload.get("workTitle", ""),
                max_len=120,
            )
        except ValueError:
            return error(400, "反馈附加字段格式无效。")

        result = await asyncio.to_thread(
            store.save_feedback,
            category=category,
            text=text,
            image_bytes=image_bytes,
            page=page,
            job_id=job_id,
            title=title,
            ip_masked=mask_ip(ip),
            ua_summary=_ua_summary(request),
        )
        return web.json_response(result, status=201)

    async def list_feedback(request: web.Request) -> web.Response:
        if not _is_admin(request, client_ip_fn=client_ip):
            return error(403, "仅限管理员或本机查看反馈。")
        items = await asyncio.to_thread(store.list_feedback, FEEDBACK_LIST_LIMIT)
        if request.query.get("format", "").lower() == "html":
            return web.Response(
                text=_render_feedback_html(items),
                content_type="text/html",
                charset="utf-8",
            )
        return web.json_response({"items": items})

    async def get_feedback_image(request: web.Request) -> web.Response:
        if not _is_admin(request, client_ip_fn=client_ip):
            return error(403, "仅限管理员或本机查看反馈截图。")
        fb_id = request.match_info["id"]
        data = await asyncio.to_thread(store.read_feedback_image, fb_id)
        if data is None:
            return error(404, "未找到该反馈截图。")
        return web.Response(body=data, content_type="image/jpeg")

    app.router.add_get("/api/shared", list_shared)
    app.router.add_get("/api/shared/{id}", get_shared)
    app.router.add_post("/api/shared", create_shared)
    app.router.add_delete("/api/shared/{id}", delete_shared)
    app.router.add_post("/api/shared/{id}/like", toggle_like)
    app.router.add_get("/api/shared/{id}/comments", list_comments)
    app.router.add_post("/api/shared/{id}/comments", create_comment)
    app.router.add_delete("/api/shared/{id}/comments/{cid}", delete_comment)
    app.router.add_post("/api/feedback", create_feedback)
    app.router.add_get("/api/feedback", list_feedback)
    app.router.add_get("/api/feedback/{id}/image.jpg", get_feedback_image)
    return store
