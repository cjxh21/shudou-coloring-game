"""Lightweight SQLite gameplay/creation analytics and 4xx/scan security monitor."""
from __future__ import annotations

from collections import deque
from contextlib import closing
import datetime
import hashlib
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import secrets
import sqlite3
import threading
import time


ALLOWED_EVENTS = frozenset({"play_start", "play_finish"})
ALLOWED_KINDS = frozenset({"sample", "shared", "upload", "tutorial"})
_LEVEL_ID_RE = re.compile(r"^[a-zA-Z0-9._:-]{1,64}$")

SCAN_404_WINDOW_S = 60.0
SCAN_404_MAX_PER_IP = 40
EVENT_WINDOW_S = 60.0
EVENT_MAX_PER_IP = 60
SEC_LOG_WINDOW_S = 60.0
SEC_LOG_MAX_PER_IP = 15
MAX_SECURITY_ROWS = 2000


def _local_day(ts: float | None = None) -> str:
    dt = datetime.datetime.fromtimestamp(ts if ts is not None else time.time())
    return dt.strftime("%Y-%m-%d")


def _clean_path(raw: str) -> str:
    text = (raw or "/").replace("\r", " ").replace("\n", " ").strip()
    return text[:160]


def _clean_ua(raw: str) -> str:
    text = (raw or "").replace("\r", " ").replace("\n", " ").strip()
    return text[:120]


def _setup_security_logger(log_path: Path | None) -> logging.Logger:
    name = f"color_event.security.{id(log_path) if log_path else 'null'}"
    logger = logging.getLogger(name)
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


class StatsStore:
    """Thread-safe SQLite store for public telemetry and 4xx/scan security monitoring."""

    def __init__(self, db_path: Path, *, security_log_path: Path | None = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._salt = self._load_or_create_salt(self.db_path.parent / ".stats_salt")
        self._sec_log = _setup_security_logger(security_log_path)
        self._404_hits: dict[str, deque[float]] = {}
        self._event_hits: dict[str, deque[float]] = {}
        self._sec_log_hits: dict[str, deque[float]] = {}
        self._sec_writes = 0
        self._init_db()

    @staticmethod
    def _load_or_create_salt(path: Path) -> bytes:
        try:
            if path.is_file():
                raw = path.read_bytes().strip()
                if len(raw) >= 16:
                    return raw
        except OSError:
            pass
        salt = secrets.token_hex(16).encode("ascii")
        try:
            path.write_bytes(salt)
        except OSError:
            pass
        return salt

    def _connect(self):
        con = sqlite3.connect(self.db_path, timeout=10.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        return closing(con)

    def _init_db(self) -> None:
        with self._lock, self._connect() as con:
            with con:
                con.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_counts (
                    day TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (day, metric)
                );
                CREATE TABLE IF NOT EXISTS daily_visitors (
                    day TEXT NOT NULL,
                    ip_hash TEXT NOT NULL,
                    PRIMARY KEY (day, ip_hash)
                );
                CREATE TABLE IF NOT EXISTS level_counts (
                    kind TEXT NOT NULL,
                    level_id TEXT NOT NULL,
                    opens INTEGER NOT NULL DEFAULT 0,
                    starts INTEGER NOT NULL DEFAULT 0,
                    finishes INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (kind, level_id)
                );
                CREATE TABLE IF NOT EXISTS security_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts INTEGER NOT NULL,
                    day TEXT NOT NULL,
                    ip_masked TEXT NOT NULL,
                    method TEXT NOT NULL,
                    path TEXT NOT NULL,
                    status INTEGER NOT NULL,
                    ua TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sec_ts ON security_events(ts);
                CREATE INDEX IF NOT EXISTS idx_sec_status ON security_events(status, ts);
                """
            )

    def _hash_ip(self, ip: str) -> str:
        return hashlib.sha256(self._salt + (ip or "unknown").encode("utf-8", errors="ignore")).hexdigest()[:20]

    def _bump_window(self, buckets: dict[str, deque[float]], ip: str, window: float, limit: int) -> bool:
        now = time.monotonic()
        dq = buckets.get(ip)
        if dq is None:
            dq = deque()
            buckets[ip] = dq
        while dq and now - dq[0] > window:
            dq.popleft()
        if len(dq) >= limit:
            return False
        dq.append(now)
        if len(buckets) > 2048:
            stale = [k for k, v in buckets.items() if not v or now - v[-1] > window]
            for k in stale:
                buckets.pop(k, None)
        return True

    def is_404_throttled(self, ip: str) -> bool:
        with self._lock:
            now = time.monotonic()
            dq = self._404_hits.get(ip)
            if not dq:
                return False
            while dq and now - dq[0] > SCAN_404_WINDOW_S:
                dq.popleft()
            return len(dq) >= SCAN_404_MAX_PER_IP

    def allow_client_event(self, ip: str) -> bool:
        with self._lock:
            return self._bump_window(self._event_hits, ip, EVENT_WINDOW_S, EVENT_MAX_PER_IP)

    def _inc_metric(self, con: sqlite3.Connection, day: str, metric: str, delta: int = 1) -> None:
        con.execute(
            """
            INSERT INTO daily_counts (day, metric, count)
            VALUES (?, ?, ?)
            ON CONFLICT(day, metric) DO UPDATE SET count = count + excluded.count
            """,
            (day, metric, int(delta)),
        )

    def record_metric(self, metric: str, delta: int = 1) -> None:
        day = _local_day()
        with self._lock, self._connect() as con:
            with con:
                self._inc_metric(con, day, metric, delta)

    def record_visit(self, ip: str) -> None:
        day = _local_day()
        ip_hash = self._hash_ip(ip)
        with self._lock, self._connect() as con:
            with con:
                self._inc_metric(con, day, "visit", 1)
                con.execute(
                    "INSERT OR IGNORE INTO daily_visitors (day, ip_hash) VALUES (?, ?)",
                    (day, ip_hash),
                )

    def record_level_open(self, kind: str, level_id: str) -> None:
        if kind not in ALLOWED_KINDS:
            return
        lid = (level_id or "").strip()[:64]
        if not lid or not _LEVEL_ID_RE.fullmatch(lid):
            return
        day = _local_day()
        metric = "sample_open" if kind == "sample" else ("shared_open" if kind == "shared" else "level_open")
        with self._lock, self._connect() as con:
            with con:
                self._inc_metric(con, day, metric, 1)
                con.execute(
                    """
                    INSERT INTO level_counts (kind, level_id, opens, starts, finishes)
                    VALUES (?, ?, 1, 0, 0)
                    ON CONFLICT(kind, level_id) DO UPDATE SET opens = opens + 1
                    """,
                    (kind, lid),
                )

    def record_play_event(self, event: str, kind: str, level_id: str) -> bool:
        if event not in ALLOWED_EVENTS or kind not in ALLOWED_KINDS:
            return False
        lid = (level_id or "custom").strip()[:64]
        if not _LEVEL_ID_RE.fullmatch(lid):
            lid = "custom"
        day = _local_day()
        col = "starts" if event == "play_start" else "finishes"
        with self._lock, self._connect() as con:
            with con:
                self._inc_metric(con, day, event, 1)
                con.execute(
                    f"""
                    INSERT INTO level_counts (kind, level_id, opens, starts, finishes)
                    VALUES (?, ?, 0, ?, ?)
                    ON CONFLICT(kind, level_id) DO UPDATE SET {col} = {col} + 1
                    """,
                    (kind, lid, 1 if event == "play_start" else 0, 1 if event == "play_finish" else 0),
                )
        return True

    def record_security(
        self,
        ip: str,
        ip_masked: str,
        method: str,
        path: str,
        status: int,
        user_agent: str = "",
    ) -> None:
        now_ts = int(time.time())
        day = _local_day(now_ts)
        c_method = (method or "GET").upper()[:12]
        c_path = _clean_path(path)
        c_ua = _clean_ua(user_agent)
        with self._lock:
            if status == 404:
                self._bump_window(self._404_hits, ip, SCAN_404_WINDOW_S, SCAN_404_MAX_PER_IP + 1)
            should_log = self._bump_window(
                self._sec_log_hits, f"{ip}:{status}", SEC_LOG_WINDOW_S, SEC_LOG_MAX_PER_IP
            )
            with self._connect() as con:
                with con:
                    self._inc_metric(con, day, "sec_4xx" if status < 500 else "sec_5xx", 1)
                    if status in (400, 403, 404, 413, 415, 429):
                        self._inc_metric(con, day, f"sec_{status}", 1)
                    if should_log:
                        con.execute(
                            """
                            INSERT INTO security_events (ts, day, ip_masked, method, path, status, ua)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (now_ts, day, ip_masked, c_method, c_path, int(status), c_ua),
                        )
                        self._sec_writes += 1
                        if self._sec_writes % 100 == 0:
                            con.execute(
                                """
                                DELETE FROM security_events
                                WHERE id NOT IN (
                                    SELECT id FROM security_events ORDER BY id DESC LIMIT ?
                                )
                                """,
                                (MAX_SECURITY_ROWS,),
                            )
        if should_log:
            self._sec_log.warning(
                "HTTP_ERR status=%d method=%s path=%s ip=%s ua=%s",
                status, c_method, c_path, ip_masked, c_ua or "-",
            )

    def public_summary(self, *, cloud_used: int = 0, shared_works: int = 0) -> dict:
        today = _local_day()
        with self._lock, self._connect() as con:
            totals = dict(
                con.execute(
                    "SELECT metric, SUM(count) FROM daily_counts GROUP BY metric"
                ).fetchall()
            )
            today_map = dict(
                con.execute(
                    "SELECT metric, count FROM daily_counts WHERE day = ?", (today,)
                ).fetchall()
            )
            total_uv = con.execute("SELECT COUNT(DISTINCT ip_hash) FROM daily_visitors").fetchone()[0]
            today_uv = con.execute(
                "SELECT COUNT(*) FROM daily_visitors WHERE day = ?", (today,)
            ).fetchone()[0]

        db_uploads = int(totals.get("upload_ok", 0) or 0)
        total_uploads = max(db_uploads, int(cloud_used or 0))
        today_uploads = int(today_map.get("upload_ok", 0) or 0)
        total_plays = int(totals.get("play_start", 0) or 0)
        total_finishes = int(totals.get("play_finish", 0) or 0)
        total_visits = int(totals.get("visit", 0) or 0)
        sec_blocked = int(totals.get("sec_403", 0) or 0) + int(totals.get("sec_429", 0) or 0)
        return {
            "totalVisits": total_visits,
            "uniqueVisitors": int(total_uv or 0),
            "totalPlays": total_plays,
            "totalFinishes": total_finishes,
            "totalUploads": total_uploads,
            "sharedWorks": int(shared_works or 0),
            "blockedAbuse": sec_blocked,
            "today": {
                "day": today,
                "visits": int(today_map.get("visit", 0) or 0),
                "uniqueVisitors": int(today_uv or 0),
                "plays": int(today_map.get("play_start", 0) or 0),
                "finishes": int(today_map.get("play_finish", 0) or 0),
                "uploads": today_uploads,
            },
        }

    def admin_summary(self, *, cloud_used: int = 0, shared_works: int = 0) -> dict:
        pub = self.public_summary(cloud_used=cloud_used, shared_works=shared_works)
        since_24h = int(time.time()) - 86400
        with self._lock, self._connect() as con:
            top_levels = [
                {"kind": r[0], "levelId": r[1], "opens": r[2], "starts": r[3], "finishes": r[4]}
                for r in con.execute(
                    """
                    SELECT kind, level_id, opens, starts, finishes
                    FROM level_counts
                    ORDER BY starts DESC, opens DESC
                    LIMIT 20
                    """
                ).fetchall()
            ]
            sec_by_status = dict(
                con.execute(
                    """
                    SELECT status, COUNT(*)
                    FROM security_events
                    WHERE ts >= ?
                    GROUP BY status
                    """,
                    (since_24h,),
                ).fetchall()
            )
            top_404_paths = [
                {"path": r[0], "count": r[1]}
                for r in con.execute(
                    """
                    SELECT path, COUNT(*) AS c
                    FROM security_events
                    WHERE ts >= ? AND status = 404
                    GROUP BY path
                    ORDER BY c DESC
                    LIMIT 15
                    """,
                    (since_24h,),
                ).fetchall()
            ]
            top_err_ips = [
                {"ip": r[0], "count": r[1]}
                for r in con.execute(
                    """
                    SELECT ip_masked, COUNT(*) AS c
                    FROM security_events
                    WHERE ts >= ?
                    GROUP BY ip_masked
                    ORDER BY c DESC
                    LIMIT 15
                    """,
                    (since_24h,),
                ).fetchall()
            ]
            recent_sec = [
                {
                    "time": datetime.datetime.fromtimestamp(r[0]).strftime("%Y-%m-%d %H:%M:%S"),
                    "ip": r[1],
                    "method": r[2],
                    "path": r[3],
                    "status": r[4],
                    "ua": r[5],
                }
                for r in con.execute(
                    """
                    SELECT ts, ip_masked, method, path, status, ua
                    FROM security_events
                    ORDER BY id DESC
                    LIMIT 20
                    """
                ).fetchall()
            ]
        return {
            "public": pub,
            "topLevels": top_levels,
            "security24h": {
                "byStatus": {str(k): v for k, v in sec_by_status.items()},
                "top404Paths": top_404_paths,
                "topErrorIps": top_err_ips,
                "recent": recent_sec,
            },
        }
