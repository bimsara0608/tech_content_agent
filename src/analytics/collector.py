"""
Analytics Collector (Phase 2 Milestone 4 / P2-4.1).

Records published/scheduled posts into the normalized `publications` table,
schedules checkpoint polling tasks (`T+6h`, `T+24h`, `T+72h`, `T+7d`), fetches
YouTube & TikTok video statistics (with API-key and yt-dlp fallbacks when
OAuth tokens lack read scopes), and sends 1-tap LinkedIn metric check-in
prompts via Telegram.
"""

from __future__ import annotations

import asyncio
import html
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import parse_qs, urlparse

import aiosqlite
import httpx

from src.config import Settings
from src.database.models import (
    init_database,
    run_phase2_migration,
    run_v2_migration,
)
from src.logger import get_logger
from src.scheduler.publish_scheduler import UTC_FMT, _parse_utc_iso

logger = get_logger(__name__)

_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_LINKEDIN_URN_RE = re.compile(r"(urn:li:(?:ugcPost|share|activity):\d+)")
_TIKTOK_VIDEO_RE = re.compile(r"/video/(\d+)")
_NUMERIC_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?[kmKM]?$")
_KV_METRIC_RE = re.compile(
    r"(?P<key>impressions?|views?|imp|reactions?|likes?|comments?|shares?|reposts?|saves?)"
    r"\s*[:= ]\s*(?P<val>\d+(?:\.\d+)?[kmKM]?)",
    re.IGNORECASE,
)


def extract_youtube_video_id(url_or_id: str | None) -> str | None:
    """Extract an 11-character YouTube video ID from Shorts/watch/youtu.be URLs or bare IDs."""
    if not url_or_id:
        return None
    raw = str(url_or_id).strip()
    if _YOUTUBE_ID_RE.match(raw):
        return raw

    parsed = urlparse(raw)
    host = (parsed.netloc or "").lower()
    if "youtube.com" not in host and "youtu.be" not in host:
        return None

    path_parts = [p for p in parsed.path.split("/") if p]
    if "youtu.be" in host and path_parts:
        candidate = path_parts[0]
        return candidate if _YOUTUBE_ID_RE.match(candidate) else None

    if len(path_parts) >= 2 and path_parts[0] in ("shorts", "embed", "live", "v"):
        candidate = path_parts[1]
        return candidate if _YOUTUBE_ID_RE.match(candidate) else None

    qs_id = parse_qs(parsed.query).get("v", [None])[0]
    if qs_id and _YOUTUBE_ID_RE.match(qs_id):
        return qs_id
    return None


def extract_linkedin_post_urn(url_or_urn: str | None) -> str | None:
    """Extract a LinkedIn post URN (`urn:li:ugcPost:...` / `urn:li:share:...`) from a URL or string."""
    if not url_or_urn:
        return None
    match = _LINKEDIN_URN_RE.search(str(url_or_urn))
    return match.group(1) if match else None


def extract_tiktok_video_id(url_or_id: str | None) -> str | None:
    """Extract numeric TikTok video ID when available; returns None for generic profile URLs."""
    if not url_or_id:
        return None
    raw = str(url_or_id).strip()
    if raw.isdigit():
        return raw
    match = _TIKTOK_VIDEO_RE.search(raw)
    return match.group(1) if match else None


def _expand_compact_number(token: str) -> int:
    """Parse integers with optional k/m suffixes (e.g. '40k' -> 40000, '1.2m' -> 1200000)."""
    cleaned = token.strip().lower().replace(",", "")
    multiplier = 1
    if cleaned.endswith("k"):
        multiplier = 1_000
        cleaned = cleaned[:-1]
    elif cleaned.endswith("m"):
        multiplier = 1_000_000
        cleaned = cleaned[:-1]
    return int(round(float(cleaned) * multiplier))


def parse_linkedin_metrics_reply(raw_text: str) -> dict[str, int]:
    """
    Parse quick LinkedIn metric replies into normalized counts.

    Supported formats:
      - Positional: `40000 320 28`, `40k, 320, 28`, `40k 320`, `40000`
      - Labeled:    `impressions: 40000 reactions: 320 comments: 28 shares: 12`
    """
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Please enter your LinkedIn stats (e.g. `40000 320 28`).")

    result = {"views": 0, "likes": 0, "comments": 0, "shares": 0, "saves": 0}
    kv_matches = list(_KV_METRIC_RE.finditer(text))
    if kv_matches:
        key_map = {
            "impression": "views",
            "impressions": "views",
            "imp": "views",
            "view": "views",
            "views": "views",
            "reaction": "likes",
            "reactions": "likes",
            "like": "likes",
            "likes": "likes",
            "comment": "comments",
            "comments": "comments",
            "share": "shares",
            "shares": "shares",
            "repost": "shares",
            "reposts": "shares",
            "save": "saves",
            "saves": "saves",
        }
        matched_any = False
        for m in kv_matches:
            field = key_map.get(m.group("key").lower())
            if field:
                result[field] = _expand_compact_number(m.group("val"))
                matched_any = True
        if matched_any:
            return result

    tokens = [t.strip(",") for t in re.split(r"[\s,/|]+", text) if t.strip(",")]
    if not tokens or not all(_NUMERIC_TOKEN_RE.match(t) for t in tokens):
        raise ValueError(
            "Could not parse metrics. Reply with `impressions reactions comments` "
            "(e.g. `40000 320 28` or `12.5k 180 14`)."
        )

    values = [_expand_compact_number(t) for t in tokens]
    fields = ("views", "likes", "comments", "shares", "saves")
    for idx, val in enumerate(values[: len(fields)]):
        result[fields[idx]] = val
    return result


def _format_checkpoint_label(hours: int) -> str:
    return "T+7d" if hours == 168 else f"T+{hours}h"


def _extract_caption_fields(caption: Any) -> tuple[str | None, str | None, str | None]:
    """Extract normalized (title, description, tags_json) from caption models, dicts, or JSON."""
    if caption is None:
        return None, None, None

    if isinstance(caption, str):
        try:
            caption = json.loads(caption)
        except json.JSONDecodeError:
            return None, caption, None

    data: dict[str, Any]
    if isinstance(caption, dict):
        data = caption
    elif hasattr(caption, "model_dump"):
        data = caption.model_dump()
    else:
        data = vars(caption)

    title = data.get("title") or data.get("hook")
    description = (
        data.get("description")
        or data.get("post_text")
        or data.get("caption")
    )
    if not title and description:
        first_line = str(description).strip().splitlines()[0]
        title = first_line[:120]

    raw_tags = data.get("tags") or data.get("hashtags") or []
    tags_json = json.dumps(list(raw_tags)) if raw_tags else None
    return (
        str(title)[:200] if title else None,
        str(description) if description else None,
        tags_json,
    )


def _derive_platform_post_id(platform: str, platform_url: str | None) -> str | None:
    if platform == "youtube":
        return extract_youtube_video_id(platform_url)
    if platform == "linkedin":
        return extract_linkedin_post_urn(platform_url)
    if platform == "tiktok":
        return extract_tiktok_video_id(platform_url)
    return None


class AnalyticsCollector:
    """
    Collects, normalizes, and stores post-publication analytics across platforms.
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.db_path = Path(settings.paths.db_file)
        self._schema_ready = False

    def ensure_schema(self) -> None:
        """Ensure base, V2, and Phase 2 scheduler/analytics tables exist."""
        if self._schema_ready and self.db_path.exists():
            return
        if not self.db_path.exists():
            init_database(self.db_path)
            run_v2_migration(self.db_path)
        run_phase2_migration(self.db_path)
        self._schema_ready = True

    def _checkpoints_for_platform(self, platform: str) -> list[int]:
        cfg = self.settings.analytics
        if platform == "youtube":
            return list(cfg.youtube_checkpoints_hours)
        if platform == "tiktok":
            return list(cfg.tiktok_checkpoints_hours)
        if platform == "linkedin":
            return list(cfg.linkedin_checkin_hours)
        return []

    async def _resolve_chat_id(self, db: aiosqlite.Connection, job_id: str) -> int | None:
        cur = await db.execute(
            "SELECT chat_id FROM scheduled_posts WHERE job_id = ? ORDER BY id DESC LIMIT 1",
            (job_id,),
        )
        row = await cur.fetchone()
        if row and row[0]:
            return int(row[0])

        cur = await db.execute(
            "SELECT telegram_chat_id FROM content_jobs WHERE id = ? LIMIT 1",
            (job_id,),
        )
        row = await cur.fetchone()
        if row and row[0]:
            return int(row[0])

        auth_users = getattr(self.settings, "authorized_user_ids", []) or []
        return int(auth_users[0]) if auth_users else None

    async def record_publication(
        self,
        job_id: str,
        platform: str,
        platform_url: str | None = None,
        caption: Any = None,
        published_at_utc: str | datetime | None = None,
        platform_post_id: str | None = None,
        privacy_status: str = "public",
        idempotency_key: str | None = None,
        schedule_checkpoints: bool = True,
    ) -> int:
        """
        Idempotently record a published or natively scheduled item in `publications`
        and schedule checkpoint analytics tasks anchored to its release timestamp.
        """
        self.ensure_schema()
        platform = platform.lower().strip()
        resolved_post_id = platform_post_id or _derive_platform_post_id(platform, platform_url)
        title, description, tags_json = _extract_caption_fields(caption)

        if published_at_utc is None:
            anchor_dt = datetime.now(timezone.utc)
        elif isinstance(published_at_utc, datetime):
            anchor_dt = (
                published_at_utc.replace(tzinfo=timezone.utc)
                if published_at_utc.tzinfo is None
                else published_at_utc.astimezone(timezone.utc)
            )
        else:
            anchor_dt = _parse_utc_iso(str(published_at_utc))

        published_at_str = anchor_dt.strftime(UTC_FMT)
        idem_key = idempotency_key or f"{job_id}:{platform}"

        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            await db.execute("PRAGMA foreign_keys=ON")

            cur = await db.execute(
                "SELECT id FROM publications WHERE idempotency_key = ? LIMIT 1",
                (idem_key,),
            )
            existing = await cur.fetchone()

            if existing:
                pub_id = int(existing["id"])
                await db.execute(
                    """
                    UPDATE publications
                    SET platform_post_id = COALESCE(?, platform_post_id),
                        platform_url = COALESCE(?, platform_url),
                        title = COALESCE(?, title),
                        description = COALESCE(?, description),
                        tags = COALESCE(?, tags),
                        privacy_status = ?,
                        published_at = COALESCE(?, published_at),
                        status = 'published'
                    WHERE id = ?
                    """,
                    (
                        resolved_post_id,
                        platform_url,
                        title,
                        description,
                        tags_json,
                        privacy_status,
                        published_at_str,
                        pub_id,
                    ),
                )
            else:
                cur = await db.execute(
                    """
                    INSERT INTO publications (
                        job_id, platform, platform_post_id, platform_url, status,
                        title, description, tags, privacy_status, published_at, idempotency_key
                    ) VALUES (?, ?, ?, ?, 'published', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        job_id,
                        platform,
                        resolved_post_id,
                        platform_url,
                        title,
                        description,
                        tags_json,
                        privacy_status,
                        published_at_str,
                        idem_key,
                    ),
                )
                pub_id = int(cur.lastrowid)

            if schedule_checkpoints:
                for hours in self._checkpoints_for_platform(platform):
                    due_str = (anchor_dt + timedelta(hours=hours)).strftime(UTC_FMT)
                    await db.execute(
                        """
                        INSERT OR IGNORE INTO analytics_tasks (
                            publication_id, job_id, platform, checkpoint_label,
                            checkpoint_hours, due_at_utc, status
                        ) VALUES (?, ?, ?, ?, ?, ?, 'pending')
                        """,
                        (
                            pub_id,
                            job_id,
                            platform,
                            _format_checkpoint_label(hours),
                            int(hours),
                            due_str,
                        ),
                    )

            await db.commit()
            return pub_id

    async def backfill_from_scheduled_posts(self) -> int:
        """
        Backfill `publications` and `analytics_tasks` from historical rows in
        `scheduled_posts` where `status` is `published` or `scheduled_native`.
        Idempotent via `idempotency_key`.
        """
        self.ensure_schema()
        synced = 0
        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                SELECT s.id, s.job_id, s.platform, s.caption_json, s.scheduled_at_utc,
                       s.status, s.platform_url, s.published_at
                FROM scheduled_posts s
                LEFT JOIN publications p
                       ON p.idempotency_key = (s.job_id || ':' || s.platform)
                WHERE s.status IN ('published', 'scheduled_native')
                  AND p.id IS NULL
                ORDER BY s.id ASC
                """
            )
            rows = await cur.fetchall()

        for row in rows:
            anchor = row["published_at"] or row["scheduled_at_utc"]
            privacy = "scheduled" if row["status"] == "scheduled_native" else "public"
            await self.record_publication(
                job_id=row["job_id"],
                platform=row["platform"],
                platform_url=row["platform_url"],
                caption=row["caption_json"],
                published_at_utc=anchor,
                privacy_status=privacy,
            )
            synced += 1

        if synced:
            logger.info(f"[AnalyticsCollector] Backfilled {synced} publications from scheduled_posts")
        return synced

    async def fetch_youtube_metrics(self, video_id_or_url: str) -> dict[str, Any]:
        """
        Fetch YouTube video statistics with layered fallbacks:
          1) OAuth Data API (`videos.list(part="statistics")`)
          2) Public YouTube Data API key (`YOUTUBE_API_KEY`, if configured)
          3) Public `yt-dlp` metadata extraction (`view_count`, `like_count`, `comment_count`)
        """
        video_id = extract_youtube_video_id(video_id_or_url)
        if not video_id:
            raise ValueError(f"Could not extract YouTube video ID from: {video_id_or_url!r}")

        oauth_error: Exception | None = None
        token_path = Path("config") / "youtube_token.json"
        if token_path.exists():
            try:
                resp = await asyncio.to_thread(self._fetch_youtube_via_oauth, video_id)
                if resp is not None:
                    return resp
            except Exception as exc:
                oauth_error = exc
                logger.info(
                    f"[AnalyticsCollector] YouTube OAuth stats unavailable for {video_id} "
                    f"({exc}); trying public fallback"
                )

        if self.settings.youtube_api_key:
            try:
                resp = await self._fetch_youtube_via_api_key(video_id, self.settings.youtube_api_key)
                if resp is not None:
                    return resp
            except Exception as exc:
                logger.warning(f"[AnalyticsCollector] YOUTUBE_API_KEY lookup failed for {video_id}: {exc}")

        try:
            return await asyncio.to_thread(self._fetch_youtube_via_ytdlp, video_id)
        except Exception as ytdlp_exc:
            if oauth_error:
                raise RuntimeError(
                    f"YouTube stats failed via OAuth ({oauth_error}) and yt-dlp ({ytdlp_exc})"
                ) from ytdlp_exc
            raise

    def _fetch_youtube_via_oauth(self, video_id: str) -> dict[str, Any] | None:
        from src.publishers.youtube_publisher import YoutubePublisher

        service = YoutubePublisher(self.settings)._get_authenticated_service()
        response = service.videos().list(part="statistics", id=video_id).execute()
        items = response.get("items") or []
        if not items:
            return None
        return self._normalize_youtube_statistics(items[0].get("statistics", {}), source="youtube_oauth", raw=items[0])

    async def _fetch_youtube_via_api_key(self, video_id: str, api_key: str) -> dict[str, Any] | None:
        url = "https://www.googleapis.com/youtube/v3/videos"
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params={"part": "statistics", "id": video_id, "key": api_key})
            resp.raise_for_status()
            payload = resp.json()
        items = payload.get("items") or []
        if not items:
            return None
        return self._normalize_youtube_statistics(
            items[0].get("statistics", {}), source="youtube_api_key", raw=items[0]
        )

    @staticmethod
    def _normalize_youtube_statistics(
        stats: dict[str, Any], source: str, raw: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "views": int(stats.get("viewCount") or 0),
            "likes": int(stats.get("likeCount") or 0),
            "comments": int(stats.get("commentCount") or 0),
            "shares": 0,
            "saves": int(stats.get("favoriteCount") or 0),
            "source": source,
            "raw_data": raw,
        }

    @staticmethod
    def _fetch_youtube_via_ytdlp(video_id: str) -> dict[str, Any]:
        import yt_dlp

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": False,
        }
        url = f"https://www.youtube.com/shorts/{video_id}"
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
        if not info:
            raise RuntimeError(f"yt-dlp returned empty metadata for {video_id}")
        return {
            "views": int(info.get("view_count") or 0),
            "likes": int(info.get("like_count") or 0),
            "comments": int(info.get("comment_count") or 0),
            "shares": 0,
            "saves": 0,
            "source": "yt_dlp",
            "raw_data": {
                "id": info.get("id"),
                "title": info.get("title"),
                "view_count": info.get("view_count"),
                "like_count": info.get("like_count"),
                "comment_count": info.get("comment_count"),
                "duration": info.get("duration"),
            },
        }

    async def fetch_tiktok_metrics(self, url_or_id: str | None) -> tuple[dict[str, Any] | None, str | None]:
        """
        Fetch TikTok video metrics via `/v2/video/query/` when token holds `video.list`
        and a concrete video ID exists. Returns `(metrics, skip_reason)`.
        """
        video_id = extract_tiktok_video_id(url_or_id)
        if not video_id:
            return None, "No TikTok video_id available (Inbox draft / profile URL)"

        from src.publishers.tiktok_publisher import TiktokPublisher

        publisher = TiktokPublisher(self.settings)
        if not publisher.token_path.exists():
            return None, "tiktok_token.json not found"

        token_data = publisher._load_token_data()
        raw_scope = str(token_data.get("scope") or "")
        scopes = {s.strip() for s in re.split(r"[,\s]+", raw_scope) if s.strip()}
        if "video.list" not in scopes:
            return None, "TikTok token lacks video.list scope"

        access_token = await asyncio.to_thread(publisher._get_access_token)
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                "https://open.tiktokapis.com/v2/video/query/",
                params={"fields": "id,view_count,like_count,comment_count,share_count"},
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json",
                },
                json={"filters": {"video_ids": [video_id]}},
            )
            resp.raise_for_status()
            payload = resp.json()

        videos = (payload.get("data") or {}).get("videos") or []
        if not videos:
            return None, f"TikTok video {video_id} not returned by video/query"

        item = videos[0]
        return {
            "views": int(item.get("view_count") or 0),
            "likes": int(item.get("like_count") or 0),
            "comments": int(item.get("comment_count") or 0),
            "shares": int(item.get("share_count") or 0),
            "saves": 0,
            "source": "tiktok_video_query",
            "raw_data": item,
        }, None

    async def _insert_analytics_snapshot(
        self,
        publication_id: int,
        job_id: str,
        platform: str,
        post_id: str | None,
        metrics: dict[str, Any],
    ) -> int:
        raw_blob = json.dumps(
            {
                "source": metrics.get("source", "unknown"),
                "data": metrics.get("raw_data", {}),
            }
        )
        async with aiosqlite.connect(str(self.db_path)) as db:
            cur = await db.execute(
                """
                INSERT INTO analytics (
                    publication_id, job_id, platform, post_id,
                    views, likes, comments, shares, saves, raw_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    publication_id,
                    job_id,
                    platform,
                    post_id,
                    int(metrics.get("views", 0)),
                    int(metrics.get("likes", 0)),
                    int(metrics.get("comments", 0)),
                    int(metrics.get("shares", 0)),
                    int(metrics.get("saves", 0)),
                    raw_blob,
                ),
            )
            await db.commit()
            return int(cur.lastrowid)

    async def record_manual_linkedin_metrics(
        self,
        publication_id: int,
        raw_reply: str,
        task_id: int | None = None,
    ) -> dict[str, Any]:
        """Parse and store manually reported LinkedIn impressions/reactions/comments."""
        self.ensure_schema()
        metrics = parse_linkedin_metrics_reply(raw_reply)
        metrics["source"] = "telegram_manual"
        metrics["raw_data"] = {"raw_reply": raw_reply}

        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT id, job_id, platform, platform_post_id, title FROM publications WHERE id = ?",
                (publication_id,),
            )
            pub = await cur.fetchone()
            if not pub:
                raise ValueError(f"Publication #{publication_id} not found.")

            now_str = datetime.now(timezone.utc).strftime(UTC_FMT)
            await db.execute(
                """
                INSERT INTO analytics (
                    publication_id, job_id, platform, post_id,
                    views, likes, comments, shares, saves, raw_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pub["id"],
                    pub["job_id"],
                    pub["platform"],
                    pub["platform_post_id"],
                    metrics["views"],
                    metrics["likes"],
                    metrics["comments"],
                    metrics["shares"],
                    metrics["saves"],
                    json.dumps({"source": "telegram_manual", "raw_reply": raw_reply}),
                ),
            )
            if task_id is not None:
                await db.execute(
                    """
                    UPDATE analytics_tasks
                    SET status = 'completed', completed_at = ?
                    WHERE id = ?
                    """,
                    (now_str, task_id),
                )
            else:
                await db.execute(
                    """
                    UPDATE analytics_tasks
                    SET status = 'completed', completed_at = ?
                    WHERE publication_id = ?
                      AND status IN ('pending', 'prompted')
                    """,
                    (now_str, publication_id),
                )
            await db.commit()

        metrics["publication_id"] = int(pub["id"])
        metrics["job_id"] = pub["job_id"]
        metrics["title"] = pub["title"] or f"Job {pub['job_id'][-8:]}"
        return metrics

    async def sync_youtube_publications(self) -> dict[str, int]:
        """Immediately refresh metrics for all known YouTube publications."""
        self.ensure_schema()
        summary = {"synced": 0, "failed": 0, "skipped": 0}
        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                SELECT id, job_id, platform, platform_post_id, platform_url, privacy_status
                FROM publications
                WHERE platform = 'youtube'
                ORDER BY id DESC
                """
            )
            pubs = await cur.fetchall()

        for pub in pubs:
            target = pub["platform_post_id"] or pub["platform_url"]
            if not extract_youtube_video_id(target):
                summary["skipped"] += 1
                continue
            try:
                metrics = await self.fetch_youtube_metrics(target)
                await self._insert_analytics_snapshot(
                    publication_id=int(pub["id"]),
                    job_id=pub["job_id"],
                    platform="youtube",
                    post_id=extract_youtube_video_id(target),
                    metrics=metrics,
                )
                summary["synced"] += 1
            except Exception as exc:
                logger.warning(f"[AnalyticsCollector] Manual YouTube sync failed for pub #{pub['id']}: {exc}")
                summary["failed"] += 1
        return summary

    async def get_recent_linkedin_publications(self, limit: int = 5) -> list[dict[str, Any]]:
        """List recent LinkedIn publications for `/logstats` selection."""
        self.ensure_schema()
        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                SELECT p.id, p.job_id, p.title, p.platform_url, p.published_at,
                       (SELECT views FROM analytics a WHERE a.publication_id = p.id ORDER BY a.id DESC LIMIT 1) AS latest_views
                FROM publications p
                WHERE p.platform = 'linkedin'
                ORDER BY p.id DESC
                LIMIT ?
                """,
                (limit,),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def process_due_analytics(
        self,
        bot: Any = None,
        now_utc: Optional[datetime] = None,
    ) -> dict[str, int]:
        """
        Execute all `pending` checkpoint tasks whose `due_at_utc <= now_utc`.
        Returns counts for `{completed, prompted, skipped, retried, failed}`.
        """
        self.ensure_schema()
        now_dt = now_utc or datetime.now(timezone.utc)
        now_str = now_dt.strftime(UTC_FMT)
        counts = {"completed": 0, "prompted": 0, "skipped": 0, "retried": 0, "failed": 0}

        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                SELECT t.id AS task_id, t.publication_id, t.job_id, t.platform,
                       t.checkpoint_label, t.checkpoint_hours, t.due_at_utc, t.attempts,
                       p.platform_post_id, p.platform_url, p.title
                FROM analytics_tasks t
                JOIN publications p ON p.id = t.publication_id
                WHERE t.status = 'pending' AND t.due_at_utc <= ?
                ORDER BY t.due_at_utc ASC, t.checkpoint_hours ASC
                """,
                (now_str,),
            )
            due_tasks = [dict(r) for r in await cur.fetchall()]

        if not due_tasks:
            return counts

        # Deduplicate multiple due LinkedIn check-ins for the same publication: prompt once for latest.
        latest_li_task_by_pub: dict[int, int] = {}
        for item in due_tasks:
            if item["platform"] == "linkedin":
                latest_li_task_by_pub[int(item["publication_id"])] = int(item["task_id"])

        for item in due_tasks:
            task_id = int(item["task_id"])
            pub_id = int(item["publication_id"])
            platform = item["platform"]

            if platform == "linkedin":
                if latest_li_task_by_pub.get(pub_id) != task_id:
                    await self._mark_task_status(
                        task_id, "skipped", error="Superseded by newer LinkedIn checkpoint"
                    )
                    counts["skipped"] += 1
                    continue

                prompted = await self._send_linkedin_checkin_prompt(item, bot=bot)
                if prompted:
                    counts["prompted"] += 1
                else:
                    # Without an interactive bot instance we retry on next cycle instead of losing the check-in
                    counts["retried"] += 1
                continue

            try:
                if platform == "youtube":
                    target = item["platform_post_id"] or item["platform_url"]
                    if not extract_youtube_video_id(target):
                        await self._mark_task_status(task_id, "skipped", error="Missing YouTube video ID")
                        counts["skipped"] += 1
                        continue
                    metrics = await self.fetch_youtube_metrics(target)
                    post_id = extract_youtube_video_id(target)
                elif platform == "tiktok":
                    target = item["platform_post_id"] or item["platform_url"]
                    metrics, skip_reason = await self.fetch_tiktok_metrics(target)
                    if metrics is None:
                        await self._mark_task_status(task_id, "skipped", error=skip_reason)
                        counts["skipped"] += 1
                        continue
                    post_id = extract_tiktok_video_id(target)
                else:
                    await self._mark_task_status(task_id, "skipped", error=f"Unsupported platform {platform}")
                    counts["skipped"] += 1
                    continue

                await self._insert_analytics_snapshot(
                    publication_id=pub_id,
                    job_id=item["job_id"],
                    platform=platform,
                    post_id=post_id,
                    metrics=metrics,
                )
                await self._mark_task_status(task_id, "completed", completed_at=now_str)
                counts["completed"] += 1
                logger.info(
                    f"[AnalyticsCollector] Collected {platform} {item['checkpoint_label']} "
                    f"for pub #{pub_id}: views={metrics['views']} likes={metrics['likes']}"
                )
            except Exception as exc:
                attempts = int(item["attempts"]) + 1
                if attempts >= 3:
                    await self._mark_task_status(task_id, "failed", attempts=attempts, error=str(exc))
                    counts["failed"] += 1
                else:
                    retry_due = (now_dt + timedelta(minutes=15)).strftime(UTC_FMT)
                    await self._mark_task_status(
                        task_id,
                        "pending",
                        attempts=attempts,
                        error=str(exc),
                        due_at_utc=retry_due,
                    )
                    counts["retried"] += 1

        return counts

    async def _mark_task_status(
        self,
        task_id: int,
        status: str,
        attempts: int | None = None,
        error: str | None = None,
        completed_at: str | None = None,
        due_at_utc: str | None = None,
    ) -> None:
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute(
                """
                UPDATE analytics_tasks
                SET status = ?,
                    attempts = COALESCE(?, attempts),
                    last_error = ?,
                    completed_at = COALESCE(?, completed_at),
                    due_at_utc = COALESCE(?, due_at_utc)
                WHERE id = ?
                """,
                (status, attempts, error, completed_at, due_at_utc, task_id),
            )
            await db.commit()

    async def _send_linkedin_checkin_prompt(self, item: dict[str, Any], bot: Any) -> bool:
        if bot is None:
            return False

        pub_id = int(item["publication_id"])
        task_id = int(item["task_id"])
        async with aiosqlite.connect(str(self.db_path)) as db:
            chat_id = await self._resolve_chat_id(db, item["job_id"])

        if not chat_id:
            logger.warning(f"[AnalyticsCollector] No chat_id found for LinkedIn check-in pub #{pub_id}")
            return False

        from telegram import InlineKeyboardButton, InlineKeyboardMarkup

        title = item.get("title") or f"Job {item['job_id'][-8:]}"
        label = item["checkpoint_label"]
        url_line = f"\n🔗 {html.escape(item['platform_url'])}" if item.get("platform_url") else ""
        msg = (
            f"📊 <b>LinkedIn Analytics Check-in ({html.escape(label)})</b>\n"
            f"<b>Post:</b> {html.escape(str(title)[:100])}{url_line}\n\n"
            f"Tap below to log <code>impressions reactions comments</code> "
            f"(e.g. <code>40000 320 28</code>) so the Strategy Optimizer can learn what performs best!"
        )
        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton(
                    f"📝 Log Stats ({label})",
                    callback_data=f"logstats-{pub_id}_{task_id}",
                ),
                InlineKeyboardButton(
                    "⏭️ Skip",
                    callback_data=f"skipstats-{task_id}_{pub_id}",
                ),
            ]
        ])

        await bot.send_message(
            chat_id=chat_id,
            text=msg,
            parse_mode="HTML",
            reply_markup=keyboard,
            disable_web_page_preview=True,
        )
        await self._mark_task_status(
            task_id,
            "prompted",
            attempts=int(item["attempts"]) + 1,
        )
        return True

    async def run_worker_loop(self, bot: Any = None) -> None:
        """
        Long-running background asyncio worker inside Telegram's event loop.
        Backfills legacy rows, polls due analytics checkpoints, and triggers weekly digests.
        """
        if not self.settings.analytics.enabled:
            logger.info("[AnalyticsCollector] Disabled in settings; background worker not running.")
            return

        self.ensure_schema()
        try:
            await self.backfill_from_scheduled_posts()
        except Exception as exc:
            logger.warning(f"[AnalyticsCollector] Initial backfill error: {exc}")

        from src.agents.optimizer import StrategyOptimizerAgent

        optimizer = StrategyOptimizerAgent(self.settings)
        poll_sec = max(30, int(self.settings.analytics.poll_interval_seconds))
        logger.info(f"[AnalyticsCollector] Worker started (poll every {poll_sec}s)")

        while True:
            try:
                await self.process_due_analytics(bot=bot)
                await optimizer.maybe_send_weekly_digest(bot=bot)
            except asyncio.CancelledError:
                logger.info("[AnalyticsCollector] Worker shutting down cleanly.")
                raise
            except Exception:
                logger.exception("[AnalyticsCollector] Error in analytics poll tick")
            await asyncio.sleep(poll_sec)
