"""
Smart Publish Scheduler & Time-Slot Optimizer (Phase 2 Milestone 2).

Handles:
- Computing platform-specific optimal posting windows with collision avoidance
- Parsing natural-language custom schedule times in the configured timezone
- Persisting and managing scheduled posts in SQLite (`scheduled_posts`)
- Running an async background worker inside the Telegram bot event loop
"""

from __future__ import annotations

import asyncio
import html
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import aiosqlite

from src.agents.publishers.linkedin import LinkedinCaption
from src.agents.publishers.youtube import YoutubeCaption
from src.config import PlatformScheduleConfig, Settings
from src.database.models import run_phase2_migration
from src.logger import get_logger

logger = get_logger(__name__)

UTC_FMT = "%Y-%m-%dT%H:%M:%SZ"


def _get_zone(tz_name: str) -> ZoneInfo:
    try:
        return ZoneInfo(tz_name)
    except Exception:
        logger.warning(f"Unknown timezone '{tz_name}', falling back to UTC")
        return ZoneInfo("UTC")


def format_local_dt(dt_utc: datetime, tz_name: str) -> str:
    """Format a UTC datetime into a friendly local display string."""
    if dt_utc.tzinfo is None:
        dt_utc = dt_utc.replace(tzinfo=timezone.utc)
    tz = _get_zone(tz_name)
    local_dt = dt_utc.astimezone(tz)
    return local_dt.strftime("%a %d %b, %I:%M %p") + f" ({tz_name})"


def _parse_utc_iso(ts: str) -> datetime:
    return datetime.strptime(ts, UTC_FMT).replace(tzinfo=timezone.utc)


def _has_collision(
    candidate_utc: datetime,
    existing_utc: list[datetime],
    min_gap_minutes: int,
) -> bool:
    gap = timedelta(minutes=max(1, min_gap_minutes))
    return any(abs(candidate_utc - ex) < gap for ex in existing_utc)


def compute_next_best_slot(
    platform: str,
    settings: Settings,
    existing_scheduled_utc: Optional[list[datetime]] = None,
    now_utc: Optional[datetime] = None,
) -> tuple[datetime, str]:
    """
    Find the next optimal peak posting time for `platform`.

    Strategy:
    1. Search the next 14 days in the configured timezone for peak hours on the
       platform's preferred days (at least 10 minutes in the future and at least
       `min_gap_minutes` away from existing scheduled posts on that platform).
    2. If no preferred-day slot is open within the first 3 days, check any day's
       peak hours so urgent posts aren't delayed unnecessarily—Wait: prefer
       preferred days within 3 days first, otherwise pick earliest preferred day
       within 14 days, and only fall back to non-preferred days if all preferred
       slots over 14 days collide.
    """
    sched_cfg = settings.scheduling
    tz_name = sched_cfg.timezone
    tz = _get_zone(tz_name)

    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    min_lead_utc = now + timedelta(minutes=10)
    existing = [
        (d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc))
        for d in (existing_scheduled_utc or [])
    ]

    plat_cfg = sched_cfg.platforms.get(platform) or PlatformScheduleConfig()
    parsed_hours: list[tuple[int, int]] = []
    for hm in plat_cfg.peak_hours:
        try:
            h_s, m_s = hm.split(":", 1)
            parsed_hours.append((int(h_s), int(m_s)))
        except ValueError:
            continue
    if not parsed_hours:
        parsed_hours = [(9, 0), (13, 0), (18, 0)]
    parsed_hours.sort()

    preferred_days = set(plat_cfg.preferred_days or range(7))
    now_local = now.astimezone(tz)

    # Pass 1: Look for preferred-day peak slots over next 14 days
    for day_offset in range(14):
        local_date = (now_local + timedelta(days=day_offset)).date()
        if local_date.weekday() not in preferred_days:
            continue
        for hour, minute in parsed_hours:
            candidate_local = datetime(
                local_date.year, local_date.month, local_date.day, hour, minute, tzinfo=tz
            )
            candidate_utc = candidate_local.astimezone(timezone.utc)
            if candidate_utc < min_lead_utc:
                continue
            if not _has_collision(candidate_utc, existing, sched_cfg.min_gap_minutes):
                return candidate_utc, format_local_dt(candidate_utc, tz_name)

    # Pass 2: Any day's peak slots over next 14 days
    for day_offset in range(14):
        local_date = (now_local + timedelta(days=day_offset)).date()
        for hour, minute in parsed_hours:
            candidate_local = datetime(
                local_date.year, local_date.month, local_date.day, hour, minute, tzinfo=tz
            )
            candidate_utc = candidate_local.astimezone(timezone.utc)
            if candidate_utc < min_lead_utc:
                continue
            if not _has_collision(candidate_utc, existing, sched_cfg.min_gap_minutes):
                return candidate_utc, format_local_dt(candidate_utc, tz_name)

    # Ultimate fallback: tomorrow first peak hour
    fallback_local = datetime(
        now_local.year, now_local.month, now_local.day, parsed_hours[0][0], parsed_hours[0][1], tzinfo=tz
    ) + timedelta(days=1)
    fallback_utc = fallback_local.astimezone(timezone.utc)
    return fallback_utc, format_local_dt(fallback_utc, tz_name)


def parse_custom_schedule_time(
    text: str,
    tz_name: str,
    now_utc: Optional[datetime] = None,
) -> tuple[datetime, str]:
    """
    Parse user-entered schedule time into (dt_utc, friendly_local_display).

    Supported formats (in `tz_name`):
    - Relative: 'in 30m', 'in 2h', 'in 1.5h', '+45m', '+2h'
    - Time only (today, or tomorrow if already passed): '08:30', '18:00', '7:30 AM', '6pm'
    - Tomorrow + time: 'tomorrow 08:30', 'tomorrow 9am', 'tmr 18:30'
    - Explicit date + time: '2026-12-03 08:30', '2026-12-03 8:30 AM', '12-03 09:00', 'Dec 3 08:30'
    """
    raw = text.strip()
    if not raw:
        raise ValueError("Please enter a valid time (e.g. `in 2h`, `08:30`, `tomorrow 9am`, or `2026-12-05 18:00`).")

    tz = _get_zone(tz_name)
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now_local = now.astimezone(tz)

    # 1. Relative: in 30m / +2h / in 1.5 hours
    rel_match = re.fullmatch(
        r"(?:in\s+|\+)\s*(\d+(?:\.\d+)?)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)",
        raw,
        flags=re.IGNORECASE,
    )
    if rel_match:
        amount = float(rel_match.group(1))
        unit = rel_match.group(2).lower()
        if unit.startswith("m"):
            delta = timedelta(minutes=amount)
        elif unit.startswith("h"):
            delta = timedelta(hours=amount)
        else:
            delta = timedelta(days=amount)
        dt_utc = (now + delta).replace(second=0, microsecond=0)
        return dt_utc, format_local_dt(dt_utc, tz_name)

    def _parse_clock(clock_str: str) -> tuple[int, int] | None:
        s = clock_str.strip().upper()
        for fmt in ("%H:%M", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p"):
            try:
                t = datetime.strptime(s, fmt)
                return t.hour, t.minute
            except ValueError:
                continue
        return None

    # 2. Today / tomorrow + clock
    day_prefix_match = re.match(r"^(today|tomorrow|tmr)\s+(.+)$", raw, flags=re.IGNORECASE)
    if day_prefix_match:
        prefix = day_prefix_match.group(1).lower()
        hm = _parse_clock(day_prefix_match.group(2))
        if hm is None:
            raise ValueError(f"Could not understand time '{day_prefix_match.group(2)}'.")
        base_date = now_local.date() + timedelta(days=1 if prefix in ("tomorrow", "tmr") else 0)
        candidate_local = datetime(base_date.year, base_date.month, base_date.day, hm[0], hm[1], tzinfo=tz)
        candidate_utc = candidate_local.astimezone(timezone.utc)
        if candidate_utc <= now + timedelta(minutes=1):
            raise ValueError("That time is already in the past. Please pick a future time.")
        return candidate_utc, format_local_dt(candidate_utc, tz_name)

    # 3. Bare clock time -> today, or tomorrow if already passed
    bare_hm = _parse_clock(raw)
    if bare_hm is not None:
        candidate_local = datetime(
            now_local.year, now_local.month, now_local.day, bare_hm[0], bare_hm[1], tzinfo=tz
        )
        if candidate_local <= now_local + timedelta(minutes=1):
            candidate_local += timedelta(days=1)
        candidate_utc = candidate_local.astimezone(timezone.utc)
        return candidate_utc, format_local_dt(candidate_utc, tz_name)

    # 4. Explicit date + time
    normalized = re.sub(r"\s+", " ", raw.upper())
    explicit_formats = [
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %I:%M %p",
        "%Y-%m-%d %I:%M%p",
        "%Y-%m-%d %I %p",
        "%Y-%m-%d %I%p",
        "%Y/%m/%d %H:%M",
        "%m-%d %H:%M",
        "%m-%d %I:%M %p",
        "%b %d %H:%M",
        "%b %d %I:%M %p",
        "%b %d %I %p",
        "%b %d %Y %H:%M",
        "%b %d %Y %I:%M %p",
    ]
    for fmt in explicit_formats:
        try:
            parsed = datetime.strptime(normalized, fmt)
            if "%Y" not in fmt:
                parsed = parsed.replace(year=now_local.year)
                if parsed.replace(tzinfo=tz) <= now_local:
                    parsed = parsed.replace(year=now_local.year + 1)
            candidate_local = parsed.replace(tzinfo=tz)
            candidate_utc = candidate_local.astimezone(timezone.utc)
            if candidate_utc <= now + timedelta(minutes=1):
                raise ValueError("Scheduled time must be in the future.")
            return candidate_utc, format_local_dt(candidate_utc, tz_name)
        except ValueError as exc:
            if "must be in the future" in str(exc):
                raise
            continue

    raise ValueError(
        "Could not parse schedule time. Examples: `in 2h`, `08:30`, `tomorrow 9am`, `2026-12-03 18:00`."
    )


def serialize_caption(platform: str, caption: Any) -> str:
    """Serialize platform caption (BaseModel or str) to JSON for SQLite storage."""
    if hasattr(caption, "model_dump"):
        return json.dumps({"kind": platform, "data": caption.model_dump()})
    return json.dumps({"kind": "text", "data": str(caption or "")})


def deserialize_caption(platform: str, caption_json: str) -> Any:
    """Reconstruct platform caption object from stored JSON."""
    payload = json.loads(caption_json)
    data = payload.get("data")
    if platform == "youtube":
        return YoutubeCaption(**data)
    if platform == "linkedin":
        return LinkedinCaption(**data)
    return str(data or "")


class PublishScheduler:
    """Manages the `scheduled_posts` SQLite queue and background publishing worker."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.db_path = settings.paths.db_file
        self._schema_ready = False

    def ensure_schema(self) -> None:
        if self._schema_ready and Path(self.db_path).exists():
            return
        run_phase2_migration(self.db_path)
        self._schema_ready = True

    async def get_next_best_slot(self, platform: str, now_utc: Optional[datetime] = None) -> tuple[datetime, str]:
        """Compute the next non-colliding peak slot for `platform`."""
        self.ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "SELECT scheduled_at_utc FROM scheduled_posts "
                "WHERE platform = ? AND status IN ('queued', 'scheduled_native')",
                (platform,),
            )
            rows = await cursor.fetchall()
        existing = [_parse_utc_iso(r[0]) for r in rows if r[0]]
        return compute_next_best_slot(platform, self.settings, existing_scheduled_utc=existing, now_utc=now_utc)

    async def enqueue_post(
        self,
        job_id: str,
        platform: str,
        chat_id: int,
        caption: Any,
        video_path: str,
        scheduled_at_utc: datetime,
        mode: str = "local_queue",
        status: str = "queued",
        platform_url: Optional[str] = None,
    ) -> int:
        """Insert a scheduled publish entry into `scheduled_posts` and return its row ID."""
        self.ensure_schema()
        dt_utc = (
            scheduled_at_utc.replace(tzinfo=timezone.utc)
            if scheduled_at_utc.tzinfo is None
            else scheduled_at_utc.astimezone(timezone.utc)
        )
        utc_str = dt_utc.strftime(UTC_FMT)
        local_disp = format_local_dt(dt_utc, self.settings.scheduling.timezone)
        cap_json = serialize_caption(platform, caption)

        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                """
                INSERT INTO scheduled_posts (
                    job_id, platform, chat_id, caption_json, video_path,
                    scheduled_at_utc, local_display, mode, status, platform_url
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    platform,
                    chat_id,
                    cap_json,
                    video_path,
                    utc_str,
                    local_disp,
                    mode,
                    status,
                    platform_url,
                ),
            )
            await db.commit()
            sched_id = cur.lastrowid

        logger.info(
            f"Scheduled {platform} post #{sched_id} for Job {job_id} at {utc_str} (mode={mode})"
        )
        return int(sched_id)

    async def list_upcoming(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return upcoming queued / native-scheduled posts ordered soonest-first."""
        self.ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                SELECT id, job_id, platform, chat_id, scheduled_at_utc, local_display,
                       mode, status, platform_url, created_at
                FROM scheduled_posts
                WHERE status IN ('queued', 'scheduled_native', 'processing')
                ORDER BY scheduled_at_utc ASC
                LIMIT ?
                """,
                (limit,),
            )
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def cancel_post(self, schedule_id: int) -> Optional[dict[str, Any]]:
        """Cancel a queued/scheduled entry; returns the cancelled row or None if not cancellable."""
        self.ensure_schema()
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT * FROM scheduled_posts WHERE id = ? AND status IN ('queued', 'scheduled_native')",
                (schedule_id,),
            )
            row = await cur.fetchone()
            if not row:
                return None
            await db.execute(
                "UPDATE scheduled_posts SET status = 'cancelled' WHERE id = ?",
                (schedule_id,),
            )
            await db.commit()
            return dict(row)

    async def reschedule_post(self, schedule_id: int, new_utc: datetime) -> Optional[dict[str, Any]]:
        """Update scheduled time for an existing queued local post."""
        self.ensure_schema()
        dt_utc = new_utc.replace(tzinfo=timezone.utc) if new_utc.tzinfo is None else new_utc.astimezone(timezone.utc)
        utc_str = dt_utc.strftime(UTC_FMT)
        local_disp = format_local_dt(dt_utc, self.settings.scheduling.timezone)
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT * FROM scheduled_posts WHERE id = ? AND status = 'queued'",
                (schedule_id,),
            )
            row = await cur.fetchone()
            if not row:
                return None
            await db.execute(
                "UPDATE scheduled_posts SET scheduled_at_utc = ?, local_display = ? WHERE id = ?",
                (utc_str, local_disp, schedule_id),
            )
            await db.commit()
            updated = dict(row)
            updated["scheduled_at_utc"] = utc_str
            updated["local_display"] = local_disp
            return updated

    async def process_due_posts(
        self,
        bot: Any = None,
        now_utc: Optional[datetime] = None,
    ) -> int:
        """
        Dispatch any due `queued` posts and mark past-due `scheduled_native` items published.
        Returns number of posts processed.
        """
        self.ensure_schema()
        now = now_utc or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now_str = now.strftime(UTC_FMT)

        # 1. Mark due YouTube native-scheduled posts as published once release time arrives
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            nat_cur = await db.execute(
                "SELECT id, job_id, chat_id, caption_json, scheduled_at_utc, platform_url FROM scheduled_posts "
                "WHERE status = 'scheduled_native' AND scheduled_at_utc <= ?",
                (now_str,),
            )
            native_due = [dict(r) for r in await nat_cur.fetchall()]
            if native_due:
                await db.execute(
                    "UPDATE scheduled_posts SET status = 'published', published_at = ? "
                    "WHERE status = 'scheduled_native' AND scheduled_at_utc <= ?",
                    (now_str, now_str),
                )
                await db.commit()

        for nat in native_due:
            fc_status_note = ""
            try:
                from src.analytics import AnalyticsCollector, extract_youtube_video_id

                await AnalyticsCollector(self.settings).record_publication(
                    job_id=nat["job_id"],
                    platform="youtube",
                    platform_url=nat.get("platform_url"),
                    caption=nat.get("caption_json"),
                    published_at_utc=nat.get("scheduled_at_utc") or now_str,
                    privacy_status="public",
                )
                cap_obj = deserialize_caption("youtube", nat.get("caption_json") or "{}")
                fc_text = (getattr(cap_obj, "first_comment", None) or "").strip()
                yt_id = extract_youtube_video_id(nat.get("platform_url"))
                if fc_text and yt_id and self.settings.publishing.youtube.auto_first_comment:
                    from src.publishers.youtube_publisher import YoutubePublisher

                    yt_pub = YoutubePublisher(self.settings)
                    await yt_pub.post_first_comment(yt_id, fc_text)
                    fc_status_note = yt_pub.format_comment_status_html(cap_obj)
            except Exception as e:
                logger.warning(f"Failed post-release sync for native YouTube post: {e}")

            if bot is not None:
                try:
                    await bot.send_message(
                        chat_id=nat["chat_id"],
                        text=(
                            f"⏰ <b>Scheduled YouTube Short is now LIVE!</b>{fc_status_note}\n"
                            f"Job: <code>{html.escape(nat['job_id'][-8:])}</code>\n"
                            f"🔗 {html.escape(nat.get('platform_url') or '')}"
                        ),
                        parse_mode="HTML",
                    )
                except Exception as e:
                    logger.warning(f"Failed to notify Telegram for native YouTube release: {e}")

        # 2. Fetch due local_queue items
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                "SELECT * FROM scheduled_posts "
                "WHERE status = 'queued' AND scheduled_at_utc <= ? "
                "ORDER BY scheduled_at_utc ASC",
                (now_str,),
            )
            due_rows = [dict(r) for r in await cur.fetchall()]

        processed = 0
        for row in due_rows:
            sched_id = row["id"]
            # Atomically claim row
            async with aiosqlite.connect(self.db_path) as db:
                res = await db.execute(
                    "UPDATE scheduled_posts SET status = 'processing' WHERE id = ? AND status = 'queued'",
                    (sched_id,),
                )
                await db.commit()
                if res.rowcount == 0:
                    continue

            processed += 1
            platform = row["platform"]
            job_id = row["job_id"]
            chat_id = row["chat_id"]
            video_path = row["video_path"]

            try:
                if not Path(video_path).exists():
                    raise FileNotFoundError(f"Video file missing: {video_path}")

                caption = deserialize_caption(platform, row["caption_json"])
                self._last_publish_note = ""
                url = await self._publish_item(platform, video_path, caption)
                done_str = datetime.now(timezone.utc).strftime(UTC_FMT)

                async with aiosqlite.connect(self.db_path) as db:
                    await db.execute(
                        "UPDATE scheduled_posts SET status = 'published', platform_url = ?, published_at = ? WHERE id = ?",
                        (url, done_str, sched_id),
                    )
                    await db.commit()

                try:
                    from src.analytics import AnalyticsCollector

                    await AnalyticsCollector(self.settings).record_publication(
                        job_id=job_id,
                        platform=platform,
                        platform_url=url,
                        caption=caption,
                        published_at_utc=done_str,
                        privacy_status="public",
                    )
                except Exception as exc:
                    logger.warning(f"Failed to record analytics publication for scheduled #{sched_id}: {exc}")

                if bot is not None:
                    await self._notify_success(bot, chat_id, job_id, platform, url, caption, row["local_display"])

            except Exception as e:
                logger.exception(f"Scheduled publish #{sched_id} failed ({platform})")
                async with aiosqlite.connect(self.db_path) as db:
                    await db.execute(
                        "UPDATE scheduled_posts SET status = 'failed', error_message = ? WHERE id = ?",
                        (str(e), sched_id),
                    )
                    await db.commit()
                if bot is not None:
                    try:
                        await bot.send_message(
                            chat_id=chat_id,
                            text=(
                                f"❌ <b>Scheduled {html.escape(platform.upper())} Publish Failed</b>\n"
                                f"Queue ID: <code>#{sched_id}</code> | Job: <code>{html.escape(job_id[-8:])}</code>\n"
                                f"Error: {html.escape(str(e)[:500])}"
                            ),
                            parse_mode="HTML",
                        )
                    except Exception:
                        pass

        return processed + len(native_due)

    async def _publish_item(self, platform: str, video_path: str, caption: Any) -> str:
        if platform == "youtube":
            from src.publishers.youtube_publisher import YoutubePublisher
            pub = YoutubePublisher(self.settings)
            url = await pub.upload_video(video_path, caption)
            self._last_publish_note = pub.format_comment_status_html(caption)
            return url
        if platform == "tiktok":
            from src.publishers.tiktok_publisher import TiktokPublisher
            return await TiktokPublisher(self.settings).publish(video_path, caption)
        if platform == "linkedin":
            from src.publishers.linkedin_publisher import LinkedinPublisher
            pub = LinkedinPublisher(self.settings)
            url = await pub.publish(video_path, caption)
            self._last_publish_note = pub.format_comment_status_html(caption)
            return url
        raise NotImplementedError(f"Scheduled publishing not supported for '{platform}'")

    async def _notify_success(
        self,
        bot: Any,
        chat_id: int,
        job_id: str,
        platform: str,
        url: str,
        caption: Any,
        local_display: Optional[str],
    ) -> None:
        try:
            if platform == "tiktok":
                safe_cap = html.escape(str(caption or ""))
                if self.settings.publishing.tiktok.mode == "direct":
                    msg = (
                        f"⏰✅ <b>Scheduled TikTok Video Published!</b>\n"
                        f"Job: <code>{html.escape(job_id[-8:])}</code> ({html.escape(local_display or '')})\n"
                        f"Posted via TikTok Direct Post (<code>{html.escape(self.settings.publishing.tiktok.privacy_level)}</code>)."
                    )
                else:
                    msg = (
                        f"⏰✅ <b>Scheduled TikTok Video Sent to Inbox!</b>\n"
                        f"Job: <code>{html.escape(job_id[-8:])}</code> ({html.escape(local_display or '')})\n"
                        f"Open <b>TikTok mobile app → Inbox → System notifications</b> to post.\n\n"
                        f"<b>Tap to copy caption:</b>\n<pre>{safe_cap}</pre>"
                    )
            else:
                extra_note = getattr(self, "_last_publish_note", "") or ""
                msg = (
                    f"⏰✅ <b>Scheduled {html.escape(platform.capitalize())} Post Published!</b>\n"
                    f"Job: <code>{html.escape(job_id[-8:])}</code>{extra_note}\n"
                    f"🔗 {html.escape(url)}"
                )
            await bot.send_message(chat_id=chat_id, text=msg, parse_mode="HTML")
        except Exception as e:
            logger.warning(f"Failed to send scheduled publish confirmation to Telegram: {e}")

    async def run_worker_loop(self, bot: Any = None) -> None:
        """Background polling loop that dispatches due scheduled posts."""
        interval = max(5, int(self.settings.scheduling.poll_interval_seconds))
        logger.info(f"PublishScheduler worker started (poll interval: {interval}s)")
        try:
            while True:
                try:
                    await self.process_due_posts(bot=bot)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(f"PublishScheduler loop error: {e}")
                await asyncio.sleep(interval)
        except asyncio.CancelledError:
            logger.info("PublishScheduler worker stopped cleanly.")
            raise
