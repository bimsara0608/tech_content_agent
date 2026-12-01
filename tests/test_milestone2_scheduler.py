"""Tests for Phase 2 Milestone 2: Smart Publish Scheduler & Queue Worker."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import aiosqlite
import pytest

from src.agents.publishers.linkedin import LinkedinCaption
from src.agents.publishers.youtube import YoutubeCaption
from src.config import Settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration
from src.publishers.youtube_publisher import YoutubePublisher
from src.scheduler import (
    PublishScheduler,
    compute_next_best_slot,
    deserialize_caption,
    parse_custom_schedule_time,
    serialize_caption,
)


def _make_settings(tmp_path: Path, tz: str = "Asia/Colombo") -> Settings:
    s = Settings()
    s.paths = s.paths.resolve(tmp_path)
    Path(s.paths.db_dir).mkdir(parents=True, exist_ok=True)
    init_database(s.paths.db_file)
    run_v2_migration(s.paths.db_file)
    run_phase2_migration(s.paths.db_file)
    s.scheduling.timezone = tz
    return s


async def _insert_job(db_path: str, job_id: str) -> None:
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """
            INSERT INTO content_jobs
            (id, correlation_id, source_url, source_platform, current_state, created_at, updated_at)
            VALUES (?, ?, 'https://example.com', 'instagram', 'WAITING_PLATFORM_SELECTION',
                    '2026-12-01T00:00:00Z', '2026-12-01T00:00:00Z')
            """,
            (job_id, f"corr-{job_id}"),
        )
        await db.commit()


class TestSlotOptimizerAndTimeParser:
    def test_compute_next_best_slot_picks_preferred_day_and_avoids_collision(self, tmp_path: Path):
        s = _make_settings(tmp_path, tz="Asia/Colombo")
        tz = ZoneInfo("Asia/Colombo")
        # Tuesday 2026-12-01 07:00 AM local -> 07:30 AM is first LinkedIn slot
        now_local = datetime(2026, 12, 1, 7, 0, tzinfo=tz)
        now_utc = now_local.astimezone(timezone.utc)

        slot1_utc, label1 = compute_next_best_slot("linkedin", s, existing_scheduled_utc=[], now_utc=now_utc)
        assert slot1_utc.astimezone(tz).hour == 7
        assert slot1_utc.astimezone(tz).minute == 30
        assert "Asia/Colombo" in label1

        # With 07:30 occupied and min_gap=120m, 08:30 collides (60m < 120m), so picks 12:15 PM!
        slot2_utc, _ = compute_next_best_slot(
            "linkedin", s, existing_scheduled_utc=[slot1_utc], now_utc=now_utc
        )
        assert slot2_utc.astimezone(tz).hour == 12
        assert slot2_utc.astimezone(tz).minute == 15

    def test_parse_custom_schedule_time_variants(self, tmp_path: Path):
        tz_name = "Asia/Colombo"
        tz = ZoneInfo(tz_name)
        now_local = datetime(2026, 12, 1, 10, 0, tzinfo=tz)
        now_utc = now_local.astimezone(timezone.utc)

        # Relative
        dt_rel, _ = parse_custom_schedule_time("in 2h", tz_name, now_utc=now_utc)
        assert dt_rel == now_utc + timedelta(hours=2)

        # Bare clock already passed today (08:30 < 10:00) -> rolls to tomorrow 08:30
        dt_roll, _ = parse_custom_schedule_time("08:30", tz_name, now_utc=now_utc)
        assert dt_roll.astimezone(tz).day == 2
        assert dt_roll.astimezone(tz).hour == 8 and dt_roll.astimezone(tz).minute == 30

        # Tomorrow 9am
        dt_tmr, _ = parse_custom_schedule_time("tomorrow 9am", tz_name, now_utc=now_utc)
        assert dt_tmr.astimezone(tz).day == 2
        assert dt_tmr.astimezone(tz).hour == 9

        # Explicit date
        dt_exp, _ = parse_custom_schedule_time("2026-12-05 18:45", tz_name, now_utc=now_utc)
        assert (dt_exp.astimezone(tz).day, dt_exp.astimezone(tz).hour, dt_exp.astimezone(tz).minute) == (5, 18, 45)

        # Explicit past date rejected
        with pytest.raises(ValueError):
            parse_custom_schedule_time("2026-11-01 08:00", tz_name, now_utc=now_utc)


class TestSchedulerQueueAndExecution:
    @pytest.mark.asyncio
    async def test_caption_serialization_roundtrip(self):
        yt = YoutubeCaption(title="Test Short #Shorts", description="Desc #Shorts")
        li = LinkedinCaption(title="Test LinkedIn", commentary="Short summary. Credit: Org #Tech")
        assert deserialize_caption("youtube", serialize_caption("youtube", yt)) == yt
        assert deserialize_caption("linkedin", serialize_caption("linkedin", li)) == li
        assert deserialize_caption("tiktok", serialize_caption("tiktok", "TikTok #fyp")) == "TikTok #fyp"

    @pytest.mark.asyncio
    async def test_enqueue_list_cancel_and_due_dispatch(self, tmp_path: Path):
        s = _make_settings(tmp_path)
        job_id = "job-sched-001"
        await _insert_job(s.paths.db_file, job_id)

        video_file = tmp_path / "final.mp4"
        video_file.write_bytes(b"fake-mp4")

        scheduler = PublishScheduler(s)
        future_utc = datetime.now(timezone.utc) + timedelta(hours=3)
        li_cap = LinkedinCaption(title="NDT Drone", commentary="Summary. Credit: Org #Robotics")

        sched_id = await scheduler.enqueue_post(
            job_id=job_id,
            platform="linkedin",
            chat_id=12345,
            caption=li_cap,
            video_path=str(video_file),
            scheduled_at_utc=future_utc,
        )
        upcoming = await scheduler.list_upcoming()
        assert len(upcoming) == 1
        assert upcoming[0]["id"] == sched_id

        # Not due yet -> 0 processed
        assert await scheduler.process_due_posts() == 0

        # Make it due and verify dispatch + Telegram alert
        due_utc = datetime.now(timezone.utc) - timedelta(seconds=10)
        await scheduler.reschedule_post(sched_id, due_utc)

        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()

        with patch.object(
            PublishScheduler, "_publish_item", new=AsyncMock(return_value="https://www.linkedin.com/feed/update/123/")
        ) as mock_pub:
            count = await scheduler.process_due_posts(bot=mock_bot)

        assert count == 1
        mock_pub.assert_awaited_once()
        mock_bot.send_message.assert_awaited_once()
        assert await scheduler.list_upcoming() == []

        # Enqueue another and test cancel
        sched_id2 = await scheduler.enqueue_post(
            job_id=job_id,
            platform="tiktok",
            chat_id=12345,
            caption="Short #fyp",
            video_path=str(video_file),
            scheduled_at_utc=future_utc,
        )
        cancelled = await scheduler.cancel_post(sched_id2)
        assert cancelled is not None
        assert cancelled["id"] == sched_id2
        assert await scheduler.list_upcoming() == []

    @pytest.mark.asyncio
    async def test_youtube_native_publish_at_sets_private_and_publishAt(self, tmp_path: Path):
        s = _make_settings(tmp_path)
        video_file = tmp_path / "yt.mp4"
        video_file.write_bytes(b"fake-mp4")

        pub = YoutubePublisher(s)
        mock_insert = MagicMock()
        mock_insert.next_chunk.return_value = (None, {"id": "yt123"})
        mock_videos = MagicMock()
        mock_videos.insert.return_value = mock_insert
        mock_service = MagicMock()
        mock_service.videos.return_value = mock_videos

        sched_time = datetime(2026, 12, 5, 14, 0, tzinfo=timezone.utc)
        with patch.object(pub, "_get_authenticated_service", return_value=mock_service):
            url = await pub.upload_video(
                str(video_file),
                YoutubeCaption(title="Test #Shorts", description="Desc #Shorts"),
                publish_at=sched_time,
            )

        assert url == "https://youtube.com/shorts/yt123"
        insert_body = mock_videos.insert.call_args.kwargs["body"]
        assert insert_body["status"]["privacyStatus"] == "private"
        assert insert_body["status"]["publishAt"] == "2026-12-05T14:00:00Z"
