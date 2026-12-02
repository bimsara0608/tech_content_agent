"""
Tests for Phase 2 Milestone 4: Analytics Ingestion & Self-Improving Loop
(`src/analytics/collector.py`, `src/agents/optimizer.py`, Telegram handlers/callbacks,
and prompt feedback injection).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.editorial import (
    AttributionSpec,
    EditorialAgent,
    NarrationSpec,
    ScriptSegment,
    StorySpec,
    VisualBeat,
)
from src.agents.optimizer import (
    OPTIMIZER_CACHE_KEY,
    WEEKLY_DIGEST_KEY,
    StrategyOptimizerAgent,
)
from src.agents.publishers.linkedin import LinkedinCaption, LinkedinCaptionAgent
from src.agents.publishers.youtube import YoutubeCaption
from src.analytics import (
    AnalyticsCollector,
    extract_linkedin_post_urn,
    extract_tiktok_video_id,
    extract_youtube_video_id,
    parse_linkedin_metrics_reply,
)
from src.config import Settings, load_settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration
from src.scheduler import PublishScheduler


def _make_settings(tmp_path: Path, **analytics_overrides) -> Settings:
    settings = load_settings(project_root=Path(__file__).resolve().parent.parent)
    db_file = tmp_path / "m4_test.db"
    settings.paths.db_file = str(db_file)
    settings.paths.data_dir = str(tmp_path)
    settings.paths.db_dir = str(tmp_path)
    settings.scheduling.timezone = "Asia/Colombo"
    settings.authorized_user_ids = [8856462579]
    for key, val in analytics_overrides.items():
        setattr(settings.analytics, key, val)
    return settings


def _seed_job_and_spec(
    db_path: Path | str,
    job_id: str,
    topic: str = "Pocket 660W GaN Charger",
    hook: str = "Why does this 660W charger stay cool?",
    banner: str = "660W Pocket Sun",
    duration: float = 32.0,
) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(
            """
            INSERT INTO content_jobs (
                id, telegram_chat_id, source_url, source_platform, source_author,
                source_metadata, source_caption, current_state, video_duration_seconds
            ) VALUES (?, 8856462579, ?, 'instagram', '@maker', ?, 'Demo caption', 'PUBLISHED', ?)
            """,
            (job_id, f"https://example.com/{job_id}", json.dumps({"title": topic}), duration),
        )
        conn.execute(
            """
            INSERT INTO story_specs (
                job_id, version, topic, novelty, editorial_angle, audience,
                hook, script, visual_beats, visual_hook_banner, technical_domain,
                target_output_duration
            ) VALUES (?, 1, ?, 'Compact GaN design', 'Thermal engineering', 'Engineers', ?, '[]', '[]', ?, 'Power Electronics', ?)
            """,
            (job_id, topic, hook, banner, duration),
        )
        conn.commit()
    finally:
        conn.close()


class TestConfigAndMigration:
    def test_settings_load_analytics_defaults(self, tmp_path, monkeypatch):
        monkeypatch.setenv("YOUTUBE_API_KEY", "yt_test_key_123")
        from src.config import _load_env_secrets

        env_secrets = _load_env_secrets()
        assert env_secrets["youtube_api_key"] == "yt_test_key_123"

        settings = load_settings(project_root=Path(__file__).resolve().parent.parent)
        assert settings.analytics.enabled is True
        assert settings.analytics.youtube_checkpoints_hours == [6, 24, 72, 168]
        assert settings.analytics.linkedin_checkin_hours == [24, 72]
        assert settings.analytics.weekly_digest_day == 0

    def test_youtube_setup_scopes_include_readonly(self):
        from src.setup_youtube import SCOPES

        assert "https://www.googleapis.com/auth/youtube.upload" in SCOPES
        assert "https://www.googleapis.com/auth/youtube.readonly" in SCOPES

    def test_phase2_migration_creates_analytics_tables_idempotently(self, tmp_path):
        db_file = tmp_path / "schema.db"
        init_database(db_file)
        run_v2_migration(db_file)
        run_phase2_migration(db_file)
        run_phase2_migration(db_file)  # idempotent second run

        conn = sqlite3.connect(str(db_file))
        try:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            assert "analytics_tasks" in tables
            assert "agent_metadata" in tables
        finally:
            conn.close()


class TestParsers:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("https://youtube.com/shorts/98FsXaYfCQc", "98FsXaYfCQc"),
            ("https://www.youtube.com/watch?v=N7tTIqu80Us&t=5s", "N7tTIqu80Us"),
            ("https://youtu.be/AbCdEf12345", "AbCdEf12345"),
            ("98FsXaYfCQc", "98FsXaYfCQc"),
            ("https://www.tiktok.com/profile", None),
            (None, None),
        ],
    )
    def test_extract_youtube_video_id(self, raw, expected):
        assert extract_youtube_video_id(raw) == expected

    def test_extract_linkedin_and_tiktok_ids(self):
        urn = extract_linkedin_post_urn(
            "https://www.linkedin.com/feed/update/urn:li:ugcPost:7533855134695706624/"
        )
        assert urn == "urn:li:ugcPost:7533855134695706624"
        assert extract_tiktok_video_id("https://www.tiktok.com/profile") is None
        assert extract_tiktok_video_id("https://www.tiktok.com/@u/video/744112233445566") == "744112233445566"

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("40000 320 28", {"views": 40000, "likes": 320, "comments": 28, "shares": 0, "saves": 0}),
            ("40k, 320", {"views": 40000, "likes": 320, "comments": 0, "shares": 0, "saves": 0}),
            ("1.5k 80 4 2", {"views": 1500, "likes": 80, "comments": 4, "shares": 2, "saves": 0}),
            (
                "impressions: 12.5k reactions: 210 comments: 19 shares: 8",
                {"views": 12500, "likes": 210, "comments": 19, "shares": 8, "saves": 0},
            ),
        ],
    )
    def test_parse_linkedin_metrics_reply_valid(self, text, expected):
        assert parse_linkedin_metrics_reply(text) == expected

    def test_parse_linkedin_metrics_reply_invalid(self):
        with pytest.raises(ValueError):
            parse_linkedin_metrics_reply("not valid numbers")


class TestAnalyticsCollector:
    @pytest.mark.asyncio
    async def test_record_publication_and_backfill_idempotent(self, tmp_path):
        settings = _make_settings(tmp_path)
        collector = AnalyticsCollector(settings)
        collector.ensure_schema()
        _seed_job_and_spec(settings.paths.db_file, "job-001")

        # Insert historical scheduled_posts entries (one native YouTube, one published LinkedIn)
        scheduler = PublishScheduler(settings)
        scheduler.ensure_schema()
        await scheduler.enqueue_post(
            job_id="job-001",
            platform="youtube",
            chat_id=8856462579,
            caption=YoutubeCaption(title="GaN Charger #Shorts", description="Cool tech", tags=["GaN"]),
            video_path="dummy.mp4",
            scheduled_at_utc=datetime(2026, 12, 1, 14, 0, tzinfo=timezone.utc),
            mode="youtube_native",
            status="scheduled_native",
            platform_url="https://youtube.com/shorts/98FsXaYfCQc",
        )
        await scheduler.enqueue_post(
            job_id="job-001",
            platform="linkedin",
            chat_id=8856462579,
            caption=LinkedinCaption(title="GaN Thermal Post", commentary="Credit: @maker #Engineering"),
            video_path="dummy.mp4",
            scheduled_at_utc=datetime(2026, 12, 1, 4, 0, tzinfo=timezone.utc),
            mode="local_queue",
            status="published",
            platform_url="https://www.linkedin.com/feed/update/urn:li:ugcPost:7533855134695706624/",
        )

        added = await collector.backfill_from_scheduled_posts()
        assert added == 2
        # Running backfill a second time adds 0 duplicates
        assert await collector.backfill_from_scheduled_posts() == 0

        conn = sqlite3.connect(str(settings.paths.db_file))
        try:
            pubs = conn.execute(
                "SELECT platform, platform_post_id, published_at, privacy_status FROM publications ORDER BY platform"
            ).fetchall()
            assert len(pubs) == 2
            li_pub, yt_pub = pubs[0], pubs[1]
            assert li_pub[1] == "urn:li:ugcPost:7533855134695706624"
            assert yt_pub[1] == "98FsXaYfCQc"
            assert yt_pub[2] == "2026-12-01T14:00:00Z"  # Anchored to publishAt!
            assert yt_pub[3] == "scheduled"

            # Verify checkpoints: 2 LinkedIn + 4 YouTube = 6 tasks
            tasks = conn.execute(
                "SELECT platform, checkpoint_label, due_at_utc FROM analytics_tasks ORDER BY platform, checkpoint_hours"
            ).fetchall()
            assert [t[:2] for t in tasks] == [
                ("linkedin", "T+24h"),
                ("linkedin", "T+72h"),
                ("youtube", "T+6h"),
                ("youtube", "T+24h"),
                ("youtube", "T+72h"),
                ("youtube", "T+7d"),
            ]
            # YouTube T+6h checkpoint anchored to 14:00 -> 20:00Z
            assert tasks[2][2] == "2026-12-01T20:00:00Z"
        finally:
            conn.close()

    @pytest.mark.asyncio
    async def test_youtube_oauth_403_falls_back_to_ytdlp(self, tmp_path):
        settings = _make_settings(tmp_path)
        collector = AnalyticsCollector(settings)

        fake_oauth_fail = MagicMock(side_effect=RuntimeError("HttpError 403 insufficientPermissions"))
        fake_ytdlp_ok = MagicMock(
            return_value={
                "views": 1850,
                "likes": 92,
                "comments": 7,
                "shares": 0,
                "saves": 0,
                "source": "yt_dlp",
                "raw_data": {"id": "98FsXaYfCQc"},
            }
        )
        fake_token = MagicMock()
        fake_token.exists.return_value = True

        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(collector, "_fetch_youtube_via_oauth", fake_oauth_fail),
            patch.object(collector, "_fetch_youtube_via_ytdlp", fake_ytdlp_ok),
        ):
            res = await collector.fetch_youtube_metrics("https://youtube.com/shorts/98FsXaYfCQc")

        assert res["views"] == 1850
        assert res["likes"] == 92
        assert res["source"] == "yt_dlp"
        fake_oauth_fail.assert_called_once_with("98FsXaYfCQc")
        fake_ytdlp_ok.assert_called_once_with("98FsXaYfCQc")

    @pytest.mark.asyncio
    async def test_tiktok_skips_when_missing_scope_or_video_id(self, tmp_path):
        settings = _make_settings(tmp_path)
        collector = AnalyticsCollector(settings)

        metrics, reason = await collector.fetch_tiktok_metrics("https://www.tiktok.com/profile")
        assert metrics is None
        assert "No TikTok video_id" in reason

        fake_pub = MagicMock()
        fake_pub.token_path.exists.return_value = True
        fake_pub._load_token_data.return_value = {"scope": "user.info.basic,video.publish,video.upload"}

        with patch("src.publishers.tiktok_publisher.TiktokPublisher", return_value=fake_pub):
            metrics2, reason2 = await collector.fetch_tiktok_metrics(
                "https://www.tiktok.com/@creator/video/744112233445566"
            )
        assert metrics2 is None
        assert "video.list" in reason2

    @pytest.mark.asyncio
    async def test_process_due_analytics_collects_youtube_and_deduplicates_linkedin_prompt(self, tmp_path):
        settings = _make_settings(tmp_path)
        collector = AnalyticsCollector(settings)
        collector.ensure_schema()
        _seed_job_and_spec(settings.paths.db_file, "job-due-1")

        # Released 80h ago -> YouTube checkpoints & BOTH LinkedIn T+24h and T+72h are due!
        past_dt = datetime(2026, 11, 25, 4, 0, 0, tzinfo=timezone.utc)
        now_dt = past_dt + timedelta(hours=80)

        await collector.record_publication(
            job_id="job-due-1",
            platform="youtube",
            platform_url="https://youtube.com/shorts/98FsXaYfCQc",
            caption=YoutubeCaption(title="Test Short", description="Desc"),
            published_at_utc=past_dt,
        )
        li_pub_id = await collector.record_publication(
            job_id="job-due-1",
            platform="linkedin",
            platform_url="https://www.linkedin.com/feed/update/urn:li:ugcPost:7533855134695706624/",
            caption=LinkedinCaption(title="Test LinkedIn", commentary="Summary Credit: @maker"),
            published_at_utc=past_dt,
        )

        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()

        with patch.object(
            collector,
            "fetch_youtube_metrics",
            AsyncMock(
                return_value={
                    "views": 2400,
                    "likes": 110,
                    "comments": 9,
                    "shares": 0,
                    "saves": 0,
                    "source": "yt_dlp",
                    "raw_data": {},
                }
            ),
        ):
            summary = await collector.process_due_analytics(bot=mock_bot, now_utc=now_dt)

        assert summary["completed"] == 3  # 80h < 168h -> T+6h, T+24h, T+72h due!
        assert summary["skipped"] == 1    # T+24h superseded by T+72h LinkedIn check-in
        assert summary["prompted"] == 1   # Only ONE Telegram LinkedIn check-in sent!
        mock_bot.send_message.assert_awaited_once()

        # Verify manual LinkedIn logging completes open check-in & writes snapshot
        saved = await collector.record_manual_linkedin_metrics(li_pub_id, "40000 320 28")
        assert saved["views"] == 40000
        assert saved["likes"] == 320
        assert saved["comments"] == 28

        conn = sqlite3.connect(str(settings.paths.db_file))
        try:
            open_li = conn.execute(
                "SELECT COUNT(*) FROM analytics_tasks WHERE publication_id = ? AND status IN ('pending', 'prompted')",
                (li_pub_id,),
            ).fetchone()[0]
            assert open_li == 0
        finally:
            conn.close()

    @pytest.mark.asyncio
    async def test_process_due_analytics_due_at_72h_exact_counts(self, tmp_path):
        settings = _make_settings(tmp_path)
        collector = AnalyticsCollector(settings)
        collector.ensure_schema()
        _seed_job_and_spec(settings.paths.db_file, "job-due-2")

        past_dt = datetime(2026, 11, 20, 4, 0, 0, tzinfo=timezone.utc)
        now_dt = past_dt + timedelta(hours=200)  # all 4 checkpoints due
        await collector.record_publication(
            job_id="job-due-2",
            platform="youtube",
            platform_url="https://youtube.com/shorts/98FsXaYfCQc",
            published_at_utc=past_dt,
        )
        with patch.object(
            collector,
            "fetch_youtube_metrics",
            AsyncMock(return_value={"views": 500, "likes": 20, "comments": 1, "shares": 0, "saves": 0, "source": "yt_dlp", "raw_data": {}}),
        ):
            summary = await collector.process_due_analytics(bot=None, now_utc=now_dt)
        assert summary["completed"] == 4


class TestStrategyOptimizerAndFeedbackLoop:
    @pytest.mark.asyncio
    async def test_optimizer_analysis_prompt_feedback_and_weekly_digest_idempotency(self, tmp_path):
        settings = _make_settings(tmp_path, min_samples_for_feedback=2)
        collector = AnalyticsCollector(settings)
        collector.ensure_schema()

        _seed_job_and_spec(settings.paths.db_file, "job-a", topic="GaN 660W Charger", hook="Why so small?", banner="660W Pocket Sun", duration=32.0)
        _seed_job_and_spec(settings.paths.db_file, "job-b", topic="Drone NDT Sensor", hook="How drones see cracks", banner="Ultrasonic Drone", duration=55.0)

        # Publish Job A on Monday 09:00 Asia/Colombo (03:30 UTC) -> 40,000 LinkedIn impressions
        p1 = await collector.record_publication(
            job_id="job-a",
            platform="linkedin",
            platform_url="https://www.linkedin.com/feed/update/urn:li:ugcPost:1111/",
            caption=LinkedinCaption(title="GaN 660W Charger", commentary="Credit: @a #Tech"),
            published_at_utc="2026-11-30T03:30:00Z",
        )
        await collector.record_manual_linkedin_metrics(p1, "40000 320 28")

        # Publish Job B on Tuesday 19:00 Asia/Colombo (13:30 UTC) -> 3,200 YouTube views
        p2 = await collector.record_publication(
            job_id="job-b",
            platform="youtube",
            platform_url="https://youtube.com/shorts/N7tTIqu80Us",
            caption=YoutubeCaption(title="Ultrasonic NDT Drone #Shorts", description="Desc"),
            published_at_utc="2026-12-01T13:30:00Z",
        )
        await collector._insert_analytics_snapshot(
            p2,
            "job-b",
            "youtube",
            "N7tTIqu80Us",
            {"views": 3200, "likes": 140, "comments": 12, "shares": 0, "saves": 0, "source": "yt_dlp", "raw_data": {}},
        )

        optimizer = StrategyOptimizerAgent(settings)
        report = await optimizer.analyze_performance(use_llm=False)

        assert report.total_publications == 2
        assert report.measured_publications == 2
        assert report.total_views == 43200
        assert report.best_duration_bucket == "medium (26-40s)"
        assert report.best_posting_slots[0]["label"] == "Mon 09:00"
        assert "660W Pocket Sun" in "\n".join(report.rules)

        # Prompt feedback injection works cleanly when >= min_samples_for_feedback
        block = optimizer.get_prompt_feedback_block(platform="linkedin")
        assert "PERFORMANCE LEARNINGS" in block
        assert "Mon 09:00" in block

        # Disabled flag suppresses injection cleanly
        settings.analytics.inject_learnings_into_prompts = False
        assert optimizer.get_prompt_feedback_block() == ""
        settings.analytics.inject_learnings_into_prompts = True

        # Weekly digest sends once on Monday 09:15 Asia/Colombo (03:45 UTC) & is idempotent same ISO week
        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()
        monday_0915_local_as_utc = datetime(2026, 12, 7, 3, 45, tzinfo=timezone.utc)

        with patch.object(optimizer, "_synthesize_with_llm", AsyncMock(return_value=None)):
            sent1 = await optimizer.maybe_send_weekly_digest(bot=mock_bot, now_utc=monday_0915_local_as_utc)
            sent2 = await optimizer.maybe_send_weekly_digest(
                bot=mock_bot,
                now_utc=monday_0915_local_as_utc + timedelta(hours=2),
            )

        assert sent1 is True
        assert sent2 is False
        mock_bot.send_message.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_editorial_and_linkedin_inject_cached_learnings(self, tmp_path):
        settings = _make_settings(tmp_path, min_samples_for_feedback=1)
        collector = AnalyticsCollector(settings)
        collector.ensure_schema()
        _seed_job_and_spec(settings.paths.db_file, "job-fb-1", banner=" Pocket Reactor ")
        pub_id = await collector.record_publication(
            job_id="job-fb-1",
            platform="linkedin",
            published_at_utc="2026-11-30T03:30:00Z",
        )
        await collector.record_manual_linkedin_metrics(pub_id, "25000 180 12")
        await StrategyOptimizerAgent(settings).analyze_performance(use_llm=False)

        # 1. Verify LinkedinCaptionAgent injects PERFORMANCE LEARNINGS into user_prompt
        li_agent = LinkedinCaptionAgent(settings)
        li_agent.llm = MagicMock()
        li_agent.llm.generate_structured = AsyncMock(
            return_value=LinkedinCaption(
                title="Test Title",
                commentary="Summary text Credit: @maker #Engineering",
                first_comment="Reference: https://example.com",
            )
        )
        dummy_spec = StorySpec(
            topic="Topic",
            novelty="Novelty",
            editorial_angle="Angle",
            audience="Engineers",
            hook="Opening hook line",
            visual_hook_banner="Pocket Reactor",
            ending_type="practical_takeaway",
            script=[ScriptSegment(start_time=0.0, end_time=3.0, speaker="NARRATOR", text="Hello world")],
            visual_beats=[VisualBeat(start_time=0.0, end_time=3.0, description="Clip")],
            attribution=AttributionSpec(original_creator="Maker"),
            narration=NarrationSpec(
                language="en",
                target_duration_seconds=20.0,
                estimated_duration_seconds=1.0,
                word_count=2,
                target_wpm=145,
                timing_status="PASS",
            ),
        )
        await li_agent.generate_caption(dummy_spec)
        li_prompt = li_agent.llm.generate_structured.call_args.kwargs["user_prompt"]
        assert "PERFORMANCE LEARNINGS FROM PREVIOUS POSTS" in li_prompt

        # 2. Verify EditorialAgent.generate_draft merges learnings into research_context
        ed_agent = EditorialAgent(settings)
        with (
            patch.object(
                ed_agent.researcher,
                "research_topic",
                AsyncMock(
                    return_value=SimpleNamespace(
                        to_prompt_block=lambda: "RESEARCH FACTS",
                        verified_facts=[],
                        summary=None,
                        official_creator_or_org=None,
                    )
                ),
            ),
            patch.object(ed_agent, "_generate_with_timing_loop", AsyncMock(return_value=dummy_spec)) as mock_gen,
            patch.object(ed_agent, "_validate_and_fix_ending", AsyncMock(return_value=dummy_spec)),
            patch.object(ed_agent, "_validate_and_fix_hook", AsyncMock(return_value=dummy_spec)),
            patch.object(ed_agent, "_save_story_spec", AsyncMock()),
        ):
            await ed_agent.generate_draft("job-fb-1")

        ctx_passed = mock_gen.call_args.kwargs["research_context"]
        assert "RESEARCH FACTS" in ctx_passed
        assert "PERFORMANCE LEARNINGS FROM PREVIOUS POSTS" in ctx_passed


class TestTelegramAnalyticsHandlersAndCallbacks:
    @pytest.mark.asyncio
    async def test_analytics_and_logstats_commands(self, tmp_path):
        from src.telegram_bot.callbacks import handle_callback_query
        from src.telegram_bot.handlers import analytics_command, handle_message, logstats_command

        settings = _make_settings(tmp_path)
        collector = AnalyticsCollector(settings)
        collector.ensure_schema()
        _seed_job_and_spec(settings.paths.db_file, "job-tg-1", topic="Laser Cleaner")
        pub_id = await collector.record_publication(
            job_id="job-tg-1",
            platform="linkedin",
            platform_url="https://www.linkedin.com/feed/update/urn:li:ugcPost:999/",
            caption=LinkedinCaption(title="Laser Rust Cleaner", commentary="Credit: @maker #Laser"),
            published_at_utc="2026-11-30T03:30:00Z",
        )

        # Create an open analytics task so skipstats callback can be tested too
        conn = sqlite3.connect(str(settings.paths.db_file))
        task_id = conn.execute(
            "SELECT id FROM analytics_tasks WHERE publication_id = ? LIMIT 1", (pub_id,)
        ).fetchone()[0]
        conn.close()

        # 1. `/logstats 12k 95 7` inline command
        reply_mock = AsyncMock()
        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=8856462579),
            effective_chat=SimpleNamespace(id=8856462579),
            message=SimpleNamespace(reply_text=reply_mock, text="/logstats 12k 95 7"),
        )
        context = SimpleNamespace(
            args=["12k", "95", "7"],
            user_data={},
            bot_data={"settings": settings, "authorized_users": [8856462579]},
            application=SimpleNamespace(bot_data={"settings": settings}),
        )
        await logstats_command(update, context)
        saved_html = reply_mock.call_args.kwargs.get("text") or reply_mock.call_args.args[0]
        assert "12,000" in saved_html
        assert "95" in saved_html

        # 2. `/analytics` shows recorded impressions cleanly
        reply_mock.reset_mock()
        await analytics_command(update, context)
        digest_html = reply_mock.call_args.args[0]
        assert "Analytics & Strategy Digest" in digest_html
        assert "12,000" in digest_html

        # 3. `logstats-{pub_id}_{task_id}` callback sets waiting state, reply updates metrics
        query_mock = MagicMock()
        query_mock.answer = AsyncMock()
        query_mock.edit_message_text = AsyncMock()
        query_mock.data = f"logstats-{pub_id}_{task_id}"
        cb_update = SimpleNamespace(callback_query=query_mock)
        await handle_callback_query(cb_update, context)
        assert context.user_data["waiting_for_linkedin_metrics"] == (pub_id, task_id)

        reply_mock.reset_mock()
        msg_update = SimpleNamespace(
            effective_user=SimpleNamespace(id=8856462579),
            effective_chat=SimpleNamespace(id=8856462579),
            message=SimpleNamespace(reply_text=reply_mock, text="45000 410 35"),
        )
        await handle_message(msg_update, context)
        assert "waiting_for_linkedin_metrics" not in context.user_data
        assert "45,000" in reply_mock.call_args.args[0]

        # 4. `skipstats-{task_id}_{pub_id}` callback marks skipped cleanly
        query_mock.edit_message_text.reset_mock()
        query_mock.data = f"skipstats-{task_id}_{pub_id}"
        await handle_callback_query(cb_update, context)
        conn = sqlite3.connect(str(settings.paths.db_file))
        st = conn.execute("SELECT status FROM analytics_tasks WHERE id = ?", (task_id,)).fetchone()[0]
        conn.close()
        assert st == "skipped"
