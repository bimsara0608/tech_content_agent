"""
Tests for official product URL research extraction, non-social first comments,
YouTube & LinkedIn first-comment posting, TikTok safety, setup_youtube scope checks,
and Telegram 4-option first-comment review controls.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.editorial import (
    AttributionSpec,
    NarrationSpec,
    ScriptSegment,
    StorySpec,
    VisualBeat,
)
from src.agents.publishers import (
    merge_official_url_into_first_comment,
    replace_link_in_first_comment,
    strip_social_urls,
)
from src.agents.publishers.linkedin import LinkedinCaption, LinkedinCaptionAgent
from src.agents.publishers.youtube import YoutubeCaption, YoutubeCaptionAgent
from src.agents.researcher import (
    ProductResearchAgent,
    ResearchReport,
    _select_best_official_url,
    is_social_or_blocked_url,
)
from src.config import load_settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration
from src.publishers.youtube_publisher import YoutubePublisher
from src.scheduler import PublishScheduler


def _make_settings(tmp_path: Path):
    settings = load_settings(project_root=Path(__file__).resolve().parent.parent)
    db_file = tmp_path / "fc_test.db"
    settings.paths.db_file = str(db_file)
    settings.paths.data_dir = str(tmp_path)
    settings.paths.db_dir = str(tmp_path)
    settings.paths.renders_dir = str(tmp_path / "renders")
    settings.authorized_user_ids = [8856462579]
    return settings


def _make_spec(official_url: str | None = "https://unitree.com/go2", org: str | None = "Unitree Robotics") -> StorySpec:
    return StorySpec(
        topic="Unitree Go2 Quadruped",
        novelty="4D LiDAR navigation",
        editorial_angle="Autonomous terrain sensing",
        audience="Robotics Engineers",
        hook="This quadruped maps stairs in real time.",
        visual_hook_banner="4D LiDAR Quadruped",
        ending_type="practical_takeaway",
        attribution=AttributionSpec(original_creator=org, original_organization=org),
        script=[ScriptSegment(start_time=0.0, end_time=15.0, speaker="NARRATOR", text="Unitree Go2 uses 4D LiDAR.")],
        visual_beats=[VisualBeat(start_time=0.0, end_time=15.0, description="Robot walking stairs")],
        narration=NarrationSpec(
            language="en",
            target_duration_seconds=15.0,
            estimated_duration_seconds=15.0,
            word_count=6,
            target_wpm=145,
            timing_status="PASS",
        ),
        research_report=ResearchReport(
            verified_facts=["4D LiDAR L1 with 360x90 FOV"],
            official_creator_or_org=org,
            official_product_url=official_url,
            summary="Unitree Go2 is a quadruped robot with wide-angle 4D LiDAR.",
            provider="ddgs",
        ),
    )


class TestOfficialUrlSelectionAndHelpers:
    def test_select_best_official_url_skips_social_and_prefers_company_domain(self):
        candidates = [
            "https://www.instagram.com/reel/abc/",
            "https://www.youtube.com/watch?v=xyz",
            "https://techcrunch.com/2025/01/01/unitree-go2-news/",
            "https://www.unitree.com/go2/",
        ]
        picked = _select_best_official_url(
            candidates,
            org_name="Unitree Robotics",
            product_hint="Unitree Go2 quadruped",
        )
        assert picked == "https://www.unitree.com/go2/"
        assert is_social_or_blocked_url("https://www.tiktok.com/@user/video/123") is True
        assert is_social_or_blocked_url("https://www.unitree.com/go2/") is False

    def test_strip_social_urls_and_replace_link_preserve_comment_text(self):
        cleaned = strip_social_urls(
            "Does 4D LiDAR beat stereo depth outdoors?\n\nOriginal source / reference: https://www.instagram.com/reel/abc/"
        )
        assert "instagram.com" not in cleaned
        assert "4D LiDAR" in cleaned

        merged = merge_official_url_into_first_comment(
            "What payload would you mount on this?\nWatch: https://instagram.com/reel/abc",
            official_url="https://www.unitree.com/go2/",
            org_or_product="Unitree Robotics",
        )
        assert "instagram.com" not in merged
        assert "https://www.unitree.com/go2/" in merged
        assert "Official Unitree Robotics page:" in merged
        assert "What payload would you mount on this?" in merged

        replaced = replace_link_in_first_comment(
            merged,
            new_url="https://shop.unitree.com/products/unitree-go2",
        )
        assert "https://shop.unitree.com/products/unitree-go2" in replaced
        assert "https://www.unitree.com/go2/" not in replaced
        assert "What payload would you mount on this?" in replaced

    @pytest.mark.asyncio
    async def test_research_enrich_official_url_rejects_social_links(self, tmp_path):
        settings = _make_settings(tmp_path)
        agent = ProductResearchAgent(settings)

        initial_report = ResearchReport(
            queries_run=["Ziyan F15 drone"],
            verified_facts=["Autonomous battery swap dock"],
            official_creator_or_org="Ziyan UAS",
            source_urls=["https://www.instagram.com/reel/xyz"],
            summary="Ziyan F15 autonomous dock",
            provider="ddgs",
        )

        with (
            patch.object(
                agent,
                "_search_ddgs",
                AsyncMock(return_value=[{"title": "Ziyan Official", "url": "https://www.ziyanuas.com/f15", "body": "Official"}]),
            ),
            patch.object(
                agent,
                "_resolve_and_verify_url",
                AsyncMock(return_value="https://www.ziyanuas.com/f15"),
            ),
        ):
            enriched = await agent._enrich_official_product_url(initial_report, source_title="Ziyan F15")

        assert enriched.official_product_url == "https://www.ziyanuas.com/f15"


class TestPlatformAgentsAndPublishersFirstComment:
    @pytest.mark.asyncio
    async def test_linkedin_and_youtube_agents_use_official_url_not_video_url(self, tmp_path):
        settings = _make_settings(tmp_path)
        spec = _make_spec(official_url="https://www.unitree.com/go2/", org="Unitree Robotics")

        li_agent = LinkedinCaptionAgent(settings)
        li_agent.llm = MagicMock()
        li_agent.llm.generate_structured = AsyncMock(
            return_value=LinkedinCaption(
                title="Unitree Go2 4D LiDAR Navigation",
                commentary="Compact quadruped with real-time terrain mapping.\n\nCredit: Unitree Robotics\n#Robotics #Engineering",
                first_comment="See original video: https://www.instagram.com/reel/DehVsEVj7v9/\nHow would you deploy this?",
            )
        )
        li_cap = await li_agent.generate_caption(
            spec,
            source_platform="instagram",
            source_url="https://www.instagram.com/reel/DehVsEVj7v9/",
        )
        assert "instagram.com" not in (li_cap.first_comment or "")
        assert "https://www.unitree.com/go2/" in (li_cap.first_comment or "")
        assert "How would you deploy this?" in (li_cap.first_comment or "")

        yt_agent = YoutubeCaptionAgent(settings)
        yt_agent.llm = MagicMock()
        yt_agent.llm.generate_structured = AsyncMock(
            return_value=YoutubeCaption(
                title="Unitree Go2 4D LiDAR Quadruped #Shorts",
                description="Real-time 4D LiDAR navigation.\n\n#Robotics #Shorts",
                tags=["Unitree Go2", "quadruped"],
                first_comment="Would you test this outdoors?",
            )
        )
        yt_cap = await yt_agent.generate_caption(spec)
        assert "https://www.unitree.com/go2/" in (yt_cap.first_comment or "")
        assert "Would you test this outdoors?" in (yt_cap.first_comment or "")

    @pytest.mark.asyncio
    async def test_youtube_publisher_posts_first_comment_live_and_scheduled_release(self, tmp_path):
        settings = _make_settings(tmp_path)
        init_database(settings.paths.db_file)
        run_v2_migration(settings.paths.db_file)
        run_phase2_migration(settings.paths.db_file)

        video_file = tmp_path / "yt.mp4"
        video_file.write_bytes(b"mp4bytes")

        mock_upload_req = MagicMock()
        mock_upload_req.next_chunk.return_value = (None, {"id": "ytLive12345"})
        mock_comment_exec = MagicMock()
        mock_comment_exec.execute.return_value = {"id": "cmt_1"}

        mock_service = MagicMock()
        mock_service.videos.return_value.insert.return_value = mock_upload_req
        mock_service.commentThreads.return_value.insert.return_value = mock_comment_exec

        pub = YoutubePublisher(settings)
        pub._get_authenticated_service = MagicMock(return_value=mock_service)

        cap = YoutubeCaption(
            title="Unitree Go2 #Shorts",
            description="Short desc #Shorts",
            tags=["Robotics"],
            first_comment="Official Unitree Robotics page: https://www.unitree.com/go2/",
        )
        url = await pub.upload_video(str(video_file), cap)
        assert url == "https://youtube.com/shorts/ytLive12345"
        assert pub.last_comment_posted is True
        mock_service.commentThreads.return_value.insert.assert_called_once()

        # Scheduled native upload waits until release time before posting first comment
        mock_service.commentThreads.return_value.insert.reset_mock()
        mock_upload_req.next_chunk.return_value = (None, {"id": "ytSched9876"})
        sched_url = await pub.upload_video(
            str(video_file),
            cap,
            publish_at=datetime(2026, 12, 10, 13, 0, tzinfo=timezone.utc),
        )
        assert sched_url == "https://youtube.com/shorts/ytSched9876"
        assert pub.last_comment_posted is None
        mock_service.commentThreads.return_value.insert.assert_not_called()

        # Now enqueue as scheduled_native and verify PublishScheduler posts the first comment on release
        conn = sqlite3.connect(settings.paths.db_file)
        conn.execute(
            "INSERT INTO content_jobs (id, telegram_chat_id, source_url, source_platform, current_state) "
            "VALUES ('job-yt-sched', 8856462579, 'https://example.com/v', 'instagram', 'PUBLISHING')"
        )
        conn.commit()
        conn.close()

        scheduler = PublishScheduler(settings)
        await scheduler.enqueue_post(
            job_id="job-yt-sched",
            platform="youtube",
            chat_id=8856462579,
            caption=cap,
            video_path=str(video_file),
            scheduled_at_utc=datetime(2026, 12, 1, 13, 0, tzinfo=timezone.utc),
            mode="youtube_native",
            status="scheduled_native",
            platform_url="https://youtube.com/shorts/ytSched9876",
        )
        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()
        with patch("src.publishers.youtube_publisher.YoutubePublisher", return_value=pub):
            processed = await scheduler.process_due_posts(
                bot=mock_bot,
                now_utc=datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc),
            )
        assert processed == 1
        mock_service.commentThreads.return_value.insert.assert_called_once()
        sent_html = mock_bot.send_message.call_args.kwargs["text"]
        assert "First comment posted automatically" in sent_html


class TestTelegramFirstCommentFourChoices:
    @pytest.mark.asyncio
    async def test_caption_preview_shows_four_first_comment_choices_and_handles_all_flows(self, tmp_path):
        from src.telegram_bot.callbacks import handle_callback_query
        from src.telegram_bot.handlers import generate_caption_for_platform, handle_message

        settings = _make_settings(tmp_path)
        init_database(settings.paths.db_file)
        run_v2_migration(settings.paths.db_file)
        run_phase2_migration(settings.paths.db_file)

        spec = _make_spec(official_url="https://www.unitree.com/go2/", org="Unitree Robotics")
        conn = sqlite3.connect(settings.paths.db_file)
        conn.execute(
            "INSERT INTO content_jobs (id, telegram_chat_id, source_url, source_platform, source_author, current_state) "
            "VALUES ('job-fc-1', 8856462579, 'https://www.instagram.com/reel/xyz', 'instagram', '@curated', 'FINAL_APPROVED')"
        )
        conn.execute(
            "INSERT INTO story_specs (job_id, version, topic, novelty, editorial_angle, audience, hook, script, visual_beats, attribution, source_facts) "
            "VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "job-fc-1",
                spec.topic,
                spec.novelty,
                spec.editorial_angle,
                spec.audience,
                spec.hook,
                json.dumps([s.model_dump() for s in spec.script]),
                json.dumps([v.model_dump() for v in spec.visual_beats]),
                spec.attribution.model_dump_json(),
                spec.research_report.model_dump_json(),
            ),
        )
        conn.commit()
        conn.close()

        mock_bot = MagicMock()
        mock_bot.edit_message_text = AsyncMock()
        context = SimpleNamespace(
            user_data={},
            bot_data={"settings": settings, "authorized_users": [8856462579]},
            bot=mock_bot,
            application=SimpleNamespace(bot_data={"settings": settings}, bot=mock_bot),
        )

        # 1. Generate LinkedIn caption preview -> Stage 1 shows ALL 4 first-comment choices
        li_out = LinkedinCaption(
            title="Unitree Go2 4D LiDAR",
            commentary="Quadruped mapping.\n\nCredit: Unitree Robotics\n#Robotics",
            first_comment="What payload would you test?\n\nOfficial Unitree Robotics page: https://www.unitree.com/go2/",
        )
        with patch("src.agents.publishers.linkedin.LinkedinCaptionAgent.generate_caption", AsyncMock(return_value=li_out)):
            await generate_caption_for_platform(8856462579, context, "job-fc-1", "linkedin", message_id_to_edit=101)

        preview_call = mock_bot.edit_message_text.call_args_list[-1].kwargs
        assert "https://www.unitree.com/go2/" in preview_call["text"]
        assert "Review Link" in preview_call["text"]
        btn_callbacks = [b.callback_data for row in preview_call["reply_markup"].inline_keyboard for b in row]
        assert "fc-ok-linkedin_job-fc-1" in btn_callbacks
        assert "fc-link-linkedin_job-fc-1" in btn_callbacks
        assert "fc-custom-linkedin_job-fc-1" in btn_callbacks
        assert "fc-none-linkedin_job-fc-1" in btn_callbacks
        assert "post-now-linkedin_job-fc-1" not in btn_callbacks

        # 2. Choice A: Approve first comment -> moves to Stage 2 publish controls
        query = MagicMock()
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()
        query.message = SimpleNamespace(chat_id=8856462579, message_id=101, text="preview")
        query.data = "fc-ok-linkedin_job-fc-1"
        await handle_callback_query(SimpleNamespace(callback_query=query), context)

        stage2_markup = query.edit_message_text.call_args.kwargs["reply_markup"]
        stage2_cbs = [b.callback_data for row in stage2_markup.inline_keyboard for b in row]
        assert "post-now-linkedin_job-fc-1" in stage2_cbs
        assert "fc-reopen-linkedin_job-fc-1" in stage2_cbs
        assert context.user_data["fc_status_linkedin_job-fc-1"] == "approved"

        # 3. Choice B: Fix Link Only -> pasting URL updates link WITHOUT starting a new URL job
        query.data = "fc-link-linkedin_job-fc-1"
        await handle_callback_query(SimpleNamespace(callback_query=query), context)
        assert context.user_data["waiting_for_first_comment"] == ("job-fc-1", "linkedin", "link_only")

        reply_mock = AsyncMock()
        msg_update = SimpleNamespace(
            effective_user=SimpleNamespace(id=8856462579),
            effective_chat=SimpleNamespace(id=8856462579),
            message=SimpleNamespace(reply_text=reply_mock, text="https://shop.unitree.com/go2-pro"),
        )
        await handle_message(msg_update, context)
        updated_cap = context.user_data["caption_linkedin_job-fc-1"]
        assert "https://shop.unitree.com/go2-pro" in updated_cap.first_comment
        assert "https://www.unitree.com/go2/" not in updated_cap.first_comment
        assert "What payload would you test?" in updated_cap.first_comment
        assert "waiting_for_first_comment" not in context.user_data

        # 4. Choice C: Custom First Comment -> replaces entire first comment
        query.data = "fc-custom-linkedin_job-fc-1"
        await handle_callback_query(SimpleNamespace(callback_query=query), context)
        msg_update.message.text = "Official specs here: https://unitree.com/specs"
        await handle_message(msg_update, context)
        assert context.user_data["caption_linkedin_job-fc-1"].first_comment == "Official specs here: https://unitree.com/specs"

        # 5. Choice D: No First Comment -> disables & clears first_comment
        query.data = "fc-none-linkedin_job-fc-1"
        await handle_callback_query(SimpleNamespace(callback_query=query), context)
        assert context.user_data["caption_linkedin_job-fc-1"].first_comment is None
        assert context.user_data["fc_status_linkedin_job-fc-1"] == "disabled"
        assert "Disabled" in query.edit_message_text.call_args.kwargs["text"]


def test_setup_youtube_scope_detection_does_not_trust_passed_scopes(tmp_path):
    """Ensure reading youtube_token.json without SCOPES arg reports only truly granted scopes."""
    from google.oauth2.credentials import Credentials
    from src.setup_youtube import SCOPES

    token_file = tmp_path / "youtube_token.json"
    token_file.write_text(
        json.dumps(
            {
                "token": "ya29.fake",
                "refresh_token": "1//fake",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "cid",
                "client_secret": "csec",
                "scopes": ["https://www.googleapis.com/auth/youtube.upload"],
            }
        ),
        encoding="utf-8",
    )
    creds = Credentials.from_authorized_user_file(str(token_file))
    assert not set(SCOPES).issubset(set(creds.scopes or []))
