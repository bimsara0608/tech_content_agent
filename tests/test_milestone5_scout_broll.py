"""
Tests for Phase 2 Milestone 5:
- P2-5.1 Daily Trend Scout Agent (`src/agents/scout.py`)
- P2-5.2 Ken Burns Image-to-Motion, Title Card Generator, and Multi-Clip B-Roll Stitcher
  (`src/media/renderer.py`, `src/media/planner.py`, `src/media/assets.py`)
- Telegram `/scout`, `scoutdraft_*`, `scoutskip_*`, `addbroll_*`, `brolldone_*`
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agents.editorial import EditorialAgent
from src.agents.scout import TrendLead, TrendScoutAgent
from src.config import load_settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration
from src.media.assets import AssetManager
from src.media.planner import MediaClipSpec, RenderCue, RenderPlan
from src.media.renderer import VideoRenderer


def _make_settings(tmp_path: Path):
    settings = load_settings(project_root=Path(__file__).resolve().parent.parent)
    db_file = tmp_path / "m5_test.db"
    settings.paths.db_file = str(db_file)
    settings.paths.data_dir = str(tmp_path)
    settings.paths.db_dir = str(tmp_path)
    settings.paths.assets_dir = str(tmp_path / "assets")
    settings.paths.renders_dir = str(tmp_path / "renders")
    settings.scheduling.timezone = "Asia/Colombo"
    settings.authorized_user_ids = [8856462579]
    init_database(db_file)
    run_v2_migration(db_file)
    run_phase2_migration(db_file)
    return settings


def _run_ffmpeg_sync(args: list[str]) -> None:
    proc = subprocess.run(args, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg helper failed: {proc.stderr}")


def _probe_stream_info(video_path: Path) -> tuple[int, int, float]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height:format=duration",
            "-of", "json",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    stream = info["streams"][0]
    dur = float(info["format"]["duration"])
    return int(stream["width"]), int(stream["height"]), dur


class TestScoutConfigAndSchema:
    def test_scout_and_broll_config_defaults(self, tmp_path):
        settings = _make_settings(tmp_path)
        assert settings.scout.enabled is True
        assert settings.scout.max_ideas == 3
        assert "cs.RO" in settings.scout.arxiv_categories
        assert settings.video.enable_ken_burns is True
        assert settings.video.default_image_duration_sec == 20.0
        assert settings.video.clip_crossfade_sec == 0.35

    def test_scout_leads_table_created_idempotently(self, tmp_path):
        settings = _make_settings(tmp_path)
        run_phase2_migration(settings.paths.db_file)
        conn = sqlite3.connect(settings.paths.db_file)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        conn.close()
        assert "scout_leads" in tables


class TestTrendScoutAgent:
    def test_parse_arxiv_xml_extracts_papers(self):
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>https://arxiv.org/abs/2612.00123v1</id>
            <title>Cable-Driven Tendon Hand With Force Sensing</title>
            <summary>We demonstrate a lightweight 5-finger tendon-actuated robotic hand.</summary>
          </entry>
        </feed>
        """
        leads = TrendScoutAgent._parse_arxiv_xml(sample_xml)
        assert len(leads) == 1
        assert leads[0].source_kind == "arxiv"
        assert "Tendon Hand" in leads[0].title
        assert leads[0].source_url == "https://arxiv.org/abs/2612.00123v1"

    @pytest.mark.asyncio
    async def test_scout_now_dedupes_persists_and_delivers_once_per_day(self, tmp_path):
        settings = _make_settings(tmp_path)
        scout = TrendScoutAgent(settings)

        sample_candidates = [
            TrendLead(
                source_kind="github",
                title="open-arm/tendon-gripper (1,200 stars)",
                summary="Open-source 3D printed cable gripper for manipulation",
                source_url="https://github.com/open-arm/tendon-gripper",
                media_type="article",
                score=8.5,
            ),
            TrendLead(
                source_kind="arxiv",
                title="Sub-millimeter Magnetic Coil Actuator",
                summary="PCB stator actuator achieving 20N/g",
                source_url="https://arxiv.org/abs/2612.09999",
                media_type="article",
                score=7.2,
            ),
        ]

        with (
            patch.object(scout, "discover_candidates", AsyncMock(return_value=sample_candidates)),
            patch("src.agents.llm_client.LLMClient.generate_structured", AsyncMock(side_effect=RuntimeError("offline"))),
        ):
            leads = await scout.scout_now(digest_date="2026-12-04", limit=2)

        assert len(leads) == 2
        assert all(l.id is not None for l in leads)
        assert leads[0].pitch

        # Daily delivery before 08:00 local (Asia/Colombo = UTC+5:30 -> 07:30 local = 02:00Z) returns False
        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()
        early_utc = datetime(2026, 12, 4, 2, 0, tzinfo=timezone.utc)
        assert await scout.maybe_send_daily_digest(bot=mock_bot, now_utc=early_utc) is False

        # After 08:15 local (02:45Z) sends once and is idempotent on repeat calls same day
        due_utc = datetime(2026, 12, 4, 2, 45, tzinfo=timezone.utc)
        with patch.object(scout, "scout_now", AsyncMock(return_value=leads)):
            sent1 = await scout.maybe_send_daily_digest(bot=mock_bot, now_utc=due_utc)
            sent2 = await scout.maybe_send_daily_digest(bot=mock_bot, now_utc=due_utc)

        assert sent1 is True
        assert sent2 is False
        mock_bot.send_message.assert_awaited_once()
        html_body = mock_bot.send_message.call_args.kwargs["text"]
        assert "open-arm/tendon-gripper" in html_body
        markup_cbs = [
            b.callback_data
            for row in mock_bot.send_message.call_args.kwargs["reply_markup"].inline_keyboard
            for b in row
        ]
        assert any(cb.startswith("scoutdraft_") for cb in markup_cbs)


class TestKenBurnsAndMultiClipRenderer:
    @pytest.mark.asyncio
    async def test_title_card_ken_burns_and_multiclip_real_ffmpeg(self, tmp_path):
        settings = _make_settings(tmp_path)
        settings.video.enable_loudnorm = True
        settings.video.clip_crossfade_sec = 0.25
        renderer = VideoRenderer(settings)

        # 1. Generate a Title Card PNG + synthetic 2s audio + synthetic 2s video clip
        card_png = Path(
            renderer.generate_title_card_image(
                tmp_path / "assets" / "card.png",
                headline="Tendon Driven 5-Finger Gripper",
                badge="ARXIV",
                subtitle="High force density robotics breakdown",
            )
        )
        assert card_png.exists() and card_png.stat().st_size > 1000

        # Also test EditorialAgent recognizes static image duration cleanly without ffprobe crash
        editorial = EditorialAgent(settings)
        img_dur = await editorial._resolve_video_duration("job-img", str(card_png))
        assert img_dur == settings.video.default_image_duration_sec

        # Create short synthetic TTS MP3 (3.0s) and short landscape clip (2.0s) via FFmpeg
        tts_mp3 = tmp_path / "narration.mp3"
        _run_ffmpeg_sync([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=3.0",
            "-c:a", "libmp3lame", "-b:a", "128k", str(tts_mp3),
        ])
        broll_vid = tmp_path / "clip.mp4"
        _run_ffmpeg_sync([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=navy:s=640x360:d=2.0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(broll_vid),
        ])

        # 2. Mixed multi-clip B-roll render (Title Card with Ken Burns + Video Clip)
        plan = RenderPlan(
            job_id="job-m5-broll",
            cues=[
                RenderCue(
                    text="Tendon driven gripper",
                    speaker="NARRATOR",
                    audio_path=str(tts_mp3),
                    start_time_sec=0.0,
                    end_time_sec=3.0,
                    duration_sec=3.0,
                )
            ],
            total_duration_sec=3.0,
            source_media_path=str(card_png),
            source_media_type="image",
            visual_hook_banner="Tendon Driven Gripper",
            media_clips=[
                MediaClipSpec(path=str(card_png), media_type="image", duration_sec=1.7, motion="zoom_in"),
                MediaClipSpec(path=str(broll_vid), media_type="video", duration_sec=1.6),
            ],
        )

        out_mp4 = Path(await renderer.render(plan))
        assert out_mp4.exists() and out_mp4.stat().st_size > 5000
        w, h, dur = _probe_stream_info(out_mp4)
        assert (w, h) == (1080, 1920)
        assert 2.6 <= dur <= 3.4

        # 3. Single image render with Ken Burns zoompan works without multi-clip branch
        plan_single_img = RenderPlan(
            job_id="job-m5-kb",
            cues=[
                RenderCue(
                    text="Single card motion",
                    speaker="NARRATOR",
                    audio_path=str(tts_mp3),
                    start_time_sec=0.0,
                    end_time_sec=3.0,
                    duration_sec=3.0,
                )
            ],
            total_duration_sec=3.0,
            source_media_path=str(card_png),
            source_media_type="image",
            visual_hook_banner="Single Card Motion",
        )
        out_single = Path(await renderer.render(plan_single_img))
        assert out_single.exists()
        sw, sh, sdur = _probe_stream_info(out_single)
        assert (sw, sh) == (1080, 1920)
        assert 2.6 <= sdur <= 3.4

    @pytest.mark.asyncio
    async def test_asset_manager_fetch_all_local_refs(self, tmp_path):
        settings = _make_settings(tmp_path)
        f1 = Path(settings.paths.assets_dir) / "one.png"
        f2 = Path(settings.paths.assets_dir) / "two.mp4"
        f1.parent.mkdir(parents=True, exist_ok=True)
        f1.write_bytes(b"png")
        f2.write_bytes(b"mp4")

        conn = sqlite3.connect(settings.paths.db_file)
        conn.execute(
            "INSERT INTO content_jobs (id, source_url, source_platform, source_media_refs) VALUES (?, ?, ?, ?)",
            (
                "job-assets-1",
                "https://github.com/org/repo",
                "github",
                json.dumps([{"url": f"local://{f1}", "type": "image"}, {"url": f"local://{f2}", "type": "video"}]),
            ),
        )
        conn.commit()
        conn.close()

        assets = await AssetManager(settings).fetch_all_source_media("job-assets-1")
        assert assets == [(str(f1), "image"), (str(f2), "video")]


class TestScoutTelegramFlow:
    @pytest.mark.asyncio
    async def test_scout_command_draft_and_broll_upload(self, tmp_path):
        from src.telegram_bot.callbacks import handle_callback_query
        from src.telegram_bot.handlers import handle_video, scout_command

        settings = _make_settings(tmp_path)
        scout = TrendScoutAgent(settings)
        lead = TrendLead(
            source_kind="github",
            title="robot-org/micro-arm",
            summary="Compact 6-DOF desktop parallel arm",
            source_url="https://github.com/robot-org/micro-arm",
            media_type="article",
            score=9.1,
            pitch="See a $90 desktop arm hit 0.1mm repeatability.",
        )
        with (
            patch.object(scout, "discover_candidates", AsyncMock(return_value=[lead])),
            patch("src.agents.llm_client.LLMClient.generate_structured", AsyncMock(side_effect=RuntimeError("offline"))),
        ):
            saved = await scout.scout_now(digest_date="2026-12-04", limit=1)
        lead_id = saved[0].id

        mock_bot = MagicMock()
        mock_bot.send_message = AsyncMock()
        status_msg = MagicMock()
        status_msg.edit_text = AsyncMock()
        reply_mock = AsyncMock(return_value=status_msg)

        update = SimpleNamespace(
            effective_user=SimpleNamespace(id=8856462579),
            effective_chat=SimpleNamespace(id=8856462579),
            message=SimpleNamespace(reply_text=reply_mock),
        )
        context = SimpleNamespace(
            user_data={},
            bot_data={"settings": settings, "authorized_users": [8856462579]},
            bot=mock_bot,
            application=SimpleNamespace(bot_data={"settings": settings}, bot=mock_bot),
        )

        # 1. `/scout` command displays leads with scoutdraft callback
        with patch("src.agents.scout.TrendScoutAgent.scout_now", AsyncMock(return_value=saved)):
            await scout_command(update, context)
        assert "robot-org/micro-arm" in status_msg.edit_text.call_args.args[0]

        # 2. Tap `scoutdraft_<lead_id>` -> generates Title Card + creates ContentJob
        query = MagicMock()
        query.answer = AsyncMock()
        query.edit_message_text = AsyncMock()
        query.message = SimpleNamespace(chat_id=8856462579, message_id=50)
        query.data = f"scoutdraft_{lead_id}"

        with patch("src.agents.scout.TrendScoutAgent.extract_preview_image", AsyncMock(return_value=None)):
            await handle_callback_query(SimpleNamespace(callback_query=query), context)

        mock_bot.send_message.assert_awaited_once()
        created_job_id = None
        for row in mock_bot.send_message.call_args.kwargs["reply_markup"].inline_keyboard:
            for btn in row:
                if btn.callback_data.startswith("addbroll_"):
                    created_job_id = btn.callback_data.split("_", 1)[1]
        assert created_job_id is not None

        # 3. Tap `addbroll_<job_id>` and upload a photo -> appends to multi-clip B-roll refs
        query.data = f"addbroll_{created_job_id}"
        await handle_callback_query(SimpleNamespace(callback_query=query), context)
        assert context.user_data["waiting_for_broll"] == created_job_id

        photo_update = SimpleNamespace(
            effective_user=SimpleNamespace(id=8856462579),
            effective_chat=SimpleNamespace(id=8856462579),
            message=SimpleNamespace(
                video=None,
                document=None,
                photo=[SimpleNamespace(file_id="tg_photo_999")],
                reply_text=AsyncMock(),
            ),
        )
        await handle_video(photo_update, context)
        refs = context.user_data[f"broll_refs_{created_job_id}"]
        assert len(refs) == 2
        assert refs[0]["url"].startswith("local://")
        assert refs[1] == {"url": "telegram://tg_photo_999", "type": "image"}
