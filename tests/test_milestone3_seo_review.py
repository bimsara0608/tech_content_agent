"""
Milestone 3 Test Suite:
- Config & DB migration (visual_hook_banner, loudnorm, TikTok direct, LinkedIn first comment)
- Editorial V3 hooks & visual_hook_banner normalization + persistence
- VideoRenderer visual hook drawtext + loudnorm filter chains + real FFmpeg render smoke test
- YouTube SEO tags + YoutubePublisher snippet tags
- LinkedIn zero-URL commentary + non-fatal first comment posting
- TikTok Inbox vs Direct Post init payloads
- Automated ReviewEngine (Gates A-D)
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import aiosqlite
import pytest

from src.agents.editorial import (
    AttributionSpec,
    EditorialAgent,
    NarrationSpec,
    ResearchReport,
    ScriptSegment,
    StorySpec,
    VisualBeat,
    _LLMStorySpec,
    has_weak_hook_opener,
    normalize_visual_hook_banner,
)
from src.agents.publishers.linkedin import (
    LinkedinCaption,
    LinkedinCaptionAgent,
    extract_and_strip_urls,
    sanitize_linkedin_caption,
)
from src.agents.publishers.tiktok import TiktokCaption, TiktokCaptionAgent
from src.agents.publishers.youtube import (
    YoutubeCaption,
    YoutubeCaptionAgent,
    sanitize_youtube_caption,
)
from src.config import Settings, load_settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration
from src.media.planner import RenderCue, RenderPlan, ShotPlanner
from src.media.renderer import VideoRenderer
from src.publishers.linkedin_publisher import LinkedinPublisher
from src.publishers.tiktok_publisher import TiktokPublisher
from src.publishers.youtube_publisher import YoutubePublisher
from src.review import ReviewEngine, compute_trigram_overlap_percent
from src.scheduler.publish_scheduler import deserialize_caption, serialize_caption


def make_settings(tmp_path: Path) -> Settings:
    settings = Settings()
    settings.paths = settings.paths.resolve(tmp_path)
    Path(settings.paths.db_dir).mkdir(parents=True, exist_ok=True)
    Path(settings.paths.renders_dir).mkdir(parents=True, exist_ok=True)
    init_database(settings.paths.db_file)
    run_v2_migration(settings.paths.db_file)
    run_phase2_migration(settings.paths.db_file)
    return settings


def make_attr() -> AttributionSpec:
    return AttributionSpec(
        post_uploader="Robotics Lab",
        original_creator="Dr. Ada Lovelace",
        original_organization="ETH Zurich",
        attribution_type="research_organization",
        confidence="HIGH",
        evidence="Developed by ETH Zurich",
    )


def make_spec(
    opener: str = "This 40-gram magnetic actuator lifts two kilograms without gears.",
    banner: str | None = "Gearless Magnetic Micro Actuator",
    timing_status: str = "PASS",
    attr: AttributionSpec | None = None,
) -> StorySpec:
    return StorySpec(
        topic="Magnetic Micro Actuator",
        novelty="Uses helical flux switching without mechanical gearboxes",
        editorial_angle="Direct-drive actuation eliminates backlash in miniature robotics",
        audience="Robotics engineers",
        hook=opener,
        visual_hook_banner=banner,
        ending_type="practical_takeaway",
        attribution=attr or make_attr(),
        script=[
            ScriptSegment(start_time=0.0, end_time=10.0, speaker="NARRATOR", text=opener),
            ScriptSegment(
                start_time=10.0,
                end_time=20.0,
                speaker="NARRATOR",
                text="ETH Zurich engineers etched triple-layer copper coils onto a flexible polyimide sheet.",
            ),
        ],
        visual_beats=[
            VisualBeat(start_time=0.0, end_time=20.0, description="Close-up actuator bench test"),
        ],
        narration=NarrationSpec(
            language="en",
            target_duration_seconds=20.0,
            estimated_duration_seconds=20.0,
            word_count=24,
            target_wpm=145,
            timing_status=timing_status,
        ),
    )


# =============================================================================
# 1. Config & Database Migration
# =============================================================================


def test_config_defaults_milestone3():
    settings = load_settings()
    assert settings.video.enable_visual_hook is True
    assert settings.video.visual_hook_duration_sec == 2.5
    assert settings.video.enable_loudnorm is True
    assert settings.publishing.linkedin.auto_first_comment is True
    assert settings.publishing.linkedin.strip_urls_from_body is True
    assert settings.publishing.tiktok.mode == "inbox"
    assert settings.publishing.tiktok.privacy_level == "SELF_ONLY"


def test_migrations_idempotent_with_visual_hook_banner(tmp_path):
    db_path = tmp_path / "mig.db"
    init_database(db_path)
    run_v2_migration(db_path)
    run_phase2_migration(db_path)
    run_phase2_migration(db_path)  # Second pass must stay idempotent

    conn = sqlite3.connect(str(db_path))
    cols = {row[1] for row in conn.execute("PRAGMA table_info(story_specs)").fetchall()}
    conn.close()
    assert "visual_hook_banner" in cols


# =============================================================================
# 2. Editorial V3 Hooks & Visual Banner Persistence
# =============================================================================


def test_hook_opener_detection_and_banner_normalization():
    assert has_weak_hook_opener("In today's video we look at a drone.") is True
    assert has_weak_hook_opener("Check this out! A tiny motor.") is True
    assert has_weak_hook_opener("Three carbon tendons move this prosthetic wrist.") is False

    assert normalize_visual_hook_banner("3D Printed Pneumatic Gripper") == "3D Printed Pneumatic Gripper"
    assert normalize_visual_hook_banner("#Robotic #Hand #Video #Now #Here #Extra #Words") == "Robotic Hand Video Now Here Extra"
    fallback = normalize_visual_hook_banner(None, topic="Autonomous Cable Climbing Robot")
    assert fallback == "Autonomous Cable Climbing Robot"


@pytest.mark.asyncio
async def test_editorial_fixes_weak_opener_and_persists_banner(tmp_path):
    settings = make_settings(tmp_path)
    async with aiosqlite.connect(settings.paths.db_file) as db:
        await db.execute(
            "INSERT INTO content_jobs (id, source_url, source_platform, source_author, source_caption, video_duration_seconds) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("job-v3-1", "https://example.com/v", "instagram", "Lab", "Cool actuator demo", 22.0),
        )
        await db.commit()

    weak_draft = _LLMStorySpec(
        topic="Magnetic Micro Actuator",
        novelty="Gearless actuator",
        editorial_angle="No backlash",
        audience="Engineers",
        hook="Check this out!",
        visual_hook_banner="Too Long Banner Containing Way More Than Six Words",
        ending_type="practical_takeaway",
        attribution=make_attr(),
        script=[
            ScriptSegment(
                start_time=0.0,
                end_time=22.0,
                speaker="NARRATOR",
                text="In today's video we see how " + " ".join(["actuator"] * 47) + " works cleanly.",
            )
        ],
        visual_beats=[VisualBeat(start_time=0.0, end_time=22.0, description="demo")],
    )
    strong_draft = _LLMStorySpec(
        topic="Magnetic Micro Actuator",
        novelty="Gearless actuator",
        editorial_angle="No backlash",
        audience="Engineers",
        hook="A 40-gram coil lifts two kilograms",
        visual_hook_banner="Gearless Magnetic Micro Actuator",
        ending_type="practical_takeaway",
        attribution=make_attr(),
        script=[
            ScriptSegment(
                start_time=0.0,
                end_time=22.0,
                speaker="NARRATOR",
                text="A forty-gram copper coil lifts " + " ".join(["component"] * 47) + " smoothly.",
            )
        ],
        visual_beats=[VisualBeat(start_time=0.0, end_time=22.0, description="demo")],
    )

    agent = EditorialAgent(settings)
    agent.researcher.research_topic = AsyncMock(return_value=ResearchReport())
    agent.llm = AsyncMock()
    agent.llm.generate_structured = AsyncMock(side_effect=[weak_draft, strong_draft])

    saved = await agent.generate_draft("job-v3-1")
    assert agent.llm.generate_structured.await_count == 2
    assert saved.visual_hook_banner == "Gearless Magnetic Micro Actuator"
    assert not has_weak_hook_opener(saved.script[0].text)

    loaded, *_ = await agent._get_story_spec_full("job-v3-1")
    assert loaded is not None
    assert loaded.visual_hook_banner == "Gearless Magnetic Micro Actuator"


# =============================================================================
# 3. VideoRenderer Visual Hook + Loudnorm + Real FFmpeg Pipeline
# =============================================================================


def test_renderer_command_flags_loudnorm_toggle(tmp_path):
    settings = make_settings(tmp_path)
    renderer = VideoRenderer(settings)

    cmd_norm = renderer._build_ducked_cmd(
        ["-stream_loop", "-1"], "src.mp4", "tts.mp3", "out.mp4", 10.0, "setsar=1", 0.35, enable_loudnorm=True
    )
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in " ".join(cmd_norm)

    cmd_no_norm = renderer._build_ducked_cmd(
        ["-stream_loop", "-1"], "src.mp4", "tts.mp3", "out.mp4", 10.0, "setsar=1", 0.35, enable_loudnorm=False
    )
    assert "loudnorm" not in " ".join(cmd_no_norm)

    cmd_tts_norm = renderer._build_tts_only_cmd(
        ["-loop", "1"], "src.png", "tts.mp3", "out.mp4", 10.0, "setsar=1", enable_loudnorm=True
    )
    assert "loudnorm=I=-14:TP=-1.5:LRA=11" in " ".join(cmd_tts_norm)


@pytest.mark.asyncio
async def test_shot_planner_copies_visual_hook_banner(tmp_path):
    settings = make_settings(tmp_path)
    audio_path = tmp_path / "seg.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "libmp3lame", str(audio_path)],
        check=True,
        capture_output=True,
    )
    planner = ShotPlanner(settings)
    spec = make_spec(banner="Flex Coil Lifts Two Kg")
    plan = await planner.build_plan(
        job_id="plan-job-1",
        spec=spec,
        audio_results=[{"speaker": "NARRATOR", "text": "Flex coil test", "audio_path": str(audio_path), "actual_duration_seconds": 2.0}],
        source_media_path=str(tmp_path / "missing.png"),
        media_type="image",
    )
    assert plan.visual_hook_banner == "Flex Coil Lifts Two Kg"


@pytest.mark.asyncio
async def test_real_ffmpeg_render_with_hook_banner_and_review_gate_c(tmp_path):
    settings = make_settings(tmp_path)
    # Use bundled font file in project root so drawtext executes cleanly
    settings.paths.brand_dir = str(Path("brand").resolve())
    src_mp4 = tmp_path / "src.mp4"
    tts_mp3 = tmp_path / "tts.mp3"

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=navy:s=720x1280:d=2",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=2",
            "-t", "2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(src_mp4),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "libmp3lame", str(tts_mp3)],
        check=True,
        capture_output=True,
    )

    plan = RenderPlan(
        job_id="smoke-m3",
        cues=[
            RenderCue(
                text="Magnetic coil\ntest",
                speaker="NARRATOR",
                audio_path=str(tts_mp3),
                start_time_sec=0.0,
                end_time_sec=2.0,
                duration_sec=2.0,
            )
        ],
        total_duration_sec=2.0,
        source_media_path=str(src_mp4),
        source_media_type="video",
        source_width=720,
        source_height=1280,
        visual_hook_banner="Gearless Magnetic Coil!",
    )

    renderer = VideoRenderer(settings)
    rendered_path = await renderer.render(plan)
    assert Path(rendered_path).exists()

    engine = ReviewEngine(settings)
    report = await engine.review_job(
        job_id="smoke-m3",
        spec=make_spec(),
        video_path=rendered_path,
        source_url="https://example.com/reel/1",
        source_caption="Completely different original post description about another topic.",
        source_media_path=str(src_mp4),
        plan=plan,
    )
    assert report.overall_passed is True
    assert report.video_resolution == "1080x1920"
    assert report.audio_mean_db is not None
    assert settings.review.min_audio_level_db <= report.audio_mean_db <= settings.review.max_audio_level_db
    assert "QA Passed" in report.format_telegram_summary()


# =============================================================================
# 4. YouTube SEO Tags & Backward Compatibility
# =============================================================================


def test_youtube_caption_tags_sanitization_and_scheduler_compat():
    cap = sanitize_youtube_caption(
        YoutubeCaption(
            title="  Magnetic Actuator Lifts 2Kg Without Gears  ",
            description="Quick teardown.\n\n#Robotics #Engineering #Shorts",
            tags=["#Robotics", "magnetic actuator", "robotics", "", "Micro Motor"],
        )
    )
    assert cap.tags == ["Robotics", "magnetic actuator", "Micro Motor"]

    # Legacy JSON without `tags` must deserialize cleanly for queued posts
    legacy_json = json.dumps({"kind": "youtube", "data": {"title": "Legacy", "description": "Old #Shorts"}})
    restored = deserialize_caption("youtube", legacy_json)
    assert restored.tags == []

    # Roundtrip with tags
    roundtrip = deserialize_caption("youtube", serialize_caption("youtube", cap))
    assert roundtrip.tags == ["Robotics", "magnetic actuator", "Micro Motor"]


@pytest.mark.asyncio
async def test_youtube_publisher_sends_snippet_tags(tmp_path):
    settings = make_settings(tmp_path)
    video_file = tmp_path / "vid.mp4"
    video_file.write_bytes(b"fake-mp4")

    captured_body = {}
    mock_request = MagicMock()
    mock_request.next_chunk.return_value = (None, {"id": "yt12345"})
    mock_videos = MagicMock()

    def _insert(part, body, media_body):
        captured_body.update(body)
        return mock_request

    mock_videos.insert.side_effect = _insert
    mock_service = MagicMock()
    mock_service.videos.return_value = mock_videos

    pub = YoutubePublisher(settings)
    pub._get_authenticated_service = MagicMock(return_value=mock_service)

    cap = YoutubeCaption(
        title="Magnetic Actuator Lifts 2Kg",
        description="Compact coil design.\n\n#Robotics #Shorts",
        tags=["#robotics", "micro actuator"],
    )
    url = await pub.upload_video(str(video_file), cap)
    assert url == "https://youtube.com/shorts/yt12345"
    assert captured_body["snippet"]["tags"] == ["robotics", "micro actuator"]


# =============================================================================
# 5. LinkedIn Zero-Link Body + Non-Fatal Auto First Comment
# =============================================================================


def test_linkedin_url_strip_relocates_to_first_comment():
    cleaned, urls = extract_and_strip_urls(
        "Built with a tiny coil. Read more at https://example.com/paper now!\nCredit: ETH Zurich\n#Robotics"
    )
    assert urls == ["https://example.com/paper"]
    assert "https://" not in cleaned

    sanitized = sanitize_linkedin_caption(
        LinkedinCaption(
            title="Gearless Micro Actuator",
            commentary="Check https://example.com/demo for CAD files.\nCredit: ETH Zurich\n#Robotics",
            first_comment="What torque density do you need for micro-grippers?",
        ),
        source_url="https://instagram.com/reel/abc",
        strip_urls=True,
    )
    assert "http" not in sanitized.commentary
    assert "https://example.com/demo" in sanitized.first_comment
    assert "https://instagram.com/reel/abc" in sanitized.first_comment
    assert "torque density" in sanitized.first_comment


@pytest.mark.asyncio
async def test_linkedin_publisher_posts_first_comment_non_fatally(tmp_path):
    settings = make_settings(tmp_path)
    settings.linkedin_access_token = "tok"
    video_file = tmp_path / "li.mp4"
    video_file.write_bytes(b"abc" * 100)

    def _resp(status, json_data=None, headers=None, text="ok"):
        r = MagicMock()
        r.status_code = status
        r.is_success = 200 <= status < 300
        r.json.return_value = json_data or {}
        r.headers = headers or {}
        r.text = text
        return r

    posted_urls: list[str] = []
    posted_comment_payloads: list[dict] = []

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kw):
            if "userinfo" in url:
                return _resp(200, {"sub": "user123"})
            return _resp(200, {"status": "AVAILABLE"})

        async def post(self, url, **kw):
            posted_urls.append(url)
            if "initializeUpload" in url:
                return _resp(
                    200,
                    {
                        "value": {
                            "video": "urn:li:video:1",
                            "uploadToken": "ut",
                            "uploadInstructions": [
                                {"uploadUrl": "https://upload.example/p1", "firstByte": 0, "lastByte": 299}
                            ],
                        }
                    },
                )
            if "finalizeUpload" in url:
                return _resp(200, {})
            if url.endswith("/rest/posts"):
                return _resp(201, {}, headers={"x-restli-id": "urn:li:share:999"})
            if "/comments" in url:
                posted_comment_payloads.append(kw["json"])
                return _resp(403, {}, text="Comment scope not granted")
            return _resp(200, {})

        async def put(self, url, **kw):
            return _resp(200, {}, headers={"ETag": "etag-1"})

    pub = LinkedinPublisher(settings)
    pub.comment_settle_delay_sec = 0.0
    pub._load_credentials = MagicMock(return_value=("tok", "urn:li:person:user123"))
    cap = LinkedinCaption(
        title="Gearless Micro Actuator",
        commentary="Clean engineering summary with https://spam-link.example\nCredit: ETH\n#Robotics",
        first_comment="Original source: https://instagram.com/reel/abc",
    )

    with patch("src.publishers.linkedin_publisher.httpx.AsyncClient", FakeClient):
        url = await pub.publish(str(video_file), cap)

    # Post must still succeed even though both REST and v2 /comments returned 403
    assert url == "https://www.linkedin.com/feed/update/urn:li:share:999/"
    assert pub.last_comment_posted is False
    status_html = pub.format_comment_status_html(cap)
    assert "skipped" in status_html
    assert "https://instagram.com/reel/abc" in status_html
    assert any("/rest/socialActions/urn%3Ali%3Ashare%3A999/comments" in u for u in posted_urls)
    assert any("/v2/socialActions/urn%3Ali%3Ashare%3A999/comments" in u for u in posted_urls)
    assert posted_comment_payloads[0]["actor"] == "urn:li:person:user123"
    assert "Original source" in posted_comment_payloads[0]["message"]["text"]


@pytest.mark.asyncio
async def test_linkedin_publisher_falls_back_to_v2_comments_on_rest_403(tmp_path):
    settings = make_settings(tmp_path)
    video_file = tmp_path / "li2.mp4"
    video_file.write_bytes(b"xyz" * 100)

    def _resp(status, json_data=None, headers=None, text="ok"):
        r = MagicMock()
        r.status_code = status
        r.is_success = 200 <= status < 300
        r.json.return_value = json_data or {}
        r.headers = headers or {}
        r.text = text
        return r

    v2_calls = 0
    seen_urls: list[str] = []

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kw):
            if "userinfo" in url:
                return _resp(200, {"sub": "user123"})
            return _resp(200, {"status": "AVAILABLE"})

        async def post(self, url, **kw):
            nonlocal v2_calls
            seen_urls.append(url)
            if "initializeUpload" in url:
                return _resp(
                    200,
                    {
                        "value": {
                            "video": "urn:li:video:1",
                            "uploadToken": "ut",
                            "uploadInstructions": [
                                {"uploadUrl": "https://upload.example/p1", "firstByte": 0, "lastByte": 299}
                            ],
                        }
                    },
                )
            if "finalizeUpload" in url:
                return _resp(200, {})
            if url.endswith("/rest/posts"):
                return _resp(201, {}, headers={"x-restli-id": "urn:li:ugcPost:7533855"})
            if "/rest/socialActions/" in url:
                return _resp(403, {}, text="partnerApiSocialActions requires Community Management")
            if "/v2/socialActions/" in url:
                v2_calls += 1
                if v2_calls == 1:
                    return _resp(404, {}, text="Propagating URN")
                return _resp(201, {"id": "comment-1"})
            return _resp(200, {})

        async def put(self, url, **kw):
            return _resp(200, {}, headers={"ETag": "etag-1"})

    pub = LinkedinPublisher(settings)
    pub.comment_settle_delay_sec = 0.0
    pub._load_credentials = MagicMock(return_value=("tok", "urn:li:person:user123"))
    cap = LinkedinCaption(
        title="Swarm Drone Barrier",
        commentary="Summary.\nCredit: Swarm Defense\n#Robotics",
        first_comment="Source: https://www.instagram.com/reel/abc/",
    )

    with patch("src.publishers.linkedin_publisher.httpx.AsyncClient", FakeClient):
        url = await pub.publish(str(video_file), cap)

    assert url == "https://www.linkedin.com/feed/update/urn:li:ugcPost:7533855/"
    assert pub.last_comment_posted is True
    assert pub.last_comment_error is None
    assert "posted automatically" in pub.format_comment_status_html(cap)
    assert any("/v2/socialActions/urn%3Ali%3AugcPost%3A7533855/comments" in u for u in seen_urls)
    assert v2_calls == 2


# =============================================================================
# 6. TikTok Inbox vs Direct Post & Caption SEO
# =============================================================================


def test_tiktok_build_init_request_inbox_vs_direct(tmp_path):
    settings = make_settings(tmp_path)
    pub = TiktokPublisher(settings)

    # Default inbox mode
    url, payload = pub._build_init_request("tok", 12345, caption="Laser sensor #tech #fyp")
    assert url.endswith("/inbox/video/init/")
    assert "post_info" not in payload

    # Direct post mode with creator_info validation
    settings.publishing.tiktok.mode = "direct"
    settings.publishing.tiktok.privacy_level = "PUBLIC_TO_EVERYONE"
    pub._query_creator_info = MagicMock(return_value={"privacy_level_options": ["SELF_ONLY", "PUBLIC_TO_EVERYONE"]})
    url_dir, payload_dir = pub._build_init_request("tok", 12345, caption="Laser sensor #tech #fyp")
    assert url_dir.endswith("/v2/post/publish/video/init/")
    assert payload_dir["post_info"]["privacy_level"] == "PUBLIC_TO_EVERYONE"
    assert payload_dir["post_info"]["title"] == "Laser sensor #tech #fyp"

    # Disallowed privacy option safely falls back to SELF_ONLY
    pub._query_creator_info = MagicMock(return_value={"privacy_level_options": ["SELF_ONLY"]})
    _, payload_fallback = pub._build_init_request("tok", 12345, caption="Laser sensor")
    assert payload_fallback["post_info"]["privacy_level"] == "SELF_ONLY"


@pytest.mark.asyncio
async def test_tiktok_caption_agent_prompt_seo(tmp_path):
    settings = make_settings(tmp_path)
    llm = AsyncMock()
    llm.generate_structured = AsyncMock(return_value=TiktokCaption(text="Compact MEMS lidar scans fast #robotics #fyp"))
    agent = TiktokCaptionAgent(llm)
    out = await agent.generate_caption(make_spec())
    assert "#robotics" in out
    assert "TikTok search SEO" in agent.system_prompt


# =============================================================================
# 7. Automated ReviewEngine Gates A-D Failure Modes
# =============================================================================


def test_trigram_overlap_metric():
    src = "engineers built a foldable titanium drone frame weighing ninety grams"
    copied = "engineers built a foldable titanium drone frame weighing ninety grams today"
    original = "the foldable airframe survives hard warehouse drops without cracking"
    assert compute_trigram_overlap_percent(copied, src) > 80.0
    assert compute_trigram_overlap_percent(original, src) == 0.0


@pytest.mark.asyncio
async def test_review_engine_catches_gate_failures(tmp_path):
    settings = make_settings(tmp_path)
    fake_video = tmp_path / "render.mp4"
    fake_video.write_bytes(b"video-data")

    engine = ReviewEngine(settings)
    engine._probe_media = AsyncMock(
        return_value={
            "streams": [{"codec_type": "video", "width": 1081, "height": 1920, "sample_aspect_ratio": "4:3"}],
            "format": {"duration": "195.0"},
        }
    )

    spec = make_spec(opener="In today's video check out this revolutionary drone.")
    report = await engine.review_job(
        job_id="qa-fail-1",
        spec=spec,
        video_path=str(fake_video),
        source_url="not-a-url",
        source_caption=" ".join(seg.text for seg in spec.script),
        linkedin_commentary="See https://outbound.example for details",
    )
    assert report.overall_passed is False
    # Expect failures across all 4 gates (invalid url, overlap > 30%, odd dim + non-1:1 SAR + missing audio, duration > 180 + LI url)
    combined = " ".join(report.failures)
    assert "source URL" in combined
    assert "overlap" in combined
    assert "sample aspect ratio" in combined
    assert "180s" in combined
    assert "outbound URL" in combined

    # Out-of-bounds audio level also fails Gate C
    engine._probe_media = AsyncMock(
        return_value={
            "streams": [
                {"codec_type": "video", "width": 1080, "height": 1920, "sample_aspect_ratio": "1:1"},
                {"codec_type": "audio", "codec_name": "aac"},
            ],
            "format": {"duration": "25.0"},
        }
    )
    engine._measure_mean_volume_db = AsyncMock(return_value=-45.0)
    report_quiet = await engine.review_job(
        job_id="qa-fail-2",
        spec=make_spec(),
        video_path=str(fake_video),
        source_url="https://example.com/v",
        source_caption="Completely distinct source text here.",
    )
    assert report_quiet.overall_passed is False
    assert any("-45.0 dB" in f for f in report_quiet.failures)


def test_telegram_caption_preview_formatting_and_drawtext_escaping():
    from src.media.renderer import _escape_drawtext
    from src.telegram_bot.handlers import _format_platform_caption_preview

    yt_preview = _format_platform_caption_preview(
        "youtube",
        YoutubeCaption(
            title="Actuator <Test>_v2",
            description="Details #Shorts",
            tags=["micro_actuator", "robotics"],
        ),
    )
    assert "Actuator &lt;Test&gt;_v2" in yt_preview
    assert "micro_actuator, robotics" in yt_preview

    li_preview = _format_platform_caption_preview(
        "linkedin",
        LinkedinCaption(
            title="Actuator Demo",
            commentary="Clean engineering body.\nCredit: ETH\n#Robotics",
            first_comment="Reference: https://example.com",
        ),
    )
    assert "Auto First Comment" in li_preview
    assert "https://example.com" in li_preview

    escaped = _escape_drawtext("50% Fast, 2:1 Ratio's")
    assert escaped == "50\\% Fast\\, 2\\:1 Ratio\u2019s"


# =============================================================================
# 8. User-Reported Fixes: Dash Glyphs, Top Banner Fit & Pre-Download Outro Trim
# =============================================================================


def test_drawtext_normalizes_unsupported_dashes_and_strips_missing_glyphs():
    from src.media.renderer import _load_font_codepoints, _normalize_drawtext

    font_path = Path("brand/font.ttf").resolve()
    codepoints = _load_font_codepoints(str(font_path))
    assert codepoints is not None
    assert ord("-") in codepoints
    assert ord("\u2010") not in codepoints
    assert ord("\u2011") not in codepoints

    raw = "self\u2010driving\u2011car \u2013 3\u2014axis \u221210dB 🚀 test"
    normalized = _normalize_drawtext(raw, supported_codepoints=codepoints)
    assert normalized == "self-driving-car - 3-axis -10dB  test"
    for ch in normalized:
        assert ch == "\n" or ord(ch) in codepoints


def test_banner_wrapping_and_fitting_prevents_horizontal_crop():
    from src.media.renderer import _fit_text_layout, _measure_text_px

    font_path = Path("brand/font.ttf").resolve()
    long_banner = "Autonomous Quadruped Robot Climbs Industrial Stairs Without Sensors"

    # Portrait 1080p canvas: must wrap onto balanced lines and fit inside 86% width including padding
    max_w_portrait = int(1080 * 0.86)
    box_pad = 17
    fitted_p, size_p = _fit_text_layout(
        long_banner,
        font_path=font_path,
        max_width_px=max_w_portrait,
        target_font_size=52,
        min_font_size=22,
        max_lines=3,
        box_pad_px=box_pad,
    )
    assert "\n" in fitted_p
    assert _measure_text_px(fitted_p, font_path, size_p) + 2 * box_pad <= max_w_portrait

    # Narrow 640x360 landscape canvas: scales down and wraps without overflowing edges
    max_w_landscape = int(640 * 0.86)
    fitted_l, size_l = _fit_text_layout(
        long_banner,
        font_path=font_path,
        max_width_px=max_w_landscape,
        target_font_size=32,
        min_font_size=20,
        max_lines=3,
        box_pad_px=10,
    )
    assert _measure_text_px(fitted_l, font_path, size_l) + 20 <= max_w_landscape


@pytest.mark.asyncio
async def test_outro_trim_duration_and_editorial_window(tmp_path):
    from src.agents.editorial import resolve_effective_narration_duration

    assert resolve_effective_narration_duration(60.0, trim_end_sec=5.0) == 55.0
    assert resolve_effective_narration_duration(60.0, stop_at_sec=52.5) == 52.5
    assert resolve_effective_narration_duration(20.0, trim_end_sec=25.0) == 5.0

    settings = make_settings(tmp_path)
    async with aiosqlite.connect(settings.paths.db_file) as db:
        await db.execute(
            "INSERT INTO content_jobs (id, source_url, source_platform, source_author, source_caption, video_duration_seconds) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("job-trim-1", "https://example.com/v2", "instagram", "Lab", "60s clip with 5s logo", 60.0),
        )
        await db.commit()

    draft_over = _LLMStorySpec(
        topic="Cable Climbing Robot",
        novelty="Dual-wheel tensioner",
        editorial_angle="Inspects bridge cables safely",
        audience="Engineers",
        hook="This cable bot climbs 90-degree steel stays.",
        visual_hook_banner="90-Degree Cable Inspection Robot",
        ending_type="practical_takeaway",
        attribution=make_attr(),
        script=[
            ScriptSegment(
                start_time=0.0,
                end_time=55.0,
                speaker="NARRATOR",
                # 135 words (~55.9s) must be rejected as TOO_LONG for a 55s hard cutoff
                text="This cable bot climbs vertical steel stays using " + " ".join(["rollers"] * 126) + " safely.",
            )
        ],
        visual_beats=[VisualBeat(start_time=0.0, end_time=55.0, description="demo")],
    )
    draft_tight = _LLMStorySpec(
        topic="Cable Climbing Robot",
        novelty="Dual-wheel tensioner",
        editorial_angle="Inspects bridge cables safely",
        audience="Engineers",
        hook="This cable bot climbs 90-degree steel stays.",
        visual_hook_banner="90-Degree Cable Inspection Robot",
        ending_type="practical_takeaway",
        attribution=make_attr(),
        script=[
            ScriptSegment(
                start_time=0.0,
                end_time=53.0,
                speaker="NARRATOR",
                # 128 words (~53.0s) fits cleanly inside 55s cutoff
                text="This cable bot climbs vertical steel stays using " + " ".join(["rollers"] * 119) + " safely.",
            )
        ],
        visual_beats=[VisualBeat(start_time=0.0, end_time=53.0, description="demo")],
    )

    agent = EditorialAgent(settings)
    agent.researcher.research_topic = AsyncMock(return_value=ResearchReport())
    agent.llm = AsyncMock()
    agent.llm.generate_structured = AsyncMock(side_effect=[draft_over, draft_tight])

    spec = await agent.generate_draft("job-trim-1", trim_end_sec=5.0)
    assert agent.llm.generate_structured.await_count == 2  # Tightened on attempt 2!
    assert spec.narration is not None
    assert spec.narration.target_duration_seconds == 55.0
    assert spec.narration.estimated_duration_seconds <= 55.0
    assert spec.narration.timing_status == "PASS"

    loaded, _, source_dur, target_dur, _ = await agent._get_story_spec_full("job-trim-1")
    assert loaded is not None
    assert source_dur == 55.0
    assert target_dur == 55.0

    # Verify raw source duration remains preserved on content_jobs
    async with aiosqlite.connect(settings.paths.db_file) as db:
        cur = await db.execute("SELECT video_duration_seconds FROM content_jobs WHERE id = ?", ("job-trim-1",))
        raw_row = await cur.fetchone()
    assert raw_row[0] == 60.0

    # Verify short explicit stop time (<20s threshold) is NOT inflated back up to 27s+
    async with aiosqlite.connect(settings.paths.db_file) as db:
        await db.execute(
            "INSERT INTO content_jobs (id, source_url, source_platform, source_author, source_caption, video_duration_seconds) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("job-short-stop", "https://example.com/v3", "instagram", "Lab", "33s clip", 33.0),
        )
        await db.commit()

    draft_15s = _LLMStorySpec(
        topic="Compact Gripper",
        novelty="Soft actuator",
        editorial_angle="Delicate grasping",
        audience="Engineers",
        hook="This pneumatic gripper lifts raw eggs.",
        visual_hook_banner="Soft Pneumatic Egg Gripper",
        ending_type="practical_takeaway",
        attribution=make_attr(),
        script=[
            ScriptSegment(
                start_time=0.0,
                end_time=14.0,
                speaker="NARRATOR",
                text="This pneumatic gripper lifts delicate glass optics " + " ".join(["cleanly"] * 25) + " reliably.",
            )
        ],
        visual_beats=[VisualBeat(start_time=0.0, end_time=14.0, description="demo")],
    )
    agent.llm.generate_structured = AsyncMock(return_value=draft_15s)
    short_spec = await agent.generate_draft("job-short-stop", stop_at_sec=15.0)
    assert short_spec.narration is not None
    assert short_spec.narration.target_duration_seconds == 15.0
    assert short_spec.narration.estimated_duration_seconds <= 15.0


@pytest.mark.asyncio
async def test_parse_narration_end_input_and_pre_download_prompt():
    from src.telegram_bot.handlers import ask_narration_end_timing, parse_narration_end_input

    assert parse_narration_end_input("0") == (0.0, None)
    assert parse_narration_end_input("full video") == (0.0, None)
    assert parse_narration_end_input("55") == (0.0, 55.0)
    assert parse_narration_end_input("42s") == (0.0, 42.0)
    assert parse_narration_end_input("0-55") == (0.0, 55.0)
    assert parse_narration_end_input("0:00-0:55") == (0.0, 55.0)
    assert parse_narration_end_input("-5") == (5.0, None)
    assert parse_narration_end_input("-8s") == (8.0, None)
    assert parse_narration_end_input("stop 6 sec before end") == (6.0, None)
    assert parse_narration_end_input("0:55") == (0.0, 55.0)
    assert parse_narration_end_input("1:10") == (0.0, 70.0)
    assert parse_narration_end_input("at 48s") == (0.0, 48.0)

    with pytest.raises(ValueError):
        parse_narration_end_input("no numbers here")

    ctx = MagicMock()
    ctx.user_data = {}
    ctx.bot = AsyncMock()
    await ask_narration_end_timing(chat_id=12345, context=ctx, job_id="job-trim-ui", duration_hint=60.0)

    assert ctx.user_data["waiting_for_narration_end"] == "job-trim-ui"
    ctx.bot.send_message.assert_awaited_once()
    kwargs = ctx.bot.send_message.await_args.kwargs
    assert "60s" in kwargs["text"]
    cb_data = [btn.callback_data for row in kwargs["reply_markup"].inline_keyboard for btn in row]
    assert "trimend-0_job-trim-ui" in cb_data
    assert "trimend-5_job-trim-ui" in cb_data
    assert "trimend-custom_job-trim-ui" in cb_data


@pytest.mark.asyncio
async def test_adapter_duration_extraction_and_audio_cutoff_pace_guard(tmp_path):
    from src.adapters.base import parse_ytdlp_duration
    from src.adapters.platforms.instagram import InstagramAdapter
    from src.telegram_bot.handlers import process_audio_pipeline

    assert parse_ytdlp_duration({"duration": 32.99}) == 32.99
    assert parse_ytdlp_duration({"duration": 0}) is None
    assert parse_ytdlp_duration({"duration": "bad"}) is None

    adapter = InstagramAdapter()
    fake_info = {
        "title": "Swarm Defense Demo",
        "description": "Aerial swarm test",
        "uploader": "SwarmDefense",
        "url": "https://cdn.example/video.mp4",
        "duration": 32.99,
    }
    with patch("src.adapters.platforms.instagram.yt_dlp.YoutubeDL") as mock_ydl_cls:
        mock_ydl_cls.return_value.__enter__.return_value.extract_info.return_value = fake_info
        meta = await adapter.extract("https://www.instagram.com/reel/abc123/")
    assert meta.media[0].duration_seconds == 32.99

    # Audio pipeline must auto-adjust TTS pace slightly if measured audio exceeds outro cutoff
    settings = make_settings(tmp_path)
    async with aiosqlite.connect(settings.paths.db_file) as db:
        await db.execute(
            "INSERT INTO content_jobs (id, source_url, source_platform, source_author, source_caption, video_duration_seconds) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("job-aud-1", "https://example.com/v", "instagram", "Lab", "desc", 33.0),
        )
        await db.commit()

    spec = make_spec()
    editorial = EditorialAgent(settings)
    await editorial._save_story_spec("job-aud-1", 1, spec, source_duration=30.0, target_output_duration=30.0, loop_count=1)

    mp3_slow = tmp_path / "slow.mp3"
    mp3_fast = tmp_path / "fast.mp3"
    for p in (mp3_slow, mp3_fast):
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "libmp3lame", str(p)],
            check=True,
            capture_output=True,
        )

    fake_status_msg = MagicMock()
    fake_status_msg.edit_text = AsyncMock()
    fake_status_msg.delete = AsyncMock()
    fake_audio_msg = MagicMock(message_id=77)

    ctx = MagicMock()
    ctx.bot_data = {"settings": settings}
    ctx.application = MagicMock(bot_data={"settings": settings})
    ctx.user_data = {f"source_media_job-aud-1": (str(tmp_path / "src.png"), "image")}
    ctx.bot = MagicMock()
    ctx.bot.send_message = AsyncMock(return_value=fake_status_msg)
    ctx.bot.send_audio = AsyncMock(return_value=fake_audio_msg)

    tts_calls = []

    async def fake_generate_audio(self, job_id, segments, custom_voice=None, rate_override=None):
        tts_calls.append(rate_override)
        if rate_override is None:
            return [{"segment_index": 0, "speaker": "NARRATOR", "text": "test", "audio_path": str(mp3_slow), "actual_duration_seconds": 31.6}]
        return [{"segment_index": 0, "speaker": "NARRATOR", "text": "test", "audio_path": str(mp3_fast), "actual_duration_seconds": 29.5}]

    with patch("src.media.tts.VoiceEngine.generate_audio", fake_generate_audio):
        await process_audio_pipeline(12345, ctx, "job-aud-1")

    assert len(tts_calls) == 2
    assert tts_calls[0] is None
    assert tts_calls[1] is not None and tts_calls[1].startswith("+")
    sent_caption = ctx.bot.send_audio.await_args.kwargs["caption"]
    assert "29.5s" in sent_caption
    assert "30.0s cutoff" in sent_caption


@pytest.mark.asyncio
async def test_telegram_custom_time_button_and_message_flow(tmp_path):
    from src.telegram_bot.callbacks import handle_callback_query
    from src.telegram_bot.handlers import handle_message

    settings = make_settings(tmp_path)
    user_data: dict = {"pending_insight_job-e2e": "focus on actuators"}

    # 1. Click "Type Exact Time" inline button
    query = MagicMock()
    query.data = "trimend-custom_job-e2e"
    query.answer = AsyncMock()
    query.edit_message_text = AsyncMock()
    query.message = MagicMock(chat_id=999)

    upd_cb = MagicMock(callback_query=query)
    ctx = MagicMock()
    ctx.user_data = user_data
    ctx.bot_data = {"settings": settings, "authorized_users": [42]}

    await handle_callback_query(upd_cb, ctx)
    assert user_data["waiting_for_narration_end"] == "job-e2e"
    query.edit_message_text.assert_awaited_once()

    # 2. Reply with exact seconds "30" -> invokes process_editorial_draft(stop_at_sec=30.0)
    upd_msg = MagicMock()
    upd_msg.effective_user = MagicMock(id=42)
    upd_msg.effective_chat = MagicMock(id=999)
    upd_msg.message = MagicMock(text="30")

    with patch("src.telegram_bot.handlers.process_editorial_draft", new_callable=AsyncMock) as mock_draft:
        await handle_message(upd_msg, ctx)

    assert "waiting_for_narration_end" not in user_data
    mock_draft.assert_awaited_once_with(
        999,
        ctx,
        "job-e2e",
        user_insight="focus on actuators",
        trim_end_sec=0.0,
        stop_at_sec=30.0,
    )
