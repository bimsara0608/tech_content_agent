"""Tests for orientation-aware video aspect ratio, SAR/DAR, and thumbnail extraction."""

import json
import subprocess
from pathlib import Path

import pytest

from src.config import load_settings
from src.media.planner import RenderCue, RenderPlan, ShotPlanner
from src.media.renderer import VideoRenderer


def _ffprobe_stream(path: Path) -> dict:
    res = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,sample_aspect_ratio,display_aspect_ratio",
            "-of", "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(res.stdout)["streams"][0]


def _make_sample_media(tmp_path: Path, size: str, name: str, metadata_rotate: int | None = None):
    video_path = tmp_path / f"{name}.mp4"
    audio_path = tmp_path / f"{name}.mp3"

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", f"color=c=blue:s={size}:d=2",
        "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
        "-t", "2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        str(video_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)

    if metadata_rotate is not None:
        raw_path = tmp_path / f"{name}_raw.mp4"
        video_path.replace(raw_path)
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-noautorotate",
                "-display_rotation:v:0", str(metadata_rotate),
                "-i", str(raw_path),
                "-c", "copy",
                str(video_path),
            ],
            check=True,
            capture_output=True,
        )

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
            "-t", "2",
            "-c:a", "libmp3lame",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
    )
    return video_path, audio_path


@pytest.mark.asyncio
async def test_portrait_and_rotated_video_sar_dar(tmp_path: Path):
    settings = load_settings()
    settings.paths.renders_dir = str(tmp_path / "renders")
    planner = ShotPlanner(settings)
    renderer = VideoRenderer(settings)

    # 1. Rotated portrait source (coded 1280x720 with rotate=90 -> display 720x1280)
    rot_vid, audio_path = _make_sample_media(tmp_path, "1280x720", "rotated", metadata_rotate=90)
    w, h = await planner.get_video_dimensions(str(rot_vid))
    assert (w, h) == (720, 1280)

    plan = RenderPlan(
        job_id="test_rot",
        cues=[
            RenderCue(
                text="Test caption",
                speaker="NARRATOR",
                audio_path=str(audio_path),
                start_time_sec=0.0,
                end_time_sec=2.0,
                duration_sec=2.0,
            )
        ],
        total_duration_sec=2.0,
        source_media_path=str(rot_vid),
        source_media_type="video",
        source_duration_sec=2.0,
        loop_count=1,
        source_width=w,
        source_height=h,
    )
    out_path = Path(await renderer.render(plan))
    stream = _ffprobe_stream(out_path)
    assert stream["width"] == 1080
    assert stream["height"] == 1920
    assert stream["sample_aspect_ratio"] == "1:1"
    assert stream["display_aspect_ratio"] == "9:16"

    thumb = await renderer.extract_thumbnail(str(out_path), str(tmp_path / "thumb.jpg"))
    assert thumb is not None
    thumb_stream = _ffprobe_stream(Path(thumb))
    assert (thumb_stream["width"], thumb_stream["height"]) == (1080, 1920)


@pytest.mark.asyncio
async def test_landscape_video_preserves_aspect_and_sets_sar(tmp_path: Path):
    settings = load_settings()
    settings.paths.renders_dir = str(tmp_path / "renders")
    planner = ShotPlanner(settings)
    renderer = VideoRenderer(settings)

    land_vid, audio_path = _make_sample_media(tmp_path, "1280x720", "landscape")
    w, h = await planner.get_video_dimensions(str(land_vid))
    assert (w, h) == (1280, 720)

    plan = RenderPlan(
        job_id="test_land",
        cues=[
            RenderCue(
                text="Landscape test",
                speaker="NARRATOR",
                audio_path=str(audio_path),
                start_time_sec=0.0,
                end_time_sec=2.0,
                duration_sec=2.0,
            )
        ],
        total_duration_sec=2.0,
        source_media_path=str(land_vid),
        source_media_type="video",
        source_duration_sec=2.0,
        loop_count=1,
        source_width=w,
        source_height=h,
    )
    out_path = Path(await renderer.render(plan))
    stream = _ffprobe_stream(out_path)
    assert stream["width"] == 1280
    assert stream["height"] == 720
    assert stream["sample_aspect_ratio"] == "1:1"
    assert stream["display_aspect_ratio"] == "16:9"
