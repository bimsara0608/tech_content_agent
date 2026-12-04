"""
Shot Planner.

Analyzes the generated audio and the StorySpec to build a precise Render Plan.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from typing import Optional
from pydantic import BaseModel, Field

from src.logger import get_logger
from src.config import Settings
from src.agents.editorial import StorySpec

logger = get_logger(__name__)

class RenderCue(BaseModel):
    """A specific event in the video timeline."""
    text: str
    speaker: str
    audio_path: str
    start_time_sec: float
    end_time_sec: float
    duration_sec: float


class MediaClipSpec(BaseModel):
    """Single visual segment (video or image) in a multi-clip B-roll timeline."""
    path: str
    media_type: str = "video"   # "video" or "image"
    duration_sec: Optional[float] = None
    motion: str = "zoom_in"     # "zoom_in", "zoom_out", "pan_right", "pan_left"


class RenderPlan(BaseModel):
    """The complete blueprint for FFmpeg to render the video."""
    job_id: str
    cues: list[RenderCue]
    total_duration_sec: float
    source_media_path: str
    source_media_type: str
    source_duration_sec: float = 0.0      # Duration of the original clip
    loop_count: int = 1                   # How many times the clip must loop
    source_width: int = 0                 # Pixel width of source video (0 = unknown)
    source_height: int = 0                # Pixel height of source video (0 = unknown)
    visual_hook_banner: Optional[str] = None  # 3-6 word hook banner shown at t=0..2.5s
    media_clips: list[MediaClipSpec] = Field(default_factory=list)


class ShotPlanner:
    """Calculates timestamps and builds the RenderPlan."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        
    async def get_audio_duration(self, filepath: str) -> float:
        """Uses ffprobe to precisely measure audio duration in seconds."""
        # ffprobe is part of FFmpeg which we installed via Winget
        cmd = [
            "ffprobe", 
            "-v", "error", 
            "-show_entries", "format=duration", 
            "-of", "default=noprint_wrappers=1:nokey=1", 
            filepath
        ]
        
        try:
            # We run this in a threadpool so we don't block the async event loop
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            stdout, stderr = await process.communicate()
            
            if process.returncode != 0:
                logger.error(f"ffprobe failed: {stderr.decode()}")
                # Fallback estimate if ffprobe fails (2.5 words per second)
                return 3.0 
                
            return float(stdout.decode().strip())
            
        except Exception as e:
            logger.error(f"Failed to run ffprobe: {e}")
            return 3.0

    async def get_video_dimensions(self, filepath: str) -> tuple[int, int]:
        """
        Return display (width, height) of a video file using ffprobe,
        accounting for sample aspect ratio (SAR) and rotation metadata.
        """
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,sample_aspect_ratio:stream_tags=rotate",
            "-show_entries", "stream_side_data=rotation",
            "-of", "json",
            filepath,
        ]
        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            stdout, _ = await process.communicate()
            if process.returncode == 0 and stdout:
                data = json.loads(stdout.decode("utf-8", errors="replace"))
                streams = data.get("streams") or []
                if streams:
                    stream = streams[0]
                    width = int(stream.get("width") or 0)
                    height = int(stream.get("height") or 0)
                    if width <= 0 or height <= 0:
                        return 0, 0

                    # Apply non-square pixel aspect ratio (SAR) if present
                    sar = stream.get("sample_aspect_ratio") or ""
                    if ":" in sar:
                        try:
                            sar_num, sar_den = (int(x) for x in sar.split(":", 1))
                            if sar_num > 0 and sar_den > 0 and sar_num != sar_den:
                                width = round(width * sar_num / sar_den)
                        except ValueError:
                            pass

                    # Check rotation metadata (tags.rotate or Display Matrix side_data)
                    rotation = 0
                    tags = stream.get("tags") or {}
                    if "rotate" in tags:
                        try:
                            rotation = int(float(tags["rotate"]))
                        except (TypeError, ValueError):
                            rotation = 0
                    if rotation == 0:
                        for sd in stream.get("side_data_list") or []:
                            if "rotation" in sd:
                                try:
                                    rotation = int(float(sd["rotation"]))
                                    break
                                except (TypeError, ValueError):
                                    pass

                    if abs(rotation) % 180 == 90:
                        width, height = height, width

                    return width, height
        except Exception as e:
            logger.error(f"Failed to detect video dimensions: {e}")
        return 0, 0
            
    async def build_plan(
        self,
        job_id: str,
        spec: StorySpec,
        audio_results: list[dict],
        source_media_path: str,
        media_type: str,
        source_duration_sec: float = 0.0,
        loop_count: int = 1,
        media_clips: Optional[list[MediaClipSpec]] = None,
    ) -> RenderPlan:
        """
        Calculates the start and end time of every script segment.
        Uses actual audio durations from TTS (actual_duration_seconds) if available.
        """
        logger.info(f"ShotPlanner building RenderPlan for Job {job_id}")
        
        cues = []
        current_time = 0.0
        
        for audio_data in audio_results:
            # Prefer measured duration; fall back to ffprobe measurement
            if audio_data.get("actual_duration_seconds", 0) > 0:
                duration = audio_data["actual_duration_seconds"]
            else:
                duration = await self.get_audio_duration(audio_data["audio_path"])
            
            # Split text into 4-word caption chunks for readability
            words = audio_data["text"].split()
            chunks = []
            for i in range(0, len(words), 4):
                chunk_words = words[i:i+4]
                if len(chunk_words) > 2:
                    chunk_text = " ".join(chunk_words[:2]) + "\n" + " ".join(chunk_words[2:])
                else:
                    chunk_text = " ".join(chunk_words)
                chunks.append(chunk_text)
            
            if not chunks:
                continue
                
            chunk_duration = duration / len(chunks)
            
            for chunk in chunks:
                cue = RenderCue(
                    text=chunk,
                    speaker=audio_data["speaker"],
                    audio_path=audio_data["audio_path"],
                    start_time_sec=current_time,
                    end_time_sec=current_time + chunk_duration,
                    duration_sec=chunk_duration
                )
                cues.append(cue)
                current_time += chunk_duration
            
        # Detect video dimensions for orientation-aware rendering
        source_width, source_height = 0, 0
        resolved_clips = list(media_clips or [])
        if media_type == "video" and len(resolved_clips) <= 1:
            source_width, source_height = await self.get_video_dimensions(source_media_path)
            logger.info(f"Source video dimensions: {source_width}x{source_height}")
        
        plan = RenderPlan(
            job_id=job_id,
            cues=cues,
            total_duration_sec=current_time,
            source_media_path=source_media_path,
            source_media_type=media_type,
            source_duration_sec=source_duration_sec,
            loop_count=loop_count,
            source_width=source_width,
            source_height=source_height,
            visual_hook_banner=getattr(spec, "visual_hook_banner", None),
            media_clips=resolved_clips,
        )
        
        logger.info(
            f"RenderPlan complete. Total duration: {plan.total_duration_sec:.2f}s | "
            f"Loop count: {plan.loop_count}"
        )
        return plan
