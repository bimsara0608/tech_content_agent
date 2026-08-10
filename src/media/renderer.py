"""
FFmpeg Renderer.

Takes the RenderPlan and executes FFmpeg to produce the final video.
"""

from __future__ import annotations

import os
import asyncio
import subprocess
from pathlib import Path

from src.logger import get_logger
from src.config import Settings
from src.media.planner import RenderPlan

logger = get_logger(__name__)

class VideoRenderer:
    """The FFmpeg Engine."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.renders_dir = Path(settings.paths.renders_dir)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self.brand_dir = Path(settings.paths.brand_dir)
        self.font_path = self.brand_dir / "font.ttf"
        
    async def render(self, plan: RenderPlan) -> str:
        """
        Executes FFmpeg to render the final video.
        Returns the path to the completed .mp4 file.
        """
        logger.info(f"VideoRenderer starting render for Job {plan.job_id}")
        
        # Paths
        concat_txt_path = self.renders_dir / f"{plan.job_id}_concat.txt"
        merged_audio_path = self.renders_dir / f"{plan.job_id}_audio.mp3"
        final_video_path = self.renders_dir / f"{plan.job_id}_final.mp4"
        
        # 1. Merge the TTS audio files using the FFmpeg concat demuxer
        with open(concat_txt_path, "w") as f:
            last_audio_path = None
            for cue in plan.cues:
                audio_path_fwd = Path(cue.audio_path).absolute().as_posix()
                if audio_path_fwd != last_audio_path:
                    f.write(f"file '{audio_path_fwd}'\n")
                    last_audio_path = audio_path_fwd
                
        concat_cmd = [
            "ffmpeg", "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_txt_path),
            "-c", "copy",
            str(merged_audio_path)
        ]
        
        logger.info("Merging audio tracks...")
        await self._run_command(concat_cmd)
        
        # 2. Build the DrawText Filtergraph for Captions
        # FFmpeg fontfile path needs special escaping on Windows for the filtergraph
        font_file_escaped = self.font_path.absolute().as_posix().replace(":", "\\:")
        
        drawtext_filters = []
        for cue in plan.cues:
            # We must escape colons and single quotes in the text
            safe_text = cue.text.replace("'", "\u2019").replace(":", "\\:")
            
            # Show the text only between start_time and end_time
            # Place it in the center, near the bottom (y=h-200)
            enable_expr = f"between(t,{cue.start_time_sec},{cue.end_time_sec})"
            
            f_str = (
                f"drawtext=fontfile='{font_file_escaped}':"
                f"text='{safe_text}':"
                f"fontcolor=white:"
                f"fontsize=56:"
                f"bordercolor=black:"
                f"borderw=4:"
                f"x='(w-text_w)/2':"
                f"y='(h*0.75)':"
                f"text_align=M+C:"
                f"enable='{enable_expr}'"
            )
            drawtext_filters.append(f_str)
            
        vf_string = ",".join(drawtext_filters)
        
        # 3. Final Render Command
        
        # If it's an image, use -loop 1. If it's a video, use -stream_loop -1
        loop_flag = ["-loop", "1"] if plan.source_media_type == "image" else ["-stream_loop", "-1"]
        
        # Add the text filters, plus scale to ensure dimensions are even (libx264 requirement)
        # and format to yuv420p for max compatibility
        final_vf = f"scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p,{vf_string}"
        
        render_cmd = [
            "ffmpeg", "-y",
        ] + loop_flag + [
            "-i", str(plan.source_media_path),
            "-i", str(merged_audio_path),
            "-map", "0:v",
            "-map", "1:a",
            "-t", str(plan.total_duration_sec),
            "-vf", final_vf,
            "-c:v", "libx264",
            "-preset", "fast",
            "-c:a", "aac",
            str(final_video_path)
        ]
        
        logger.info(f"Rendering final video (duration: {plan.total_duration_sec:.2f}s)...")
        await self._run_command(render_cmd)
        
        logger.info(f"Render complete: {final_video_path.name}")
        return str(final_video_path)
        
    async def _run_command(self, cmd: list[str]) -> None:
        """Helper to run an async subprocess and raise on error."""
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        
        if process.returncode != 0:
            logger.error(f"FFmpeg command failed:\nCommand: {' '.join(cmd)}\nError: {stderr.decode()}")
            raise RuntimeError(f"FFmpeg error: {stderr.decode()}")
