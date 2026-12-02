"""
FFmpeg Renderer.

Takes the RenderPlan and executes FFmpeg to produce the final video.

Audio strategy:
- Image sources: TTS narration audio only (no original audio to mix)
- Video sources with background_audio enabled:
    Original video audio is ducked to background_audio_volume (default 15%)
    and mixed under the TTS narration so the video feels alive without
    the original audio competing with the voiceover.
- Video sources with background_audio disabled:
    Original audio is discarded; only TTS narration is used.
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
from pathlib import Path

from src.logger import get_logger
from src.config import Settings
from src.media.planner import RenderPlan

logger = get_logger(__name__)

# Single-pass EBU R128 broadcast loudness normalization + 48 kHz resample (loudnorm
# internally upsamples to 192 kHz, so resampling avoids AAC encoder NaN/rate quirks).
_LOUDNORM_FILTER = "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000"
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", re.IGNORECASE)


def _escape_drawtext(text: str) -> str:
    """Escape characters that have special meaning inside FFmpeg drawtext values."""
    return (
        text.replace("\\", "\\\\")
        .replace("'", "\u2019")
        .replace(":", "\\:")
        .replace("%", "\\%")
        .replace(",", "\\,")
    )


class VideoRenderer:
    """The FFmpeg Engine."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.renders_dir = Path(settings.paths.renders_dir)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self.brand_dir = Path(settings.paths.brand_dir)
        self.font_path = self.brand_dir / "font.ttf"

    async def concat_tts_audio(self, plan: RenderPlan) -> str:
        """
        Concatenates all TTS audio segments from the RenderPlan into a single .mp3.
        Returns the path to the merged audio file.
        """
        concat_txt_path = self.renders_dir / f"{plan.job_id}_concat.txt"
        merged_audio_path = self.renders_dir / f"{plan.job_id}_audio.mp3"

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
            str(merged_audio_path),
        ]
        logger.info("Merging TTS audio tracks...")
        await self._run_command(concat_cmd)
        return str(merged_audio_path)

    async def render(self, plan: RenderPlan) -> str:
        """
        Executes FFmpeg to render the final video.
        Returns the path to the completed .mp4 file.
        """
        logger.info(f"VideoRenderer starting render for Job {plan.job_id}")

        merged_audio_path = await self.concat_tts_audio(plan)
        final_video_path = self.renders_dir / f"{plan.job_id}_final.mp4"

        # ── Step 2: Build DrawText filter chain for captions ─────────────────
        # On Windows, the fontfile path inside filtergraph needs colons escaped
        font_file_escaped = self.font_path.absolute().as_posix().replace(":", "\\:")

        # For portrait (h≈1920): 64px. For landscape (h≈1080): 64px equivalent.
        # We can't use conditionals inside filtergraph at this stage so we compute
        # a fixed pixel value based on what the actual output resolution will be.
        is_landscape_pre = (
            plan.source_width > 0
            and plan.source_height > 0
            and plan.source_width > plan.source_height
        )
        if is_landscape_pre:
            # Landscape output height = source height (no scaling applied)
            font_size = max(48, plan.source_height // 17)  # ≈64px for 1080p
        else:
            # Portrait output height = 1920px after normalization
            font_size = 64

        drawtext_filters = []

        # First-3s high-contrast visual hook banner at top safe zone
        if self.settings.video.enable_visual_hook and (plan.visual_hook_banner or "").strip():
            hook_text = _escape_drawtext(plan.visual_hook_banner.strip())
            hook_dur = min(
                float(self.settings.video.visual_hook_duration_sec),
                max(0.5, float(plan.total_duration_sec or 2.5)),
            )
            hook_font_size = max(44, font_size - 10)
            hook_filter = (
                f"drawtext=fontfile='{font_file_escaped}':"
                f"text='{hook_text}':"
                f"fontcolor=white:"
                f"fontsize={hook_font_size}:"
                f"bordercolor=black:"
                f"borderw=3:"
                f"box=1:"
                f"boxcolor=black@0.72:"
                f"boxborderw=18:"
                f"x='(w-text_w)/2':"
                f"y='(h*0.14)':"
                f"enable='between(t,0,{hook_dur:.2f})'"
            )
            drawtext_filters.append(hook_filter)

        for cue in plan.cues:
            safe_text = _escape_drawtext(cue.text)
            enable_expr = f"between(t,{cue.start_time_sec},{cue.end_time_sec})"
            f_str = (
                f"drawtext=fontfile='{font_file_escaped}':"
                f"text='{safe_text}':"
                f"fontcolor=white:"
                f"fontsize={font_size}:"
                f"bordercolor=black:"
                f"borderw=4:"
                f"x='(w-text_w)/2':"
                f"y='(h*0.82)':"
                f"text_align=M+C:"
                f"enable='{enable_expr}'"
            )
            drawtext_filters.append(f_str)

        drawtext_chain = ",".join(drawtext_filters)

        # ── Step 3: Build orientation-aware video filter chain ─────────────────
        is_landscape = (
            plan.source_width > 0
            and plan.source_height > 0
            and plan.source_width > plan.source_height
        )

        if is_landscape:
            # Landscape video: preserve original display aspect ratio with square
            # pixels (setsar=1) and even dimensions for H.264, without letterboxing.
            logger.info(
                f"Landscape source detected ({plan.source_width}x{plan.source_height}). "
                "Skipping letterbox normalization."
            )
            filters = [
                "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2",
                "setsar=1",
                "format=yuv420p",
            ]
        else:
            # Portrait or unknown: normalize to 1080x1920 with square pixels (setsar=1)
            # so SAR/DAR metadata is explicitly 1:1 / 9:16 for Telegram, Shorts, and Reels.
            filters = [
                "scale=1080:1920:force_original_aspect_ratio=decrease",
                "pad=1080:1920:(ow-iw)/2:(oh-ih)/2",
                "setsar=1",
                "format=yuv420p",
            ]
        if drawtext_chain:
            filters.append(drawtext_chain)
        video_filter_chain = ",".join(filters)

        # ── Step 3: Decide audio strategy and build the render command ────────
        is_video_source = plan.source_media_type == "video"
        use_ducking = (
            is_video_source
            and self.settings.video.enable_background_audio
        )
        bg_vol = self.settings.video.background_audio_volume

        if is_video_source:
            loop_flag = ["-stream_loop", "-1"]
        else:
            loop_flag = ["-loop", "1"]

        use_loudnorm = bool(self.settings.video.enable_loudnorm)
        if use_loudnorm:
            has_signal = await self._has_audible_audio(str(merged_audio_path))
            if not has_signal and use_ducking:
                has_signal = await self._has_audible_audio(str(plan.source_media_path))
            if not has_signal:
                logger.info("Skipping loudnorm for pure-silence audio input to prevent AAC NaN frames.")
                use_loudnorm = False

        if use_ducking:
            render_cmd = self._build_ducked_cmd(
                loop_flag=loop_flag,
                source_path=str(plan.source_media_path),
                tts_path=str(merged_audio_path),
                output_path=str(final_video_path),
                duration=plan.total_duration_sec,
                video_filter_chain=video_filter_chain,
                bg_vol=bg_vol,
                enable_loudnorm=use_loudnorm,
            )
            logger.info(
                f"Rendering with audio ducking (bg volume: {int(bg_vol * 100)}%, loudnorm={use_loudnorm}) "
                f"for {plan.total_duration_sec:.2f}s..."
            )
        else:
            render_cmd = self._build_tts_only_cmd(
                loop_flag=loop_flag,
                source_path=str(plan.source_media_path),
                tts_path=str(merged_audio_path),
                output_path=str(final_video_path),
                duration=plan.total_duration_sec,
                video_filter_chain=video_filter_chain,
                enable_loudnorm=use_loudnorm,
            )
            logger.info(
                f"Rendering (TTS only, no background audio, loudnorm={use_loudnorm}) "
                f"for {plan.total_duration_sec:.2f}s..."
            )

        await self._run_command(render_cmd)

        # ── Fallback: if ducking failed (e.g. video had no audio track), ──────
        # we would have already raised. But in case the caller wants to be
        # resilient, a retry without ducking is trivial to add here.

        logger.info(f"Render complete: {final_video_path.name}")
        return str(final_video_path)

    async def _has_audible_audio(self, media_path: str) -> bool:
        """Return False if media audio is pure digital silence (avoids loudnorm div-by-zero NaN)."""
        cmd = ["ffmpeg", "-i", media_path, "-af", "volumedetect", "-f", "null", os.devnull]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            _, stderr = await proc.communicate()
            text = stderr.decode("utf-8", errors="replace") if stderr else ""
            match = _MAX_VOL_RE.search(text)
            if not match:
                return False
            return float(match.group(1)) > -75.0
        except Exception:
            return True

    # ── Command builders ──────────────────────────────────────────────────────

    def _build_ducked_cmd(
        self,
        loop_flag: list[str],
        source_path: str,
        tts_path: str,
        output_path: str,
        duration: float,
        video_filter_chain: str,
        bg_vol: float,
        enable_loudnorm: bool = True,
    ) -> list[str]:
        """
        Build FFmpeg command that mixes original video audio (ducked) with TTS.

        Filter graph:
          [0:v] → scale/format/drawtext → [v_out]
          [0:a] → volume=bg_vol         → [bg]
          [1:a] + [bg] → amix (+ loudnorm) → [a_out]
        """
        audio_post = f",{_LOUDNORM_FILTER}" if enable_loudnorm else ""
        filter_complex = (
            f"[0:v]{video_filter_chain}[v_out];"
            f"[0:a]volume={bg_vol}[bg];"
            f"[1:a][bg]amix=inputs=2:duration=first:dropout_transition=2{audio_post}[a_out]"
        )
        return [
            "ffmpeg", "-y",
        ] + loop_flag + [
            "-i", source_path,       # input 0: source video (looped)
            "-i", tts_path,          # input 1: merged TTS narration
            "-t", str(duration),
            "-filter_complex", filter_complex,
            "-map", "[v_out]",
            "-map", "[a_out]",
            "-c:v", "libx264",
            "-preset", "fast",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            output_path,
        ]

    def _build_tts_only_cmd(
        self,
        loop_flag: list[str],
        source_path: str,
        tts_path: str,
        output_path: str,
        duration: float,
        video_filter_chain: str,
        enable_loudnorm: bool = True,
    ) -> list[str]:
        """
        Build FFmpeg command using only TTS audio (no background audio).
        Used for image sources or when background audio is disabled.
        """
        audio_args = ["-af", _LOUDNORM_FILTER] if enable_loudnorm else []
        return [
            "ffmpeg", "-y",
        ] + loop_flag + [
            "-i", source_path,
            "-i", tts_path,
            "-map", "0:v",
            "-map", "1:a",
            "-t", str(duration),
            "-vf", video_filter_chain,
            *audio_args,
            "-c:v", "libx264",
            "-preset", "fast",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            output_path,
        ]

    async def extract_thumbnail(self, video_path: str, thumb_path: str) -> str | None:
        """Extract a single JPEG frame preserving video SAR/aspect ratio for Telegram previews."""
        cmd = [
            "ffmpeg", "-y",
            "-ss", "0.5",
            "-i", video_path,
            "-frames:v", "1",
            "-vf", "scale=trunc(iw*sar/2)*2:trunc(ih/2)*2",
            "-q:v", "3",
            thumb_path,
        ]
        try:
            await self._run_command(cmd)
            if Path(thumb_path).exists():
                return thumb_path
        except Exception as e:
            logger.warning(f"Thumbnail extraction failed (non-fatal): {e}")
        return None

    # ── Helpers ───────────────────────────────────────────────────────────────

    async def _run_command(self, cmd: list[str]) -> None:
        """Run an async subprocess and raise a clear error if it fails."""
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()

        if process.returncode != 0:
            logger.error(
                f"FFmpeg command failed:\n"
                f"Command: {' '.join(cmd)}\n"
                f"Error: {stderr.decode()}"
            )
            raise RuntimeError(f"FFmpeg error: {stderr.decode()}")
