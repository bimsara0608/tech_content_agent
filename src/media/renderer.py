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
import struct
import subprocess
from functools import lru_cache
from pathlib import Path

from src.logger import get_logger
from src.config import Settings
from src.media.planner import RenderPlan

logger = get_logger(__name__)

# Single-pass EBU R128 broadcast loudness normalization + 48 kHz resample (loudnorm
# internally upsamples to 192 kHz, so resampling avoids AAC encoder NaN/rate quirks).
_LOUDNORM_FILTER = "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000"
_MAX_VOL_RE = re.compile(r"max_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", re.IGNORECASE)

# Normalize unsupported/exotic Unicode punctuation (especially LLMs emitting U+2010/U+2011)
# cleanly to standard ASCII glyphs that TrueType fonts reliably support.
_TEXT_NORMALIZE_TABLE = str.maketrans({
    "\u2010": "-",   # Hyphen (missing in Arial Bold -> would draw box)
    "\u2011": "-",   # Non-breaking hyphen (missing in Arial Bold -> would draw box)
    "\u2012": "-",   # Figure dash
    "\u2013": "-",   # En dash
    "\u2014": "-",   # Em dash
    "\u2015": "-",   # Horizontal bar
    "\u2212": "-",   # Minus sign
    "\u2043": "-",   # Hyphen bullet
    "\ufe63": "-",   # Small hyphen-minus
    "\uff0d": "-",   # Fullwidth hyphen-minus
    "\u2022": "-",   # Bullet
    "\u00ad": "",    # Soft hyphen
    "\u200b": "",    # Zero-width space
    "\u200c": "",    # Zero-width non-joiner
    "\u200d": "",    # Zero-width joiner
    "\ufeff": "",    # BOM / zero-width NBSP
    "\r": "",        # CR (can render as box in drawtext)
    "\u00a0": " ",   # Non-breaking space
    "\u2009": " ",   # Thin space
    "\u202f": " ",   # Narrow no-break space
    "\u2026": "...", # Ellipsis
    "\u2018": "\u2019",
    "\u201c": '"',
    "\u201d": '"',
})


@lru_cache(maxsize=8)
def _load_font_codepoints(font_path_str: str) -> frozenset[int] | None:
    """Parse TrueType cmap table to collect supported Unicode codepoints for a font file."""
    try:
        data = Path(font_path_str).read_bytes()
        num_tables = struct.unpack(">H", data[4:6])[0]
        cmap_data = None
        for i in range(num_tables):
            off = 12 + i * 16
            tag = data[off : off + 4].decode("latin1", errors="ignore")
            if tag == "cmap":
                t_off, t_len = struct.unpack(">II", data[off + 8 : off + 16])
                cmap_data = data[t_off : t_off + t_len]
                break
        if not cmap_data:
            return None

        n_sub = struct.unpack(">H", cmap_data[2:4])[0]
        codepoints: set[int] = set()
        for i in range(n_sub):
            _, _, sub_off = struct.unpack(">HHI", cmap_data[4 + i * 8 : 12 + i * 8])
            if sub_off + 2 > len(cmap_data):
                continue
            sub_fmt = struct.unpack(">H", cmap_data[sub_off : sub_off + 2])[0]
            if sub_fmt == 4 and sub_off + 8 <= len(cmap_data):
                seg_count = struct.unpack(">H", cmap_data[sub_off + 6 : sub_off + 8])[0] // 2
                end_off = sub_off + 14
                start_off = end_off + 2 * seg_count + 2
                if start_off + 2 * seg_count <= len(cmap_data):
                    end_codes = struct.unpack(f">{seg_count}H", cmap_data[end_off : end_off + 2 * seg_count])
                    start_codes = struct.unpack(f">{seg_count}H", cmap_data[start_off : start_off + 2 * seg_count])
                    for s, e in zip(start_codes, end_codes):
                        if s != 0xFFFF:
                            codepoints.update(range(s, e + 1))
            elif sub_fmt == 12 and sub_off + 16 <= len(cmap_data):
                n_groups = struct.unpack(">I", cmap_data[sub_off + 12 : sub_off + 16])[0]
                for g in range(n_groups):
                    g_off = sub_off + 16 + g * 12
                    if g_off + 12 <= len(cmap_data):
                        s, e, _ = struct.unpack(">III", cmap_data[g_off : g_off + 12])
                        codepoints.update(range(s, e + 1))
        return frozenset(codepoints) if codepoints else None
    except Exception:
        return None


def _normalize_drawtext(text: str, supported_codepoints: frozenset[int] | None = None) -> str:
    """Replace unsupported Unicode punctuation with ASCII equivalents and strip missing glyphs."""
    cleaned = (text or "").translate(_TEXT_NORMALIZE_TABLE)
    if supported_codepoints:
        cleaned = "".join(
            ch for ch in cleaned if ch == "\n" or ord(ch) in supported_codepoints
        )
    return cleaned


def _escape_drawtext(text: str, supported_codepoints: frozenset[int] | None = None) -> str:
    """Normalize unsupported glyphs and escape FFmpeg drawtext filter characters."""
    normalized = _normalize_drawtext(text, supported_codepoints=supported_codepoints)
    apostrophe = (
        "\u2019"
        if (supported_codepoints is None or ord("\u2019") in supported_codepoints)
        else ""
    )
    return (
        normalized.replace("\\", "\\\\")
        .replace("'", apostrophe)
        .replace(":", "\\:")
        .replace("%", "\\%")
        .replace(",", "\\,")
    )


def _measure_text_px(text: str, font_path: Path, font_size: int) -> int:
    """Measure the maximum pixel line width of multi-line text for a given TTF size."""
    lines = text.splitlines() or [text]
    try:
        from PIL import ImageFont

        font = ImageFont.truetype(str(font_path), font_size)
        widths = []
        for line in lines:
            bbox = font.getbbox(line)
            widths.append((bbox[2] - bbox[0]) if bbox else 0)
        return max(widths) if widths else 0
    except Exception:
        longest = max((len(line) for line in lines), default=len(text))
        return int(longest * font_size * 0.62)


def _wrap_balanced(text: str, target_lines: int) -> str:
    """Wrap words evenly across `target_lines` lines so edges don't look ragged."""
    words = " ".join((text or "").split()).split()
    if len(words) <= 1 or target_lines <= 1:
        return " ".join(words)
    if target_lines == 2:
        best_split = 1
        best_max_len = float("inf")
        for i in range(1, len(words)):
            left = " ".join(words[:i])
            right = " ".join(words[i:])
            score = max(len(left), len(right))
            if score < best_max_len:
                best_max_len = score
                best_split = i
        return " ".join(words[:best_split]) + "\n" + " ".join(words[best_split:])

    # 3+ lines: target evenly distributed character lengths per line
    total_chars = sum(len(w) for w in words) + max(0, len(words) - 1)
    line_limit = max(1, (total_chars + target_lines - 1) // target_lines)
    lines: list[str] = []
    cur: list[str] = []
    for word in words:
        candidate = " ".join(cur + [word])
        if cur and len(candidate) > line_limit and len(lines) + 1 < target_lines:
            lines.append(" ".join(cur))
            cur = [word]
        else:
            cur.append(word)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines)


def _fit_text_layout(
    text: str,
    font_path: Path,
    max_width_px: int,
    target_font_size: int,
    min_font_size: int = 24,
    max_lines: int = 2,
    box_pad_px: int = 0,
    preserve_existing_breaks: bool = False,
) -> tuple[str, int]:
    """
    Wrap and scale text so its rendered width fits cleanly inside `max_width_px`
    including any surrounding box border padding.
    """
    avail_px = max(120, max_width_px - 2 * box_pad_px)
    single_line = " ".join((text or "").split())
    if not single_line:
        return "", target_font_size

    candidates = [text.strip()] if (preserve_existing_breaks and "\n" in text) else []
    if len(single_line.split()) <= 3:
        candidates.append(single_line)
    else:
        candidates.extend([single_line, _wrap_balanced(single_line, 2)])
        if max_lines >= 3:
            candidates.append(_wrap_balanced(single_line, 3))
    if preserve_existing_breaks and _wrap_balanced(single_line, 2) not in candidates:
        candidates.append(_wrap_balanced(single_line, 2))

    # Deduplicate candidate layouts while keeping preference order
    unique_candidates: list[str] = []
    for c in candidates:
        if c and c not in unique_candidates:
            unique_candidates.append(c)

    for size in range(target_font_size, min_font_size - 1, -2):
        for layout in unique_candidates:
            if _measure_text_px(layout, font_path, size) <= avail_px:
                return layout, size

    # Last resort for narrow resolutions: use widest-split layout and shrink down to 16px
    fallback_layout = _wrap_balanced(single_line, max(2, min(max_lines, len(single_line.split()))))
    for size in range(min_font_size - 2, 15, -2):
        if _measure_text_px(fallback_layout, font_path, size) <= avail_px:
            return fallback_layout, size
    return fallback_layout, 16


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
        supported_codepoints = _load_font_codepoints(str(self.font_path.resolve()))

        # Compute exact canvas output dimensions after orientation normalization
        is_landscape_pre = (
            plan.source_width > 0
            and plan.source_height > 0
            and plan.source_width > plan.source_height
        )
        if is_landscape_pre:
            out_w = max(2, (plan.source_width // 2) * 2)
            out_h = max(2, (plan.source_height // 2) * 2)
            font_size = min(max(24, out_h // 17), max(24, out_w // 18))
        else:
            out_w, out_h = 1080, 1920
            font_size = 64

        drawtext_filters = []

        # First-3s high-contrast visual hook banner at top safe zone (auto-wrapped & fitted)
        if self.settings.video.enable_visual_hook and (plan.visual_hook_banner or "").strip():
            raw_banner = _normalize_drawtext(
                plan.visual_hook_banner.strip(),
                supported_codepoints=supported_codepoints,
            )
            if raw_banner:
                initial_hook_size = max(28, min(52, font_size - 10 if font_size >= 40 else font_size))
                box_pad = max(10, initial_hook_size // 3)
                fitted_banner, hook_font_size = _fit_text_layout(
                    raw_banner,
                    font_path=self.font_path,
                    max_width_px=int(out_w * 0.86),
                    target_font_size=initial_hook_size,
                    min_font_size=22,
                    max_lines=3,
                    box_pad_px=box_pad,
                )
                hook_text = _escape_drawtext(fitted_banner, supported_codepoints=supported_codepoints)
                hook_dur = min(
                    float(self.settings.video.visual_hook_duration_sec),
                    max(0.5, float(plan.total_duration_sec or 2.5)),
                )
                box_pad = max(10, hook_font_size // 3)
                y_expr = "(h*0.06)" if is_landscape_pre else "(h*0.11)"
                hook_filter = (
                    f"drawtext=fontfile='{font_file_escaped}':"
                    f"text='{hook_text}':"
                    f"fontcolor=white:"
                    f"fontsize={hook_font_size}:"
                    f"bordercolor=black:"
                    f"borderw=3:"
                    f"box=1:"
                    f"boxcolor=black@0.72:"
                    f"boxborderw={box_pad}:"
                    f"line_spacing=8:"
                    f"x='(w-text_w)/2':"
                    f"y='{y_expr}':"
                    f"text_align=M+C:"
                    f"enable='between(t,0,{hook_dur:.2f})'"
                )
                drawtext_filters.append(hook_filter)

        cue_max_w = int(out_w * 0.88)
        for cue in plan.cues:
            norm_cue = _normalize_drawtext(cue.text, supported_codepoints=supported_codepoints)
            fitted_cue, cue_font_size = _fit_text_layout(
                norm_cue,
                font_path=self.font_path,
                max_width_px=cue_max_w,
                target_font_size=font_size,
                min_font_size=20,
                max_lines=3,
                preserve_existing_breaks=True,
            )
            safe_text = _escape_drawtext(fitted_cue, supported_codepoints=supported_codepoints)
            enable_expr = f"between(t,{cue.start_time_sec},{cue.end_time_sec})"
            f_str = (
                f"drawtext=fontfile='{font_file_escaped}':"
                f"text='{safe_text}':"
                f"fontcolor=white:"
                f"fontsize={cue_font_size}:"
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
