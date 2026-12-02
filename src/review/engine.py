"""
Automated Quality Assurance & Risk Gate Engine (Milestone 3).

Runs Gates A-D on rendered videos and StorySpecs before user approval:
- Gate A: Source Integrity (source URL, source file presence, attribution sanity)
- Gate B: Editorial Integrity (timing status, anti-hype guardrails, hook quality, trigram overlap)
- Gate C: Media Integrity (ffprobe streams, even dimensions, SAR 1:1, ffmpeg volumedetect dB)
- Gate D: Platform Risk (vertical/Shorts duration limit, LinkedIn zero-URL check)
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.agents.editorial import (
    StorySpec,
    count_script_words,
    has_weak_hook_opener,
)
from src.agents.publishers.linkedin import extract_and_strip_urls
from src.config import Settings
from src.logger import get_logger
from src.media.planner import RenderPlan

logger = get_logger(__name__)

ANTI_HYPE_PHRASES = (
    "revolutionary",
    "game-changing",
    "game changing",
    "incredible breakthrough",
    "the future is here",
    "mind-blowing",
)

_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", re.IGNORECASE)


def compute_trigram_overlap_percent(script_text: str, source_caption: Optional[str]) -> float:
    """
    Calculate percentage of script 3-word sequences (shingles) that appear verbatim
    in the original source caption. Returns 0.0 when source caption is empty or < 3 words.
    """
    src_tokens = re.findall(r"[a-z0-9]+", (source_caption or "").lower())
    scr_tokens = re.findall(r"[a-z0-9]+", (script_text or "").lower())
    if len(src_tokens) < 3 or len(scr_tokens) < 3:
        return 0.0

    src_trigrams = {tuple(src_tokens[i : i + 3]) for i in range(len(src_tokens) - 2)}
    scr_trigrams = [tuple(scr_tokens[i : i + 3]) for i in range(len(scr_tokens) - 2)]
    if not scr_trigrams:
        return 0.0

    matches = sum(1 for tg in scr_trigrams if tg in src_trigrams)
    return round((matches / len(scr_trigrams)) * 100.0, 1)


class GateResult(BaseModel):
    """Outcome of a single automated QA gate."""

    gate_name: str
    passed: bool
    severity: Literal["pass", "warning", "fail"]
    issues: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class ReviewReport(BaseModel):
    """Aggregate report produced by ReviewEngine across Gates A-D."""

    job_id: str
    overall_passed: bool
    gates: list[GateResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    audio_mean_db: Optional[float] = None
    video_resolution: Optional[str] = None
    video_duration_sec: Optional[float] = None
    source_overlap_percent: float = 0.0

    def format_telegram_summary(self) -> str:
        """Render a concise HTML summary safe for Telegram message captions."""
        badge = "✅ QA Passed" if self.overall_passed else "⚠️ QA Attention Needed"
        parts = [f"<b>{badge}</b>"]

        metrics: list[str] = []
        if self.video_resolution:
            metrics.append(html.escape(self.video_resolution))
        if self.video_duration_sec is not None:
            metrics.append(f"{self.video_duration_sec:.1f}s")
        if self.audio_mean_db is not None:
            metrics.append(f"{self.audio_mean_db:.1f} dB")
        metrics.append(f"overlap {self.source_overlap_percent:.0f}%")
        if metrics:
            parts.append(f"<i>({' | '.join(metrics)})</i>")

        if self.failures:
            parts.append("• <b>Issues:</b> " + "; ".join(html.escape(f) for f in self.failures[:3]))
        elif self.warnings:
            parts.append("• <b>Notes:</b> " + "; ".join(html.escape(w) for w in self.warnings[:2]))
        return "\n".join(parts)


class ReviewEngine:
    """Runs Gates A-D on rendered videos, StorySpecs, and source metadata."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.cfg = settings.review

    async def review_job(
        self,
        job_id: str,
        spec: Optional[StorySpec],
        video_path: str,
        source_url: Optional[str] = None,
        source_caption: Optional[str] = None,
        source_media_path: Optional[str] = None,
        plan: Optional[RenderPlan] = None,
        linkedin_commentary: Optional[str] = None,
    ) -> ReviewReport:
        """Execute all enabled QA gates and return a structured ReviewReport."""
        gates: list[GateResult] = []
        warnings: list[str] = []
        failures: list[str] = []
        overlap_pct = 0.0
        audio_mean_db: Optional[float] = None
        video_resolution: Optional[str] = None
        video_duration_sec: Optional[float] = None

        if self.cfg.gate_a_source_integrity:
            gate_a = self._run_gate_a(
                spec=spec,
                source_url=source_url,
                source_media_path=source_media_path or (plan.source_media_path if plan else None),
            )
            gates.append(gate_a)

        if self.cfg.gate_b_editorial_integrity:
            gate_b, overlap_pct = self._run_gate_b(spec=spec, source_caption=source_caption)
            gates.append(gate_b)

        if self.cfg.gate_c_media_integrity:
            gate_c, video_resolution, video_duration_sec, audio_mean_db = await self._run_gate_c(
                video_path=video_path
            )
            gates.append(gate_c)

        if self.cfg.gate_d_platform_risk:
            dur = video_duration_sec or (plan.total_duration_sec if plan else 0.0)
            gate_d = self._run_gate_d(
                duration_sec=dur,
                linkedin_commentary=linkedin_commentary,
            )
            gates.append(gate_d)

        for gate in gates:
            if not gate.passed:
                failures.extend(gate.issues)
            elif gate.severity == "warning":
                warnings.extend(gate.issues)

        overall_passed = len(failures) == 0
        logger.info(
            f"[ReviewEngine] Job {job_id}: passed={overall_passed} "
            f"(failures={len(failures)}, warnings={len(warnings)})"
        )
        return ReviewReport(
            job_id=job_id,
            overall_passed=overall_passed,
            gates=gates,
            warnings=warnings,
            failures=failures,
            audio_mean_db=audio_mean_db,
            video_resolution=video_resolution,
            video_duration_sec=video_duration_sec,
            source_overlap_percent=overlap_pct,
        )

    def _run_gate_a(
        self,
        spec: Optional[StorySpec],
        source_url: Optional[str],
        source_media_path: Optional[str],
    ) -> GateResult:
        """Gate A: Source URL, media presence, and attribution verification."""
        issues: list[str] = []
        hard_fail = False

        if source_url is not None and not str(source_url).strip().startswith(("http://", "https://")):
            issues.append("Invalid or missing source URL")
            hard_fail = True

        if source_media_path and not Path(source_media_path).exists():
            issues.append("Source media file is missing on disk")
            hard_fail = True

        if spec and spec.attribution:
            attr = spec.attribution
            if attr.attribution_type == "unknown" or (
                not attr.original_creator and not attr.original_organization
            ):
                issues.append("Original creator could not be verified (LOW attribution)")

        severity: Literal["pass", "warning", "fail"] = (
            "fail" if hard_fail else ("warning" if issues else "pass")
        )
        return GateResult(
            gate_name="Gate A: Source Integrity",
            passed=not hard_fail,
            severity=severity,
            issues=issues,
        )

    def _run_gate_b(
        self,
        spec: Optional[StorySpec],
        source_caption: Optional[str],
    ) -> tuple[GateResult, float]:
        """Gate B: Script completeness, timing, anti-hype guardrails, and originality."""
        if not spec or not spec.script:
            return (
                GateResult(
                    gate_name="Gate B: Editorial Integrity",
                    passed=False,
                    severity="fail",
                    issues=["StorySpec or narration script is empty"],
                ),
                0.0,
            )

        issues: list[str] = []
        hard_fail = False
        script_text = " ".join(seg.text for seg in spec.script).strip()
        words = count_script_words(spec.script)
        overlap_pct = compute_trigram_overlap_percent(script_text, source_caption)

        if words == 0:
            issues.append("Narration script has 0 words")
            hard_fail = True

        if overlap_pct > float(self.cfg.max_source_overlap_percent):
            issues.append(
                f"Source caption trigram overlap {overlap_pct:.1f}% exceeds "
                f"max {self.cfg.max_source_overlap_percent}%"
            )
            hard_fail = True

        if spec.narration and spec.narration.timing_status != "PASS":
            issues.append(f"Timing status is {spec.narration.timing_status}")

        if has_weak_hook_opener(spec.script[0].text):
            issues.append("Opening line starts with a generic low-retention phrase")

        lowered = script_text.lower()
        hype_hits = [p for p in ANTI_HYPE_PHRASES if p in lowered]
        if hype_hits:
            issues.append(f"Avoid hype phrasing: {', '.join(hype_hits)}")

        severity: Literal["pass", "warning", "fail"] = (
            "fail" if hard_fail else ("warning" if issues else "pass")
        )
        return (
            GateResult(
                gate_name="Gate B: Editorial Integrity",
                passed=not hard_fail,
                severity=severity,
                issues=issues,
                details={"word_count": words, "overlap_percent": overlap_pct},
            ),
            overlap_pct,
        )

    async def _run_gate_c(
        self, video_path: str
    ) -> tuple[GateResult, Optional[str], Optional[float], Optional[float]]:
        """Gate C: Rendered MP4 streams, dimensions, SAR=1:1, and volumedetect checks."""
        path = Path(video_path)
        if not path.exists():
            return (
                GateResult(
                    gate_name="Gate C: Media Integrity",
                    passed=False,
                    severity="fail",
                    issues=[f"Rendered video not found: {path.name}"],
                ),
                None,
                None,
                None,
            )

        if path.stat().st_size == 0:
            return (
                GateResult(
                    gate_name="Gate C: Media Integrity",
                    passed=False,
                    severity="fail",
                    issues=["Rendered video file is 0 bytes"],
                ),
                None,
                None,
                None,
            )

        probe = await self._probe_media(str(path))
        issues: list[str] = []
        hard_fail = False
        resolution: Optional[str] = None
        duration_sec: Optional[float] = None
        mean_db: Optional[float] = None

        if probe is None:
            issues.append("ffprobe failed to inspect rendered video")
            hard_fail = True
        else:
            streams = probe.get("streams") or []
            video_streams = [s for s in streams if s.get("codec_type") == "video"]
            audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

            if not video_streams:
                issues.append("Missing video stream in rendered output")
                hard_fail = True
            else:
                vs = video_streams[0]
                w = int(vs.get("width") or 0)
                h = int(vs.get("height") or 0)
                sar = str(vs.get("sample_aspect_ratio") or "1:1")
                if w > 0 and h > 0:
                    resolution = f"{w}x{h}"
                if w <= 0 or h <= 0 or w % 2 != 0 or h % 2 != 0:
                    issues.append(f"Invalid or odd video dimensions: {w}x{h}")
                    hard_fail = True
                if sar not in ("", "1:1", "0:1"):
                    issues.append(f"Non-square sample aspect ratio detected: {sar}")
                    hard_fail = True

            if not audio_streams:
                issues.append("Missing audio stream in rendered output")
                hard_fail = True

            raw_dur = (probe.get("format") or {}).get("duration")
            if raw_dur is not None:
                try:
                    duration_sec = float(raw_dur)
                    if duration_sec <= 0:
                        issues.append("Rendered video duration is <= 0s")
                        hard_fail = True
                except (TypeError, ValueError):
                    issues.append(f"Invalid format duration metadata: {raw_dur}")

            if audio_streams and self.cfg.enable_volumedetect and not hard_fail:
                mean_db = await self._measure_mean_volume_db(str(path))
                if mean_db is not None:
                    if mean_db < self.cfg.min_audio_level_db or mean_db > self.cfg.max_audio_level_db:
                        issues.append(
                            f"Audio mean level {mean_db:.1f} dB outside "
                            f"[{self.cfg.min_audio_level_db}, {self.cfg.max_audio_level_db}] dB"
                        )
                        hard_fail = True

        severity: Literal["pass", "warning", "fail"] = (
            "fail" if hard_fail else ("warning" if issues else "pass")
        )
        return (
            GateResult(
                gate_name="Gate C: Media Integrity",
                passed=not hard_fail,
                severity=severity,
                issues=issues,
                details={
                    "resolution": resolution,
                    "duration_sec": duration_sec,
                    "audio_mean_db": mean_db,
                },
            ),
            resolution,
            duration_sec,
            mean_db,
        )

    def _run_gate_d(
        self,
        duration_sec: float,
        linkedin_commentary: Optional[str],
    ) -> GateResult:
        """Gate D: Platform compliance and algorithmic suppression checks."""
        issues: list[str] = []
        hard_fail = False

        if duration_sec > float(self.cfg.max_shorts_duration_sec):
            issues.append(
                f"Duration {duration_sec:.1f}s exceeds Shorts limit "
                f"{self.cfg.max_shorts_duration_sec:.0f}s"
            )
            hard_fail = True
        elif duration_sec > 60.0:
            issues.append(
                f"Duration {duration_sec:.1f}s exceeds 60s optimal TikTok/Reels hook window"
            )

        if linkedin_commentary:
            _, urls = extract_and_strip_urls(linkedin_commentary)
            if urls:
                issues.append(f"LinkedIn post body contains {len(urls)} outbound URL(s)")
                hard_fail = True

        severity: Literal["pass", "warning", "fail"] = (
            "fail" if hard_fail else ("warning" if issues else "pass")
        )
        return GateResult(
            gate_name="Gate D: Platform Risk",
            passed=not hard_fail,
            severity=severity,
            issues=issues,
        )

    async def _probe_media(self, video_path: str) -> Optional[dict[str, Any]]:
        """Run ffprobe JSON inspection asynchronously."""
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,sample_aspect_ratio:format=duration",
            "-of",
            "json",
            video_path,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            stdout, _ = await proc.communicate()
            if proc.returncode != 0 or not stdout:
                return None
            return json.loads(stdout.decode("utf-8", errors="replace"))
        except Exception as exc:
            logger.warning(f"[ReviewEngine] ffprobe invocation error: {exc}")
            return None

    async def _measure_mean_volume_db(self, video_path: str) -> Optional[float]:
        """Run FFmpeg volumedetect and return mean_volume in dB."""
        cmd = [
            "ffmpeg",
            "-i",
            video_path,
            "-af",
            "volumedetect",
            "-f",
            "null",
            os.devnull,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            _, stderr = await proc.communicate()
            output = stderr.decode("utf-8", errors="replace") if stderr else ""
            match = _MEAN_VOL_RE.search(output)
            if match:
                return float(match.group(1))
        except Exception as exc:
            logger.warning(f"[ReviewEngine] volumedetect failed: {exc}")
        return None
