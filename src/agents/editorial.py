"""
Editorial Agent V2.

Production-grade editorial system with:
- Duration-aware narration generation (video duration → target words)
- Programmatic timing validation loop (Python controls word count, not LLM)
- Structured attribution model (uploader vs original creator are separate)
- Automatic revision on timing failure (max 3 attempts)
- Natural story structure with ending quality check
- Backward-compatible DB loading (old StorySpec records still work)
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import aiosqlite
from math import ceil, floor
from typing import Optional
from pydantic import BaseModel, Field
from datetime import datetime

from src.logger import get_logger
from src.config import Settings
from src.agents.llm_client import LLMClient
from src.agents.researcher import ProductResearchAgent, ResearchReport

logger = get_logger(__name__)


# =============================================================================
# Utility Functions
# =============================================================================

def count_words(text: str) -> int:
    """
    Count spoken words in narration text.
    Only counts actual word tokens; ignores punctuation-only tokens.
    This is the single authoritative word-counting function.
    """
    if not text:
        return 0
    # Strip common punctuation and split on whitespace
    tokens = re.findall(r"[A-Za-z0-9''\-]+", text)
    return len(tokens)


def count_script_words(script: list["ScriptSegment"]) -> int:
    """Count total spoken words across all script segments."""
    return sum(count_words(seg.text) for seg in script)


def estimate_duration_seconds(word_count: int, wpm: int) -> float:
    """Estimate narration duration from word count and speech rate."""
    if wpm <= 0:
        return 0.0
    return (word_count / wpm) * 60.0


def calculate_target_duration(
    video_duration: float,
    cfg: "EditorialV2Config",
) -> float:
    """
    Determine the narration target duration based on source video length.

    If the video is short (< short_video_threshold), the narration
    is stretched to fill min_short_video_target..max_short_video_target seconds.
    The exact target is proportionally capped so very short clips don't
    unnecessarily pad all the way to 30 s.
    """
    if video_duration >= cfg.short_video_threshold:
        return video_duration

    # For short clips: pick a target proportional to clip length, capped
    # e.g. 5s → ~22s, 14s → ~20s
    raw_target = cfg.min_short_video_target + (
        (video_duration / cfg.short_video_threshold)
        * (cfg.max_short_video_target - cfg.min_short_video_target)
    )
    return round(max(cfg.min_short_video_target, min(raw_target, cfg.max_short_video_target)), 1)


def calculate_loop_count(source_duration: float, target_output_duration: float) -> int:
    """Calculate how many times the source video must loop to cover the narration."""
    if source_duration <= 0:
        return 1
    return max(1, ceil(target_output_duration / source_duration))


def resolve_effective_narration_duration(
    raw_video_duration: float,
    trim_end_sec: float = 0.0,
    stop_at_sec: Optional[float] = None,
) -> float:
    """
    Compute the usable video duration for narration timing after excluding
    an ending outro/logo window.

    - If `stop_at_sec` is specified (> 0), cap narration window at `min(raw, stop_at_sec)`.
    - Otherwise if `trim_end_sec` > 0, subtract it from `raw_video_duration`.
    - Ensures a positive floor so aggressive trim inputs don't produce <= 0s.
    """
    raw = max(0.0, float(raw_video_duration))
    if raw <= 0.0:
        return 0.0

    if stop_at_sec is not None and float(stop_at_sec) > 0:
        usable = min(raw, float(stop_at_sec))
    elif trim_end_sec and float(trim_end_sec) > 0:
        usable = raw - float(trim_end_sec)
    else:
        usable = raw

    floor_sec = min(raw, 5.0) if raw >= 5.0 else raw
    if usable < floor_sec:
        logger.warning(
            f"[Editorial V2] Outro trim ({trim_end_sec=}, {stop_at_sec=}) leaves {usable:.1f}s "
            f"for {raw:.1f}s clip; clamping to {floor_sec:.1f}s"
        )
        usable = floor_sec
    return round(min(raw, usable), 2)


def compute_word_budget(
    target_duration: float,
    cfg: "EditorialV2Config",
    has_cutoff: bool = False,
) -> tuple[int, int, Optional[int]]:
    """
    Calculate `(target_words, tolerance_words, max_words)`.

    When `has_cutoff` is True (user trimmed an outro or set an exact stop time),
    `target_words` aims slightly under the cutoff and `max_words` enforces a hard
    upper cap so narration timing never spills past the cutoff onto an outro logo.
    """
    if not has_cutoff:
        target_words = max(1, round(target_duration * cfg.target_wpm / 60))
        tolerance_words = round(target_words * cfg.timing_tolerance_percent / 100)
        return target_words, tolerance_words, None

    buffer_sec = (
        target_duration * 0.15
        if target_duration <= 4.0
        else min(2.0, max(1.0, target_duration * 0.05))
    )
    aim_duration = max(1.0, target_duration - buffer_sec)
    hard_max_duration = max(1.0, target_duration - 0.4) if target_duration > 4.0 else aim_duration

    max_words = max(1, int(floor(hard_max_duration * cfg.target_wpm / 60)))
    target_words = min(max_words, max(1, round(aim_duration * cfg.target_wpm / 60)))
    tolerance_words = max(1, round(target_words * cfg.timing_tolerance_percent / 100))
    return target_words, tolerance_words, max_words


async def get_video_duration(video_path: str) -> float:
    """
    Use ffprobe to measure the duration of a video file in seconds.
    Raises ValueError if duration cannot be determined.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        video_path,
    ]
    try:
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        if process.returncode != 0:
            raise ValueError(f"ffprobe error: {stderr.decode().strip()}")
        duration = float(stdout.decode().strip())
        return duration
    except (ValueError, OSError) as e:
        raise ValueError(f"Cannot determine video duration from '{video_path}': {e}")


# =============================================================================
# V2 Pydantic Output Models
# =============================================================================

class AttributionSpec(BaseModel):
    """
    Structured attribution separating the post uploader from the original creator.
    The LLM must never hallucinate; if evidence is absent, fields are null.
    """
    post_uploader: Optional[str] = Field(
        None, description="Account/channel that published the post"
    )
    original_creator: Optional[str] = Field(
        None, description="Person or entity who built/developed the technology"
    )
    original_organization: Optional[str] = Field(
        None, description="University, lab, or company that developed the technology"
    )
    attribution_type: str = Field(
        default="unknown",
        description=(
            "One of: 'post_uploader', 'original_creator', 'research_organization', "
            "'company', 'institution', 'unknown'"
        )
    )
    confidence: str = Field(
        default="LOW",
        description="Attribution confidence: 'HIGH', 'MEDIUM', or 'LOW'"
    )
    evidence: Optional[str] = Field(
        None, description="Direct quote or paraphrase from caption supporting this attribution (null if absent)"
    )


class NarrationSpec(BaseModel):
    """Python-calculated narration metrics. Fields are set by the application, not the LLM."""
    language: str = Field(description="ISO language code of the narration, e.g. 'en'")
    target_duration_seconds: float = Field(description="Target narration length in seconds")
    estimated_duration_seconds: float = Field(description="Estimated duration based on word count")
    word_count: int = Field(description="Actual word count of the narration text")
    target_wpm: int = Field(description="Words-per-minute rate used for estimation")
    timing_status: str = Field(description="'PASS', 'TOO_SHORT', or 'TOO_LONG'")


class ScriptSegment(BaseModel):
    """A single spoken segment with numerical timing."""
    start_time: float = Field(0.0, description="Segment start time in seconds")
    end_time: float = Field(0.0, description="Segment end time in seconds")
    speaker: str = Field(description="Speaker identifier, e.g. 'NARRATOR'")
    text: str = Field(description="Exact words to be spoken")


class VisualBeat(BaseModel):
    """A visual event in the video timeline."""
    start_time: float = Field(description="Beat start time in seconds")
    end_time: float = Field(description="Beat end time in seconds")
    description: str = Field(description="What is happening on screen during this period")


class StorySpec(BaseModel):
    """
    V2 StorySpec: full editorial specification including attribution,
    narration timing, and structured script.
    """
    topic: str = Field(description="3–5 word summary of the video topic")
    novelty: str = Field(description="Why is this interesting or new?")
    editorial_angle: str = Field(description="The unique perspective on this topic")
    audience: str = Field(description="Target audience for this video")
    hook: str = Field(description="Opening hook to grab attention in the first 3 seconds")
    visual_hook_banner: Optional[str] = Field(
        None,
        description=(
            "3-6 word high-contrast title-case banner overlaid on-screen during t=0..2.5s "
            "to stop scrolling (no emojis or hashtags, e.g., 'Robotic Hand Ties Knots')."
        ),
    )
    ending_type: str = Field(
        description=(
            "The type of ending used: 'practical_takeaway', 'return_to_hook', "
            "'consequence', or 'simple_conclusion'"
        )
    )

    attribution: AttributionSpec = Field(description="Structured source attribution")
    script: list[ScriptSegment] = Field(description="Word-for-word voiceover script")
    visual_beats: list[VisualBeat] = Field(description="Visual timeline corresponding to script")

    # NarrationSpec is populated by Python after generation, not by the LLM.
    # We store it on the model so it travels through the pipeline cleanly.
    narration: Optional[NarrationSpec] = Field(None, description="Python-calculated narration metrics")
    research_report: Optional[ResearchReport] = Field(
        None, description="Verified web research facts gathered before script generation"
    )


# =============================================================================
# LLM Output Schema (subset that the LLM actually fills in)
# =============================================================================

class _LLMStorySpec(BaseModel):
    """
    Restricted schema passed to the LLM. Python-controlled fields
    (narration timing) are excluded to prevent the LLM from inventing them.
    """
    topic: str
    novelty: str
    editorial_angle: str
    audience: str
    hook: str
    visual_hook_banner: Optional[str] = None
    ending_type: str
    attribution: AttributionSpec
    script: list[ScriptSegment]
    visual_beats: list[VisualBeat]


WEAK_HOOK_OPENERS = (
    "in today's video",
    "in this video",
    "check this out",
    "have you ever wondered",
    "wait until you see",
    "hey guys",
    "welcome back",
    "today we are",
    "today we're",
    "here is a cool",
    "watch what happens",
)


def has_weak_hook_opener(text: str) -> bool:
    """Return True when the narration opens with generic low-retention filler."""
    cleaned = " ".join((text or "").lower().strip().split())
    if not cleaned:
        return True
    return any(cleaned.startswith(opener) for opener in WEAK_HOOK_OPENERS)


def normalize_visual_hook_banner(
    banner: Optional[str],
    topic: str = "",
    hook: str = "",
    max_words: int = 6,
    max_chars: int = 48,
) -> str:
    """Return a clean 3-6 word visual hook banner suitable for top-of-frame rendering."""
    raw = " ".join((banner or "").replace("#", "").strip().strip("\"'").split())
    words = raw.split()
    if 2 <= len(words) <= max_words and len(raw) <= max_chars:
        return raw

    if len(words) > max_words:
        trimmed = " ".join(words[:max_words])
        if len(trimmed) <= max_chars:
            return trimmed

    # Synthesize deterministically from topic or hook
    fallback_src = " ".join((topic or hook or "How This Works").replace("#", "").split())
    fallback_words = [w.strip(".,!?:;\"'") for w in fallback_src.split() if w.strip(".,!?:;\"'")]
    candidate = " ".join(fallback_words[:max_words])
    if len(candidate) > max_chars:
        candidate = candidate[:max_chars].rsplit(" ", 1)[0].strip()
    return candidate or "Engineering Breakdown"


# =============================================================================
# Editorial Agent V2
# =============================================================================

class EditorialAgent:
    """
    V2 Editorial Agent.

    Responsibilities:
    - Determine target narration duration from video duration
    - Generate narration via LLM
    - Validate word count and timing in Python
    - Automatically revise up to max_timing_revisions times
    - Save versioned StorySpecs
    - Support user-driven revision (with timing validation)
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)
        self.researcher = ProductResearchAgent(settings, llm_client=self.llm)
        self.db_path = settings.paths.db_file
        self.cfg = settings.editorial_v2

    # =========================================================================
    # Public API
    # =========================================================================

    async def generate_draft(
        self,
        job_id: str,
        user_insight: Optional[str] = None,
        video_path: Optional[str] = None,
        trim_end_sec: float = 0.0,
        stop_at_sec: Optional[float] = None,
    ) -> StorySpec:
        """
        Generate a V2 StorySpec for the given job.

        Pipeline:
          1. Fetch source metadata from DB
          2. Determine video duration (from video_path or DB) and subtract outro logo trim
          3. Calculate target duration and word count
          4. Generate narration via LLM
          5. Validate timing in Python (auto-revise up to max_timing_revisions)
          6. Validate ending quality
          7. Save StorySpec to DB
          8. Return final StorySpec
        """
        logger.info(f"[Editorial V2] Starting draft generation for Job {job_id}")

        # 1. Fetch metadata & optional source title
        platform, author, caption = await self._fetch_metadata(job_id)
        source_title = await self._fetch_source_title(job_id)

        # 1b. Run live product/tech web research (non-fatal)
        research_report = await self.researcher.research_topic(
            source_caption=caption,
            source_author=author,
            user_insight=user_insight,
            source_title=source_title,
        )
        research_context = research_report.to_prompt_block()

        # 1c. Inject performance learnings from StrategyOptimizer (non-fatal)
        try:
            from src.agents.optimizer import StrategyOptimizerAgent

            feedback_block = StrategyOptimizerAgent(self.settings).get_prompt_feedback_block()
            if feedback_block:
                research_context = (
                    f"{research_context}\n\n{feedback_block}".strip()
                    if research_context
                    else feedback_block
                )
        except Exception as exc:
            logger.debug(f"[Editorial V2] Optimizer feedback skipped: {exc}")

        # 2. Get video duration & apply user outro-trim window
        raw_video_duration = await self._resolve_video_duration(job_id, video_path)
        has_user_cutoff = bool(
            (trim_end_sec and trim_end_sec > 0)
            or (stop_at_sec is not None and stop_at_sec > 0)
        )
        video_duration = resolve_effective_narration_duration(
            raw_video_duration,
            trim_end_sec=trim_end_sec,
            stop_at_sec=stop_at_sec,
        )
        logger.info(
            f"[Editorial V2] Video duration: {raw_video_duration:.1f}s | "
            f"Narration window: {video_duration:.1f}s "
            f"(trim_end={trim_end_sec:.1f}s, stop_at={stop_at_sec})"
        )

        # 3. Calculate targets (respect explicit user cutoff without short-video stretching)
        if stop_at_sec is not None and stop_at_sec > 0:
            target_duration = video_duration
            loop_count = calculate_loop_count(raw_video_duration, target_duration)
        elif trim_end_sec and trim_end_sec > 0 and raw_video_duration >= self.cfg.short_video_threshold:
            target_duration = video_duration
            loop_count = 1
        else:
            target_duration = calculate_target_duration(video_duration, self.cfg)
            loop_count = calculate_loop_count(video_duration, target_duration)

        target_words, tolerance_words, max_words = compute_word_budget(
            target_duration, self.cfg, has_cutoff=has_user_cutoff
        )

        logger.info(
            f"[Editorial V2] Target duration: {target_duration:.1f}s | "
            f"Target words: {target_words} ± {tolerance_words} (max={max_words}) | "
            f"Loop count: {loop_count}"
        )

        # 4+5. Generate + timing validation loop
        spec = await self._generate_with_timing_loop(
            job_id=job_id,
            platform=platform,
            author=author,
            caption=caption,
            user_insight=user_insight,
            research_context=research_context,
            video_duration=video_duration,
            target_duration=target_duration,
            target_words=target_words,
            tolerance_words=tolerance_words,
            max_words=max_words,
        )

        # 6. Check ending quality (attempt one automatic fix if poor)
        spec = await self._validate_and_fix_ending(
            spec, target_duration, target_words, tolerance_words, max_words=max_words
        )

        # 6b. Check first-3s hook opener & normalize visual_hook_banner
        spec = await self._validate_and_fix_hook(
            spec, target_words, tolerance_words, max_words=max_words
        )

        # Attach research report if non-empty
        if research_report.verified_facts or research_report.summary or research_report.official_creator_or_org:
            spec.research_report = research_report

        # 7. Attach Python-calculated NarrationSpec
        actual_words = count_script_words(spec.script)
        estimated_dur = estimate_duration_seconds(actual_words, self.cfg.target_wpm)
        timing_status = self._timing_status(actual_words, target_words, tolerance_words, max_words=max_words)

        spec.narration = NarrationSpec(
            language="en",
            target_duration_seconds=target_duration,
            estimated_duration_seconds=round(estimated_dur, 2),
            word_count=actual_words,
            target_wpm=self.cfg.target_wpm,
            timing_status=timing_status,
        )

        # 8. Save to DB (persist usable window on story_spec so revisions/audio preserve it)
        await self._save_story_spec(
            job_id=job_id,
            version=1,
            spec=spec,
            source_duration=video_duration,
            target_output_duration=target_duration,
            loop_count=loop_count,
        )
        await self._save_video_duration(job_id, raw_video_duration)

        logger.info(
            f"[Editorial V2] Draft complete | Words: {actual_words} | "
            f"Est duration: {estimated_dur:.1f}s | Status: {timing_status}"
        )
        return spec

    async def revise_draft(
        self,
        job_id: str,
        revision_instructions: str,
    ) -> StorySpec:
        """
        Revise an existing StorySpec based on user instructions.
        Runs through the same timing validation loop after revision.
        """
        logger.info(f"[Editorial V2] Starting revision for Job {job_id}")

        latest_spec, latest_version, source_duration, target_duration, loop_count = (
            await self._get_story_spec_full(job_id)
        )
        if not latest_spec:
            raise ValueError(f"No existing StorySpec found for Job {job_id} to revise.")

        if target_duration is None:
            target_duration = source_duration or 30.0

        raw_dur = await self._fetch_raw_video_duration(job_id)
        has_cutoff = bool(raw_dur and target_duration < raw_dur - 0.2)
        target_words, tolerance_words, max_words = compute_word_budget(
            target_duration, self.cfg, has_cutoff=has_cutoff
        )
        actual_words = count_script_words(latest_spec.script)
        estimated_dur = estimate_duration_seconds(actual_words, self.cfg.target_wpm)

        research_context = latest_spec.research_report.to_prompt_block() if latest_spec.research_report else ""

        spec = await self._revise_with_timing_loop(
            current_spec=latest_spec,
            revision_instructions=revision_instructions,
            target_duration=target_duration,
            target_words=target_words,
            tolerance_words=tolerance_words,
            actual_words=actual_words,
            estimated_dur=estimated_dur,
            research_context=research_context,
            max_words=max_words,
        )

        spec = await self._validate_and_fix_ending(
            spec, target_duration, target_words, tolerance_words, max_words=max_words
        )
        spec = await self._validate_and_fix_hook(
            spec, target_words, tolerance_words, max_words=max_words
        )
        spec.research_report = latest_spec.research_report

        new_actual_words = count_script_words(spec.script)
        new_estimated_dur = estimate_duration_seconds(new_actual_words, self.cfg.target_wpm)
        timing_status = self._timing_status(new_actual_words, target_words, tolerance_words, max_words=max_words)

        spec.narration = NarrationSpec(
            language="en",
            target_duration_seconds=target_duration,
            estimated_duration_seconds=round(new_estimated_dur, 2),
            word_count=new_actual_words,
            target_wpm=self.cfg.target_wpm,
            timing_status=timing_status,
        )

        new_version = latest_version + 1
        await self._save_story_spec(
            job_id=job_id,
            version=new_version,
            spec=spec,
            source_duration=source_duration,
            target_output_duration=target_duration,
            loop_count=loop_count or 1,
        )

        logger.info(
            f"[Editorial V2] Revision complete v{new_version} | "
            f"Words: {new_actual_words} | Status: {timing_status}"
        )
        return spec

    # =========================================================================
    # Internal Generation & Validation
    # =========================================================================

    async def _generate_with_timing_loop(
        self,
        job_id: str,
        platform: str,
        author: str,
        caption: str,
        user_insight: Optional[str],
        video_duration: float,
        target_duration: float,
        target_words: int,
        tolerance_words: int,
        research_context: str = "",
        max_words: Optional[int] = None,
    ) -> StorySpec:
        """Call the LLM and retry up to max_timing_revisions if timing fails."""
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(
            platform=platform,
            author=author,
            caption=caption,
            user_insight=user_insight,
            video_duration=video_duration,
            target_duration=target_duration,
            target_words=target_words,
            research_context=research_context,
            max_words=max_words,
        )

        last_spec = None
        for attempt in range(1, self.cfg.max_timing_revisions + 2):
            raw = await self.llm.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=_LLMStorySpec,
            )
            spec = self._llm_to_storyspec(raw)
            actual_words = count_script_words(spec.script)
            estimated_dur = estimate_duration_seconds(actual_words, self.cfg.target_wpm)
            status = self._timing_status(actual_words, target_words, tolerance_words, max_words=max_words)

            logger.info(
                f"[Editorial V2] Attempt {attempt} | Words: {actual_words} | "
                f"Est: {estimated_dur:.1f}s | Status: {status}"
            )

            last_spec = spec
            if status == "PASS":
                break

            if attempt > self.cfg.max_timing_revisions:
                logger.warning(
                    f"[Editorial V2] Timing still fails after {self.cfg.max_timing_revisions} revisions. "
                    f"Using closest result (words={actual_words})."
                )
                break

            # Build a targeted timing-correction prompt
            direction = "shorter" if status == "TOO_LONG" else "longer"
            delta = abs(actual_words - target_words)
            user_prompt = self._build_timing_correction_prompt(
                current_script=spec.script,
                actual_words=actual_words,
                estimated_dur=estimated_dur,
                target_words=target_words,
                target_duration=target_duration,
                tolerance_words=tolerance_words,
                direction=direction,
                delta=delta,
                user_insight=user_insight,
                original_user_prompt=user_prompt,
                max_words=max_words,
            )

        return last_spec

    async def _revise_with_timing_loop(
        self,
        current_spec: StorySpec,
        revision_instructions: str,
        target_duration: float,
        target_words: int,
        tolerance_words: int,
        actual_words: int,
        estimated_dur: float,
        research_context: str = "",
        max_words: Optional[int] = None,
    ) -> StorySpec:
        """Apply user revision instructions and validate timing."""
        system_prompt = (
            "You are an expert technology video scriptwriter. "
            "You are revising an existing narration based on user feedback. "
            "Keep the parts the user liked; change only what they asked for. "
            "If VERIFIED WEB RESEARCH is supplied, use it to keep technical facts and specs accurate. "
            "The narration must remain conversational, technically accurate, and never robotic."
        )

        lo, hi = self._word_bounds(target_words, tolerance_words, max_words=max_words)
        current_text = "\n".join(f"- {s.speaker}: {s.text}" for s in current_spec.script)
        research_block = f"{research_context}\n\n" if research_context else ""
        user_prompt = (
            f"{research_block}"
            f"CURRENT NARRATION:\n{current_text}\n\n"
            f"CURRENT WORD COUNT: {actual_words}\n"
            f"ESTIMATED DURATION: {estimated_dur:.1f}s\n"
            f"TARGET DURATION: {target_duration:.1f}s\n"
            f"TARGET RANGE: {lo}–{hi} words\n\n"
            f"USER REVISION:\n\"{revision_instructions}\"\n\n"
            f"TASK: Incorporate the user's feedback while keeping the narration within {lo}–{hi} words."
        )

        last_spec = current_spec
        for attempt in range(1, self.cfg.max_timing_revisions + 2):
            raw = await self.llm.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=_LLMStorySpec,
            )
            spec = self._llm_to_storyspec(raw)
            words = count_script_words(spec.script)
            dur = estimate_duration_seconds(words, self.cfg.target_wpm)
            status = self._timing_status(words, target_words, tolerance_words, max_words=max_words)

            logger.info(
                f"[Editorial V2] Revision attempt {attempt} | Words: {words} | Status: {status}"
            )

            last_spec = spec
            if status == "PASS":
                break

            if attempt > self.cfg.max_timing_revisions:
                logger.warning(
                    f"[Editorial V2] Revision timing failed after {self.cfg.max_timing_revisions} attempts."
                )
                break

            direction = "shorter" if status == "TOO_LONG" else "longer"
            user_prompt = (
                f"CURRENT NARRATION:\n"
                + "\n".join(f"- {s.speaker}: {s.text}" for s in spec.script)
                + f"\n\nCURRENT WORD COUNT: {words}\n"
                f"ESTIMATED DURATION: {dur:.1f}s\n"
                f"TARGET DURATION: {target_duration:.1f}s\n"
                f"PROBLEM: Narration is too {direction} by about {abs(words - target_words)} words.\n"
                f"USER REVISION: \"{revision_instructions}\"\n\n"
                f"TASK: Rewrite to incorporate the user's feedback AND bring word count to "
                f"{lo}–{hi} words."
            )

        return last_spec

    async def _validate_and_fix_ending(
        self,
        spec: StorySpec,
        target_duration: float,
        target_words: int,
        tolerance_words: int,
        max_words: Optional[int] = None,
    ) -> StorySpec:
        """
        Check that the final sentence ends naturally.
        If it's abrupt or incomplete, request a targeted ending fix from the LLM.
        """
        if not spec.script:
            return spec

        last_text = spec.script[-1].text.strip()

        # Basic ending quality checks
        ends_with_punctuation = last_text[-1] in ".!?" if last_text else False
        is_very_short = len(last_text.split()) < 5
        has_abrupt_phrases = any(
            p in last_text.lower()
            for p in ["and that's it", "the future", "change everything", "that's all"]
        )

        ending_is_ok = ends_with_punctuation and not is_very_short and not has_abrupt_phrases

        if ending_is_ok:
            return spec

        logger.info("[Editorial V2] Ending quality check failed, requesting fix")

        current_words = count_script_words(spec.script)
        lo, hi = self._word_bounds(target_words, tolerance_words, max_words=max_words)
        system_prompt = (
            "You are a video script editor. "
            "Fix only the final sentence of the narration so it ends naturally and completely. "
            "Do not add new information. Do not change earlier segments."
        )
        full_script = "\n".join(f"- {s.speaker}: {s.text}" for s in spec.script)
        user_prompt = (
            f"CURRENT SCRIPT:\n{full_script}\n\n"
            f"PROBLEM: The final sentence is poor:\n\"{last_text}\"\n\n"
            f"TASK: Rewrite the full script, improving only the final sentence so it concludes naturally. "
            f"Keep total words near {min(current_words, hi)} (acceptable range: {lo}–{hi} words)."
        )

        try:
            raw = await self.llm.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=_LLMStorySpec,
            )
            fixed_spec = self._llm_to_storyspec(raw)
            logger.info("[Editorial V2] Ending fixed successfully")
            return fixed_spec
        except Exception as e:
            logger.warning(f"[Editorial V2] Ending fix failed, keeping original: {e}")
            return spec

    async def _validate_and_fix_hook(
        self,
        spec: StorySpec,
        target_words: int,
        tolerance_words: int,
        max_words: Optional[int] = None,
    ) -> StorySpec:
        """
        Ensure the opening segment avoids weak generic filler and normalize the
        3-6 word on-screen visual_hook_banner.
        """
        if spec.script and has_weak_hook_opener(spec.script[0].text):
            logger.info("[Editorial V3] Weak hook opener detected, requesting punchy rewrite")
            first_text = spec.script[0].text.strip()
            current_words = count_script_words(spec.script)
            lo, hi = self._word_bounds(target_words, tolerance_words, max_words=max_words)
            full_script = "\n".join(f"- {s.speaker}: {s.text}" for s in spec.script)
            system_prompt = (
                "You are a short-form retention editor. "
                "Rewrite ONLY the opening hook sentence so the first 3 seconds state a concrete "
                "mechanism, visual surprise, contrast, or real number immediately. "
                "NEVER start with 'In today's video', 'Check this out', 'Hey guys', or generic hype."
            )
            user_prompt = (
                f"CURRENT SCRIPT:\n{full_script}\n\n"
                f"WEAK OPENER: \"{first_text}\"\n\n"
                f"TASK: Rewrite the full script replacing only the weak opener with a direct, "
                f"high-curiosity engineering hook. Keep total words near {min(current_words, hi)} "
                f"(acceptable range: {lo}–{hi} words)."
            )
            try:
                raw = await self.llm.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    response_model=_LLMStorySpec,
                )
                spec = self._llm_to_storyspec(raw)
                logger.info("[Editorial V3] Opening hook strengthened successfully")
            except Exception as e:
                logger.warning(f"[Editorial V3] Hook fix failed, keeping original: {e}")

        spec.visual_hook_banner = normalize_visual_hook_banner(
            spec.visual_hook_banner,
            topic=spec.topic,
            hook=spec.hook,
        )
        return spec

    # =========================================================================
    # Prompt Construction
    # =========================================================================

    def _build_system_prompt(self) -> str:
        return (
            "ROLE\n"
            "You are an expert technology storyteller and short-form video scriptwriter.\n\n"
            "OBJECTIVE\n"
            "Turn the supplied source material and the user's editorial perspective into a "
            "high-retention spoken narration for a short-form video.\n\n"
            "PRIMARY RULE\n"
            "Tell the truth about what is actually shown. Never invent facts.\n"
            "When VERIFIED WEB RESEARCH is provided, use those verified specs, product names, "
            "and practical applications to ground the narration accurately.\n\n"
            "FIRST 3 SECONDS HOOK & VISUAL BANNER (RETENTION CRITICAL)\n"
            "- Open immediately in sentence 1 with a surprising engineering fact, real constraint, "
            "contrast, or physical mechanism visible on screen.\n"
            "- NEVER open with filler like 'In today's video', 'Check this out', 'Have you ever wondered', "
            "'Wait until you see', 'Hey guys', or 'Welcome back'.\n"
            "- Fill visual_hook_banner with a crisp 3-6 word title-case hook headline shown at the top "
            "for the first 2.5 seconds (no emojis, no hashtags, e.g., '3D Printed Pneumatic Gripper').\n\n"
            "SPOKEN SEARCH SEO\n"
            "- Naturally speak the exact product name, domain keyword, or mechanism early in the narration "
            "because YouTube Shorts, LinkedIn, and TikTok index spoken transcripts for search.\n\n"
            "ATTRIBUTION RULES\n"
            "- Carefully distinguish the post uploader from the actual developer/researcher.\n"
            "- The post uploader may simply be a media curator sharing someone else's work.\n"
            "- Attribute development to a person/org if explicitly stated in the caption OR verified "
            "in the supplied VERIFIED WEB RESEARCH block.\n"
            "- If an organization name is in a foreign language AND has a well-known official "
            "English name, use the English name. Do NOT invent translations for names that "
            "have no recognized English equivalent. Do NOT translate person names.\n"
            "- If you cannot find reliable attribution, set original_creator to null and "
            "confidence to 'LOW'.\n"
            "- The attribution sentence should feel like part of the story, not a disclaimer.\n\n"
            "STYLE\n"
            "- Conversational, technical but accessible, human, concise.\n"
            "- No corporate buzzwords, no fake excitement, no generic AI hype.\n"
            "- Avoid: 'revolutionary', 'game-changing', 'incredible breakthrough', "
            "'the future is here'.\n"
            "- Prefer concrete explanations over vague superlatives.\n\n"
            "STRUCTURE\n"
            "- Use a natural editorial structure; vary it per video.\n"
            "- Do NOT always open with the attribution.\n"
            "- Common patterns: Hook → What → Who → How → Why | Who → Observation → How → Takeaway.\n\n"
            "ENDING & LOOPABILITY\n"
            "- End with a complete, natural sentence.\n"
            "- No abrupt stops, no 'and that's it', no repeated idea from prior sentence.\n"
            "- Prefer loop-ready or takeaway endings ('return_to_hook', 'practical_takeaway', 'consequence') "
            "that connect smoothly back to why the opening demonstration matters.\n\n"
            "TIMING\n"
            "- The target word count is supplied in the user prompt. Write to fill it naturally.\n"
            "- Do NOT mention the word count or timing in the narration.\n\n"
            "USER INSIGHT\n"
            "- The user's perspective is an editorial lens, not the entire script topic.\n"
            "- Incorporate it where relevant; do not force every sentence to address it.\n"
            "- Never introduce unsupported claims to match the user's insight."
        )

    def _build_user_prompt(
        self,
        platform: str,
        author: str,
        caption: str,
        user_insight: Optional[str],
        video_duration: float,
        target_duration: float,
        target_words: int,
        research_context: str = "",
        max_words: Optional[int] = None,
    ) -> str:
        lines = []

        if user_insight:
            lines.append("=== USER'S EDITORIAL PERSPECTIVE ===")
            lines.append(f'"{user_insight}"')
            lines.append("Use this as your editorial lens throughout the script.\n")

        if research_context:
            lines.append(research_context)
            lines.append("")

        cap_note = (
            f" (HARD CEILING: strictly <= {max_words} words so narration stops before {target_duration:.1f}s)"
            if max_words is not None
            else ""
        )
        lines += [
            f"SOURCE PLATFORM: {platform}",
            f"POST UPLOADER: {author}",
            f"ORIGINAL CAPTION:\n{caption}\n",
            f"VIDEO DURATION: {video_duration:.1f} seconds",
            f"TARGET NARRATION: approximately {target_duration:.1f} seconds",
            f"TARGET WORD COUNT: approximately {target_words} words{cap_note} "
            f"(write naturally to fill this — do not count aloud)",
            f"TARGET WPM: {self.cfg.target_wpm}",
        ]

        return "\n".join(lines)

    def _build_timing_correction_prompt(
        self,
        current_script: list[ScriptSegment],
        actual_words: int,
        estimated_dur: float,
        target_words: int,
        target_duration: float,
        tolerance_words: int,
        direction: str,
        delta: int,
        user_insight: Optional[str],
        original_user_prompt: str,
        max_words: Optional[int] = None,
    ) -> str:
        lo, hi = self._word_bounds(target_words, tolerance_words, max_words=max_words)
        current_text = "\n".join(f"- {s.speaker}: {s.text}" for s in current_script)
        lines = [
            "TIMING CORRECTION REQUIRED\n",
            f"CURRENT SCRIPT:\n{current_text}\n",
            f"CURRENT WORD COUNT: {actual_words}",
            f"ESTIMATED DURATION: {estimated_dur:.1f}s",
            f"TARGET DURATION: {target_duration:.1f}s",
            f"TARGET RANGE: {lo}–{hi} words\n",
            f"PROBLEM: Script is too {direction} by approximately {delta} words.",
            f"TASK: Rewrite the script to stay strictly within {lo}–{hi} words "
            f"while preserving the story quality, attribution accuracy, and editorial angle.",
        ]
        if user_insight:
            lines.append(f'\nUSER\'S EDITORIAL PERSPECTIVE (still apply): "{user_insight}"')
        return "\n".join(lines)

    # =========================================================================
    # Database Operations
    # =========================================================================

    async def _fetch_metadata(self, job_id: str) -> tuple[str, str, str]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT source_platform, source_author, source_caption FROM content_jobs WHERE id = ?",
                (job_id,),
            )
            row = await cursor.fetchone()
            if not row:
                raise ValueError(f"Job {job_id} not found in database.")
            return (
                row["source_platform"] or "unknown",
                row["source_author"] or "Unknown",
                row["source_caption"] or "",
            )

    async def _fetch_source_title(self, job_id: str) -> Optional[str]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT source_metadata FROM content_jobs WHERE id = ?",
                (job_id,),
            )
            row = await cursor.fetchone()
            if not row or not row["source_metadata"]:
                return None
            try:
                meta = json.loads(row["source_metadata"])
                return meta.get("title")
            except Exception:
                return None

    async def _fetch_raw_video_duration(self, job_id: str) -> Optional[float]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT video_duration_seconds FROM content_jobs WHERE id = ?", (job_id,)
            )
            row = await cursor.fetchone()
            if row and row["video_duration_seconds"]:
                return float(row["video_duration_seconds"])
        return None

    async def _resolve_video_duration(
        self, job_id: str, video_path: Optional[str]
    ) -> float:
        """
        Determine video duration:
          1. Use the provided video_path if available.
          2. Fall back to the stored value in content_jobs.
          3. If neither is available, raise a clear error.
        """
        if video_path:
            from pathlib import Path

            if Path(video_path).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                img_dur = float(getattr(self.settings.video, "default_image_duration_sec", 20.0))
                logger.info(f"[Editorial V2] Image/Title-Card source detected; using default duration: {img_dur:.1f}s")
                return img_dur
            try:
                duration = await get_video_duration(video_path)
                logger.info(f"[Editorial V2] Duration from video file: {duration:.2f}s")
                return duration
            except ValueError as e:
                logger.warning(f"[Editorial V2] Could not read duration from file: {e}")

        # Try DB
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT video_duration_seconds FROM content_jobs WHERE id = ?", (job_id,)
            )
            row = await cursor.fetchone()
            if row and row["video_duration_seconds"]:
                logger.info(
                    f"[Editorial V2] Duration from DB: {row['video_duration_seconds']:.2f}s"
                )
                return float(row["video_duration_seconds"])

        raise ValueError(
            "Video duration is unavailable. The source video must be downloaded before "
            "the editorial agent can generate a narration. "
            "Please ensure the media pipeline downloads the video first."
        )

    async def _save_video_duration(self, job_id: str, duration: float) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE content_jobs SET video_duration_seconds = ?, updated_at = ? WHERE id = ?",
                (duration, datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), job_id),
            )
            await db.commit()

    async def _save_story_spec(
        self,
        job_id: str,
        version: int,
        spec: StorySpec,
        source_duration: Optional[float],
        target_output_duration: Optional[float],
        loop_count: int,
    ) -> None:
        narration_json = spec.narration.model_dump_json() if spec.narration else None
        attribution_json = spec.attribution.model_dump_json() if spec.attribution else None
        source_facts_json = spec.research_report.model_dump_json() if spec.research_report else None

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT OR REPLACE INTO story_specs (
                    job_id, version, topic, novelty, editorial_angle,
                    audience, hook, visual_hook_banner, script, visual_beats,
                    attribution, narration_spec, source_facts,
                    source_duration, target_output_duration, loop_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    version,
                    spec.topic,
                    spec.novelty,
                    spec.editorial_angle,
                    spec.audience,
                    spec.hook,
                    spec.visual_hook_banner,
                    json.dumps([s.model_dump() for s in spec.script]),
                    json.dumps([v.model_dump() for v in spec.visual_beats]),
                    attribution_json,
                    narration_json,
                    source_facts_json,
                    source_duration,
                    target_output_duration,
                    loop_count,
                ),
            )
            await db.execute(
                "UPDATE content_jobs SET story_spec_version = ?, updated_at = ? WHERE id = ?",
                (version, datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), job_id),
            )
            await db.commit()
        logger.info(f"[Editorial V2] Saved StorySpec v{version} for Job {job_id}")

    async def _get_story_spec(self, job_id: str) -> tuple[Optional[StorySpec], int]:
        """
        Backward-compatible loader. Returns (spec, version).
        Old records missing V2 fields will use safe defaults.
        """
        spec, version, *_ = await self._get_story_spec_full(job_id)
        return spec, version

    async def _get_story_spec_full(
        self, job_id: str
    ) -> tuple[Optional[StorySpec], int, Optional[float], Optional[float], Optional[int]]:
        """Load latest StorySpec plus V2 duration/loop fields."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            # Ensure older SQLite tables also tolerate queries if migration wasn't run
            cols_cur = await db.execute("PRAGMA table_info(story_specs)")
            col_names = {c[1] for c in await cols_cur.fetchall()}
            banner_select = ", visual_hook_banner" if "visual_hook_banner" in col_names else ""
            cursor = await db.execute(
                f"""
                SELECT version, topic, novelty, editorial_angle, audience, hook{banner_select}, script,
                       visual_beats, attribution, narration_spec, source_facts,
                       source_duration, target_output_duration, loop_count
                FROM story_specs
                WHERE job_id = ?
                ORDER BY version DESC LIMIT 1
                """,
                (job_id,),
            )
            row = await cursor.fetchone()

        if not row:
            return None, 0, None, None, None

        # Parse script — handle both old (str timing) and new (float timing) formats
        script_data = json.loads(row["script"])
        script = []
        for s in script_data:
            # Old format has no start_time/end_time → default to 0
            script.append(ScriptSegment(
                start_time=s.get("start_time", 0.0),
                end_time=s.get("end_time", 0.0),
                speaker=s.get("speaker", "NARRATOR"),
                text=s.get("text", ""),
            ))

        # Parse visual beats — backward compat with old string timestamp
        visual_beats_data = json.loads(row["visual_beats"])
        visual_beats = []
        for v in visual_beats_data:
            visual_beats.append(VisualBeat(
                start_time=v.get("start_time", 0.0),
                end_time=v.get("end_time", 0.0),
                description=v.get("description", v.get("timestamp_estimate", "")),
            ))

        # Parse attribution (may be absent in old records)
        attribution = None
        if row["attribution"]:
            try:
                attribution = AttributionSpec(**json.loads(row["attribution"]))
            except Exception:
                pass
        if attribution is None:
            attribution = AttributionSpec(
                attribution_type="unknown",
                confidence="LOW",
                evidence="Legacy record — attribution not available",
            )

        # Parse narration spec (may be absent in old records)
        narration = None
        if row["narration_spec"]:
            try:
                narration = NarrationSpec(**json.loads(row["narration_spec"]))
            except Exception:
                pass

        # Parse research report if stored
        research_report = None
        if row["source_facts"]:
            try:
                research_report = ResearchReport(**json.loads(row["source_facts"]))
            except Exception:
                pass

        visual_banner = (
            row["visual_hook_banner"]
            if "visual_hook_banner" in row.keys()
            else None
        )

        spec = StorySpec(
            topic=row["topic"],
            novelty=row["novelty"],
            editorial_angle=row["editorial_angle"],
            audience=row["audience"],
            hook=row["hook"],
            visual_hook_banner=visual_banner,
            ending_type="simple_conclusion",
            attribution=attribution,
            script=script,
            visual_beats=visual_beats,
            narration=narration,
            research_report=research_report,
        )

        return (
            spec,
            row["version"],
            row["source_duration"],
            row["target_output_duration"],
            row["loop_count"],
        )

    # =========================================================================
    # Helpers
    # =========================================================================

    @staticmethod
    def _word_bounds(
        target_words: int,
        tolerance: int,
        max_words: Optional[int] = None,
    ) -> tuple[int, int]:
        upper = min(target_words + tolerance, max_words) if max_words is not None else (target_words + tolerance)
        lower = min(upper, max(1, target_words - tolerance))
        return lower, max(1, upper)

    @staticmethod
    def _timing_status(
        actual_words: int,
        target_words: int,
        tolerance: int,
        max_words: Optional[int] = None,
    ) -> str:
        lower, upper = EditorialAgent._word_bounds(target_words, tolerance, max_words=max_words)
        if actual_words < lower:
            return "TOO_SHORT"
        if actual_words > upper:
            return "TOO_LONG"
        return "PASS"

    @staticmethod
    def _llm_to_storyspec(raw: _LLMStorySpec) -> StorySpec:
        """Convert the restricted LLM output schema to a full StorySpec."""
        return StorySpec(
            topic=raw.topic,
            novelty=raw.novelty,
            editorial_angle=raw.editorial_angle,
            audience=raw.audience,
            hook=raw.hook,
            visual_hook_banner=raw.visual_hook_banner,
            ending_type=raw.ending_type,
            attribution=raw.attribution,
            script=raw.script,
            visual_beats=raw.visual_beats,
        )
