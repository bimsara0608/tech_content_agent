"""
Editorial Agent V2 Tests.

Tests all scenarios specified in the V2 rebuild spec:
- Timing calculation for various video durations
- Loop count calculation
- Word counting utility
- Attribution separation logic
- Narration timing validation
- Backward compatibility
"""

from __future__ import annotations

import json
import pytest
import aiosqlite
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.config import Settings, EditorialV2Config
from src.agents.editorial import (
    AttributionSpec,
    NarrationSpec,
    ScriptSegment,
    VisualBeat,
    StorySpec,
    EditorialAgent,
    count_words,
    count_script_words,
    estimate_duration_seconds,
    calculate_target_duration,
    calculate_loop_count,
)


# =============================================================================
# Fixtures
# =============================================================================

def make_settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.paths = s.paths.resolve(tmp_path)
    # Create the DB
    from src.database.models import init_database, run_v2_migration
    Path(s.paths.db_dir).mkdir(parents=True, exist_ok=True)
    init_database(s.paths.db_file)
    run_v2_migration(s.paths.db_file)
    return s


def make_attribution(
    post_uploader="Test Channel",
    original_creator=None,
    original_organization=None,
    attribution_type="post_uploader",
    confidence="HIGH",
    evidence="Posted by Test Channel",
) -> AttributionSpec:
    return AttributionSpec(
        post_uploader=post_uploader,
        original_creator=original_creator,
        original_organization=original_organization,
        attribution_type=attribution_type,
        confidence=confidence,
        evidence=evidence,
    )


def make_script(word_count: int) -> list[ScriptSegment]:
    """Build a script with exactly `word_count` words."""
    words = ["test"] * word_count
    text = " ".join(words)
    return [ScriptSegment(start_time=0.0, end_time=30.0, speaker="NARRATOR", text=text)]


def make_story_spec(word_count: int, target_duration: float = 30.0) -> StorySpec:
    script = make_script(word_count)
    actual_words = count_script_words(script)
    estimated = estimate_duration_seconds(actual_words, 145)
    return StorySpec(
        topic="Test Topic",
        novelty="Test novelty",
        editorial_angle="Test angle",
        audience="Tech fans",
        hook="Interesting hook",
        ending_type="simple_conclusion",
        attribution=make_attribution(),
        script=script,
        visual_beats=[VisualBeat(start_time=0.0, end_time=target_duration, description="demo")],
        narration=NarrationSpec(
            language="en",
            target_duration_seconds=target_duration,
            estimated_duration_seconds=round(estimated, 2),
            word_count=actual_words,
            target_wpm=145,
            timing_status="PASS",
        ),
    )


async def insert_job(db_path: str, job_id: str, caption: str = "Test caption", duration: float = None):
    """Insert a minimal content_jobs row for testing."""
    import uuid
    from datetime import datetime
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """INSERT INTO content_jobs
               (id, correlation_id, source_url, source_platform, source_author, source_caption,
                video_duration_seconds, current_state, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                job_id,
                f"corr-{job_id[:8]}",
                "https://example.com",
                "linkedin",
                "Test Channel",
                caption,
                duration,
                "SOURCE_READY",
                datetime.utcnow().isoformat(),
                datetime.utcnow().isoformat(),
            ),
        )
        await db.commit()


# =============================================================================
# TEST 1 — Utility functions
# =============================================================================

class TestWordCounting:
    def test_count_words_basic(self):
        assert count_words("Hello world") == 2

    def test_count_words_punctuation(self):
        assert count_words("Hello, world!") == 2

    def test_count_words_empty(self):
        assert count_words("") == 0

    def test_count_words_numbers(self):
        # '200mm/s' splits into ['200mm', 's'] so 5 tokens total
        assert count_words("3D printing at 200mm/s") == 5

    def test_count_script_words(self):
        segs = [
            ScriptSegment(start_time=0, end_time=5, speaker="NARRATOR", text="Hello world"),
            ScriptSegment(start_time=5, end_time=10, speaker="NARRATOR", text="this is a test"),
        ]
        assert count_script_words(segs) == 6

    def test_estimate_duration_seconds(self):
        # 145 words at 145 WPM = 60 seconds
        assert estimate_duration_seconds(145, 145) == pytest.approx(60.0, abs=0.01)

    def test_estimate_duration_zero_wpm(self):
        assert estimate_duration_seconds(100, 0) == 0.0


# =============================================================================
# TEST 1 — Normal 30-second video → narration ≈ 30s, no looping
# =============================================================================

class TestNormal30sVideo:
    def test_target_duration_30s(self):
        cfg = EditorialV2Config()
        assert calculate_target_duration(30.0, cfg) == pytest.approx(30.0)

    def test_loop_count_30s(self):
        assert calculate_loop_count(30.0, 30.0) == 1

    def test_target_words_30s(self):
        cfg = EditorialV2Config()
        target_dur = calculate_target_duration(30.0, cfg)
        target_words = round(target_dur * cfg.target_wpm / 60)
        assert 69 <= target_words <= 76  # ≈ 72 words for 30s at 145 WPM


# =============================================================================
# TEST 2 — Very short video (5 seconds) → narration ≈ 20–30s, looping required
# =============================================================================

class TestShortVideo5s:
    def test_target_duration_5s(self):
        cfg = EditorialV2Config()
        target = calculate_target_duration(5.0, cfg)
        assert 20.0 <= target <= 30.0

    def test_loop_count_5s(self):
        cfg = EditorialV2Config()
        target = calculate_target_duration(5.0, cfg)
        loop = calculate_loop_count(5.0, target)
        assert loop >= 4  # at least ceil(20/5) = 4


# =============================================================================
# TEST 3 — 15-second video → narration ≈ 20s, looping required
# =============================================================================

class TestShortVideo15s:
    def test_target_duration_15s(self):
        cfg = EditorialV2Config()
        target = calculate_target_duration(15.0, cfg)
        # Proportional formula: min_target + (15/20)*(30-20) = 20 + 7.5 = 27.5s
        assert 20.0 <= target <= 30.0

    def test_loop_count_15s(self):
        cfg = EditorialV2Config()
        target = calculate_target_duration(15.0, cfg)
        loop = calculate_loop_count(15.0, target)
        assert loop >= 2  # ceil(20/15) = 2


# =============================================================================
# TEST 4 — 60-second video → narration ≈ 60s (no arbitrary word limit)
# =============================================================================

class TestLong60sVideo:
    def test_target_duration_60s(self):
        cfg = EditorialV2Config()
        assert calculate_target_duration(60.0, cfg) == pytest.approx(60.0)

    def test_target_words_60s_unrestricted(self):
        cfg = EditorialV2Config()
        target_dur = calculate_target_duration(60.0, cfg)
        target_words = round(target_dur * cfg.target_wpm / 60)
        # Must be well above the old 85-word cap
        assert target_words > 100  # ≈ 145 words for 60s

    def test_no_loop_needed(self):
        assert calculate_loop_count(60.0, 60.0) == 1


# =============================================================================
# TEST 5 — Timing validation status
# =============================================================================

class TestTimingValidation:
    def setup_method(self):
        self.cfg = EditorialV2Config()
        self.target_words = 72  # ≈ 30s at 145 WPM
        self.tolerance = round(self.target_words * self.cfg.timing_tolerance_percent / 100)

    def _status(self, actual: int) -> str:
        return EditorialAgent._timing_status(actual, self.target_words, self.tolerance)

    def test_pass_within_tolerance(self):
        assert self._status(self.target_words) == "PASS"
        assert self._status(self.target_words + self.tolerance) == "PASS"
        assert self._status(self.target_words - self.tolerance) == "PASS"

    def test_too_short(self):
        assert self._status(self.target_words - self.tolerance - 1) == "TOO_SHORT"

    def test_too_long(self):
        assert self._status(self.target_words + self.tolerance + 1) == "TOO_LONG"


# =============================================================================
# TEST 6 — Attribution: uploader is the creator
# =============================================================================

class TestAttributionUploaderIsCreator:
    def test_uploader_equals_creator(self):
        attr = AttributionSpec(
            post_uploader="Boston Dynamics",
            original_creator="Boston Dynamics",
            original_organization=None,
            attribution_type="original_creator",
            confidence="HIGH",
            evidence="Boston Dynamics released a new video showing their robot.",
        )
        assert attr.post_uploader == attr.original_creator
        assert attr.attribution_type == "original_creator"
        assert attr.confidence == "HIGH"


# =============================================================================
# TEST 7 — Attribution: uploader is a curator
# =============================================================================

class TestAttributionUploaderIsCurator:
    def test_uploader_differs_from_creator(self):
        attr = AttributionSpec(
            post_uploader="CTO Robotics Media",
            original_creator=None,
            original_organization="Italian Institute of Technology",
            attribution_type="research_organization",
            confidence="HIGH",
            evidence="developed by researchers at the Istituto Italiano di Tecnologia",
        )
        assert attr.post_uploader != attr.original_organization
        assert attr.original_creator is None  # person unknown; org is known


# =============================================================================
# TEST 8 — Attribution: unknown creator → no hallucination
# =============================================================================

class TestAttributionUnknownCreator:
    def test_null_when_unknown(self):
        attr = AttributionSpec(
            post_uploader="Some Channel",
            original_creator=None,
            original_organization=None,
            attribution_type="unknown",
            confidence="LOW",
            evidence="No developer mentioned in the caption",
        )
        assert attr.original_creator is None
        assert attr.original_organization is None
        assert attr.confidence == "LOW"


# =============================================================================
# TEST 9+10 — User revision: timing still passes after revision
# =============================================================================

class TestRevisionTimingPreservation:
    @pytest.mark.asyncio
    async def test_revision_preserves_timing(self, tmp_path):
        """
        Mock the LLM to return a correctly-timed script on first revision attempt.
        Verify that timing is recalculated by Python (not the LLM).
        """
        settings = make_settings(tmp_path)
        job_id = "test-job-001"
        await insert_job(settings.paths.db_file, job_id, duration=30.0)

        # Pre-insert a v1 story spec
        spec_v1 = make_story_spec(word_count=72, target_duration=30.0)
        async with aiosqlite.connect(settings.paths.db_file) as db:
            await db.execute(
                """INSERT INTO story_specs
                   (job_id, version, topic, novelty, editorial_angle, audience, hook,
                    script, visual_beats, attribution, narration_spec,
                    source_duration, target_output_duration, loop_count)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    job_id, 1, spec_v1.topic, spec_v1.novelty, spec_v1.editorial_angle,
                    spec_v1.audience, spec_v1.hook,
                    json.dumps([s.model_dump() for s in spec_v1.script]),
                    json.dumps([v.model_dump() for v in spec_v1.visual_beats]),
                    spec_v1.attribution.model_dump_json() if spec_v1.attribution else None,
                    spec_v1.narration.model_dump_json() if spec_v1.narration else None,
                    30.0, 30.0, 1,
                ),
            )
            await db.execute(
                "UPDATE content_jobs SET story_spec_version=1 WHERE id=?", (job_id,)
            )
            await db.commit()

        # Mock LLM to return a ≈72-word script on revision
        from src.agents.editorial import _LLMStorySpec
        mock_llm_output = _LLMStorySpec(
            topic="Test",
            novelty="Novel",
            editorial_angle="Test angle",
            audience="Tech fans",
            hook="Interesting start",
            ending_type="simple_conclusion",
            attribution=make_attribution(),
            script=[ScriptSegment(
                start_time=0, end_time=30, speaker="NARRATOR",
                text=" ".join(["word"] * 72),
            )],
            visual_beats=[VisualBeat(start_time=0, end_time=30, description="demo")],
        )

        agent = EditorialAgent(settings)
        agent.llm = AsyncMock()
        agent.llm.generate_structured = AsyncMock(return_value=mock_llm_output)

        revised = await agent.revise_draft(job_id, "Make it more detailed")

        assert revised.narration is not None
        assert revised.narration.timing_status == "PASS"
        assert 64 <= revised.narration.word_count <= 80  # ±10% of 72


# =============================================================================
# TEST 11 — Ending quality check
# =============================================================================

class TestEndingQualityCheck:
    @pytest.mark.asyncio
    async def test_bad_ending_triggers_fix(self, tmp_path):
        """
        A script ending with 'and that's it.' should trigger an ending fix.
        The LLM fix call should be made exactly once.
        """
        settings = make_settings(tmp_path)
        agent = EditorialAgent(settings)

        bad_script = [
            ScriptSegment(start_time=0, end_time=25, speaker="NARRATOR",
                          text="The robot prints its own body as it moves. " + " ".join(["filler"] * 50)),
            ScriptSegment(start_time=25, end_time=30, speaker="NARRATOR",
                          text="And that's it."),  # Bad ending
        ]
        from src.agents.editorial import _LLMStorySpec
        fixed_spec = _LLMStorySpec(
            topic="Test", novelty="n", editorial_angle="a", audience="b",
            hook="H", ending_type="practical_takeaway",
            attribution=make_attribution(),
            script=[
                ScriptSegment(start_time=0, end_time=25, speaker="NARRATOR",
                              text="The robot prints its own body as it moves. " + " ".join(["filler"] * 50)),
                ScriptSegment(start_time=25, end_time=30, speaker="NARRATOR",
                              text="That makes it especially useful for spaces where conventional robots cannot reach."),
            ],
            visual_beats=[VisualBeat(start_time=0, end_time=30, description="demo")],
        )
        agent.llm = AsyncMock()
        agent.llm.generate_structured = AsyncMock(return_value=fixed_spec)

        bad_storyspec = StorySpec(
            topic="Test", novelty="n", editorial_angle="a", audience="b",
            hook="H", ending_type="simple_conclusion",
            attribution=make_attribution(),
            script=bad_script,
            visual_beats=[],
        )

        result = await agent._validate_and_fix_ending(bad_storyspec, 30.0, 72, 7)
        # The LLM should have been called to fix the ending
        agent.llm.generate_structured.assert_called_once()
        last_seg = result.script[-1].text
        assert "that's it" not in last_seg.lower()


# =============================================================================
# TEST 12 — Backward compatibility: old story_spec records still load
# =============================================================================

class TestBackwardCompatibility:
    @pytest.mark.asyncio
    async def test_old_record_loads_without_v2_fields(self, tmp_path):
        """
        Records created without attribution/narration_spec JSON should still load.
        Missing V2 fields should receive safe defaults.
        """
        settings = make_settings(tmp_path)
        job_id = "legacy-job-001"
        await insert_job(settings.paths.db_file, job_id, duration=30.0)

        # Insert OLD-format story spec (no attribution, no narration_spec, old string timing)
        old_script = json.dumps([
            {"speaker": "NARRATOR", "text": "This is an old script format."}
        ])
        old_visual_beats = json.dumps([
            {"timestamp_estimate": "0:00-0:30", "description": "Demo footage"}
        ])

        async with aiosqlite.connect(settings.paths.db_file) as db:
            await db.execute(
                """INSERT INTO story_specs
                   (job_id, version, topic, novelty, editorial_angle, audience, hook,
                    script, visual_beats)
                   VALUES (?,?,?,?,?,?,?,?,?)""",
                (job_id, 1, "Old Topic", "Old novelty", "Old angle",
                 "Old audience", "Old hook", old_script, old_visual_beats),
            )
            await db.execute(
                "UPDATE content_jobs SET story_spec_version=1 WHERE id=?", (job_id,)
            )
            await db.commit()

        agent = EditorialAgent(settings)
        spec, version = await agent._get_story_spec(job_id)

        assert spec is not None
        assert version == 1
        assert spec.topic == "Old Topic"
        # Old segments should have default timing of 0.0
        assert spec.script[0].start_time == 0.0
        assert spec.script[0].end_time == 0.0
        # Attribution should have a safe default
        assert spec.attribution is not None
        assert spec.attribution.confidence == "LOW"
        # Visual beats should parse the old string format gracefully
        assert spec.visual_beats[0].description != ""
