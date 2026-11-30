"""Tests for Phase 2 Milestone 1: LLM reliability/fallback & ProductResearchAgent."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import httpx
import openai
import pytest
from pydantic import BaseModel

from src.agents.editorial import (
    AttributionSpec,
    EditorialAgent,
    ScriptSegment,
    VisualBeat,
    _LLMStorySpec,
)
from src.agents.llm_client import LLMClient, RateLimitFallbackError, _strip_code_fences
from src.agents.researcher import ProductResearchAgent, ResearchReport
from src.config import Settings
from src.database.models import init_database, run_v2_migration


class _DummyOut(BaseModel):
    answer: str


def _make_settings(tmp_path: Path) -> Settings:
    s = Settings()
    s.paths = s.paths.resolve(tmp_path)
    Path(s.paths.db_dir).mkdir(parents=True, exist_ok=True)
    init_database(s.paths.db_file)
    run_v2_migration(s.paths.db_file)
    s.llm_api.model = "primary-model"
    s.llm_api.fallback_model = "fallback-model"
    return s


def _openai_msg(text: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class TestLLMClientResilience:
    def test_strip_code_fences(self):
        assert _strip_code_fences('```json\n{"answer": "ok"}\n```') == '{"answer": "ok"}'

    @pytest.mark.asyncio
    async def test_retry_on_malformed_json_then_succeed(self, tmp_path: Path):
        s = _make_settings(tmp_path)
        client = LLMClient(s)
        client.client = MagicMock()
        client.client.chat.completions.create = AsyncMock(
            side_effect=[
                _openai_msg("not valid json"),
                _openai_msg('```json\n{"answer": "recovered"}\n```'),
            ]
        )

        res = await client.generate_structured("sys", "user", _DummyOut)
        assert res.answer == "recovered"
        assert client.client.chat.completions.create.await_count == 2

    @pytest.mark.asyncio
    async def test_fallback_model_on_bad_request_json_validate_failed(self, tmp_path: Path):
        s = _make_settings(tmp_path)
        client = LLMClient(s)
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(400, request=req)
        bad_req = openai.BadRequestError("json_validate_failed", response=resp, body={})

        client.client = MagicMock()
        client.client.chat.completions.create = AsyncMock(
            side_effect=[bad_req, bad_req, _openai_msg('{"answer": "from-fallback"}')]
        )

        res = await client.generate_structured("sys", "user", _DummyOut)
        assert res.answer == "from-fallback"
        calls = client.client.chat.completions.create.await_args_list
        assert calls[0].kwargs["model"] == "primary-model"
        assert calls[2].kwargs["model"] == "fallback-model"

    @pytest.mark.asyncio
    async def test_rate_limit_still_raises_rate_limit_fallback_error(self, tmp_path: Path):
        s = _make_settings(tmp_path)
        client = LLMClient(s)
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(429, request=req)
        rate_err = openai.RateLimitError("try again in 12s", response=resp, body={})

        client.client = MagicMock()
        client.client.chat.completions.create = AsyncMock(side_effect=rate_err)

        with pytest.raises(RateLimitFallbackError) as exc_info:
            await client.generate_structured("sys", "user", _DummyOut)
        assert exc_info.value.fallback_model == "fallback-model"
        assert exc_info.value.wait_seconds == 12.0


class TestResearchAndEditorialIntegration:
    @pytest.mark.asyncio
    async def test_research_non_fatal_when_disabled(self, tmp_path: Path):
        s = _make_settings(tmp_path)
        s.research.enabled = False
        agent = ProductResearchAgent(s)
        report = await agent.research_topic("Some caption", user_insight="Ziyan F15")
        assert report.provider == "disabled"
        assert report.to_prompt_block() == ""

    @pytest.mark.asyncio
    async def test_editorial_persists_and_reloads_research_facts(self, tmp_path: Path):
        s = _make_settings(tmp_path)
        job_id = "job-research-001"
        async with aiosqlite.connect(s.paths.db_file) as db:
            await db.execute(
                """INSERT INTO content_jobs
                   (id, correlation_id, source_url, source_platform, source_author, source_caption,
                    video_duration_seconds, current_state, created_at, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    job_id, "corr-1", "https://example.com", "instagram",
                    "CuratorPage", "Watch this drone dock in action", 30.0,
                    "SOURCE_READY", "2026-11-30T00:00:00Z", "2026-11-30T00:00:00Z",
                ),
            )
            await db.commit()

        mock_report = ResearchReport(
            queries_run=["Ziyan F15 drone dock specs"],
            verified_facts=[
                "Ziyan F15 is an unmanned helicopter platform.",
                "Supports autonomous docking station takeoff and landing.",
            ],
            official_creator_or_org="ZIYAN Tech",
            source_urls=["https://example.com/ziyan-f15"],
            summary="ZIYAN F15 unmanned helicopter integrates with an autonomous dock.",
            provider="ddgs",
        )

        # 72 words ending with punctuation matches 30.0s @ 145 WPM
        script_words = " ".join(["word"] * 71) + " end."
        llm_out = _LLMStorySpec(
            topic="ZIYAN F15 Dock",
            novelty="Autonomous unmanned helicopter docking",
            editorial_angle="Practical autonomous patrol missions",
            audience="Robotics engineers",
            hook="Can an unmanned helicopter launch and recharge without a pilot?",
            ending_type="practical_takeaway",
            attribution=AttributionSpec(
                post_uploader="CuratorPage",
                original_creator=None,
                original_organization="ZIYAN Tech",
                attribution_type="company",
                confidence="HIGH",
                evidence="Verified via research",
            ),
            script=[
                ScriptSegment(start_time=0.0, end_time=30.0, speaker="NARRATOR", text=script_words)
            ],
            visual_beats=[VisualBeat(start_time=0.0, end_time=30.0, description="Docking sequence")],
        )

        editorial = EditorialAgent(s)
        editorial.researcher = MagicMock()
        editorial.researcher.research_topic = AsyncMock(return_value=mock_report)
        editorial.llm = MagicMock()
        editorial.llm.generate_structured = AsyncMock(return_value=llm_out)

        spec = await editorial.generate_draft(job_id, user_insight="Search Ziyan F15 dock")
        assert spec.research_report is not None
        assert spec.research_report.official_creator_or_org == "ZIYAN Tech"

        # Verify initial draft prompt included VERIFIED WEB RESEARCH
        prompt_sent = editorial.llm.generate_structured.await_args_list[0].kwargs["user_prompt"]
        assert "VERIFIED WEB RESEARCH" in prompt_sent
        assert "ZIYAN Tech" in prompt_sent

        # Verify persisted into story_specs.source_facts and reloaded properly
        reloaded, version, *_ = await editorial._get_story_spec_full(job_id)
        assert version == 1
        assert reloaded is not None
        assert reloaded.research_report is not None
        assert reloaded.research_report.verified_facts == mock_report.verified_facts
        assert reloaded.research_report.provider == "ddgs"
