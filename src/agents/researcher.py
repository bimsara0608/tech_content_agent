"""
Product Research & Fact-Grounding Agent (Phase 2 Milestone 1).

Performs live web research before editorial script generation so narrations and
captions include verified specs, manufacturer/creator names, and real capabilities.

Providers (in priority order):
1. Gemini API with Google Search Grounding (if GEMINI_API_KEY is set)
2. Zero-key DuckDuckGo web search via `ddgs` + LLM synthesis (default fallback)
"""

from __future__ import annotations

import asyncio
import re
from typing import Optional

import httpx
from pydantic import BaseModel, Field

from src.agents.llm_client import LLMClient
from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)


class ResearchReport(BaseModel):
    """Structured factual research report attached to a content job."""

    queries_run: list[str] = Field(default_factory=list)
    verified_facts: list[str] = Field(
        default_factory=list,
        description="Concrete, verified technical facts/specs found in search results.",
    )
    official_creator_or_org: Optional[str] = Field(
        None,
        description="Verified manufacturer, lab, or developer organization if found in search.",
    )
    source_urls: list[str] = Field(default_factory=list)
    summary: str = Field(
        default="",
        description="Concise 2-3 sentence factual overview of what the product/tech is and offers.",
    )
    provider: str = Field(default="none")

    def to_prompt_block(self) -> str:
        """Render the research findings into a clean prompt context block."""
        if not self.verified_facts and not self.summary and not self.official_creator_or_org:
            return ""

        lines = ["=== VERIFIED WEB RESEARCH (USE FOR FACTUAL ACCURACY) ==="]
        if self.official_creator_or_org:
            lines.append(f"Verified Creator/Organization: {self.official_creator_or_org}")
        if self.summary:
            lines.append(f"Product/Tech Summary: {self.summary}")
        if self.verified_facts:
            lines.append("Verified Key Facts & Specs:")
            for fact in self.verified_facts[:6]:
                lines.append(f"- {fact}")
        if self.source_urls:
            lines.append(f"Reference URLs: {', '.join(self.source_urls[:3])}")
        return "\n".join(lines)


class _SearchQueries(BaseModel):
    queries: list[str] = Field(
        description="1 to 2 concise web search queries for verifying the product, specs, and creator."
    )


class _SynthesizedResearch(BaseModel):
    verified_facts: list[str] = Field(
        description="Up to 6 concise, strictly factual specs/capabilities found ONLY in the snippets."
    )
    official_creator_or_org: Optional[str] = Field(
        None,
        description="Official manufacturer, research lab, or creator found in snippets, else null.",
    )
    summary: str = Field(
        description="2-3 sentence plain summary grounded strictly in the search snippets."
    )


def _fallback_queries(
    user_insight: Optional[str],
    source_caption: str,
    source_author: str,
    source_title: Optional[str] = None,
) -> list[str]:
    """Deterministic query extraction when LLM query formulation is skipped/fails."""
    seed_parts: list[str] = []
    for candidate in (source_title, user_insight, source_caption):
        if not candidate:
            continue
        cleaned = re.sub(r"https?://\S+|#\S+", " ", candidate)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if cleaned:
            seed_parts.append(" ".join(cleaned.split()[:10]))
            break

    if source_author and source_author.lower() not in ("unknown", "instagram user", "tiktok user"):
        seed_parts.append(source_author.strip())

    query = " ".join(seed_parts).strip()
    if not query:
        return []
    return [query[:120]]


class ProductResearchAgent:
    """Researches products/technologies mentioned in source posts or user insights."""

    def __init__(self, settings: Settings, llm_client: Optional[LLMClient] = None):
        self.settings = settings
        self.llm = llm_client or LLMClient(settings)

    async def research_topic(
        self,
        source_caption: str,
        source_author: str = "",
        user_insight: Optional[str] = None,
        source_title: Optional[str] = None,
    ) -> ResearchReport:
        """Run live search + synthesis; never raises on network/search failures."""
        if not self.settings.research.enabled:
            return ResearchReport(provider="disabled")

        if not (source_caption or user_insight or source_title):
            return ResearchReport(provider="none")

        timeout = max(5, self.settings.research.timeout_seconds + 10)
        try:
            return await asyncio.wait_for(
                self._research_impl(source_caption, source_author, user_insight, source_title),
                timeout=timeout,
            )
        except Exception as e:
            logger.warning(f"ProductResearchAgent skipped due to non-fatal error: {e}")
            return ResearchReport(provider="none")

    async def _research_impl(
        self,
        source_caption: str,
        source_author: str,
        user_insight: Optional[str],
        source_title: Optional[str],
    ) -> ResearchReport:
        queries = await self._plan_queries(source_caption, source_author, user_insight, source_title)
        if not queries:
            return ResearchReport(provider="none")

        logger.info(f"Running live product research with queries: {queries}")

        # Tier 1: Gemini Google Search Grounding (if GEMINI_API_KEY is configured)
        gemini_key = getattr(self.settings, "gemini_api_key", "")
        if gemini_key:
            report = await self._search_with_gemini_grounding(queries, gemini_key)
            if report and (report.verified_facts or report.summary):
                return report

        # Tier 2: Zero-key DuckDuckGo web search via ddgs
        snippets = await self._search_ddgs(queries)
        if not snippets:
            return ResearchReport(queries_run=queries, provider="ddgs_empty")

        return await self._synthesize_snippets(queries, snippets)

    async def _plan_queries(
        self,
        source_caption: str,
        source_author: str,
        user_insight: Optional[str],
        source_title: Optional[str],
    ) -> list[str]:
        max_q = max(1, self.settings.research.max_queries)
        system_prompt = (
            "Generate 1 or 2 SHORT web search queries (3 to 4 words each) to identify the exact "
            "product name, manufacturer, and key specs for the video below.\n"
            "Rules:\n"
            "- Keep each query short (3-4 core keywords like 'Ziyan F15 drone' or 'Ziyan F15 dock').\n"
            "- Do NOT pack 6+ words or adjectives into one query.\n"
            "- Do NOT include instructions like 'do a search'."
        )
        user_prompt = (
            f"Title: {source_title or 'N/A'}\n"
            f"Account/Author: {source_author or 'N/A'}\n"
            f"User Insight: {user_insight or 'N/A'}\n"
            f"Caption: {source_caption[:600]}"
        )
        try:
            planned = await self.llm.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=_SearchQueries,
                model_override=self.settings.llm_api.fallback_model or None,
            )
            queries = [q.strip() for q in planned.queries if q.strip()][:max_q]
            if queries:
                return queries
        except Exception as e:
            logger.debug(f"Query planning fell back to deterministic extractor: {e}")

        return _fallback_queries(user_insight, source_caption, source_author, source_title)[:max_q]

    async def _search_with_gemini_grounding(
        self, queries: list[str], api_key: str
    ) -> Optional[ResearchReport]:
        model = self.settings.research.gemini_model
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        prompt = (
            "Search Google for verified technical specs, manufacturer/developer name, and practical "
            "applications matching these queries:\n"
            + "\n".join(f"- {q}" for q in queries)
            + "\n\nProvide a concise factual summary and bullet-point verified specs only."
        )
        try:
            async with httpx.AsyncClient(timeout=float(self.settings.research.timeout_seconds)) as client:
                resp = await client.post(
                    url,
                    params={"key": api_key},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "tools": [{"google_search": {}}],
                    },
                )
            if not resp.is_success:
                logger.warning(f"Gemini grounding returned {resp.status_code}: {resp.text[:200]}")
                return None

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                return None

            parts = (candidates[0].get("content") or {}).get("parts") or []
            text = "\n".join(p.get("text", "") for p in parts if p.get("text")).strip()
            grounding_meta = candidates[0].get("groundingMetadata") or {}
            urls = []
            for chunk in grounding_meta.get("groundingChunks") or []:
                web = chunk.get("web") or {}
                if web.get("uri"):
                    urls.append(web["uri"])

            if not text:
                return None

            synth = await self.llm.generate_structured(
                system_prompt=(
                    "Extract verified technical facts, official creator/organization, and a 2-3 sentence "
                    "summary strictly from the supplied grounded text."
                ),
                user_prompt=text,
                response_model=_SynthesizedResearch,
                model_override=self.settings.llm_api.fallback_model or None,
            )
            return ResearchReport(
                queries_run=queries,
                verified_facts=synth.verified_facts,
                official_creator_or_org=synth.official_creator_or_org,
                source_urls=list(dict.fromkeys(urls))[:5],
                summary=synth.summary,
                provider="gemini_grounding",
            )
        except Exception as e:
            logger.warning(f"Gemini Google Search grounding failed, falling back to ddgs: {e}")
            return None

    async def _search_ddgs(self, queries: list[str]) -> list[dict]:
        from ddgs import DDGS

        max_res = max(1, self.settings.research.max_results_per_query)

        def _run_sync() -> list[dict]:
            collected: list[dict] = []
            seen_urls: set[str] = set()
            ddgs = DDGS(timeout=self.settings.research.timeout_seconds)

            def _try_query(q_str: str) -> list[dict]:
                for backend in ("bing", "duckduckgo", "brave", "auto"):
                    try:
                        res = ddgs.text(q_str, max_results=max_res, backend=backend) or []
                        if res:
                            return res
                    except Exception as exc:
                        if "no results" in str(exc).lower():
                            logger.debug(f"ddgs ({backend}) returned no results for '{q_str}'")
                        else:
                            logger.warning(f"ddgs ({backend}) search failed for '{q_str}': {exc}")
                return []

            for q in queries:
                results = _try_query(q)
                # If an over-specific query returns empty, broaden to first 3 words
                if not results and len(q.split()) > 3:
                    short_q = " ".join(q.split()[:3])
                    results = _try_query(short_q)

                for r in results:
                    href = r.get("href") or r.get("url") or ""
                    if href and href in seen_urls:
                        continue
                    if href:
                        seen_urls.add(href)
                    collected.append(
                        {
                            "query": q,
                            "title": r.get("title", ""),
                            "body": r.get("body", ""),
                            "url": href,
                        }
                    )
            return collected

        return await asyncio.to_thread(_run_sync)

    async def _synthesize_snippets(self, queries: list[str], snippets: list[dict]) -> ResearchReport:
        snippet_text = "\n\n".join(
            f"[{i}] {s['title']}\nURL: {s['url']}\nSnippet: {s['body']}"
            for i, s in enumerate(snippets[:8], start=1)
        )
        system_prompt = (
            "You extract verified engineering facts from web search snippets.\n"
            "STRICT RULES:\n"
            "1. ONLY include specs, names, numbers, and capabilities explicitly present in the snippets.\n"
            "2. Never invent specs or extrapolate unstated claims.\n"
            "3. Extract up to 6 crisp, useful facts and the official creator/organization if clear."
        )
        synth = await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=f"Search Snippets:\n{snippet_text}",
            response_model=_SynthesizedResearch,
            model_override=self.settings.llm_api.fallback_model or None,
        )
        urls = [s["url"] for s in snippets if s.get("url")][:5]
        return ResearchReport(
            queries_run=queries,
            verified_facts=synth.verified_facts,
            official_creator_or_org=synth.official_creator_or_org,
            source_urls=urls,
            summary=synth.summary,
            provider="ddgs",
        )
