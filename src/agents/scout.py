"""
Daily Trend Scout Agent (Phase 2 Milestone 5 / P2-5.1).

Scans free engineering, robotics, drone, and hardware sources (arXiv `cs.RO`,
GitHub Repositories API, Hacker News Algolia API, and optional YouTube Channel
RSS feeds), deduplicates against prior leads, ranks the best short-form video
concepts, persists top leads into `scout_leads`, and delivers a daily Telegram
digest with 1-tap Draft buttons.
"""

from __future__ import annotations

import asyncio
import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin

import aiosqlite
import httpx
from pydantic import BaseModel, Field

from src.config import Settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration
from src.logger import get_logger
from src.scheduler.publish_scheduler import UTC_FMT, _get_zone

logger = get_logger(__name__)

SCOUT_DIGEST_KEY = "scout_digest_last_sent_date"
_OG_IMAGE_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:image|twitter:image)["\'][^>]+content=["\']([^"\']+)["\']',
    re.IGNORECASE,
)


class TrendLead(BaseModel):
    """A candidate engineering/robotics story surfaced by the Trend Scout."""

    id: Optional[int] = None
    digest_date: str = ""
    source_kind: str
    title: str
    summary: str = ""
    source_url: str
    media_url: Optional[str] = None
    media_type: str = "article"  # "video", "image", "article"
    score: float = 0.0
    pitch: Optional[str] = None
    status: str = "new"
    job_id: Optional[str] = None


class _RankedItem(BaseModel):
    index: int = Field(description="1-based index of the candidate in the supplied list.")
    score: float = Field(description="Short-form video virality score from 1 to 10.")
    pitch: str = Field(description="One punchy sentence describing the 3s hook & visual angle.")


class _RankedBatch(BaseModel):
    selected: list[_RankedItem] = Field(default_factory=list)


def _clean_text(text: str | None, max_len: int = 320) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _score_lead_deterministic(lead: TrendLead, topics: list[str]) -> float:
    """Compute a fast heuristic relevance score using keywords, source, and visual signal."""
    haystack = f"{lead.title} {lead.summary}".lower()
    topic_hits = sum(1 for t in topics if t.lower() in haystack)
    base = float(lead.score or 0.0)
    if lead.media_type == "video":
        base += 4.0
    elif lead.media_type == "image":
        base += 1.5
    return round(base + topic_hits * 2.5, 2)


class TrendScoutAgent:
    """Discovers and ranks daily robotics/engineering stories for video production."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.db_path = Path(settings.paths.db_file)
        self._schema_ready = False

    def ensure_schema(self) -> None:
        if self._schema_ready and self.db_path.exists():
            return
        if not self.db_path.exists():
            init_database(self.db_path)
            run_v2_migration(self.db_path)
        run_phase2_migration(self.db_path)
        self._schema_ready = True

    async def _set_metadata(self, key: str, value: Any) -> None:
        import json

        self.ensure_schema()
        now_str = datetime.now(timezone.utc).strftime(UTC_FMT)
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute(
                """
                INSERT INTO agent_metadata (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value), now_str),
            )
            await db.commit()

    async def _get_metadata(self, key: str) -> Any:
        import json

        self.ensure_schema()
        async with aiosqlite.connect(str(self.db_path)) as db:
            cur = await db.execute(
                "SELECT value_json FROM agent_metadata WHERE key = ? LIMIT 1",
                (key,),
            )
            row = await cur.fetchone()
            return json.loads(row[0]) if row else None

    async def _recent_seen_urls(self, days: int = 7) -> set[str]:
        self.ensure_schema()
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime(UTC_FMT)
        async with aiosqlite.connect(str(self.db_path)) as db:
            cur = await db.execute(
                "SELECT source_url FROM scout_leads WHERE created_at >= ?",
                (cutoff,),
            )
            return {r[0] for r in await cur.fetchall() if r[0]}

    # =========================================================================
    # Free Public Feed Fetchers
    # =========================================================================

    async def _fetch_arxiv(self, client: httpx.AsyncClient, max_items: int) -> list[TrendLead]:
        cats = self.settings.scout.arxiv_categories or ["cs.RO"]
        cat_query = "+OR+".join(f"cat:{c}" for c in cats)
        url = (
            f"https://export.arxiv.org/api/query?search_query={cat_query}"
            f"&sortBy=submittedDate&sortOrder=descending&max_results={max_items}"
        )
        resp = await client.get(url)
        resp.raise_for_status()
        return self._parse_arxiv_xml(resp.text)

    @staticmethod
    def _parse_arxiv_xml(xml_text: str) -> list[TrendLead]:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(xml_text)
        leads: list[TrendLead] = []
        for entry in root.findall("atom:entry", ns):
            title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns), 140)
            summary = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns), 300)
            link = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            if title and link:
                leads.append(
                    TrendLead(
                        source_kind="arxiv",
                        title=title,
                        summary=summary,
                        source_url=link,
                        media_type="article",
                        score=3.0,
                    )
                )
        return leads

    async def _fetch_github_trending(self, client: httpx.AsyncClient, max_items: int) -> list[TrendLead]:
        since_date = (datetime.now(timezone.utc) - timedelta(days=14)).strftime("%Y-%m-%d")
        query = f"(robotics OR drone OR actuator OR mechatronics OR embodied) pushed:>={since_date}"
        resp = await client.get(
            "https://api.github.com/search/repositories",
            params={"q": query, "sort": "stars", "order": "desc", "per_page": max_items},
            headers={"Accept": "application/vnd.github+json"},
        )
        resp.raise_for_status()
        items = (resp.json() or {}).get("items") or []
        leads: list[TrendLead] = []
        for repo in items:
            name = repo.get("full_name") or repo.get("name") or ""
            url = repo.get("html_url") or ""
            if not name or not url:
                continue
            stars = int(repo.get("stargazers_count") or 0)
            desc = _clean_text(repo.get("description") or f"GitHub repository ({stars} stars)", 260)
            leads.append(
                TrendLead(
                    source_kind="github",
                    title=f"{name} ({stars:,} stars)",
                    summary=desc,
                    source_url=url,
                    media_type="article",
                    score=min(6.0, 2.0 + (stars / 500.0)),
                )
            )
        return leads

    async def _fetch_hackernews(self, client: httpx.AsyncClient, max_items: int) -> list[TrendLead]:
        resp = await client.get(
            "https://hn.algolia.com/api/v1/search_by_date",
            params={"query": "robotics OR actuator OR drone OR physical ai", "tags": "story", "hitsPerPage": max_items},
        )
        resp.raise_for_status()
        hits = (resp.json() or {}).get("hits") or []
        leads: list[TrendLead] = []
        for hit in hits:
            title = _clean_text(hit.get("title"), 140)
            url = (hit.get("url") or "").strip()
            if not title or not url:
                continue
            pts = int(hit.get("points") or 0)
            leads.append(
                TrendLead(
                    source_kind="hackernews",
                    title=title,
                    summary=f"Trending engineering discussion ({pts} HN points)",
                    source_url=url,
                    media_type="article",
                    score=min(5.5, 1.5 + (pts / 40.0)),
                )
            )
        return leads

    async def _fetch_youtube_rss(self, client: httpx.AsyncClient, max_items: int) -> list[TrendLead]:
        channel_ids = list(self.settings.scout.youtube_channel_ids or [])
        if not channel_ids:
            return []
        leads: list[TrendLead] = []
        ns = {
            "atom": "http://www.w3.org/2005/Atom",
            "media": "http://search.yahoo.com/mrss/",
        }
        for cid in channel_ids[:5]:
            try:
                resp = await client.get(f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}")
                resp.raise_for_status()
                root = ET.fromstring(resp.text)
                for entry in root.findall("atom:entry", ns)[:max_items]:
                    title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns), 140)
                    link_el = entry.find("atom:link", ns)
                    url = link_el.attrib.get("href", "") if link_el is not None else ""
                    group = entry.find("media:group", ns)
                    desc = group.findtext("media:description", default="", namespaces=ns) if group is not None else ""
                    thumb = group.find("media:thumbnail", ns) if group is not None else None
                    thumb_url = thumb.attrib.get("url") if thumb is not None else None
                    if title and url:
                        leads.append(
                            TrendLead(
                                source_kind="youtube_rss",
                                title=title,
                                summary=_clean_text(desc, 260),
                                source_url=url,
                                media_url=thumb_url or url,
                                media_type="video",
                                score=5.0,
                            )
                        )
            except Exception as exc:
                logger.debug(f"[TrendScout] YouTube RSS skipped for {cid}: {exc}")
        return leads

    # =========================================================================
    # Discovery, Ranking & Persistence
    # =========================================================================

    async def discover_candidates(self) -> list[TrendLead]:
        """Gather fresh engineering/robotics items from all enabled free feeds."""
        max_per = max(2, int(self.settings.scout.max_items_per_source))
        seen = await self._recent_seen_urls(days=7)

        async with httpx.AsyncClient(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "TechContentAgent/0.5 (TrendScout)"},
        ) as client:
            results = await asyncio.gather(
                self._fetch_arxiv(client, max_per),
                self._fetch_github_trending(client, max_per),
                self._fetch_hackernews(client, max_per),
                self._fetch_youtube_rss(client, max_per),
                return_exceptions=True,
            )

        candidates: list[TrendLead] = []
        unique_urls: set[str] = set(seen)
        for batch in results:
            if isinstance(batch, Exception):
                logger.debug(f"[TrendScout] Source fetch skipped cleanly: {batch}")
                continue
            for lead in batch:
                if lead.source_url in unique_urls:
                    continue
                unique_urls.add(lead.source_url)
                lead.score = _score_lead_deterministic(lead, self.settings.scout.topics)
                candidates.append(lead)

        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates

    async def rank_candidates(self, candidates: list[TrendLead], top_k: int) -> list[TrendLead]:
        """Rank top video-worthy candidates with optional LLM pitch generation."""
        if not candidates:
            return []

        shortlist = candidates[: max(top_k * 4, 8)]
        try:
            from src.agents.llm_client import LLMClient
            from src.agents.optimizer import StrategyOptimizerAgent

            client = LLMClient(self.settings)
            if client.is_cloud or self.settings.ollama_host:
                learnings = StrategyOptimizerAgent(self.settings).get_prompt_feedback_block()
                items_block = "\n".join(
                    f"[{i}] ({c.source_kind.upper()}) {c.title}\n    Summary: {c.summary}\n    URL: {c.source_url}"
                    for i, c in enumerate(shortlist, start=1)
                )
                sys_prompt = (
                    "You are a technical video producer curating short-form engineering videos "
                    "(robotics, drones, mechatronics, physical AI, hardware).\n"
                    f"Select the top {top_k} stories with the highest real-world engineering hook potential.\n"
                    "For each selected story, write a punchy 1-sentence visual/curiosity pitch."
                )
                user_prompt = f"{learnings}\n\nCandidates:\n{items_block}".strip()
                ranked = await client.generate_structured(
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    response_model=_RankedBatch,
                    model_override=self.settings.llm_api.fallback_model or None,
                )
                chosen: list[TrendLead] = []
                used_idx: set[int] = set()
                for item in ranked.selected:
                    idx = item.index - 1
                    if 0 <= idx < len(shortlist) and idx not in used_idx:
                        used_idx.add(idx)
                        lead = shortlist[idx].model_copy()
                        lead.score = round(float(item.score), 2)
                        lead.pitch = _clean_text(item.pitch, 180)
                        chosen.append(lead)
                        if len(chosen) >= top_k:
                            break
                if chosen:
                    return chosen
        except Exception as exc:
            logger.debug(f"[TrendScout] Using deterministic ranking fallback ({exc})")

        top = []
        for c in shortlist[:top_k]:
            copy = c.model_copy()
            if not copy.pitch:
                copy.pitch = f"Break down what {copy.title[:60]} enables and why hardware builders care."
            top.append(copy)
        return top

    async def scout_now(
        self,
        digest_date: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list[TrendLead]:
        """Run discovery + ranking + SQLite persistence and return stored leads."""
        self.ensure_schema()
        local_date = digest_date or datetime.now(_get_zone(self.settings.scheduling.timezone)).strftime("%Y-%m-%d")
        top_k = max(1, int(limit or self.settings.scout.max_ideas))

        candidates = await self.discover_candidates()
        ranked = await self.rank_candidates(candidates, top_k=top_k)

        saved: list[TrendLead] = []
        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            for lead in ranked:
                lead.digest_date = local_date
                await db.execute(
                    """
                    INSERT OR IGNORE INTO scout_leads (
                        digest_date, source_kind, title, summary, source_url,
                        media_url, media_type, score, pitch, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'new')
                    """,
                    (
                        local_date,
                        lead.source_kind,
                        lead.title,
                        lead.summary,
                        lead.source_url,
                        lead.media_url,
                        lead.media_type,
                        lead.score,
                        lead.pitch,
                    ),
                )
                cur = await db.execute(
                    "SELECT id, status, job_id FROM scout_leads WHERE digest_date = ? AND source_url = ?",
                    (local_date, lead.source_url),
                )
                row = await cur.fetchone()
                if row:
                    lead.id = int(row["id"])
                    lead.status = row["status"]
                    lead.job_id = row["job_id"]
                saved.append(lead)
            await db.commit()
        return saved

    async def get_lead(self, lead_id: int) -> Optional[TrendLead]:
        self.ensure_schema()
        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute("SELECT * FROM scout_leads WHERE id = ? LIMIT 1", (lead_id,))
            row = await cur.fetchone()
            return TrendLead(**dict(row)) if row else None

    async def update_lead_status(
        self, lead_id: int, status: str, job_id: Optional[str] = None
    ) -> None:
        self.ensure_schema()
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute(
                "UPDATE scout_leads SET status = ?, job_id = COALESCE(?, job_id) WHERE id = ?",
                (status, job_id, lead_id),
            )
            await db.commit()

    @staticmethod
    async def extract_preview_image(url: str) -> Optional[str]:
        """Try extracting an OpenGraph/Twitter preview image URL from a lead page."""
        if not url or not url.startswith(("http://", "https://")):
            return None
        try:
            async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                if not resp.is_success:
                    return None
                match = _OG_IMAGE_RE.search(resp.text[:35000])
                if not match:
                    return None
                img_url = match.group(1).strip()
                resolved = urljoin(str(resp.url), img_url)
                return resolved if resolved.startswith(("http://", "https://")) else None
        except Exception:
            return None

    # =========================================================================
    # Telegram Digest & Daily Worker
    # =========================================================================

    @staticmethod
    def format_telegram_digest(leads: list[TrendLead], digest_date: str):
        """Format ranked Trend Scout leads into Telegram HTML + 1-tap Draft buttons."""
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup

        if not leads:
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("🔄 Scan Feeds Now", callback_data="scoutrefresh_0")]
            ])
            return (
                f"🔭 <b>Daily Trend Scout ({html.escape(digest_date)})</b>\n\n"
                "No brand-new robotics/hardware leads surfaced right now. Tap below to rescan.",
                keyboard,
            )

        lines = [f"🔭 <b>Daily Trend Scout — {html.escape(digest_date)}</b>\n"]
        buttons: list[list[InlineKeyboardButton]] = []
        for idx, lead in enumerate(leads, start=1):
            badge = html.escape(lead.source_kind.upper())
            title = html.escape(lead.title[:90])
            pitch = html.escape(lead.pitch or lead.summary or "")
            lines.append(
                f"<b>{idx}. [{badge}] {title}</b>\n"
                f"💡 <i>{pitch}</i>\n"
                f"🔗 {html.escape(lead.source_url)}\n"
            )
            if lead.id is not None:
                buttons.append([
                    InlineKeyboardButton(
                        f"🎬 Draft #{idx}: {lead.title[:26]}",
                        callback_data=f"scoutdraft_{lead.id}",
                    ),
                    InlineKeyboardButton(
                        "⏭️ Dismiss",
                        callback_data=f"scoutskip_{lead.id}",
                    ),
                ])
        buttons.append([InlineKeyboardButton("🔄 Refresh Leads", callback_data="scoutrefresh_0")])
        return "\n".join(lines), InlineKeyboardMarkup(buttons)

    async def maybe_send_daily_digest(
        self,
        bot: Any = None,
        now_utc: Optional[datetime] = None,
    ) -> bool:
        """
        Send the morning Trend Scout digest once per local day after the configured
        `daily_hour:daily_minute`. Returns True if delivered.
        """
        cfg = self.settings.scout
        if not cfg.enabled or bot is None:
            return False

        now_dt = now_utc or datetime.now(timezone.utc)
        local_dt = now_dt.astimezone(_get_zone(self.settings.scheduling.timezone))
        if (local_dt.hour, local_dt.minute) < (int(cfg.daily_hour), int(cfg.daily_minute)):
            return False

        today_str = local_dt.strftime("%Y-%m-%d")
        last_sent = await self._get_metadata(SCOUT_DIGEST_KEY)
        if last_sent == today_str:
            return False

        leads = await self.scout_now(digest_date=today_str)
        if not leads:
            return False

        recipients = list(getattr(self.settings, "authorized_user_ids", []) or [])
        if not recipients:
            return False

        msg_html, keyboard = self.format_telegram_digest(leads, today_str)
        for chat_id in recipients:
            try:
                await bot.send_message(
                    chat_id=chat_id,
                    text=msg_html,
                    parse_mode="HTML",
                    reply_markup=keyboard,
                    disable_web_page_preview=True,
                )
            except Exception as exc:
                logger.warning(f"[TrendScout] Failed sending daily digest to {chat_id}: {exc}")

        await self._set_metadata(SCOUT_DIGEST_KEY, today_str)
        logger.info(f"[TrendScout] Delivered daily digest ({len(leads)} leads) for {today_str}")
        return True

    async def run_worker_loop(self, bot: Any = None) -> None:
        """Background loop checking once per poll interval whether today's scout digest is due."""
        if not self.settings.scout.enabled:
            logger.info("[TrendScout] Disabled in settings; background worker not running.")
            return

        self.ensure_schema()
        poll_sec = max(60, int(self.settings.scout.poll_interval_seconds))
        logger.info(f"[TrendScout] Worker started (poll every {poll_sec}s)")

        while True:
            try:
                await self.maybe_send_daily_digest(bot=bot)
            except asyncio.CancelledError:
                logger.info("[TrendScout] Worker shutting down cleanly.")
                raise
            except Exception:
                logger.exception("[TrendScout] Error in scout worker tick")
            await asyncio.sleep(poll_sec)
