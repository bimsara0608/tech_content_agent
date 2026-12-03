"""
Performance Analytics & Strategy Optimizer Agent (Phase 2 Milestone 4 / P2-4.2).

Correlates post-publication metrics in `analytics` with `publications`,
`story_specs`, and `content_jobs` (posting hour/weekday in local timezone,
duration brackets, hook / visual_hook_banner, technical domain, platform),
persists learned strategy guidelines in `agent_metadata`, generates weekly
Telegram digests, and injects feedback rules into future prompts.
"""

from __future__ import annotations

import html
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiosqlite
from pydantic import BaseModel, Field

from src.config import Settings
from src.database.models import init_database, run_phase2_migration, run_v2_migration
from src.logger import get_logger
from src.scheduler.publish_scheduler import UTC_FMT, _get_zone, _parse_utc_iso

logger = get_logger(__name__)

OPTIMIZER_CACHE_KEY = "strategy_optimizer_latest"
WEEKLY_DIGEST_KEY = "weekly_digest_last_sent_week"


class OptimizerLLMSynthesis(BaseModel):
    """Structured creative recommendations synthesized from analytics metrics."""

    summary: str = Field(description="1-2 sentence high-level takeaway anchored in the numbers.")
    rules: list[str] = Field(
        default_factory=list,
        description="3-5 concrete, metric-backed content/hook/timing rules for upcoming posts.",
    )


class PerformanceReport(BaseModel):
    """Aggregated analytics and strategy recommendations across platforms."""

    generated_at_utc: str
    timezone: str
    total_publications: int = 0
    measured_publications: int = 0
    total_views: int = 0
    total_engagements: int = 0
    avg_engagement_rate: float = 0.0
    platform_breakdown: dict[str, dict[str, Any]] = Field(default_factory=dict)
    best_posting_slots: list[dict[str, Any]] = Field(default_factory=list)
    best_duration_bucket: Optional[str] = None
    top_posts: list[dict[str, Any]] = Field(default_factory=list)
    rules: list[str] = Field(default_factory=list)
    llm_summary: Optional[str] = None


def _duration_bucket(seconds: float | None) -> str:
    if not seconds or seconds <= 0:
        return "unknown"
    if seconds <= 25:
        return "short (<=25s)"
    if seconds <= 40:
        return "medium (26-40s)"
    if seconds <= 60:
        return "standard (41-60s)"
    return "long (>60s)"


def _get_agent_metadata_sync(db_path: Path, key: str) -> dict[str, Any] | None:
    if not db_path.exists():
        return None
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='agent_metadata'"
        )
        if not cur.fetchone():
            return None
        row = conn.execute(
            "SELECT value_json FROM agent_metadata WHERE key = ? LIMIT 1",
            (key,),
        ).fetchone()
        if not row:
            return None
        return json.loads(row[0])
    except Exception:
        return None
    finally:
        conn.close()


class StrategyOptimizerAgent:
    """
    Turns collected metrics into actionable timing, hook, and topic rules.
    """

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
        self.ensure_schema()
        now_str = datetime.now(timezone.utc).strftime(UTC_FMT)
        payload = json.dumps(value)
        async with aiosqlite.connect(str(self.db_path)) as db:
            await db.execute(
                """
                INSERT INTO agent_metadata (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, payload, now_str),
            )
            await db.commit()

    async def _get_metadata(self, key: str) -> Any:
        self.ensure_schema()
        async with aiosqlite.connect(str(self.db_path)) as db:
            cur = await db.execute(
                "SELECT value_json FROM agent_metadata WHERE key = ? LIMIT 1",
                (key,),
            )
            row = await cur.fetchone()
            return json.loads(row[0]) if row else None

    async def _load_joined_publications(self) -> list[dict[str, Any]]:
        """
        Load all publications joined with their latest `analytics` snapshot,
        latest `story_specs`, and `content_jobs` metadata.
        """
        self.ensure_schema()
        async with aiosqlite.connect(str(self.db_path)) as db:
            db.row_factory = aiosqlite.Row
            cur = await db.execute(
                """
                WITH latest_analytics AS (
                    SELECT a.*,
                           ROW_NUMBER() OVER (
                               PARTITION BY a.publication_id
                               ORDER BY a.id DESC
                           ) AS rn
                    FROM analytics a
                ),
                latest_specs AS (
                    SELECT s.*,
                           ROW_NUMBER() OVER (
                               PARTITION BY s.job_id
                               ORDER BY s.version DESC
                           ) AS rn
                    FROM story_specs s
                )
                SELECT p.id AS publication_id,
                       p.job_id,
                       p.platform,
                       p.platform_url,
                       p.title,
                       p.privacy_status,
                       p.published_at,
                       p.created_at,
                       la.id AS analytics_id,
                       la.views,
                       la.likes,
                       la.comments,
                       la.shares,
                       la.saves,
                       la.timestamp AS metrics_timestamp,
                       ls.topic,
                       ls.hook,
                       ls.editorial_angle,
                       ls.technical_domain,
                       ls.visual_hook_banner,
                       ls.target_output_duration,
                       j.video_duration_seconds
                FROM publications p
                LEFT JOIN latest_analytics la
                       ON la.publication_id = p.id AND la.rn = 1
                LEFT JOIN latest_specs ls
                       ON ls.job_id = p.job_id AND ls.rn = 1
                LEFT JOIN content_jobs j
                       ON j.id = p.job_id
                ORDER BY p.id DESC
                """
            )
            return [dict(r) for r in await cur.fetchall()]

    async def analyze_performance(self, use_llm: bool = True) -> PerformanceReport:
        """
        Compute aggregated performance correlations and persist the resulting
        `PerformanceReport` into `agent_metadata`.
        """
        rows = await self._load_joined_publications()
        tz_name = self.settings.scheduling.timezone
        zone = _get_zone(tz_name)
        now_utc_str = datetime.now(timezone.utc).strftime(UTC_FMT)

        measured = [r for r in rows if r["analytics_id"] is not None]
        platform_stats: dict[str, list[dict[str, Any]]] = defaultdict(list)
        slot_stats: dict[tuple[str, int], list[int]] = defaultdict(list)
        duration_stats: dict[str, list[int]] = defaultdict(list)

        total_views = 0
        total_engagements = 0
        enriched_measured: list[dict[str, Any]] = []

        for r in rows:
            plat = (r["platform"] or "unknown").lower()
            platform_stats.setdefault(plat, [])

        for r in measured:
            plat = (r["platform"] or "unknown").lower()
            views = int(r["views"] or 0)
            likes = int(r["likes"] or 0)
            comments = int(r["comments"] or 0)
            shares = int(r["shares"] or 0)
            saves = int(r["saves"] or 0)
            engagements = likes + comments + shares + saves
            eng_rate = (engagements / views) if views > 0 else 0.0

            total_views += views
            total_engagements += engagements

            pub_ts = r["published_at"] or r["created_at"]
            local_slot_label = "unknown"
            if pub_ts:
                try:
                    dt_local = _parse_utc_iso(str(pub_ts)).astimezone(zone)
                    day_name = dt_local.strftime("%a")
                    local_slot_label = f"{day_name} {dt_local.strftime('%H:%M')}"
                    slot_stats[(day_name, dt_local.hour)].append(views)
                except Exception:
                    pass

            dur_sec = r["target_output_duration"] or r["video_duration_seconds"]
            dur_label = _duration_bucket(float(dur_sec) if dur_sec else None)
            if dur_label != "unknown":
                duration_stats[dur_label].append(views)

            item = {
                "publication_id": int(r["publication_id"]),
                "job_id": r["job_id"],
                "platform": plat,
                "title": r["title"] or r["topic"] or f"Job {r['job_id'][-8:]}",
                "topic": r["topic"],
                "hook": r["hook"],
                "visual_hook_banner": r["visual_hook_banner"],
                "technical_domain": r["technical_domain"],
                "duration_seconds": dur_sec,
                "duration_bucket": dur_label,
                "local_slot": local_slot_label,
                "views": views,
                "likes": likes,
                "comments": comments,
                "shares": shares,
                "saves": saves,
                "engagements": engagements,
                "engagement_rate": round(eng_rate, 4),
                "platform_url": r["platform_url"],
            }
            platform_stats[plat].append(item)
            enriched_measured.append(item)

        platform_breakdown: dict[str, dict[str, Any]] = {}
        for plat, items in platform_stats.items():
            total_posts_for_plat = sum(1 for r in rows if (r["platform"] or "").lower() == plat)
            if not items:
                platform_breakdown[plat] = {
                    "published_count": total_posts_for_plat,
                    "measured_count": 0,
                    "total_views": 0,
                    "avg_views": 0.0,
                    "avg_engagement_rate": 0.0,
                }
                continue
            p_views = sum(i["views"] for i in items)
            p_eng = sum(i["engagements"] for i in items)
            platform_breakdown[plat] = {
                "published_count": total_posts_for_plat,
                "measured_count": len(items),
                "total_views": p_views,
                "avg_views": round(p_views / len(items), 1),
                "avg_engagement_rate": round((p_eng / p_views) if p_views > 0 else 0.0, 4),
            }

        best_slots = sorted(
            [
                {
                    "day": day,
                    "hour": hour,
                    "label": f"{day} {hour:02d}:00",
                    "avg_views": round(sum(vals) / len(vals), 1),
                    "samples": len(vals),
                }
                for (day, hour), vals in slot_stats.items()
            ],
            key=lambda x: (x["avg_views"], x["samples"]),
            reverse=True,
        )[:3]

        best_duration_bucket = None
        if duration_stats:
            best_duration_bucket = max(
                duration_stats.items(),
                key=lambda kv: sum(kv[1]) / len(kv[1]),
            )[0]

        top_posts = sorted(
            enriched_measured,
            key=lambda x: (x["views"], x["engagements"]),
            reverse=True,
        )[:3]

        rules = self._derive_statistical_rules(
            enriched_measured=enriched_measured,
            best_slots=best_slots,
            best_duration_bucket=best_duration_bucket,
            top_posts=top_posts,
            tz_name=tz_name,
        )

        llm_summary: str | None = None
        min_samples = int(self.settings.analytics.min_samples_for_feedback)
        if use_llm and len(enriched_measured) >= min_samples:
            llm_out = await self._synthesize_with_llm(
                enriched_measured=enriched_measured,
                best_slots=best_slots,
                best_duration_bucket=best_duration_bucket,
                platform_breakdown=platform_breakdown,
            )
            if llm_out:
                llm_summary = llm_out.summary
                if llm_out.rules:
                    rules = llm_out.rules

        report = PerformanceReport(
            generated_at_utc=now_utc_str,
            timezone=tz_name,
            total_publications=len(rows),
            measured_publications=len(enriched_measured),
            total_views=total_views,
            total_engagements=total_engagements,
            avg_engagement_rate=round((total_engagements / total_views) if total_views > 0 else 0.0, 4),
            platform_breakdown=platform_breakdown,
            best_posting_slots=best_slots,
            best_duration_bucket=best_duration_bucket,
            top_posts=top_posts,
            rules=rules,
            llm_summary=llm_summary,
        )
        await self._set_metadata(OPTIMIZER_CACHE_KEY, report.model_dump())
        return report

    @staticmethod
    def _derive_statistical_rules(
        enriched_measured: list[dict[str, Any]],
        best_slots: list[dict[str, Any]],
        best_duration_bucket: str | None,
        top_posts: list[dict[str, Any]],
        tz_name: str,
    ) -> list[str]:
        if not enriched_measured:
            return []

        rules: list[str] = []
        if best_slots:
            top_slot = best_slots[0]
            rules.append(
                f"Best observed posting slot in {tz_name}: {top_slot['label']} "
                f"(avg {int(round(top_slot['avg_views'])):,} views across {top_slot['samples']} post(s))."
            )

        if best_duration_bucket:
            rules.append(f"Strongest performing video length bracket: {best_duration_bucket}.")

        if top_posts:
            winner = top_posts[0]
            banner = winner.get("visual_hook_banner")
            hook = winner.get("hook")
            details = f"title '{winner['title']}'"
            if banner:
                details += f" with top banner '{banner}'"
            elif hook:
                details += f" with hook '{str(hook)[:70]}'"
            rules.append(
                f"Top performer on {winner['platform'].upper()}: {details} "
                f"({winner['views']:,} views, {winner['engagement_rate'] * 100:.1f}% engagement)."
            )

        return rules

    async def _synthesize_with_llm(
        self,
        enriched_measured: list[dict[str, Any]],
        best_slots: list[dict[str, Any]],
        best_duration_bucket: str | None,
        platform_breakdown: dict[str, dict[str, Any]],
    ) -> OptimizerLLMSynthesis | None:
        try:
            from src.agents.llm_client import LLMClient

            client = LLMClient(self.settings)
            if not client.is_cloud and not self.settings.ollama_host:
                return None

            prompt_payload = {
                "platform_breakdown": platform_breakdown,
                "best_slots": best_slots,
                "best_duration_bucket": best_duration_bucket,
                "recent_posts": enriched_measured[:12],
            }
            system_prompt = (
                "You are a Performance Strategy Optimizer for a short-form tech video creator "
                "publishing to YouTube Shorts, LinkedIn Video, and TikTok. "
                "Analyze ONLY the supplied metrics JSON. Never invent numbers. "
                "Return 3-5 concrete, testable rules covering hook/banner framing, topic selection, "
                "video length, and posting schedule."
            )
            user_prompt = (
                "Summarize the key takeaways and produce 3-5 strategic rules from this analytics snapshot:\n"
                f"{json.dumps(prompt_payload, indent=2)}"
            )
            return await client.generate_structured(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_model=OptimizerLLMSynthesis,
            )
        except Exception as exc:
            logger.warning(f"[StrategyOptimizer] Optional LLM synthesis skipped: {exc}")
            return None

    async def get_prompt_feedback_block_async(self, platform: str | None = None) -> str:
        """
        Return formatted `PERFORMANCE LEARNINGS` text for Editorial / Caption prompt
        injection when enabled and sufficient samples have been measured.
        """
        cfg = self.settings.analytics
        if not cfg.enabled or not cfg.inject_learnings_into_prompts:
            return ""

        cached = await self._get_metadata(OPTIMIZER_CACHE_KEY)
        if cached:
            report = PerformanceReport(**cached)
        else:
            report = await self.analyze_performance(use_llm=False)

        return self._format_feedback_block(report, cfg.min_samples_for_feedback, platform=platform)

    def get_prompt_feedback_block(self, platform: str | None = None) -> str:
        """Synchronous helper reading cached optimizer learnings from SQLite."""
        cfg = self.settings.analytics
        if not cfg.enabled or not cfg.inject_learnings_into_prompts:
            return ""

        cached = _get_agent_metadata_sync(self.db_path, OPTIMIZER_CACHE_KEY)
        if not cached:
            return ""
        try:
            report = PerformanceReport(**cached)
        except Exception:
            return ""
        return self._format_feedback_block(report, cfg.min_samples_for_feedback, platform=platform)

    @staticmethod
    def _format_feedback_block(
        report: PerformanceReport,
        min_samples: int,
        platform: str | None = None,
    ) -> str:
        if report.measured_publications < min_samples or not report.rules:
            return ""

        header = "PERFORMANCE LEARNINGS FROM PREVIOUS POSTS (directional guidance only — stay strictly faithful to source facts):"
        lines = [header]
        for rule in report.rules[:4]:
            lines.append(f"- {rule}")
        if report.best_duration_bucket:
            lines.append(f"- Historic top duration bracket: {report.best_duration_bucket}")
        if platform and platform.lower() in report.platform_breakdown:
            pstats = report.platform_breakdown[platform.lower()]
            if pstats.get("measured_count"):
                lines.append(
                    f"- {platform.upper()} avg across {pstats['measured_count']} post(s): "
                    f"{int(round(pstats['avg_views'])):,} views"
                )
        return "\n".join(lines)

    @staticmethod
    def format_telegram_digest(report: PerformanceReport) -> str:
        """Render a clean HTML Telegram digest of performance and optimizer rules."""
        lines = [
            "📈 <b>Analytics & Strategy Digest</b>",
            f"🕒 <i>Timezone: {html.escape(report.timezone)}</i>",
            "",
            f"• <b>Published posts tracked:</b> {report.total_publications} "
            f"({report.measured_publications} with metrics)",
            f"• <b>Total views / impressions:</b> {report.total_views:,}",
            f"• <b>Avg engagement rate:</b> {report.avg_engagement_rate * 100:.2f}%",
        ]

        if report.platform_breakdown:
            lines.append("\n<b>Platform Breakdown</b>")
            for plat in ("youtube", "linkedin", "tiktok"):
                stats = report.platform_breakdown.get(plat)
                if not stats:
                    continue
                lines.append(
                    f"• <b>{html.escape(plat.upper())}:</b> "
                    f"{stats['published_count']} posts | "
                    f"{stats['total_views']:,} views "
                    f"(avg {int(round(stats['avg_views'])):,})"
                )

        if report.top_posts:
            lines.append("\n<b>Top Performers</b>")
            for post in report.top_posts[:3]:
                title = html.escape(str(post["title"])[:65])
                plat = html.escape(str(post["platform"]).upper())
                lines.append(
                    f"🏆 <b>[{plat}]</b> {title}\n"
                    f"   👁 {post['views']:,} | ❤️ {post['likes']:,} | 💬 {post['comments']:,} "
                    f"({html.escape(str(post['local_slot']))})"
                )

        if report.best_posting_slots:
            slots_str = ", ".join(
                f"{html.escape(s['label'])} ({int(round(s['avg_views'])):,} avg)"
                for s in report.best_posting_slots[:2]
            )
            lines.append(f"\n⏰ <b>Best Posting Windows:</b> {slots_str}")

        if report.llm_summary:
            lines.append(f"\n🧠 <b>Optimizer Summary:</b> {html.escape(report.llm_summary)}")

        if report.rules:
            lines.append("\n<b>Strategic Rules Applied to Future Drafts</b>")
            for r in report.rules[:5]:
                lines.append(f"• {html.escape(r)}")
        elif report.measured_publications == 0:
            lines.append(
                "\n<i>No metrics captured yet. Use /logstats after publishing on LinkedIn "
                "or wait for automatic YouTube checkpoints (T+6h, T+24h, T+72h, T+7d).</i>"
            )

        return "\n".join(lines)

    async def maybe_send_weekly_digest(
        self,
        bot: Any = None,
        now_utc: Optional[datetime] = None,
    ) -> bool:
        """
        Send the automated weekly digest once per ISO week when the local day/hour matches
        configuration. Returns True if a digest was sent.
        """
        cfg = self.settings.analytics
        if not cfg.enabled or not cfg.weekly_digest_enabled or bot is None:
            return False

        now_dt = now_utc or datetime.now(timezone.utc)
        local_dt = now_dt.astimezone(_get_zone(self.settings.scheduling.timezone))
        if local_dt.weekday() != int(cfg.weekly_digest_day):
            return False
        if local_dt.hour < int(cfg.weekly_digest_hour):
            return False

        iso_year, iso_week, _ = local_dt.isocalendar()
        week_key = f"{iso_year}-W{iso_week:02d}"
        last_sent = await self._get_metadata(WEEKLY_DIGEST_KEY)
        if last_sent == week_key:
            return False

        report = await self.analyze_performance(use_llm=True)
        digest_html = self.format_telegram_digest(report)

        recipients = list(getattr(self.settings, "authorized_user_ids", []) or [])
        if not recipients:
            return False

        for chat_id in recipients:
            try:
                await bot.send_message(
                    chat_id=chat_id,
                    text=digest_html,
                    parse_mode="HTML",
                    disable_web_page_preview=True,
                )
            except Exception as exc:
                logger.warning(f"[StrategyOptimizer] Failed to deliver weekly digest to {chat_id}: {exc}")

        await self._set_metadata(WEEKLY_DIGEST_KEY, week_key)
        logger.info(f"[StrategyOptimizer] Delivered weekly digest for {week_key}")
        return True
