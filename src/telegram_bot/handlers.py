"""
Telegram bot handlers for Tech Content Agent.

This module contains the functions that respond to user commands and messages.
"""

from __future__ import annotations

import asyncio
import html
from telegram import Update
from telegram.ext import ContextTypes

from src.logger import get_logger, set_correlation_id

logger = get_logger(__name__)


_WAITING_STATE_KEYS = (
    "active_fallback_job",
    "fallback_needs",
    "waiting_for_revision",
    "waiting_for_insight",
    "waiting_for_schedule_time",
    "waiting_for_narration_end",
    "waiting_for_linkedin_metrics",
    "waiting_for_first_comment",
    "waiting_for_broll",
)


def clear_waiting_states(user_data: dict, keep: str | None = None) -> None:
    """Clear active conversational input states so replies never route to stale flows."""
    for key in _WAITING_STATE_KEYS:
        if key != keep:
            user_data.pop(key, None)
    if keep != "active_fallback_job":
        user_data.pop("fallback_needs", None)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handle the /start command.
    
    This is the first thing that runs when a user starts a chat with the bot.
    We check if the user is authorized before responding.
    """
    # 1. We create a unique correlation ID for this interaction so we can track it in logs
    set_correlation_id(f"start-{update.effective_user.id}")
    
    # 2. Extract the user ID from the incoming update
    user_id = update.effective_user.id
    logger.info(f"Received /start from user {user_id}")

    # 3. Check authorization (we pull authorized users from bot_data which we set in bot.py)
    authorized_users: list[int] = context.bot_data.get("authorized_users", [])
    
    if user_id not in authorized_users:
        logger.warning(f"Unauthorized access attempt by {user_id}")
        await update.message.reply_text("⛔ Sorry, you are not authorized to use this bot.")
        return

    # 4. If authorized, greet the user
    welcome_message = (
        "👋 Welcome to Tech Content Agent!\n\n"
        "I am your personal AI video production & publishing assistant.\n"
        "Paste a link from Facebook, Instagram, LinkedIn, TikTok, or YouTube to start.\n"
        "Commands: /status · /history · /queue · /analytics · /logstats · /scout · /cancel"
    )
    await update.message.reply_text(welcome_message)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handle regular text messages (URLs or fallback captions).
    """
    user_id = update.effective_user.id
    authorized_users: list[int] = context.bot_data.get("authorized_users", [])
    settings = context.bot_data.get("settings")
    
    if user_id not in authorized_users:
        return  # Silently ignore unauthorized users

    text = (update.message.text or "").strip()
    logger.info(f"Received message from {user_id}: {text}")
    
    # We need the job manager to interact with the database
    from src.telegram_bot.job_manager import JobManager
    from src.state.machine import JobState
    from src.adapters.router import router
    from src.logger import set_correlation_id
    import uuid
    
    job_manager = JobManager(settings)

    # Check if user is submitting a corrected official URL or custom first comment FIRST
    # (otherwise pasting https://company.com/product would trigger new-video ingestion).
    if fc_target := context.user_data.get("waiting_for_first_comment"):
        job_fc, plat_fc, mode_fc = fc_target
        caption = context.user_data.get(f"caption_{plat_fc}_{job_fc}")
        if not caption:
            context.user_data.pop("waiting_for_first_comment", None)
            await update.message.reply_text("⚠️ Session expired for that caption. Please select the platform again.")
            return

        if mode_fc == "link_only":
            from src.agents.publishers import replace_link_in_first_comment

            try:
                updated_fc = replace_link_in_first_comment(
                    getattr(caption, "first_comment", None),
                    new_url=text,
                    org_or_product=getattr(caption, "title", None),
                )
            except ValueError as err:
                await update.message.reply_text(
                    f"⚠️ {html.escape(str(err))}\n<i>(Paste the official https://... URL, or send /cancel to abort.)</i>",
                    parse_mode="HTML",
                )
                return
        else:
            updated_fc = text.strip()
            if not updated_fc:
                await update.message.reply_text("⚠️ First comment cannot be empty (or send /cancel).")
                return

        caption.first_comment = updated_fc
        context.user_data[f"caption_{plat_fc}_{job_fc}"] = caption
        context.user_data[f"fc_status_{plat_fc}_{job_fc}"] = "approved"
        context.user_data.pop("waiting_for_first_comment", None)

        preview_html, reply_markup = await render_caption_review_message(
            plat_fc,
            job_fc,
            caption,
            settings,
            fc_status="approved",
        )
        await update.message.reply_text(
            preview_html,
            parse_mode="HTML",
            reply_markup=reply_markup,
            disable_web_page_preview=True,
        )
        return

    # Check if it looks like a URL
    if text.startswith("http://") or text.startswith("https://"):
        # Clear any dangling conversational states so they don't intercept future messages
        clear_waiting_states(context.user_data)
        
        await update.message.reply_text(f"🔍 Analyzing URL...\n{text}")
        
        try:
            # 1. Identify the platform
            adapter = router.get_adapter(text)
            
            # 2. Create a unique correlation ID and set it for the logger
            correlation_id = f"job-{uuid.uuid4().hex[:8]}"
            set_correlation_id(correlation_id)
            
            # 3. Create the job in the database (State: RECEIVED)
            job_id = await job_manager.create_job_from_url(
                url=text,
                platform=adapter.platform_name,
                telegram_chat_id=update.effective_chat.id,
                telegram_message_id=update.message.message_id,
                correlation_id=correlation_id
            )
            
            await update.message.reply_text(f"✅ Job Created: `{job_id[-8:]}`\nExtracting metadata...", parse_mode="Markdown")
            
            # 3. Transition to INGESTING
            await job_manager.update_job_state(job_id, JobState.INGESTING)
            
            # 4. Extract the data
            metadata = await adapter.extract(text)
            
            # If the platform returned empty data (like Instagram sometimes does)
            if not metadata.title and not metadata.caption and not metadata.media:
                raise ValueError("Platform returned empty metadata. Anti-bot protection likely active.")
            
            # 5. Save the data and transition to SOURCE_READY
            await job_manager.save_extracted_metadata(job_id, metadata)
            await job_manager.update_job_state(job_id, JobState.SOURCE_READY)

            dur_hints = [
                float(m.duration_seconds)
                for m in (metadata.media or [])
                if getattr(m, "duration_seconds", None)
            ]
            if dur_hints:
                context.user_data[f"duration_hint_{job_id}"] = dur_hints[0]
            
            # 6. Report back to the user
            import html
            len_line = f"<b>Length:</b> ~{dur_hints[0]:.0f}s\n" if dur_hints else ""
            response = (
                f"📝 <b>Extraction Successful</b>\n\n"
                f"<b>Title:</b> {html.escape(metadata.title or 'N/A')}\n"
                f"<b>Author:</b> {html.escape(metadata.author or 'N/A')}\n"
                f"{len_line}"
                f"<b>Media found:</b> {len(metadata.media)} item(s)\n\n"
                f"<b>What should we say about this video?</b>\n"
                f"<i>(Provide your insights, angle, or focus below. Or type 'skip' to auto-generate)</i>"
            )
            await update.message.reply_text(response, parse_mode="HTML")
            
            # 7. Pause and wait for insight
            context.user_data["waiting_for_insight"] = job_id
            
        except ValueError as e:
            # 7. FAILURE PATH: Transition to NEEDS_USER_INPUT (Manual Fallback)
            if 'job_id' not in locals():
                import uuid
                correlation_id = f"job-{uuid.uuid4().hex[:8]}"
                set_correlation_id(correlation_id)
                job_id = await job_manager.create_job_from_url(
                    url=text,
                    platform="unknown",
                    telegram_chat_id=update.effective_chat.id,
                    telegram_message_id=update.message.message_id,
                    correlation_id=correlation_id
                )
                
            await job_manager.update_job_state(job_id, JobState.NEEDS_USER_INPUT, error_msg=str(e))
            
            # Remember this job in the user's conversational state
            context.user_data["active_fallback_job"] = job_id
            context.user_data["fallback_needs"] = {"caption": True, "video": True}
            
            safe_error_msg = str(e).replace('*', '').replace('_', '\\_').replace('`', '')
            await update.message.reply_text(
                f"❌ **Extraction Failed**\n\n"
                f"The platform blocked our request or the URL is invalid.\n"
                f"Error: {safe_error_msg}\n\n"
                f"⚠️ **MANUAL FALLBACK REQUIRED**\n"
                f"Please reply to this message with the **caption text**, "
                f"and then upload the **video** directly to this chat.",
                parse_mode="Markdown"
            )
        except Exception as e:
            logger.exception("Unexpected error during extraction")
            if 'job_id' in locals():
                await job_manager.update_job_state(job_id, JobState.FAILED_RETRYABLE, error_msg=str(e))
            await update.message.reply_text("❌ An unexpected error occurred while processing the URL.")
    else:
        # Check if they are providing manual fallback caption
        active_job = context.user_data.get("active_fallback_job")
        needs = context.user_data.get("fallback_needs", {})
        
        if active_job and needs.get("caption"):
            await job_manager.save_fallback_metadata(active_job, caption=text)
            needs["caption"] = False
            
            if not needs.get("video"):
                # Both received, move to next state
                await job_manager.update_job_state(active_job, JobState.SOURCE_READY)
                context.user_data.pop("active_fallback_job")
                context.user_data.pop(f"pending_insight_{active_job}", None)
                await update.message.reply_text("✅ Caption and Video received! Transitioning to SOURCE_READY.")

                # Ask about ending outro/logo trim BEFORE downloading & timing narration
                await ask_narration_end_timing(
                    update.effective_chat.id,
                    context,
                    active_job,
                    duration_hint=context.user_data.get(f"duration_hint_{active_job}"),
                )
            else:
                await update.message.reply_text("✅ Caption saved. Now please upload the Video.")
        elif job_to_revise := context.user_data.get("waiting_for_revision"):
            # The user typed a revision request!
            # We pop it so they don't get stuck in revision state
            context.user_data.pop("waiting_for_revision")
            revision_target = context.user_data.pop("revision_target", "content")
            
            if revision_target == "caption":
                platform = context.user_data.pop("current_platform", "youtube")
                await process_caption_revision(update, context, job_to_revise, platform, text)
            else:
                await process_editorial_revision(update, context, job_to_revise, text)
        elif sched_target := context.user_data.get("waiting_for_schedule_time"):
            job_to_sched, sched_platform = sched_target
            from src.scheduler import parse_custom_schedule_time

            try:
                sched_utc, local_label = parse_custom_schedule_time(
                    text, settings.scheduling.timezone
                )
            except ValueError as err:
                await update.message.reply_text(
                    f"⚠️ {err}\n*(Or send /cancel to abort.)*",
                    parse_mode="Markdown",
                )
                return

            context.user_data.pop("waiting_for_schedule_time", None)
            await process_platform_schedule(
                update.effective_chat.id,
                context,
                job_to_sched,
                sched_platform,
                sched_utc,
                local_label,
            )
        elif job_for_end := context.user_data.get("waiting_for_narration_end"):
            try:
                trim_end_sec, stop_at_sec = parse_narration_end_input(text)
            except ValueError as err:
                await update.message.reply_text(
                    f"⚠️ {html.escape(str(err))}\n"
                    f"Examples: <code>55</code> (exact narration seconds), <code>0:55</code> (mm:ss), "
                    f"<code>-5</code> (stop 5s before end), or <code>0</code> (full video).",
                    parse_mode="HTML",
                )
                return

            context.user_data.pop("waiting_for_narration_end", None)
            insight = context.user_data.pop(f"pending_insight_{job_for_end}", None)
            await process_editorial_draft(
                update.effective_chat.id,
                context,
                job_for_end,
                user_insight=insight,
                trim_end_sec=trim_end_sec,
                stop_at_sec=stop_at_sec,
            )
        elif job_for_insight := context.user_data.get("waiting_for_insight"):
            # Store insight, then ask about outro/logo trim before downloading video
            context.user_data.pop("waiting_for_insight")
            insight = None if text.strip().lower() == "skip" else text.strip()
            context.user_data[f"pending_insight_{job_for_insight}"] = insight
            await ask_narration_end_timing(
                update.effective_chat.id,
                context,
                job_for_insight,
                duration_hint=context.user_data.get(f"duration_hint_{job_for_insight}"),
            )
        elif li_target := context.user_data.get("waiting_for_linkedin_metrics"):
            pub_id, task_id = li_target
            from src.analytics import AnalyticsCollector

            collector = AnalyticsCollector(settings)
            try:
                metrics = await collector.record_manual_linkedin_metrics(
                    publication_id=pub_id,
                    raw_reply=text,
                    task_id=task_id,
                )
            except ValueError as err:
                await update.message.reply_text(
                    f"⚠️ {html.escape(str(err))}\n<i>(Or send /cancel to abort.)</i>",
                    parse_mode="HTML",
                )
                return

            context.user_data.pop("waiting_for_linkedin_metrics", None)
            await update.message.reply_text(
                _format_saved_linkedin_metrics_html(pub_id, metrics),
                parse_mode="HTML",
            )
        else:
            await update.message.reply_text("I only understand URLs right now. Please paste a link!")


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle video or photo uploads for multi-clip B-roll or manual fallback flow."""
    user_id = update.effective_user.id
    authorized_users: list[int] = context.bot_data.get("authorized_users", [])
    
    if user_id not in authorized_users:
        return

    # 1. Check multi-clip B-roll collection mode first
    if broll_job := context.user_data.get("waiting_for_broll"):
        settings = context.bot_data.get("settings")
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        from src.telegram_bot.job_manager import JobManager

        if getattr(update.message, "video", None):
            file_id = update.message.video.file_id
            mtype = "video"
        elif getattr(update.message, "document", None):
            file_id = update.message.document.file_id
            mtype = "video"
        elif getattr(update.message, "photo", None):
            file_id = update.message.photo[-1].file_id
            mtype = "image"
        else:
            return

        refs = list(context.user_data.get(f"broll_refs_{broll_job}") or [])
        # Keep any pre-generated title card only if user adds secondary B-roll after it,
        # or append cleanly up to 4 clips.
        refs.append({"url": f"telegram://{file_id}", "type": mtype})
        context.user_data[f"broll_refs_{broll_job}"] = refs
        await JobManager(settings).save_broll_media_refs(broll_job, refs)

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton(f"✅ Done ({len(refs)} clip(s)) — Draft Script", callback_data=f"brolldone_{broll_job}")]
        ])
        await update.message.reply_text(
            f"🎞️ Added {mtype} clip #{len(refs)}. Send another clip/photo (up to 4 total) or tap Done below.",
            reply_markup=keyboard,
        )
        return

    active_job = context.user_data.get("active_fallback_job")
    needs = context.user_data.get("fallback_needs", {})
    
    if not active_job:
        await update.message.reply_text("I received media, but I wasn't expecting it. Please paste a URL or use /scout first!")
        return

    if not getattr(update.message, "video", None) and not getattr(update.message, "document", None):
        await update.message.reply_text("Please send a video file for manual fallback.")
        return
        
    if needs.get("video"):
        # The file_id is a unique identifier on Telegram's servers that we can use to download it later
        file_id = update.message.video.file_id
        if getattr(update.message.video, "duration", None):
            context.user_data[f"duration_hint_{active_job}"] = float(update.message.video.duration)
        logger.info(f"Received fallback video for Job {active_job}. File ID: {file_id}")
        
        settings = context.bot_data.get("settings")
        from src.telegram_bot.job_manager import JobManager
        from src.state.machine import JobState
        
        job_manager = JobManager(settings)
        await job_manager.save_fallback_metadata(active_job, media_file_id=file_id)
        needs["video"] = False
        
        if not needs.get("caption"):
            await job_manager.update_job_state(active_job, JobState.SOURCE_READY)
            context.user_data.pop("active_fallback_job")
            context.user_data.pop(f"pending_insight_{active_job}", None)
            await update.message.reply_text("✅ Video and Caption received! Transitioning to SOURCE_READY.")

            # Ask about ending outro/logo trim BEFORE downloading & timing narration
            await ask_narration_end_timing(
                update.effective_chat.id,
                context,
                active_job,
                duration_hint=context.user_data.get(f"duration_hint_{active_job}"),
            )
        else:
            await update.message.reply_text("✅ Video saved. Now please paste the Caption text.")


async def status_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Check the status of the most recent job."""
    settings = context.bot_data.get("settings")
    
    import aiosqlite
    async with aiosqlite.connect(settings.paths.db_file) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT id, source_platform, current_state FROM content_jobs ORDER BY created_at DESC LIMIT 1"
        )
        job = await cursor.fetchone()
        
        if job:
            await update.message.reply_text(
                f"📊 **Recent Job Status**\n\n"
                f"**ID:** `{job['id'][-8:]}`\n"
                f"**Platform:** {job['source_platform'].upper()}\n"
                f"**State:** `{job['current_state']}`",
                parse_mode="Markdown"
            )
        else:
            await update.message.reply_text("No jobs found in the database yet.")


async def history_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """List the last 5 jobs."""
    settings = context.bot_data.get("settings")
    
    import aiosqlite
    async with aiosqlite.connect(settings.paths.db_file) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT id, source_platform, current_state FROM content_jobs ORDER BY created_at DESC LIMIT 5"
        )
        jobs = await cursor.fetchall()
        
        if jobs:
            text = "📜 **Recent History**\n\n"
            for j in jobs:
                text += f"• `{j['id'][-8:]}` | {j['source_platform'].upper()} | `{j['current_state']}`\n"
            await update.message.reply_text(text, parse_mode="Markdown")
        else:
            await update.message.reply_text("No history found.")


async def cancel_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Cancel any active conversational states (manual fallback, insight, or scheduling)."""
    active_job = context.user_data.pop("active_fallback_job", None)
    context.user_data.pop("fallback_needs", None)
    sched_pending = context.user_data.pop("waiting_for_schedule_time", None)
    end_pending = context.user_data.pop("waiting_for_narration_end", None)
    li_metrics_pending = context.user_data.pop("waiting_for_linkedin_metrics", None)
    fc_pending = context.user_data.pop("waiting_for_first_comment", None)
    rev_pending = context.user_data.pop("waiting_for_revision", None)
    broll_pending = context.user_data.pop("waiting_for_broll", None)

    if active_job:
        settings = context.bot_data.get("settings")
        from src.telegram_bot.job_manager import JobManager
        from src.state.machine import JobState

        job_manager = JobManager(settings)
        await job_manager.update_job_state(active_job, JobState.FAILED_RETRYABLE, error_msg="Cancelled by user")

        await update.message.reply_text(f"🚫 Cancelled manual fallback for job `{active_job[-8:]}`.", parse_mode="Markdown")
    elif sched_pending:
        await update.message.reply_text("🚫 Cancelled custom schedule input.")
    elif end_pending:
        context.user_data.pop(f"pending_insight_{end_pending}", None)
        await update.message.reply_text("🚫 Cancelled narration timing selection.")
    elif li_metrics_pending:
        await update.message.reply_text("🚫 Cancelled LinkedIn metrics entry.")
    elif fc_pending:
        await update.message.reply_text("🚫 Cancelled first comment editing.")
    elif rev_pending:
        await update.message.reply_text("🚫 Cancelled revision input.")
    elif broll_pending:
        await update.message.reply_text("🚫 Cancelled B-roll clip upload.")
    else:
        await update.message.reply_text("Nothing to cancel right now!")


async def queue_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Show upcoming scheduled posts with inline Cancel buttons."""
    user_id = update.effective_user.id
    authorized_users: list[int] = context.bot_data.get("authorized_users", [])
    if user_id not in authorized_users:
        return

    settings = context.bot_data.get("settings")
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    from src.scheduler import PublishScheduler

    scheduler = PublishScheduler(settings)
    items = await scheduler.list_upcoming()
    if not items:
        await update.message.reply_text("📭 Your publish queue is currently empty.")
        return

    lines = ["📅 <b>Scheduled Publish Queue</b>\n"]
    buttons: list[list[InlineKeyboardButton]] = []
    for item in items:
        mode_tag = "YouTube native" if item["mode"] == "youtube_native" else "Local queue"
        lines.append(
            f"• <b>#{item['id']}</b> | <b>{html.escape(item['platform'].upper())}</b> "
            f"| Job <code>{html.escape(item['job_id'][-8:])}</code>\n"
            f"   ⏰ {html.escape(item.get('local_display') or item['scheduled_at_utc'])} <i>({mode_tag})</i>"
        )
        if item["status"] in ("queued", "scheduled_native"):
            buttons.append([
                InlineKeyboardButton(
                    f"❌ Cancel #{item['id']} ({item['platform'].upper()})",
                    callback_data=f"cancel-sched_{item['id']}",
                )
            ])

    await update.message.reply_text(
        "\n".join(lines),
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(buttons) if buttons else None,
    )


async def build_analytics_response(
    settings,
    use_llm: bool = False,
    header_note: str | None = None,
):
    """Build the formatted analytics digest HTML and action buttons cleanly."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    from src.analytics import AnalyticsCollector
    from src.agents.optimizer import StrategyOptimizerAgent

    collector = AnalyticsCollector(settings)
    await collector.backfill_from_scheduled_posts()
    optimizer = StrategyOptimizerAgent(settings)
    report = await optimizer.analyze_performance(use_llm=use_llm)
    digest_html = optimizer.format_telegram_digest(report)
    if header_note:
        digest_html = f"{header_note}\n\n{digest_html}"

    keyboard = InlineKeyboardMarkup([
        [
            InlineKeyboardButton("🔄 Sync YouTube Stats", callback_data="syncyt_0"),
            InlineKeyboardButton("📝 Log LinkedIn Stats", callback_data="listli_0"),
        ],
        [
            InlineKeyboardButton("🧠 Refresh AI Insights", callback_data="aiopt_0"),
        ],
    ])
    return digest_html, keyboard


async def analytics_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Display post-publication analytics and learned optimization rules."""
    user_id = update.effective_user.id
    authorized_users: list[int] = context.bot_data.get("authorized_users", [])
    if user_id not in authorized_users:
        return

    settings = context.bot_data.get("settings")
    digest_html, keyboard = await build_analytics_response(settings, use_llm=False)
    await update.message.reply_text(
        digest_html,
        parse_mode="HTML",
        reply_markup=keyboard,
        disable_web_page_preview=True,
    )


def _format_saved_linkedin_metrics_html(pub_id: int, metrics: dict) -> str:
    """Format confirmation HTML after saving manual LinkedIn post statistics."""
    return (
        f"✅ <b>Saved LinkedIn Metrics</b> (#{pub_id} — {html.escape(metrics['title'][:70])})\n"
        f"👁 Impressions: <code>{metrics['views']:,}</code> | "
        f"👍 Reactions: <code>{metrics['likes']:,}</code> | "
        f"💬 Comments: <code>{metrics['comments']:,}</code>\n\n"
        f"Use /analytics anytime to view insights & optimization rules."
    )


async def build_logstats_prompt_payload(settings, user_data: dict, limit: int = 5):
    """Build the `/logstats` post picker HTML and inline keyboard."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    from src.analytics import AnalyticsCollector

    collector = AnalyticsCollector(settings)
    await collector.backfill_from_scheduled_posts()
    pubs = await collector.get_recent_linkedin_publications(limit=limit)
    if not pubs:
        return None, None

    latest = pubs[0]
    clear_waiting_states(user_data, keep="waiting_for_linkedin_metrics")
    user_data["waiting_for_linkedin_metrics"] = (int(latest["id"]), None)
    buttons = [
        [
            InlineKeyboardButton(
                f"📝 #{p['id']} — {(p.get('title') or p['job_id'][-8:])[:42]}",
                callback_data=f"logstats-{p['id']}_0",
            )
        ]
        for p in pubs
    ]
    msg = (
        "📊 <b>Log LinkedIn Metrics</b>\n\n"
        f"Reply with <code>impressions reactions comments</code> (e.g. <code>40000 320 28</code>) "
        f"to update your latest post (<b>#{latest['id']}</b>), or pick a specific post below:"
    )
    return msg, InlineKeyboardMarkup(buttons)


async def logstats_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Log manual LinkedIn impressions/reactions/comments for recent posts."""
    user_id = update.effective_user.id
    authorized_users: list[int] = context.bot_data.get("authorized_users", [])
    if user_id not in authorized_users:
        return

    settings = context.bot_data.get("settings")
    from src.analytics import AnalyticsCollector

    collector = AnalyticsCollector(settings)
    await collector.backfill_from_scheduled_posts()
    pubs = await collector.get_recent_linkedin_publications(limit=5)
    if not pubs:
        await update.message.reply_text("📭 No published LinkedIn posts found yet.")
        return

    raw_args = " ".join(context.args or []).strip()
    if raw_args:
        latest = pubs[0]
        try:
            metrics = await collector.record_manual_linkedin_metrics(
                publication_id=int(latest["id"]),
                raw_reply=raw_args,
            )
            await update.message.reply_text(
                _format_saved_linkedin_metrics_html(int(latest["id"]), metrics),
                parse_mode="HTML",
            )
            return
        except ValueError as err:
            await update.message.reply_text(f"⚠️ {html.escape(str(err))}", parse_mode="HTML")
            return

    msg, keyboard = await build_logstats_prompt_payload(settings, context.user_data, limit=5)
    await update.message.reply_text(msg, parse_mode="HTML", reply_markup=keyboard)


async def scout_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Scan free robotics/tech feeds on demand and present top ranked video ideas."""
    user_id = update.effective_user.id
    authorized_users: list[int] = context.bot_data.get("authorized_users", [])
    if user_id not in authorized_users:
        return

    settings = context.bot_data.get("settings")
    from datetime import datetime
    from src.agents.scout import TrendScoutAgent
    from src.scheduler.publish_scheduler import _get_zone

    status_msg = await update.message.reply_text("🔭 Scanning robotics, arXiv, GitHub & tech feeds...")
    scout = TrendScoutAgent(settings)
    leads = await scout.scout_now()
    local_date = datetime.now(_get_zone(settings.scheduling.timezone)).strftime("%Y-%m-%d")
    digest_html, keyboard = scout.format_telegram_digest(leads, local_date)
    await status_msg.edit_text(
        digest_html,
        parse_mode="HTML",
        reply_markup=keyboard,
        disable_web_page_preview=True,
    )


async def restore_model_task(settings, original_model: str, delay_sec: float, bot, chat_id: int):
    """Wait for the rate limit to expire, then restore the original model."""
    logger.info(f"Scheduled model restore to {original_model} in {delay_sec} seconds")
    await asyncio.sleep(delay_sec)
    settings.llm_api.model = original_model
    try:
        await bot.send_message(
            chat_id=chat_id, 
            text=f"✅ **Rate Limit Cleared**\nSwitched back to primary model: `{original_model}`",
            parse_mode="Markdown"
        )
    except Exception as e:
        logger.error(f"Failed to send restore notification: {e}")

def parse_narration_end_input(raw_text: str) -> tuple[float, float | None]:
    """
    Parse user reply specifying exact narration time or ending outro/logo trim.

    Returns `(trim_end_sec, stop_at_sec)`:
    - `'0'`, `'full'`, `'skip'`, `'none'` -> `(0.0, None)`
    - `'55'`, `'55s'`, `'0:55'`, `'at 55s'`, `'@55'` -> `(0.0, 55.0)` (exact seconds)
    - `'-5'`, `'-5s'`, `'stop 5s before end'`, `'5s early'` -> `(5.0, None)` (trim before end)
    """
    import re

    cleaned = " ".join((raw_text or "").strip().lower().split())
    if not cleaned:
        raise ValueError("Please enter exact seconds (e.g. 55) or a negative trim (e.g. -5).")

    if cleaned in {"0", "0s", "0 sec", "full", "full video", "skip", "none", "no", "end"}:
        return 0.0, None

    # Explicit range like "0-55" or "0:00-0:55" -> stop at the end bound
    range_match = re.fullmatch(
        r"(?:\d{1,2}:\d{2}|\d+(?:\.\d+)?\s*s?)\s*(?:-|to)\s*(?:(\d{1,2}):(\d{2})|(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?)",
        cleaned,
    )
    if range_match:
        if range_match.group(1) is not None:
            total = int(range_match.group(1)) * 60 + int(range_match.group(2))
        else:
            total = float(range_match.group(3))
        if total <= 0:
            raise ValueError("End timestamp must be greater than 0.")
        return 0.0, float(total)

    # Exact mm:ss timestamp -> absolute stop_at_sec
    mmss = re.fullmatch(r"(\d{1,2}):(\d{2})", cleaned)
    if mmss:
        mins, secs = int(mmss.group(1)), int(mmss.group(2))
        total = mins * 60 + secs
        if total <= 0:
            raise ValueError("Timestamp must be greater than 0:00.")
        return 0.0, float(total)

    # Explicit `@55` / `at 55s` -> absolute stop_at_sec
    at_match = re.search(r"(?:^@|\bat\s+)(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?\b", cleaned)
    if at_match:
        val = float(at_match.group(1))
        if val <= 0:
            raise ValueError("Stop timestamp must be greater than 0 seconds.")
        return 0.0, val

    # Explicit negative number (e.g. "-5", "-5s") -> relative trim_end_sec
    neg_match = re.search(r"(?:^|\s)-\s*(\d+(?:\.\d+)?)", cleaned)
    if neg_match:
        return float(neg_match.group(1)), None

    num_match = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    if num_match:
        val = float(num_match.group(1))
        if val <= 0:
            return 0.0, None
        trim_keywords = ("before", "early", "trim", "cut", "outro", "logo", "minus")
        if any(kw in cleaned for kw in trim_keywords):
            return val, None
        # Plain positive number -> exact narration duration / stop time in seconds
        return 0.0, val

    raise ValueError(f"Could not parse '{raw_text}'.")


async def ask_narration_end_timing(
    chat_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    job_id: str,
    duration_hint: float | None = None,
) -> None:
    """Ask the user whether to trim an ending outro/logo window before downloading & timing narration."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup

    context.user_data["waiting_for_narration_end"] = job_id
    hint_line = (
        f"📏 <b>Detected video length:</b> ~{duration_hint:.0f}s\n\n"
        if duration_hint and duration_hint > 0
        else ""
    )
    keyboard = [
        [
            InlineKeyboardButton("🎬 Full Video (0s)", callback_data=f"trimend-0_{job_id}"),
            InlineKeyboardButton("✂️ -3s Outro", callback_data=f"trimend-3_{job_id}"),
            InlineKeyboardButton("✂️ -5s Outro", callback_data=f"trimend-5_{job_id}"),
        ],
        [
            InlineKeyboardButton("✂️ -8s Outro", callback_data=f"trimend-8_{job_id}"),
            InlineKeyboardButton("✂️ -10s Outro", callback_data=f"trimend-10_{job_id}"),
            InlineKeyboardButton("⌨️ Type Exact Time", callback_data=f"trimend-custom_{job_id}"),
        ],
    ]
    msg = (
        f"⏱️ <b>Narration Window (Logo / Outro Trim)</b>\n\n"
        f"{hint_line}"
        f"Does this video end with a creator logo or outro?\n"
        f"Choose when narration should stop so it never talks over the ending logo:\n\n"
        f"• Tap a preset or <b>Type Exact Time</b> below, <b>or</b>\n"
        f"• Reply right here with exact seconds (e.g. <code>55</code> or <code>0:55</code>) "
        f"or negative trim (e.g. <code>-5</code>)."
    )
    await context.bot.send_message(
        chat_id=chat_id,
        text=msg,
        parse_mode="HTML",
        reply_markup=InlineKeyboardMarkup(keyboard),
    )


async def process_editorial_draft(
    chat_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    job_id: str,
    user_insight: str = None,
    trim_end_sec: float = 0.0,
    stop_at_sec: float | None = None,
) -> None:
    """Helper function to trigger the Editorial Agent and send the draft to the user."""
    from src.agents.editorial import EditorialAgent
    from src.state.machine import JobState
    from src.telegram_bot.job_manager import JobManager
    from src.media.assets import AssetManager
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    
    settings = context.bot_data.get("settings")
    job_manager = JobManager(settings)
    editorial = EditorialAgent(settings)
    
    status_msg = await context.bot.send_message(
        chat_id=chat_id,
        text="⬇️ **Downloading source video to measure duration...**",
        parse_mode="Markdown",
    )
    
    try:
        # Step A: Download video FIRST so we know its actual duration
        asset_manager = AssetManager(settings, context)
        source_media_path, media_type = await asset_manager.fetch_source_media(job_id)
        
        # Cache the path in user_data so process_media_pipeline can reuse it (avoid re-download)
        context.user_data[f"source_media_{job_id}"] = (source_media_path, media_type)
        
        await status_msg.edit_text(
            "🔎 **Researching product details & drafting script...**",
            parse_mode="Markdown",
        )
        
        # Step B: Generate draft (duration-aware, honoring user's outro trim window)
        from src.agents.llm_client import RateLimitFallbackError
        try:
            spec = await editorial.generate_draft(
                job_id,
                user_insight=user_insight,
                video_path=source_media_path,
                trim_end_sec=trim_end_sec,
                stop_at_sec=stop_at_sec,
            )
        except RateLimitFallbackError as fallback_err:
            original_model = settings.llm_api.model
            settings.llm_api.model = fallback_err.fallback_model
            
            await status_msg.edit_text(
                f"⚠️ **Rate Limit Reached on `{original_model}`**\n\n"
                f"Falling back to `{fallback_err.fallback_model}` to process your request.\n"
                f"Will restore primary model in {int(fallback_err.wait_seconds)} seconds.",
                parse_mode="Markdown"
            )
            
            asyncio.create_task(
                restore_model_task(
                    settings, original_model, fallback_err.wait_seconds, context.bot, status_msg.chat_id
                )
            )
            
            # Retry generation with fallback model
            spec = await editorial.generate_draft(
                job_id,
                user_insight=user_insight,
                video_path=source_media_path,
                trim_end_sec=trim_end_sec,
                stop_at_sec=stop_at_sec,
            )
        
        # Transition state
        await job_manager.update_job_state(job_id, JobState.WAITING_CONTENT_APPROVAL)
        
        # Format draft for Telegram, including timing info
        narration = spec.narration
        trim_note = ""
        target_label = "target"
        if stop_at_sec is not None:
            trim_note = f" [stop @{stop_at_sec:g}s]"
            target_label = "max"
        elif trim_end_sec > 0:
            trim_note = f" [-{trim_end_sec:g}s outro]"
            target_label = "max"
        timing_line = ""
        if narration:
            status_emoji = "✅" if narration.timing_status == "PASS" else "⚠️"
            timing_line = (
                f"\n{status_emoji} <b>Timing:</b> {narration.word_count} words "
                f"≈ {narration.estimated_duration_seconds:.1f}s "
                f"({target_label}: {narration.target_duration_seconds:.1f}s{html.escape(trim_note)})"
            )
        
        attr = spec.attribution
        credit_line = ""
        if attr and attr.original_organization:
            credit_line = f"\n🏛️ <b>Credit:</b> {html.escape(attr.original_organization)} ({attr.confidence})"
        elif attr and attr.original_creator:
            credit_line = f"\n👤 <b>Credit:</b> {html.escape(attr.original_creator)} ({attr.confidence})"
        elif attr and attr.post_uploader:
            credit_line = f"\n📡 <b>Credit:</b> {html.escape(attr.post_uploader)} (curator)"

        research_line = ""
        if spec.research_report and spec.research_report.verified_facts:
            research_line = (
                f"\n🔎 <b>Web Research:</b> {len(spec.research_report.verified_facts)} verified fact(s) "
                f"({html.escape(spec.research_report.provider)})"
            )

        draft_text = f"📝 <b>DRAFT READY (Job: <code>{job_id[-8:]}</code>)</b>{timing_line}{credit_line}{research_line}\n\n"
        draft_text += f"<b>Topic:</b> {html.escape(spec.topic)}\n"
        draft_text += f"<b>Angle:</b> {html.escape(spec.editorial_angle)}\n"
        draft_text += f"<b>Hook:</b> {html.escape(spec.hook)}\n"
        if getattr(spec, "visual_hook_banner", None):
            draft_text += f"<b>Banner (0-2.5s):</b> <code>{html.escape(spec.visual_hook_banner)}</code>\n"
        draft_text += "\n"
        draft_text += "<b>🎬 Script:</b>\n"
        for seg in spec.script:
            draft_text += f"<i>{html.escape(seg.speaker)}:</i> {html.escape(seg.text)}\n"
            
        draft_text += "\n<b>Do you approve this draft?</b> (Or type your revisions below)"
        
        keyboard = [
            [
                InlineKeyboardButton("✅ Approve", callback_data=f"approve_{job_id}"),
                InlineKeyboardButton("✏️ Revise", callback_data=f"revise_{job_id}")
            ]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await status_msg.edit_text(draft_text, parse_mode="HTML", reply_markup=reply_markup)
        context.user_data["waiting_for_revision"] = job_id
        
    except Exception as e:
        logger.exception(f"Editorial Agent failed for Job {job_id}")
        await job_manager.update_job_state(job_id, JobState.FAILED_RETRYABLE, error_msg=str(e))
        error_text = str(e)
        if len(error_text) > 2000:
            error_text = error_text[:2000] + "... [truncated]"
        await status_msg.edit_text(f"❌ <b>Editorial Agent Failed</b>\n\nError: {html.escape(error_text)}", parse_mode="HTML")

async def process_editorial_revision(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    job_id: str,
    instructions: str,
) -> None:
    """Helper function to trigger a script revision."""
    from src.agents.editorial import EditorialAgent
    from src.state.machine import JobState
    from src.telegram_bot.job_manager import JobManager
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    
    settings = context.bot_data.get("settings")
    job_manager = JobManager(settings)
    editorial = EditorialAgent(settings)
    
    status_msg = await update.message.reply_text(
        "🤖 **Editorial Agent is rewriting the script...**", parse_mode="Markdown"
    )
    
    try:
        await job_manager.update_job_state(job_id, JobState.CONTENT_REVISION)
        from src.agents.llm_client import RateLimitFallbackError
        try:
            spec = await editorial.revise_draft(job_id, instructions)
        except RateLimitFallbackError as fallback_err:
            original_model = settings.llm_api.model
            settings.llm_api.model = fallback_err.fallback_model
            
            await status_msg.edit_text(
                f"⚠️ **Rate Limit Reached on `{original_model}`**\n\n"
                f"Falling back to `{fallback_err.fallback_model}` to process your request.\n"
                f"Will restore primary model in {int(fallback_err.wait_seconds)} seconds.",
                parse_mode="Markdown"
            )
            
            asyncio.create_task(
                restore_model_task(
                    settings, original_model, fallback_err.wait_seconds, context.bot, status_msg.chat_id
                )
            )
            
            # Retry generation with fallback model
            spec = await editorial.revise_draft(job_id, instructions)

        await job_manager.update_job_state(job_id, JobState.WAITING_CONTENT_APPROVAL)
        
        narration = spec.narration
        timing_line = ""
        if narration:
            status_emoji = "✅" if narration.timing_status == "PASS" else "⚠️"
            timing_line = (
                f"\n{status_emoji} <b>Timing:</b> {narration.word_count} words "
                f"≈ {narration.estimated_duration_seconds:.1f}s"
            )
        
        draft_text = f"📝 <b>REVISED DRAFT (Job: <code>{job_id[-8:]}</code>)</b>{timing_line}\n\n"
        draft_text += f"<b>Topic:</b> {html.escape(spec.topic)}\n"
        draft_text += f"<b>Angle:</b> {html.escape(spec.editorial_angle)}\n"
        draft_text += f"<b>Hook:</b> {html.escape(spec.hook)}\n"
        if getattr(spec, "visual_hook_banner", None):
            draft_text += f"<b>Banner (0-2.5s):</b> <code>{html.escape(spec.visual_hook_banner)}</code>\n"
        draft_text += "\n"
        draft_text += "<b>🎬 Script:</b>\n"
        for seg in spec.script:
            draft_text += f"<i>{html.escape(seg.speaker)}:</i> {html.escape(seg.text)}\n"
            
        draft_text += "\n<b>Do you approve this draft?</b> (Or type your revisions below)"
        
        keyboard = [
            [
                InlineKeyboardButton("✅ Approve", callback_data=f"approve_{job_id}"),
                InlineKeyboardButton("✏️ Revise", callback_data=f"revise_{job_id}")
            ]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        await status_msg.edit_text(draft_text, parse_mode="HTML", reply_markup=reply_markup)
        context.user_data["waiting_for_revision"] = job_id
        
    except Exception as e:
        logger.exception(f"Editorial Agent revision failed for Job {job_id}")
        await job_manager.update_job_state(job_id, JobState.FAILED_RETRYABLE, error_msg=str(e))
        error_text = str(e)
        if len(error_text) > 2000:
            error_text = error_text[:2000] + "... [truncated]"
        await status_msg.edit_text(
            f"❌ <b>Editorial Agent Revision Failed</b>\n\nError: {html.escape(error_text)}", parse_mode="HTML"
        )

async def process_audio_pipeline(
    chat_id: int, context: ContextTypes.DEFAULT_TYPE, job_id: str
) -> None:
    """Orchestrates the Audio Generation and Preview step."""
    from src.state.machine import JobState
    from src.telegram_bot.job_manager import JobManager
    from src.agents.editorial import EditorialAgent, calculate_loop_count
    from src.media.assets import AssetManager
    from src.media.tts import VoiceEngine
    from src.media.planner import ShotPlanner
    from src.media.renderer import VideoRenderer
    
    settings = context.bot_data.get("settings")
    job_manager = JobManager(settings)
    
    status_msg = await context.bot.send_message(
        chat_id=chat_id, 
        text="🎬 **Starting Media Pipeline...**\n\n⬇️ Fetching Assets...", 
        parse_mode="Markdown"
    )
    
    try:
        await job_manager.update_job_state(job_id, JobState.MEDIA_PLANNING)
        
        # 1. Reuse the pre-downloaded media if available, and gather any multi-clip B-roll
        asset_manager = AssetManager(settings, context)
        all_assets = await asset_manager.fetch_all_source_media(job_id, max_clips=4)
        cached = context.user_data.get(f"source_media_{job_id}")
        if len(all_assets) >= 2:
            source_media_path, media_type = all_assets[0]
        elif cached:
            source_media_path, media_type = cached
            logger.info(f"Reusing cached source media: {source_media_path}")
        elif all_assets:
            source_media_path, media_type = all_assets[0]
        else:
            source_media_path, media_type = await asset_manager.fetch_source_media(job_id)
        
        # 2. Get latest StorySpec (which now includes narration timing + loop_count)
        await status_msg.edit_text(
            "🎬 **Media Pipeline**\n\n🎙️ Generating AI Voiceover...", parse_mode="Markdown"
        )
        editorial = EditorialAgent(settings)
        spec, _, source_duration, target_output_duration, loop_count = (
            await editorial._get_story_spec_full(job_id)
        )
        if not spec:
            raise ValueError(f"No StorySpec found for Job {job_id}")
        
        # Resolve loop_count from DB or recalculate
        if not loop_count:
            loop_count = 1
        if not source_duration:
            source_duration = 0.0
            
        # 3. Generate TTS Audio
        voice_engine = VoiceEngine(settings)
        custom_voice = context.user_data.get(f"selected_voice_{job_id}")
        audio_results = await voice_engine.generate_audio(job_id, spec.script, custom_voice=custom_voice)
        
        # 4. Measure actual TTS duration and keep within user outro cutoff if set
        actual_tts_duration = sum(r.get("actual_duration_seconds", 0) for r in audio_results)
        raw_video_duration = await editorial._fetch_raw_video_duration(job_id)
        has_outro_cutoff = bool(
            raw_video_duration and source_duration and source_duration < raw_video_duration - 0.2
        )
        rate_note = ""
        if (
            has_outro_cutoff
            and actual_tts_duration > source_duration
            and actual_tts_duration <= source_duration * 1.20
        ):
            import math
            from pathlib import Path

            bump_pct = min(20, max(3, math.ceil((actual_tts_duration / source_duration - 1.0) * 100) + 2))
            old_paths = [r.get("audio_path") for r in audio_results if r.get("audio_path")]
            logger.info(
                f"TTS ({actual_tts_duration:.2f}s) exceeded outro cutoff ({source_duration:.2f}s); "
                f"re-synthesizing at rate=+{bump_pct}% to finish before logo."
            )
            audio_results = await voice_engine.generate_audio(
                job_id,
                spec.script,
                custom_voice=custom_voice,
                rate_override=f"+{bump_pct}%",
            )
            for p in old_paths:
                try:
                    Path(p).unlink(missing_ok=True)
                except OSError:
                    pass
            actual_tts_duration = sum(r.get("actual_duration_seconds", 0) for r in audio_results)
            rate_note = f" (auto +{bump_pct}% pace)"

        if target_output_duration:
            logger.info(
                f"TTS duration: {actual_tts_duration:.2f}s | Target: {target_output_duration:.2f}s"
            )
        
        # 5. Build Shot Plan
        await status_msg.edit_text(
            "🎬 **Media Pipeline**\n\n⏱️ Calculating Timestamps...", parse_mode="Markdown"
        )
        from src.media.planner import MediaClipSpec

        media_clips = [MediaClipSpec(path=p, media_type=t) for p, t in all_assets] if len(all_assets) >= 2 else []
        planner = ShotPlanner(settings)
        plan = await planner.build_plan(
            job_id, spec, audio_results, source_media_path, media_type,
            source_duration_sec=source_duration,
            loop_count=loop_count,
            media_clips=media_clips,
        )
        
        # 6. Build Audio Preview
        await status_msg.edit_text(
            "🎬 **Media Pipeline**\n\n🔊 Merging Audio Preview...", parse_mode="Markdown"
        )
        renderer = VideoRenderer(settings)
        merged_audio_path = await renderer.concat_tts_audio(plan)
        
        # Cache the plan for the video pipeline as the "latest" plan
        context.user_data[f"render_plan_{job_id}"] = plan
        
        await job_manager.update_job_state(job_id, JobState.WAITING_AUDIO_APPROVAL)
        await status_msg.delete()
        
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        keyboard = [
            [
                InlineKeyboardButton("✅ Approve Audio", callback_data=f"approve-audio_{job_id}"),
                InlineKeyboardButton("✏️ Revise Audio", callback_data=f"revise-audio_{job_id}")
            ],
            [
                InlineKeyboardButton("🗣️ Change Voice", callback_data=f"change-voice_{job_id}")
            ]
        ]
        
        import html
        duration_info = f"\n⏱️ <b>Measured Audio:</b> {actual_tts_duration:.1f}s{html.escape(rate_note)}"
        if has_outro_cutoff:
            if actual_tts_duration > source_duration + 0.15:
                duration_info += (
                    f" / {source_duration:.1f}s cutoff "
                    f"(⚠️ {actual_tts_duration - source_duration:.1f}s over — click Revise Audio to trim 1 line)"
                )
            else:
                duration_info += f" (fits cleanly inside {source_duration:.1f}s cutoff)"

        with open(merged_audio_path, 'rb') as audio_file:
            audio_msg = await context.bot.send_audio(
                chat_id=chat_id,
                audio=audio_file,
                caption=(
                    f"🔊 <b>Audio Preview Ready</b>{duration_info}\n\n"
                    f"Listen to the AI narration for <code>{html.escape(spec.topic)}</code>. "
                    f"If the pronunciation and pacing sound good, click Approve to render the final video!"
                ),
                parse_mode="HTML",
                reply_markup=InlineKeyboardMarkup(keyboard)
            )
            
            # Cache the exact plan linked to this specific message so older previews can still be approved
            context.user_data[f"render_plan_{job_id}_{audio_msg.message_id}"] = plan
            
    except Exception as e:
        logger.exception(f"Audio Pipeline failed for Job {job_id}")
        await job_manager.update_job_state(job_id, JobState.FAILED_RETRYABLE, error_msg=str(e))
        await status_msg.edit_text(f"❌ Audio Pipeline Failed\n\nError: {str(e)}")

async def process_video_pipeline(
    chat_id: int, context: ContextTypes.DEFAULT_TYPE, job_id: str, message_id: int = 0
) -> None:
    """Orchestrates the final Video Rendering Pipeline after audio approval."""
    from src.state.machine import JobState
    from src.telegram_bot.job_manager import JobManager
    from src.media.renderer import VideoRenderer
    
    settings = context.bot_data.get("settings")
    job_manager = JobManager(settings)
    
    status_msg = await context.bot.send_message(
        chat_id=chat_id, 
        text="🔥 **Rendering Final Video...**\n*(This may take a minute)*", 
        parse_mode="Markdown"
    )
    
    try:
        # First try to fetch the plan for this exact audio message
        plan = context.user_data.get(f"render_plan_{job_id}_{message_id}")
        if not plan:
            # Fallback to the latest plan generated
            plan = context.user_data.get(f"render_plan_{job_id}")
            
        if not plan:
            raise ValueError("RenderPlan not found in memory. Please regenerate the draft.")
            
        await job_manager.update_job_state(job_id, JobState.RENDERING)
        
        renderer = VideoRenderer(settings)
        final_video_path = await renderer.render(plan)

        # Run Automated QA Review Engine (Gates A-D)
        await job_manager.update_job_state(job_id, JobState.AUTOMATED_REVIEW)
        qa_summary = ""
        try:
            import aiosqlite
            from src.agents.editorial import EditorialAgent
            from src.review import ReviewEngine

            editorial = EditorialAgent(settings)
            spec, *_ = await editorial._get_story_spec_full(job_id)

            src_url = src_caption = None
            async with aiosqlite.connect(settings.paths.db_file) as db:
                db.row_factory = aiosqlite.Row
                cur = await db.execute(
                    "SELECT source_url, source_caption FROM content_jobs WHERE id = ?",
                    (job_id,),
                )
                row = await cur.fetchone()
                if row:
                    src_url = row["source_url"]
                    src_caption = row["source_caption"]

            review_report = await ReviewEngine(settings).review_job(
                job_id=job_id,
                spec=spec,
                video_path=final_video_path,
                source_url=src_url,
                source_caption=src_caption,
                plan=plan,
            )
            context.user_data[f"review_report_{job_id}"] = review_report
            qa_summary = "\n\n" + review_report.format_telegram_summary()
        except Exception as qa_exc:
            logger.warning(f"Automated QA review non-fatal error for Job {job_id}: {qa_exc}")
        
        await job_manager.update_job_state(job_id, JobState.VIDEO_READY_FOR_USER)
        await status_msg.edit_text(
            "✅ **Video Rendered Successfully!** Sending...", parse_mode="Markdown"
        )
        
        # Save final video path for publishing
        context.user_data[f"final_video_path_{job_id}"] = final_video_path
        
        import html
        from pathlib import Path
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        from src.media.planner import ShotPlanner

        keyboard = [[
            InlineKeyboardButton("✅ Approve Video", callback_data=f"approve-video_{job_id}")
        ]]

        # Probe output dimensions and extract a matching-aspect thumbnail so
        # Telegram never squishes portrait/landscape videos into a 1:1 square.
        planner = ShotPlanner(settings)
        out_width, out_height = await planner.get_video_dimensions(final_video_path)
        thumb_candidate = str(Path(settings.paths.renders_dir) / f"{job_id}_thumb.jpg")
        thumb_path = await renderer.extract_thumbnail(final_video_path, thumb_candidate)

        video_caption = (
            f"Here is your final video for <code>{html.escape(plan.job_id[-8:])}</code>!"
            f"{qa_summary}\n\n"
            f"Click Approve below to move to Publishing."
        )[:1020]

        try:
            with open(final_video_path, 'rb') as video_file:
                thumb_file = open(thumb_path, 'rb') if thumb_path else None
                try:
                    await context.bot.send_video(
                        chat_id=chat_id,
                        video=video_file,
                        duration=max(1, int(round(plan.total_duration_sec))) if plan.total_duration_sec else None,
                        width=out_width or None,
                        height=out_height or None,
                        thumbnail=thumb_file,
                        caption=video_caption,
                        parse_mode="HTML",
                        reply_markup=InlineKeyboardMarkup(keyboard),
                        supports_streaming=True,
                        read_timeout=120,
                        write_timeout=120,
                        connect_timeout=120
                    )
                finally:
                    if thumb_file:
                        thumb_file.close()
        finally:
            if thumb_path and Path(thumb_path).exists():
                Path(thumb_path).unlink(missing_ok=True)
            
    except Exception as e:
        logger.exception(f"Video Pipeline failed for Job {job_id}")
        await job_manager.update_job_state(job_id, JobState.FAILED_RETRYABLE, error_msg=str(e))
        await status_msg.edit_text(f"❌ Video Pipeline Failed\n\nError: {str(e)}")


async def process_publishing_pipeline(chat_id: int, context: ContextTypes.DEFAULT_TYPE, job_id: str):
    """Transition to WAITING_PLATFORM_SELECTION and ask user where to post."""
    from src.telegram_bot.job_manager import JobManager
    from src.state.machine import JobState
    
    settings = context.application.bot_data["settings"]
    job_manager = JobManager(settings)
    await job_manager.update_job_state(job_id, JobState.FINAL_APPROVED)
    await job_manager.update_job_state(job_id, JobState.WAITING_PLATFORM_SELECTION)
    
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    keyboard = [
        [
            InlineKeyboardButton("📎 LinkedIn", callback_data=f"publish-linkedin_{job_id}"),
            InlineKeyboardButton("🩳 YT Shorts", callback_data=f"publish-youtube_{job_id}")
        ],
        [
            InlineKeyboardButton("🎵 TikTok", callback_data=f"publish-tiktok_{job_id}"),
            InlineKeyboardButton("📸 Instagram", callback_data=f"publish-instagram_{job_id}")
        ],
        [
            InlineKeyboardButton("👥 Facebook", callback_data=f"publish-facebook_{job_id}")
        ]
    ]
    
    await context.bot.send_message(
        chat_id=chat_id,
        text="🎉 **Video is finalized!** Where do you want to post it?",
        parse_mode="Markdown",
        reply_markup=InlineKeyboardMarkup(keyboard)
    )

def platform_supports_first_comment(platform: str, settings) -> bool:
    """Return True if auto first comment is supported & enabled for `platform`."""
    if platform == "linkedin":
        return bool(settings.publishing.linkedin.auto_first_comment)
    if platform == "youtube":
        return bool(settings.publishing.youtube.auto_first_comment)
    return False


def _format_first_comment_preview_block(
    platform: str,
    caption,
    settings,
    fc_status: str = "pending",
) -> str:
    if not platform_supports_first_comment(platform, settings):
        return ""
    first_comment = (getattr(caption, "first_comment", None) or "").strip()
    if fc_status == "disabled" or not first_comment:
        if fc_status == "disabled":
            return "\n\n💬 <b>Auto First Comment:</b> 🚫 Disabled (will not post)"
        return "\n\n💬 <b>Auto First Comment:</b> <i>(none — tap Custom 1st Comment or Fix Link to add)</i>"
    badge = "✅ Approved" if fc_status == "approved" else "⏳ Review Link"
    return f"\n\n💬 <b>Auto First Comment ({badge}):</b>\n<i>{html.escape(first_comment)}</i>"


def _format_platform_caption_preview(
    platform: str,
    caption,
    revised: bool = False,
    settings=None,
    fc_status: str = "pending",
) -> str:
    """Format a safe HTML Telegram preview for YouTube, LinkedIn, or TikTok captions."""
    suffix = " (Revised)" if revised else ""
    fc_line = (
        _format_first_comment_preview_block(platform, caption, settings, fc_status=fc_status)
        if settings is not None
        else (
            f"\n\n💬 <b>Auto First Comment:</b>\n<i>{html.escape(getattr(caption, 'first_comment', '') or '')}</i>"
            if getattr(caption, "first_comment", None)
            else ""
        )
    )
    if platform == "youtube":
        tags = getattr(caption, "tags", None) or []
        tags_line = (
            f"\n\n<b>Tags:</b> <code>{html.escape(', '.join(tags))}</code>"
            if tags
            else ""
        )
        return (
            f"🩳 <b>YouTube Shorts Caption{suffix}</b>\n"
            f"─────────────────────────────\n"
            f"<b>Title:</b> {html.escape(caption.title)}\n\n"
            f"<b>Description:</b>\n{html.escape(caption.description)}"
            f"{tags_line}"
            f"{fc_line}"
        )
    if platform == "linkedin":
        return (
            f"📎 <b>LinkedIn Post{suffix}</b>\n"
            f"─────────────────────────────\n"
            f"<b>Video Title:</b> {html.escape(caption.title)}\n\n"
            f"{html.escape(caption.commentary)}"
            f"{fc_line}"
        )
    return (
        f"🎵 <b>TikTok Caption{suffix}</b>\n"
        f"─────────────────────────────\n"
        f"{html.escape(str(caption))}"
    )


async def render_caption_review_message(
    platform: str,
    job_id: str,
    caption,
    settings,
    fc_status: str = "pending",
    revised: bool = False,
):
    """Build complete preview HTML + Stage 1 (first-comment choice) or Stage 2 (publish) buttons."""
    caption_text = _format_platform_caption_preview(
        platform,
        caption,
        revised=revised,
        settings=settings,
        fc_status=fc_status,
    )
    slot_footer, reply_markup = await _build_caption_review_controls(
        platform,
        job_id,
        settings,
        fc_status=fc_status,
    )
    return caption_text + slot_footer, reply_markup


async def generate_caption_for_platform(chat_id: int, context: ContextTypes.DEFAULT_TYPE, job_id: str, platform: str, message_id_to_edit: int):
    """Generates a caption for a specific platform and asks for approval."""
    from src.telegram_bot.job_manager import JobManager
    from src.state.machine import JobState
    
    settings = context.application.bot_data["settings"]
    job_manager = JobManager(settings)
    await job_manager.update_job_state(job_id, JobState.WAITING_CAPTION_APPROVAL)
    
    # Store current platform in state
    context.user_data["current_platform"] = platform
    context.user_data["current_job"] = job_id
    
    # Fetch spec from database
    from src.agents.editorial import EditorialAgent
    editorial = EditorialAgent(settings)
    spec, *_ = await editorial._get_story_spec_full(job_id)
    
    if not spec:
        await context.bot.edit_message_text(
            chat_id=chat_id, message_id=message_id_to_edit, text="❌ Error: StorySpec not found in database."
        )
        return
        
    await context.bot.edit_message_text(
        chat_id=chat_id, message_id=message_id_to_edit, text=f"⏳ Generating {platform} caption..."
    )
    
    settings = context.application.bot_data["settings"]
    
    try:
        if platform == "youtube":
            from src.agents.publishers.youtube import YoutubeCaptionAgent
            agent = YoutubeCaptionAgent(settings)
            caption = await agent.generate_caption(spec)
            context.user_data[f"caption_{platform}_{job_id}"] = caption
        elif platform == "tiktok":
            from src.agents.publishers.tiktok import TiktokCaptionAgent
            from src.agents.llm_client import LLMClient
            agent = TiktokCaptionAgent(LLMClient(settings))
            caption = await agent.generate_caption(spec)
            context.user_data[f"caption_{platform}_{job_id}"] = caption
        elif platform == "linkedin":
            from src.agents.publishers.linkedin import LinkedinCaptionAgent
            import aiosqlite
            import json

            source_platform = source_author = source_url = source_caption = source_title = None
            async with aiosqlite.connect(settings.paths.db_file) as db:
                db.row_factory = aiosqlite.Row
                cur = await db.execute(
                    "SELECT source_platform, source_author, source_url, source_caption, source_metadata "
                    "FROM content_jobs WHERE id = ?",
                    (job_id,),
                )
                row = await cur.fetchone()
                if row:
                    source_platform = row["source_platform"]
                    source_author = row["source_author"]
                    source_url = row["source_url"]
                    source_caption = row["source_caption"]
                    try:
                        meta = json.loads(row["source_metadata"] or "{}")
                        source_title = meta.get("title")
                    except Exception:
                        source_title = None

            agent = LinkedinCaptionAgent(settings)
            caption = await agent.generate_caption(
                spec,
                source_platform=source_platform,
                source_author=source_author,
                source_url=source_url,
                source_caption=source_caption,
                source_title=source_title,
                research_context=(
                    spec.research_report.to_prompt_block() if spec.research_report else None
                ),
            )
            context.user_data[f"caption_{platform}_{job_id}"] = caption
        else:
            await context.bot.edit_message_text(
                chat_id=chat_id, message_id=message_id_to_edit, text=f"⚠️ Platform {platform} not fully implemented yet."
            )
            # Revert state
            await job_manager.update_job_state(job_id, JobState.WAITING_PLATFORM_SELECTION)
            return

        fc_status = "pending" if platform_supports_first_comment(platform, settings) else "approved"
        context.user_data[f"fc_status_{platform}_{job_id}"] = fc_status
        full_text, reply_markup = await render_caption_review_message(
            platform,
            job_id,
            caption,
            settings,
            fc_status=fc_status,
        )
        await context.bot.edit_message_text(
            chat_id=chat_id,
            message_id=message_id_to_edit,
            text=full_text,
            parse_mode="HTML",
            reply_markup=reply_markup,
            disable_web_page_preview=True,
        )
        
    except Exception as e:
        logger.exception(f"Caption generation failed for {platform}")
        error_text = str(e)
        if len(error_text) > 2000:
            error_text = error_text[:2000] + "... [truncated]"
        await context.bot.edit_message_text(
            chat_id=chat_id, message_id=message_id_to_edit, text=f"❌ Failed to generate caption:\n{error_text}"
        )

async def _build_caption_review_controls(
    platform: str,
    job_id: str,
    settings,
    fc_status: str = "approved",
):
    """Build schedule-slot footer text and Stage 1 (first-comment choice) or Stage 2 (publish) keyboard."""
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    from src.scheduler import PublishScheduler

    if platform_supports_first_comment(platform, settings) and fc_status == "pending":
        footer = "\n\n👇 <b>First comment check:</b> verify any link above, then pick an option below:"
        keyboard = [
            [
                InlineKeyboardButton("✅ Approve 1st Comment", callback_data=f"fc-ok-{platform}_{job_id}"),
                InlineKeyboardButton("🔗 Fix Link Only", callback_data=f"fc-link-{platform}_{job_id}"),
            ],
            [
                InlineKeyboardButton("💬 Custom 1st Comment", callback_data=f"fc-custom-{platform}_{job_id}"),
                InlineKeyboardButton("🚫 No 1st Comment", callback_data=f"fc-none-{platform}_{job_id}"),
            ],
            [
                InlineKeyboardButton("✏️ Revise Caption", callback_data=f"revise-caption-{platform}_{job_id}"),
                InlineKeyboardButton("🔙 Back to Platforms", callback_data=f"back-to-platforms_{job_id}"),
            ],
        ]
        return footer, InlineKeyboardMarkup(keyboard)

    slot_footer = ""
    best_btn_label = "⏰ Best Time"
    if settings.scheduling.enabled:
        try:
            scheduler = PublishScheduler(settings)
            _, local_label = await scheduler.get_next_best_slot(platform)
            slot_footer = f"\n\n⏰ <b>Next Optimal Slot:</b> <code>{html.escape(local_label)}</code>"
        except Exception as exc:
            logger.warning(f"Could not compute next optimal slot for {platform}: {exc}")

    keyboard = [
        [
            InlineKeyboardButton("🚀 Post Now", callback_data=f"post-now-{platform}_{job_id}"),
            InlineKeyboardButton(best_btn_label, callback_data=f"sched-best-{platform}_{job_id}"),
        ],
        [
            InlineKeyboardButton("🗓️ Pick Time", callback_data=f"sched-pick-{platform}_{job_id}"),
            InlineKeyboardButton("✏️ Revise Caption", callback_data=f"revise-caption-{platform}_{job_id}"),
        ],
    ]
    if platform_supports_first_comment(platform, settings):
        keyboard.append([
            InlineKeyboardButton("💬 Edit 1st Comment", callback_data=f"fc-reopen-{platform}_{job_id}"),
            InlineKeyboardButton("🔙 Back to Platforms", callback_data=f"back-to-platforms_{job_id}"),
        ])
    else:
        keyboard.append([
            InlineKeyboardButton("🔙 Back to Platforms", callback_data=f"back-to-platforms_{job_id}"),
        ])
    return slot_footer, InlineKeyboardMarkup(keyboard)


async def process_platform_schedule(
    chat_id: int,
    context: ContextTypes.DEFAULT_TYPE,
    job_id: str,
    platform: str,
    scheduled_utc,
    local_display: str,
    message_id_to_edit: int | None = None,
) -> None:
    """Schedule a post via YouTube native publishAt or the local SQLite queue."""
    from pathlib import Path
    from src.scheduler import PublishScheduler
    from src.state.machine import JobState
    from src.telegram_bot.job_manager import JobManager

    settings = context.application.bot_data["settings"]
    job_manager = JobManager(settings)
    scheduler = PublishScheduler(settings)

    caption = context.user_data.get(f"caption_{platform}_{job_id}")
    if not caption:
        err_msg = "❌ Could not find the generated caption. Please select the platform again."
        if message_id_to_edit:
            await context.bot.edit_message_text(chat_id=chat_id, message_id=message_id_to_edit, text=err_msg)
        else:
            await context.bot.send_message(chat_id=chat_id, text=err_msg)
        return

    video_path = str(Path(settings.paths.renders_dir) / f"{job_id}_final.mp4")
    if not Path(video_path).exists():
        err_msg = "❌ Error: Final video file not found on disk."
        if message_id_to_edit:
            await context.bot.edit_message_text(chat_id=chat_id, message_id=message_id_to_edit, text=err_msg)
        else:
            await context.bot.send_message(chat_id=chat_id, text=err_msg)
        return

    status_notice = f"⏳ Scheduling {platform.upper()} post for {local_display}..."
    if message_id_to_edit:
        await context.bot.edit_message_text(
            chat_id=chat_id, message_id=message_id_to_edit, text=status_notice
        )
    else:
        status_sent = await context.bot.send_message(chat_id=chat_id, text=status_notice)
        message_id_to_edit = status_sent.message_id

    try:
        if platform == "youtube":
            from src.publishers.youtube_publisher import YoutubePublisher

            await job_manager.update_job_state(job_id, JobState.PUBLISHING)
            publisher = YoutubePublisher(settings)
            url = await publisher.upload_video(video_path, caption, publish_at=scheduled_utc)
            sched_id = await scheduler.enqueue_post(
                job_id=job_id,
                platform=platform,
                chat_id=chat_id,
                caption=caption,
                video_path=video_path,
                scheduled_at_utc=scheduled_utc,
                mode="youtube_native",
                status="scheduled_native",
                platform_url=url,
            )
            try:
                from src.analytics import AnalyticsCollector

                await AnalyticsCollector(settings).record_publication(
                    job_id=job_id,
                    platform=platform,
                    platform_url=url,
                    caption=caption,
                    published_at_utc=scheduled_utc,
                    privacy_status="scheduled",
                )
            except Exception as analytics_exc:
                logger.warning(f"Failed to schedule analytics checkpoints for YouTube native: {analytics_exc}")

            yt_fc_note = publisher.format_comment_status_html(caption, scheduled=True)
            confirm_msg = (
                f"📅 <b>YouTube Short Scheduled!</b> (Queue <code>#{sched_id}</code>)\n"
                f"⏰ <b>Releases:</b> <code>{html.escape(local_display)}</code>\n"
                f"🔒 Uploaded as Private via YouTube native <code>publishAt</code>"
                f"{yt_fc_note}\n"
                f"🔗 {html.escape(url)}\n\n"
                f"Use /queue anytime to inspect or manage scheduled posts."
            )
        else:
            sched_id = await scheduler.enqueue_post(
                job_id=job_id,
                platform=platform,
                chat_id=chat_id,
                caption=caption,
                video_path=video_path,
                scheduled_at_utc=scheduled_utc,
                mode="local_queue",
                status="queued",
            )
            confirm_msg = (
                f"📅 <b>{html.escape(platform.upper())} Post Scheduled!</b> (Queue <code>#{sched_id}</code>)\n"
                f"⏰ <b>Will publish at:</b> <code>{html.escape(local_display)}</code>\n"
                f"🖥️ Queued in your laptop worker — keep the bot running and it will post automatically.\n\n"
                f"Use /queue anytime to view or cancel."
            )

        await context.bot.edit_message_text(
            chat_id=chat_id,
            message_id=message_id_to_edit,
            text=confirm_msg,
            parse_mode="HTML",
        )
        await process_publishing_pipeline(chat_id, context, job_id)

    except Exception as e:
        logger.exception(f"Scheduling failed for {platform}")
        await context.bot.edit_message_text(
            chat_id=chat_id,
            message_id=message_id_to_edit,
            text=f"❌ Failed to schedule {platform}:\n{e}",
        )
        await job_manager.update_job_state(job_id, JobState.WAITING_PLATFORM_SELECTION)


async def process_platform_publish(chat_id: int, context: ContextTypes.DEFAULT_TYPE, job_id: str, platform: str, message_id_to_edit: int):
    """Uploads the video using the selected platform's publisher."""
    from src.telegram_bot.job_manager import JobManager
    from src.state.machine import JobState
    
    settings = context.application.bot_data["settings"]
    job_manager = JobManager(settings)
    await job_manager.update_job_state(job_id, JobState.PUBLISHING)
    
    await context.bot.edit_message_text(
        chat_id=chat_id, message_id=message_id_to_edit, text=f"⏳ Uploading to {platform}..."
    )
    
    settings = context.application.bot_data["settings"]
    caption = context.user_data.get(f"caption_{platform}_{job_id}")
    
    from pathlib import Path
    video_path = str(Path(settings.paths.renders_dir) / f"{job_id}_final.mp4")
    
    if not Path(video_path).exists():
        await context.bot.edit_message_text(
            chat_id=chat_id, message_id=message_id_to_edit, text="❌ Error: Final video file not found on disk."
        )
        return
        
    try:
        if platform == "youtube":
            from src.publishers.youtube_publisher import YoutubePublisher
            publisher = YoutubePublisher(settings)
            url = await publisher.upload_video(video_path, caption)
            fc_note = publisher.format_comment_status_html(caption)
            success_msg = f"✅ <b>Posted to YouTube Shorts!</b>{fc_note}\n🔗 {html.escape(url)}"
        elif platform == "tiktok":
            from src.publishers.tiktok_publisher import TiktokPublisher
            publisher = TiktokPublisher(settings)
            url = await publisher.publish(video_path, caption)
            safe_caption = html.escape(str(caption or ""))
            if settings.publishing.tiktok.mode == "direct":
                success_msg = (
                    f"✅ <b>Published to TikTok Direct Post!</b>\n"
                    f"Privacy: <code>{html.escape(settings.publishing.tiktok.privacy_level)}</code>\n"
                    f"🔗 {html.escape(url)}"
                )
            else:
                success_msg = (
                    f"✅ <b>Sent to TikTok Inbox!</b>\n"
                    f"Open the <b>TikTok mobile app → Inbox → System notifications</b> to finish posting.\n\n"
                    f"<b>Tap to copy caption</b> <i>(TikTok Inbox API does not attach captions automatically)</i>:\n"
                    f"<pre>{safe_caption}</pre>"
                )
        elif platform == "linkedin":
            from src.publishers.linkedin_publisher import LinkedinPublisher
            publisher = LinkedinPublisher(settings)
            url = await publisher.publish(video_path, caption)
            fc_note = publisher.format_comment_status_html(caption)
            success_msg = f"✅ <b>Posted to LinkedIn!</b>{fc_note}\n🔗 {html.escape(url)}"
        else:
            url = None
            success_msg = f"⚠️ Platform {html.escape(platform)} upload not implemented."

        if platform in ("youtube", "tiktok", "linkedin"):
            try:
                from src.analytics import AnalyticsCollector

                privacy = (
                    settings.publishing.tiktok.mode
                    if platform == "tiktok"
                    else "public"
                )
                await AnalyticsCollector(settings).record_publication(
                    job_id=job_id,
                    platform=platform,
                    platform_url=url,
                    caption=caption,
                    privacy_status=privacy,
                )
            except Exception as analytics_exc:
                logger.warning(f"Failed to record analytics publication for {platform}: {analytics_exc}")
            
        await context.bot.edit_message_text(
            chat_id=chat_id, 
            message_id=message_id_to_edit, 
            text=success_msg,
            parse_mode="HTML",
        )
        
        # Loop back to platform selection
        await process_publishing_pipeline(chat_id, context, job_id)
        
    except Exception as e:
        logger.exception(f"Publishing failed for {platform}")
        await context.bot.edit_message_text(
            chat_id=chat_id, message_id=message_id_to_edit, text=f"❌ Failed to publish:\n{e}"
        )
        await job_manager.update_job_state(job_id, JobState.WAITING_PLATFORM_SELECTION)

async def process_caption_revision(
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
    job_id: str,
    platform: str,
    instructions: str,
) -> None:
    """Regenerates a platform caption based on user instructions."""
    from src.state.machine import JobState
    from src.telegram_bot.job_manager import JobManager
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    
    settings = context.bot_data.get("settings")
    job_manager = JobManager(settings)
    
    status_msg = await update.message.reply_text(
        f"🤖 **Rewriting the {platform} caption...**", parse_mode="Markdown"
    )
    
    try:
        current_caption = context.user_data.get(f"caption_{platform}_{job_id}")
        if not current_caption:
            raise ValueError("Could not find the current caption to revise.")
            
        if platform == "youtube":
            from src.agents.publishers.youtube import YoutubeCaptionAgent
            agent = YoutubeCaptionAgent(settings)
            revised_caption = await agent.revise_caption(current_caption, instructions)
            context.user_data[f"caption_{platform}_{job_id}"] = revised_caption
        elif platform == "tiktok":
            from src.agents.editorial import EditorialAgent
            from src.agents.llm_client import LLMClient
            from src.agents.publishers.tiktok import TiktokCaptionAgent

            editorial = EditorialAgent(settings)
            spec, *_ = await editorial._get_story_spec_full(job_id)
            agent = TiktokCaptionAgent(LLMClient(settings))
            revised_caption = await agent.revise_caption(spec, current_caption, instructions)
            context.user_data[f"caption_{platform}_{job_id}"] = revised_caption
        elif platform == "linkedin":
            from src.agents.publishers.linkedin import LinkedinCaptionAgent
            agent = LinkedinCaptionAgent(settings)
            revised_caption = await agent.revise_caption(current_caption, instructions)
            context.user_data[f"caption_{platform}_{job_id}"] = revised_caption
        else:
            raise NotImplementedError(f"Caption revision for {platform} not implemented.")

        fc_status = context.user_data.get(
            f"fc_status_{platform}_{job_id}",
            "pending" if platform_supports_first_comment(platform, settings) else "approved",
        )
        full_text, reply_markup = await render_caption_review_message(
            platform,
            job_id,
            revised_caption,
            settings,
            fc_status=fc_status,
            revised=True,
        )
        await status_msg.edit_text(
            full_text,
            parse_mode="HTML",
            reply_markup=reply_markup,
            disable_web_page_preview=True,
        )
        
    except Exception as e:
        logger.exception("Caption revision failed")
        await status_msg.edit_text(f"❌ <b>Caption Revision Failed</b>\n\nError: {e}", parse_mode="HTML")
