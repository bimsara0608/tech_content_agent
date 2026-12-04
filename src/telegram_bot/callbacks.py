"""
Telegram bot callback handlers for Tech Content Agent.

This module handles the clicks on Inline Keyboard Buttons (like Approve/Revise).
"""

from __future__ import annotations

import asyncio
import html

from telegram import Update
from telegram.ext import ContextTypes

from src.logger import get_logger, set_correlation_id
from src.state.machine import JobState
from src.telegram_bot.job_manager import JobManager

logger = get_logger(__name__)


async def _safe_edit_message_text(query, text: str, **kwargs) -> None:
    """Edit callback message text, ignoring harmless 'Message is not modified' errors."""
    try:
        await query.edit_message_text(text=text, **kwargs)
    except Exception as exc:
        if "message is not modified" in str(exc).lower():
            return
        raise

# Map short codes to actual voice names to fit within Telegram's 64-byte callback_data limit
VOICE_MAP = {
    "V1": ("en-US-SteffanNeural", "US Male (Steffan)"),
    "V2": ("en-US-ChristopherNeural", "US Male (Christopher)"),
    "V3": ("en-US-MichelleNeural", "US Female (Michelle)"),
    "V4": ("en-GB-RyanNeural", "UK Male (Ryan)"),
    "V5": ("en-GB-SoniaNeural", "UK Female (Sonia)"),
    "V6": ("en-AU-WilliamNeural", "AU Male (William)")
}


async def handle_callback_query(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handle button clicks from the inline keyboards.
    """
    query = update.callback_query
    
    # Answer the query cleanly (stale queries after restart shouldn't abort handling)
    try:
        await query.answer()
    except Exception:
        pass
    
    # Callback data is in the format "action_jobid" (e.g., "approve_123456")
    data = query.data
    parts = data.split("_", 1)
    
    if len(parts) != 2:
        logger.error(f"Invalid callback data received: {data}")
        return
        
    action, job_id = parts
    
    voice_name = None
    if action.startswith("setvoice-"):
        short_code = action.split("-", 1)[1]
        voice_name = VOICE_MAP[short_code][0] if short_code in VOICE_MAP else "en-US-SteffanNeural"
        action = "setvoice"
        
    set_correlation_id(f"callback-{job_id[-8:]}")
    logger.info(f"User clicked '{action}' for Job {job_id}")
    
    settings = context.bot_data.get("settings")
    job_manager = JobManager(settings)
    
    if action.startswith("trimend-"):
        from src.telegram_bot.handlers import clear_waiting_states

        trim_raw = action.split("-", 1)[1]
        if trim_raw == "custom":
            clear_waiting_states(context.user_data, keep="waiting_for_narration_end")
            context.user_data["waiting_for_narration_end"] = job_id
            await query.edit_message_text(
                text=(
                    "⌨️ <b>Custom Narration Time</b>\n\n"
                    "Reply in chat with the exact time in seconds:\n"
                    "• Positive seconds = exact narration length (e.g. <code>55</code> or <code>0:55</code>)\n"
                    "• Negative seconds = trim before ending (e.g. <code>-5</code> or <code>-7s</code>)\n"
                    "• <code>0</code> = use full video"
                ),
                parse_mode="HTML",
            )
            return

        try:
            trim_end_sec = float(trim_raw)
        except ValueError:
            trim_end_sec = 0.0

        if context.user_data.get("waiting_for_narration_end") == job_id:
            context.user_data.pop("waiting_for_narration_end", None)
        insight = context.user_data.pop(f"pending_insight_{job_id}", None)
        label = "Full video (no outro trim)" if trim_end_sec <= 0 else f"Stop {trim_end_sec:g}s before end"
        await query.edit_message_text(
            text=f"⏱️ <b>Narration Window Selected:</b> {html.escape(label)}",
            parse_mode="HTML",
        )
        from src.telegram_bot.handlers import process_editorial_draft

        asyncio.create_task(
            process_editorial_draft(
                query.message.chat_id,
                context,
                job_id,
                user_insight=insight,
                trim_end_sec=trim_end_sec,
            )
        )

    elif action == "approve":
        # The user approved the content!
        await job_manager.update_job_state(job_id, JobState.CONTENT_APPROVED)
        
        # Edit the message to remove the buttons
        await query.edit_message_text(
            text=f"{query.message.text}\n\n✅ **DRAFT APPROVED!**\nMoving to Media Planning...",
            parse_mode="Markdown"
        )
        
        # Clear the waiting state if it exists
        if context.user_data.get("waiting_for_revision") == job_id:
            context.user_data.pop("waiting_for_revision")
            
        # Trigger Media Planning (Stage 4)
        from src.telegram_bot.handlers import process_audio_pipeline
        asyncio.create_task(process_audio_pipeline(query.message.chat_id, context, job_id))
        
    elif action == "revise":
        # The user wants to revise
        await query.edit_message_text(
            text=f"{query.message.text}\n\n✏️ **REVISION REQUESTED**\nPlease reply to this message with your instructions on how to change the script.",
            parse_mode="Markdown"
        )
        
        # Make sure the conversational state is tracking this job
        context.user_data["waiting_for_revision"] = job_id

    elif action == "approve-audio":
        await job_manager.update_job_state(job_id, JobState.AUDIO_APPROVED)
        
        await query.edit_message_caption(
            caption=f"{query.message.caption}\n\n✅ <b>AUDIO APPROVED!</b>\nMoving to Video Rendering...",
            parse_mode="HTML"
        )
        
        if context.user_data.get("waiting_for_revision") == job_id:
            context.user_data.pop("waiting_for_revision")
            
        from src.telegram_bot.handlers import process_video_pipeline
        asyncio.create_task(process_video_pipeline(query.message.chat_id, context, job_id, query.message.message_id))

    elif action == "revise-audio":
        await query.edit_message_caption(
            caption=f"{query.message.caption}\n\n✏️ <b>AUDIO REVISION REQUESTED</b>\nPlease reply to this message with your instructions on how to fix the narration.",
            parse_mode="HTML"
        )
        
        # We reuse the waiting_for_revision state, but since the job is in WAITING_AUDIO_APPROVAL,
        # it will be handled appropriately in handle_message to loop back to audio generation.
        context.user_data["waiting_for_revision"] = job_id

    elif action == "change-voice":
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        
        current_voice = context.user_data.get(f"selected_voice_{job_id}", settings.tts.voice)
        
        keyboard = []
        for v_code, (real_name, display_name) in VOICE_MAP.items():
            name_text = f"{display_name} [Current]" if real_name == current_voice else display_name
            # Format: setvoice-<shortcode>_<jobid> e.g. setvoice-V1_jobid
            keyboard.append([InlineKeyboardButton(name_text, callback_data=f"setvoice-{v_code}_{job_id}")])
            
        await query.edit_message_caption(
            caption="🗣️ <b>Select a Voice</b>\n\nChoose a new voice below to immediately regenerate the audio preview:",
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(keyboard)
        )
        
    elif action == "setvoice":
        context.user_data[f"selected_voice_{job_id}"] = voice_name
        
        # Restore the original buttons on this old message so the user can still approve it later!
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
        await query.edit_message_caption(
            caption="🔊 <b>Audio Preview Ready</b>\n\nListen to the AI narration. If the pronunciation and pacing sound good, click Approve to render the final video!",
            parse_mode="HTML",
            reply_markup=InlineKeyboardMarkup(keyboard)
        )
        
        from src.telegram_bot.handlers import process_audio_pipeline
        asyncio.create_task(process_audio_pipeline(query.message.chat_id, context, job_id))
        
    elif action == "approve-video":
        from src.telegram_bot.handlers import process_publishing_pipeline
        await process_publishing_pipeline(query.message.chat_id, context, job_id)
        
    elif action.startswith("publish-"):
        platform = action.split("-")[1]
        from src.telegram_bot.handlers import generate_caption_for_platform
        await generate_caption_for_platform(query.message.chat_id, context, job_id, platform, query.message.message_id)
        
    elif action == "back-to-platforms":
        from src.telegram_bot.handlers import clear_waiting_states, process_publishing_pipeline
        clear_waiting_states(context.user_data)
        await query.message.delete()
        await process_publishing_pipeline(query.message.chat_id, context, job_id)
        
    elif action.startswith("fc-ok-") or action.startswith("fc-none-") or action.startswith("fc-reopen-"):
        from src.telegram_bot.handlers import clear_waiting_states, render_caption_review_message

        platform = action.rsplit("-", 1)[-1]
        clear_waiting_states(context.user_data)
        caption = context.user_data.get(f"caption_{platform}_{job_id}")
        if not caption:
            await _safe_edit_message_text(query, "❌ Caption expired in session. Please select the platform again.")
            return

        if action.startswith("fc-none-"):
            caption.first_comment = None
            fc_status = "disabled"
        elif action.startswith("fc-reopen-"):
            fc_status = "pending"
        else:
            fc_status = "approved"

        context.user_data[f"caption_{platform}_{job_id}"] = caption
        context.user_data[f"fc_status_{platform}_{job_id}"] = fc_status
        full_text, reply_markup = await render_caption_review_message(
            platform,
            job_id,
            caption,
            settings,
            fc_status=fc_status,
        )
        await _safe_edit_message_text(
            query,
            text=full_text,
            parse_mode="HTML",
            reply_markup=reply_markup,
            disable_web_page_preview=True,
        )

    elif action.startswith("fc-link-") or action.startswith("fc-custom-"):
        from src.telegram_bot.handlers import clear_waiting_states

        platform = action.rsplit("-", 1)[-1]
        caption = context.user_data.get(f"caption_{platform}_{job_id}")
        if not caption:
            await _safe_edit_message_text(query, "❌ Caption expired in session. Please select the platform again.")
            return

        clear_waiting_states(context.user_data, keep="waiting_for_first_comment")
        if action.startswith("fc-link-"):
            context.user_data["waiting_for_first_comment"] = (job_id, platform, "link_only")
            existing_fc = (getattr(caption, "first_comment", None) or "").strip()
            existing_block = (
                f"\n\n<b>Current comment:</b>\n<i>{html.escape(existing_fc)}</i>"
                if existing_fc
                else ""
            )
            prompt_text = (
                f"🔗 <b>Replace Official Link ({html.escape(platform.upper())})</b>\n\n"
                "Reply with the correct official company or product URL (e.g. <code>https://company.com/product</code>).\n"
                "I will replace only the link inside the first comment and keep the rest of the message."
                f"{existing_block}\n\n<i>(Or send /cancel to abort.)</i>"
            )
        else:
            context.user_data["waiting_for_first_comment"] = (job_id, platform, "full_custom")
            prompt_text = (
                f"💬 <b>Custom First Comment ({html.escape(platform.upper())})</b>\n\n"
                "Reply with the exact first comment text you want posted "
                "(include your link if needed).\n\n<i>(Or send /cancel to abort.)</i>"
            )
        await _safe_edit_message_text(query, text=prompt_text, parse_mode="HTML", disable_web_page_preview=True)

    elif action.startswith("approve-caption-") or action.startswith("post-now-"):
        platform = action.rsplit("-", 1)[-1]
        from src.telegram_bot.handlers import process_platform_publish
        await process_platform_publish(query.message.chat_id, context, job_id, platform, query.message.message_id)

    elif action.startswith("sched-best-"):
        platform = action.rsplit("-", 1)[-1]
        from src.scheduler import PublishScheduler
        from src.telegram_bot.handlers import process_platform_schedule

        scheduler = PublishScheduler(settings)
        slot_utc, local_label = await scheduler.get_next_best_slot(platform)
        await process_platform_schedule(
            query.message.chat_id,
            context,
            job_id,
            platform,
            slot_utc,
            local_label,
            message_id_to_edit=query.message.message_id,
        )

    elif action.startswith("sched-pick-"):
        from src.telegram_bot.handlers import clear_waiting_states

        platform = action.rsplit("-", 1)[-1]
        tz_name = settings.scheduling.timezone
        clear_waiting_states(context.user_data, keep="waiting_for_schedule_time")
        context.user_data["waiting_for_schedule_time"] = (job_id, platform)
        safe_orig = html.escape(query.message.text or "")
        await query.edit_message_text(
            text=(
                f"{safe_orig}\n\n"
                f"🗓️ <b>Schedule Time Requested ({html.escape(platform.upper())})</b>\n"
                f"Reply with when to publish in <code>{html.escape(tz_name)}</code>.\n"
                f"Examples: <code>in 2h</code>, <code>08:30</code>, <code>tomorrow 9am</code>, <code>2026-12-03 18:00</code>"
            ),
            parse_mode="HTML",
        )

    elif action == "cancel-sched":
        from src.scheduler import PublishScheduler

        scheduler = PublishScheduler(settings)
        try:
            sched_id = int(job_id)
        except ValueError:
            await query.edit_message_text("❌ Invalid schedule ID.")
            return
        cancelled = await scheduler.cancel_post(sched_id)
        if not cancelled:
            await query.edit_message_text("⚠️ That scheduled item is already published, cancelled, or not found.")
        else:
            note = (
                "\n<i>(Note: Video was already uploaded to YouTube as Private — delete/edit in YouTube Studio if needed.)</i>"
                if cancelled.get("mode") == "youtube_native"
                else ""
            )
            await query.edit_message_text(
                f"🚫 Cancelled scheduled <b>{html.escape(cancelled['platform'].upper())}</b> post <code>#{sched_id}</code> "
                f"(was <code>{html.escape(cancelled.get('local_display') or cancelled['scheduled_at_utc'])}</code>).{note}",
                parse_mode="HTML",
            )

    elif action.startswith("logstats-"):
        from src.telegram_bot.handlers import clear_waiting_states

        pub_id = int(action.split("-", 1)[1])
        task_id = int(job_id) if job_id.isdigit() and int(job_id) > 0 else None
        clear_waiting_states(context.user_data, keep="waiting_for_linkedin_metrics")
        context.user_data["waiting_for_linkedin_metrics"] = (pub_id, task_id)
        await _safe_edit_message_text(
            query,
            text=(
                f"📝 <b>Logging LinkedIn Stats for Publication #{pub_id}</b>\n\n"
                "Reply in chat with: <code>impressions reactions comments</code>\n"
                "Example: <code>40000 320 28</code> or <code>12.5k 180 14</code>"
            ),
            parse_mode="HTML",
        )

    elif action.startswith("skipstats-"):
        task_id = int(action.split("-", 1)[1])
        from src.analytics import AnalyticsCollector

        await AnalyticsCollector(settings)._mark_task_status(
            task_id, "skipped", error="Skipped by user"
        )
        await _safe_edit_message_text(query, "⏭️ Skipped LinkedIn analytics check-in for this checkpoint.")

    elif action == "syncyt":
        from src.analytics import AnalyticsCollector
        from src.telegram_bot.handlers import build_analytics_response

        await _safe_edit_message_text(query, "🔄 Syncing YouTube Shorts metrics...")
        collector = AnalyticsCollector(settings)
        await collector.backfill_from_scheduled_posts()
        res = await collector.sync_youtube_publications()
        note = (
            f"✅ <b>YouTube Sync Complete:</b> {res['synced']} updated, "
            f"{res['skipped']} skipped, {res['failed']} failed."
        )
        digest_html, keyboard = await build_analytics_response(settings, use_llm=False, header_note=note)
        await _safe_edit_message_text(
            query,
            text=digest_html,
            parse_mode="HTML",
            reply_markup=keyboard,
            disable_web_page_preview=True,
        )

    elif action == "aiopt":
        from src.telegram_bot.handlers import build_analytics_response

        await _safe_edit_message_text(query, "🧠 Generating AI strategy rules from your metrics...")
        digest_html, keyboard = await build_analytics_response(
            settings,
            use_llm=True,
            header_note="🧠 <b>AI Strategy Synthesis Updated</b>",
        )
        await _safe_edit_message_text(
            query,
            text=digest_html,
            parse_mode="HTML",
            reply_markup=keyboard,
            disable_web_page_preview=True,
        )

    elif action == "listli":
        from src.telegram_bot.handlers import build_logstats_prompt_payload

        msg, keyboard = await build_logstats_prompt_payload(settings, context.user_data, limit=5)
        if not msg:
            await _safe_edit_message_text(query, "📭 No published LinkedIn posts found yet.")
        else:
            await _safe_edit_message_text(query, msg, parse_mode="HTML", reply_markup=keyboard)

    elif action == "scoutrefresh":
        from datetime import datetime
        from src.agents.scout import TrendScoutAgent
        from src.scheduler.publish_scheduler import _get_zone

        await _safe_edit_message_text(query, "🔭 Refreshing robotics, arXiv, GitHub & tech leads...")
        scout = TrendScoutAgent(settings)
        leads = await scout.scout_now()
        local_date = datetime.now(_get_zone(settings.scheduling.timezone)).strftime("%Y-%m-%d")
        digest_html, keyboard = scout.format_telegram_digest(leads, local_date)
        await _safe_edit_message_text(
            query,
            text=digest_html,
            parse_mode="HTML",
            reply_markup=keyboard,
            disable_web_page_preview=True,
        )

    elif action == "scoutskip":
        from src.agents.scout import TrendScoutAgent

        try:
            lead_id = int(job_id)
        except ValueError:
            await _safe_edit_message_text(query, "⚠️ Invalid lead ID.")
            return
        await TrendScoutAgent(settings).update_lead_status(lead_id, "dismissed")
        await context.bot.send_message(
            chat_id=query.message.chat_id,
            text=f"⏭️ Dismissed Trend Scout lead #{lead_id}.",
        )

    elif action == "scoutdraft":
        import uuid
        from pathlib import Path
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        from src.agents.scout import TrendScoutAgent
        from src.media.renderer import VideoRenderer
        from src.telegram_bot.handlers import clear_waiting_states

        try:
            lead_id = int(job_id)
        except ValueError:
            await _safe_edit_message_text(query, "⚠️ Invalid lead ID.")
            return

        scout = TrendScoutAgent(settings)
        lead = await scout.get_lead(lead_id)
        if not lead:
            await context.bot.send_message(chat_id=query.message.chat_id, text="⚠️ Lead not found.")
            return

        clear_waiting_states(context.user_data)
        corr_id = f"scout-{uuid.uuid4().hex[:8]}"

        # 1. If lead points directly to a supported video URL, ingest via URLRouter first
        if lead.media_type == "video":
            try:
                from src.adapters.router import router

                adapter = router.get_adapter(lead.source_url)
                new_job_id = await job_manager.create_job_from_url(
                    lead.source_url, adapter.platform_name, query.message.chat_id, query.message.message_id, corr_id
                )
                await job_manager.update_job_state(new_job_id, JobState.INGESTING)
                meta = await adapter.extract_metadata(lead.source_url)
                await job_manager.save_extracted_metadata(new_job_id, meta)
                await job_manager.update_job_state(new_job_id, JobState.SOURCE_READY)
                await scout.update_lead_status(lead.id, "drafted", job_id=new_job_id)
                context.user_data["waiting_for_insight"] = new_job_id
                await context.bot.send_message(
                    chat_id=query.message.chat_id,
                    text=(
                        f"🎬 <b>Drafting Scout Lead:</b> {html.escape(lead.title[:90])}\n\n"
                        f"💡 Suggested pitch: <i>{html.escape(lead.pitch or '')}</i>\n\n"
                        "Reply with your editorial angle/insight, or type <code>skip</code>."
                    ),
                    parse_mode="HTML",
                )
                return
            except Exception as exc:
                logger.warning(f"Scout video extraction fell back to title-card B-roll ({exc})")

        # 2. Article / Paper / GitHub lead -> generate Title Card + optional og:image
        assets_dir = Path(settings.paths.assets_dir)
        assets_dir.mkdir(parents=True, exist_ok=True)
        card_path = assets_dir / f"scout_{lead.id}_card.png"
        VideoRenderer(settings).generate_title_card_image(
            output_path=card_path,
            headline=lead.title,
            badge=lead.source_kind.upper(),
            subtitle=lead.pitch or lead.summary,
        )
        media_refs = [{"url": f"local://{card_path}", "type": "image"}]
        og_img = await scout.extract_preview_image(lead.source_url)
        if og_img:
            media_refs.append({"url": og_img, "type": "image"})

        new_job_id = await job_manager.create_job_from_scout_lead(
            source_url=lead.source_url,
            source_platform=lead.source_kind,
            title=lead.title,
            summary=lead.summary,
            pitch=lead.pitch or "",
            telegram_chat_id=query.message.chat_id,
            media_refs=media_refs,
            correlation_id=corr_id,
        )
        await scout.update_lead_status(lead.id, "drafted", job_id=new_job_id)
        context.user_data[f"broll_refs_{new_job_id}"] = media_refs
        context.user_data[f"pending_insight_{new_job_id}"] = lead.pitch

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("✨ Auto-Draft (Title Card + Ken Burns)", callback_data=f"brolldone_{new_job_id}")],
            [InlineKeyboardButton("🎞️ Add Clips / Photos (Multi-Clip)", callback_data=f"addbroll_{new_job_id}")],
        ])
        await context.bot.send_message(
            chat_id=query.message.chat_id,
            text=(
                f"🎬 <b>Scout Draft Initialized</b> (<code>{new_job_id[-8:]}</code>)\n"
                f"<b>Topic:</b> {html.escape(lead.title[:100])}\n"
                f"🖼️ Prepared <b>{len(media_refs)}</b> visual asset(s) with Ken Burns motion.\n\n"
                "Draft narration right away or attach extra video/photo clips first:"
            ),
            parse_mode="HTML",
            reply_markup=keyboard,
        )

    elif action == "addbroll":
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        from src.telegram_bot.handlers import clear_waiting_states

        clear_waiting_states(context.user_data, keep="waiting_for_broll")
        context.user_data["waiting_for_broll"] = job_id
        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton("✅ Done — Draft Script", callback_data=f"brolldone_{job_id}")]
        ])
        await _safe_edit_message_text(
            query,
            text=(
                f"🎞️ <b>Upload Multi-Clip B-Roll</b> (Job <code>{html.escape(job_id[-8:])}</code>)\n\n"
                "Send 1 to 4 video clips or photos in chat, then tap <b>Done</b> when ready.\n"
                "<i>(Or send /cancel to abort.)</i>"
            ),
            parse_mode="HTML",
            reply_markup=keyboard,
        )

    elif action == "brolldone":
        from src.telegram_bot.handlers import process_editorial_draft

        if context.user_data.get("waiting_for_broll") == job_id:
            context.user_data.pop("waiting_for_broll", None)
        insight = context.user_data.pop(f"pending_insight_{job_id}", None)
        await _safe_edit_message_text(
            query,
            text="🚀 <b>Starting Script &amp; Motion Render Prep...</b>",
            parse_mode="HTML",
        )
        asyncio.create_task(
            process_editorial_draft(
                query.message.chat_id,
                context,
                job_id,
                user_insight=insight,
            )
        )

    elif action.startswith("revise-caption-"):
        from src.telegram_bot.handlers import clear_waiting_states

        platform = action.split("-")[2]
        clear_waiting_states(context.user_data, keep="waiting_for_revision")
        safe_orig = html.escape(query.message.text or "")

        await query.edit_message_text(
            text=(
                f"{safe_orig}\n\n"
                f"✏️ <b>CAPTION REVISION REQUESTED</b>\n"
                f"Please reply to this message with your instructions on how to fix the caption for {html.escape(platform)}."
            ),
            parse_mode="HTML",
        )
        
        # Save state for the message handler to catch
        context.user_data["waiting_for_revision"] = job_id
        context.user_data["revision_target"] = "caption"
        context.user_data["current_platform"] = platform
