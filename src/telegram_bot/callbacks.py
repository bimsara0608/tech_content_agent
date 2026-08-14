"""
Telegram bot callback handlers for Tech Content Agent.

This module handles the clicks on Inline Keyboard Buttons (like Approve/Revise).
"""

from __future__ import annotations

from telegram import Update
from telegram.ext import ContextTypes
import asyncio

from src.logger import get_logger, set_correlation_id
from src.state.machine import JobState
from src.telegram_bot.job_manager import JobManager

logger = get_logger(__name__)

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
    
    # Answer the query to stop the loading animation on the button
    await query.answer()
    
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
    
    if action == "approve":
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
        from src.telegram_bot.handlers import process_publishing_pipeline
        await query.message.delete()
        await process_publishing_pipeline(query.message.chat_id, context, job_id)
        
    elif action.startswith("approve-caption-"):
        platform = action.split("-")[2]
        from src.telegram_bot.handlers import process_platform_publish
        await process_platform_publish(query.message.chat_id, context, job_id, platform, query.message.message_id)
        
    elif action.startswith("revise-caption-"):
        platform = action.split("-")[2]
        
        await query.edit_message_text(
            text=f"{query.message.text}\n\n✏️ **CAPTION REVISION REQUESTED**\nPlease reply to this message with your instructions on how to fix the caption for {platform}.",
            parse_mode="Markdown"
        )
        
        # Save state for the message handler to catch
        context.user_data["waiting_for_revision"] = job_id
        context.user_data["revision_target"] = "caption"
        context.user_data["current_platform"] = platform
