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
        asyncio.create_task(process_video_pipeline(query.message.chat_id, context, job_id))

    elif action == "revise-audio":
        await query.edit_message_caption(
            caption=f"{query.message.caption}\n\n✏️ <b>AUDIO REVISION REQUESTED</b>\nPlease reply to this message with your instructions on how to fix the narration.",
            parse_mode="HTML"
        )
        
        # We reuse the waiting_for_revision state, but since the job is in WAITING_AUDIO_APPROVAL,
        # it will be handled appropriately in handle_message to loop back to audio generation.
        context.user_data["waiting_for_revision"] = job_id
