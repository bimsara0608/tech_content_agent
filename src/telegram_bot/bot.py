"""
Core Telegram Bot setup and polling engine.

This module initializes the python-telegram-bot Application, configures it
with our settings and handlers, and starts the polling loop.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from telegram.ext import Application, CommandHandler
from telegram.request import HTTPXRequest

from src.config import Settings
from src.logger import get_logger
from src.scheduler import PublishScheduler
from src.telegram_bot.handlers import start_command

logger = get_logger(__name__)


async def _on_post_init(application: Application) -> None:
    """Start the background PublishScheduler and AnalyticsCollector workers."""
    settings: Settings = application.bot_data["settings"]
    if settings.scheduling.enabled:
        scheduler = PublishScheduler(settings)
        scheduler.ensure_schema()
        application.bot_data["scheduler"] = scheduler
        application.bot_data["scheduler_task"] = asyncio.create_task(
            scheduler.run_worker_loop(bot=application.bot)
        )
    else:
        logger.info("PublishScheduler disabled in settings.")

    if settings.analytics.enabled:
        from src.analytics import AnalyticsCollector

        collector = AnalyticsCollector(settings)
        collector.ensure_schema()
        application.bot_data["analytics_collector"] = collector
        application.bot_data["analytics_task"] = asyncio.create_task(
            collector.run_worker_loop(bot=application.bot)
        )
    else:
        logger.info("AnalyticsCollector disabled in settings.")

    if settings.scout.enabled:
        from src.agents.scout import TrendScoutAgent

        scout = TrendScoutAgent(settings)
        scout.ensure_schema()
        application.bot_data["scout_agent"] = scout
        application.bot_data["scout_task"] = asyncio.create_task(
            scout.run_worker_loop(bot=application.bot)
        )
    else:
        logger.info("TrendScout disabled in settings.")


async def _on_post_shutdown(application: Application) -> None:
    """Gracefully stop background workers on bot exit."""
    for key in ("scheduler_task", "analytics_task", "scout_task"):
        task = application.bot_data.get(key)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass


async def _on_error(update: object, context) -> None:
    """Log unhandled Telegram handler exceptions visibly and notify user safely."""
    import html as _html

    logger.error("Unhandled Telegram bot exception", exc_info=context.error)
    try:
        chat = getattr(update, "effective_chat", None)
        if chat and context.bot:
            err_preview = _html.escape(str(context.error or "Unknown error")[:300])
            await context.bot.send_message(
                chat_id=chat.id,
                text=f"⚠️ <b>Something went wrong:</b>\n<code>{err_preview}</code>",
                parse_mode="HTML",
            )
    except Exception:
        pass


def start_bot(settings: Settings) -> None:
    """
    Initialize and start the Telegram bot in polling mode.
    
    This function blocks the main thread and keeps the bot running
    until the user presses Ctrl+C.
    """
    if not settings.telegram_bot_token:
        logger.error("Cannot start bot: TELEGRAM_BOT_TOKEN is not set.")
        return

    logger.info("Initializing Telegram bot application...")

    # 1. We increase the connection pool size and timeout to handle heavy media uploads later
    req = HTTPXRequest(connection_pool_size=8, read_timeout=30, write_timeout=30)
    
    # 2. Build the Application using the builder pattern
    application = (
        Application.builder()
        .token(settings.telegram_bot_token)
        .request(req)
        .post_init(_on_post_init)
        .post_shutdown(_on_post_shutdown)
        .build()
    )

    # 3. Store our global settings inside the bot's context data so handlers can access them
    application.bot_data["settings"] = settings
    application.bot_data["authorized_users"] = settings.authorized_user_ids

    # 4. Register our handlers
    # When a user types /start, it triggers the start_command function we wrote
    from telegram.ext import MessageHandler, filters, CallbackQueryHandler
    from src.telegram_bot.handlers import (
        handle_message,
        handle_video,
        status_command,
        history_command,
        cancel_command,
        queue_command,
        analytics_command,
        logstats_command,
        scout_command,
    )
    from src.telegram_bot.callbacks import handle_callback_query
    
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("history", history_command))
    application.add_handler(CommandHandler("queue", queue_command))
    application.add_handler(CommandHandler("analytics", analytics_command))
    application.add_handler(CommandHandler("logstats", logstats_command))
    application.add_handler(CommandHandler("scout", scout_command))
    application.add_handler(CommandHandler("cancel", cancel_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(MessageHandler(filters.VIDEO | filters.Document.VIDEO | filters.PHOTO, handle_video))
    application.add_handler(CallbackQueryHandler(handle_callback_query))
    application.add_error_handler(_on_error)

    # 5. Start polling! 
    # This will constantly ask Telegram "Do you have new messages?" and trigger handlers automatically.
    logger.info("Bot started successfully. Polling for updates...")
    
    # Run_polling is a blocking call. It takes over the main thread.
    application.run_polling(drop_pending_updates=True)
