"""
Core Telegram Bot setup and polling engine.

This module initializes the python-telegram-bot Application, configures it
with our settings and handlers, and starts the polling loop.
"""

from __future__ import annotations

import logging
from typing import Any

from telegram.ext import Application, CommandHandler
from telegram.request import HTTPXRequest

from src.config import Settings
from src.logger import get_logger
from src.telegram_bot.handlers import start_command

logger = get_logger(__name__)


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
        .build()
    )

    # 3. Store our global settings inside the bot's context data so handlers can access them
    application.bot_data["settings"] = settings
    application.bot_data["authorized_users"] = settings.authorized_user_ids

    # 4. Register our handlers
    # When a user types /start, it triggers the start_command function we wrote
    from telegram.ext import MessageHandler, filters, CallbackQueryHandler
    from src.telegram_bot.handlers import (
        handle_message, handle_video, status_command, history_command, cancel_command
    )
    from src.telegram_bot.callbacks import handle_callback_query
    
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("status", status_command))
    application.add_handler(CommandHandler("history", history_command))
    application.add_handler(CommandHandler("cancel", cancel_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(MessageHandler(filters.VIDEO | filters.Document.VIDEO, handle_video))
    application.add_handler(CallbackQueryHandler(handle_callback_query))

    # 5. Start polling! 
    # This will constantly ask Telegram "Do you have new messages?" and trigger handlers automatically.
    logger.info("Bot started successfully. Polling for updates...")
    
    # Run_polling is a blocking call. It takes over the main thread.
    application.run_polling(drop_pending_updates=True)
