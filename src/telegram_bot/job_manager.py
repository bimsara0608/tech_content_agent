"""
Job Manager for bridging the Telegram Bot with the Database.

This module handles the creation of ContentJobs in the SQLite database
and manages their state transitions using the State Machine we built in Stage 1.
"""

from __future__ import annotations

import json
import uuid
import aiosqlite
from datetime import datetime

from src.logger import get_logger
from src.state.machine import JobState
from src.adapters.base import SourceMetadata
from src.config import Settings

logger = get_logger(__name__)


class JobManager:
    """Manages ContentJob lifecycle in the database."""

    def __init__(self, settings: Settings):
        self.db_path = settings.paths.db_file

    async def create_job_from_url(
        self, 
        url: str, 
        platform: str, 
        telegram_chat_id: int, 
        telegram_message_id: int,
        correlation_id: str
    ) -> str:
        """
        Creates a new ContentJob in the database with the RECEIVED state.
        Returns the new Job ID.
        """
        job_id = str(uuid.uuid4())
        
        # We use aiosqlite because our bot is fully asynchronous.
        # This prevents the bot from freezing while waiting for the hard drive.
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO content_jobs (
                    id, source_url, source_platform, current_state, 
                    telegram_chat_id, telegram_message_id, correlation_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id, 
                    url, 
                    platform, 
                    JobState.RECEIVED.value,
                    telegram_chat_id,
                    telegram_message_id,
                    correlation_id
                )
            )
            await db.commit()
            
        logger.info(f"Created new ContentJob: {job_id}")
        return job_id

    async def update_job_state(self, job_id: str, new_state: JobState, error_msg: str = None) -> None:
        """Update the state of a job in the database."""
        async with aiosqlite.connect(self.db_path) as db:
            query = """
                UPDATE content_jobs 
                SET previous_state = current_state, 
                    current_state = ?, 
                    state_changed_at = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE id = ?
            """
            now = datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
            await db.execute(query, (new_state.value, now, error_msg, now, job_id))
            await db.commit()
            
        logger.info(f"Job {job_id} transitioned to {new_state.value}")

    async def save_extracted_metadata(self, job_id: str, metadata: SourceMetadata) -> None:
        """Save the successfully extracted metadata into the database."""
        
        # Convert our Python dataclasses to JSON strings so SQLite can store them
        media_json = json.dumps([{"url": m.url, "type": m.media_type} for m in metadata.media])
        
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                UPDATE content_jobs 
                SET source_author = ?,
                    source_caption = ?,
                    source_media_refs = ?,
                    extraction_status = 'success',
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    metadata.author,
                    metadata.caption or metadata.title, # Prioritize the long caption!
                    media_json,
                    datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'),
                    job_id
                )
            )
            await db.commit()
            
        logger.info(f"Saved extracted metadata for Job {job_id}")

    async def save_fallback_metadata(self, job_id: str, caption: str = None, media_file_id: str = None) -> None:
        """Save manually provided fallback data to the database."""
        async with aiosqlite.connect(self.db_path) as db:
            if caption:
                await db.execute(
                    "UPDATE content_jobs SET source_caption = ?, updated_at = ? WHERE id = ?",
                    (caption, datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'), job_id)
                )
                logger.info(f"Saved fallback caption for Job {job_id}")
                
            if media_file_id:
                # We store the Telegram file_id in the media_refs array temporarily
                media_json = json.dumps([{"url": f"telegram://{media_file_id}", "type": "video"}])
                await db.execute(
                    "UPDATE content_jobs SET source_media_refs = ?, updated_at = ? WHERE id = ?",
                    (media_json, datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'), job_id)
                )
                logger.info(f"Saved fallback video for Job {job_id}")
                
            await db.commit()

    async def create_job_from_scout_lead(
        self,
        source_url: str,
        source_platform: str,
        title: str,
        summary: str,
        pitch: str,
        telegram_chat_id: int,
        media_refs: list[dict],
        correlation_id: str,
    ) -> str:
        """Create a pre-populated SOURCE_READY ContentJob from a Trend Scout lead."""
        job_id = str(uuid.uuid4())
        now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        caption_parts = [title.strip()]
        if summary:
            caption_parts.append(summary.strip())
        if pitch:
            caption_parts.append(f"Suggested angle: {pitch.strip()}")
        caption = "\n\n".join(caption_parts)
        meta_json = json.dumps({"title": title, "official_url": source_url})
        media_json = json.dumps(media_refs)

        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO content_jobs (
                    id, source_url, source_platform, source_author,
                    source_caption, source_metadata, source_media_refs,
                    extraction_status, current_state, telegram_chat_id,
                    correlation_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'success', ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    source_url,
                    source_platform,
                    source_platform.upper(),
                    caption,
                    meta_json,
                    media_json,
                    JobState.SOURCE_READY.value,
                    telegram_chat_id,
                    correlation_id,
                    now,
                    now,
                ),
            )
            await db.commit()

        logger.info(f"Created ContentJob {job_id} from Scout lead ({source_platform})")
        return job_id

    async def save_broll_media_refs(self, job_id: str, media_refs: list[dict]) -> None:
        """Persist multi-clip B-roll media references (`[{url, type}, ...]`) for a job."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "UPDATE content_jobs SET source_media_refs = ?, updated_at = ? WHERE id = ?",
                (json.dumps(media_refs), datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), job_id),
            )
            await db.commit()
        logger.info(f"Saved {len(media_refs)} B-roll asset reference(s) for Job {job_id}")
