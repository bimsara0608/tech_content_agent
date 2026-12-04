"""
Asset Manager.

Responsible for downloading the background video from either:
1. The original platform (HTTP download)
2. Telegram (Manual fallback upload)
"""

from __future__ import annotations

import os
import sys
import json
import httpx
import aiosqlite
from pathlib import Path

from telegram.ext import ContextTypes

from src.logger import get_logger
from src.config import Settings

logger = get_logger(__name__)

class AssetManager:
    """Manages downloading and storing raw media assets."""

    def __init__(self, settings: Settings, context: ContextTypes.DEFAULT_TYPE = None):
        self.settings = settings
        self.db_path = settings.paths.db_file
        self.assets_dir = Path(settings.paths.assets_dir)
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.context = context # Needed to download from Telegram

    async def fetch_source_media(self, job_id: str) -> tuple[str, str]:
        """
        Looks up the source media for the job and downloads it.
        Returns a tuple of (local_path, media_type) where media_type is 'video' or 'image'.
        """
        logger.info(f"AssetManager fetching source media for Job {job_id}")
        
        # 1. Look up the media references from the DB
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT source_url, source_media_refs FROM content_jobs WHERE id = ?", (job_id,))
            row = await cursor.fetchone()
            
            if not row or not row["source_media_refs"]:
                raise ValueError(f"No media references found for Job {job_id}")
                
            refs = json.loads(row["source_media_refs"])
            source_url = row["source_url"]
            
        if not refs:
            raise ValueError(f"Media references array is empty for Job {job_id}")
            
        # Try to find a video, fallback to image
        media_url = None
        media_type = None
        
        for ref in refs:
            if ref.get("type") == "video":
                media_url = ref.get("url")
                media_type = "video"
                break
                
        if not media_url:
            for ref in refs:
                if ref.get("type") == "image":
                    media_url = ref.get("url")
                    media_type = "image"
                    break
                    
        if not media_url:
            raise ValueError(f"No usable media found in references for Job {job_id}")

        if media_url.startswith("local://"):
            local_p = media_url[len("local://"):]
            if not Path(local_p).exists():
                raise ValueError(f"Local asset not found: {local_p}")
            return local_p, media_type

        # Determine extension based on type
        ext = ".mp4" if media_type == "video" else Path(media_url.split("?", 1)[0]).suffix or ".jpg"
        if ext.lower() not in (".mp4", ".mov", ".jpg", ".jpeg", ".png", ".webp"):
            ext = ".mp4" if media_type == "video" else ".jpg"
        output_path = self.assets_dir / f"{job_id}_source{ext}"
        
        # 2. Download from Telegram if it's a fallback video
        if media_url.startswith("telegram://"):
            if not self.context:
                raise ValueError("AssetManager needs Telegram Context to download fallback videos.")
                
            file_id = media_url.replace("telegram://", "")
            logger.info(f"Downloading fallback video {file_id} from Telegram")
            
            # Use python-telegram-bot to get the file
            tg_file = await self.context.bot.get_file(file_id)
            await tg_file.download_to_drive(custom_path=output_path)
            
        # 3. Download from HTTP if it's a scraped video
        elif media_url.startswith("http"):
            if media_type == "video" and source_url and not source_url.startswith("telegram://"):
                logger.info(f"Downloading video via yt-dlp from original source URL: {source_url}")
                import asyncio
                cmd = [
                    sys.executable, "-m", "yt_dlp",
                    "-f", "b", # best video/audio format
                    "-o", str(output_path),
                    "--no-playlist",
                    "--extractor-args", "youtube:player_client=android",
                    source_url
                ]
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await process.communicate()
                
                if process.returncode == 0 and output_path.exists():
                    logger.info(f"Successfully downloaded source media via yt-dlp to {output_path.name}")
                    return str(output_path), media_type
                else:
                    logger.warning(f"yt-dlp download failed: {stderr.decode(errors='replace').strip()}. Falling back to raw HTTP get.")

            logger.info(f"Downloading media directly via HTTP from {media_url}")
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.get(media_url, follow_redirects=True)
                response.raise_for_status()
                
                with open(output_path, "wb") as f:
                    for chunk in response.iter_bytes(chunk_size=8192):
                        f.write(chunk)
        else:
            raise ValueError(f"Unknown media URL format: {media_url}")
            
        logger.info(f"Successfully downloaded source media to {output_path.name}")
        return str(output_path), media_type

    async def fetch_all_source_media(self, job_id: str, max_clips: int = 4) -> list[tuple[str, str]]:
        """
        Download or resolve up to `max_clips` media assets referenced by `source_media_refs`
        for multi-clip B-roll rendering. Falls back to primary `fetch_source_media` when single.
        """
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT source_media_refs FROM content_jobs WHERE id = ?",
                (job_id,),
            )
            row = await cursor.fetchone()

        if not row or not row["source_media_refs"]:
            return []

        refs = json.loads(row["source_media_refs"]) or []
        if len(refs) <= 1:
            path, mtype = await self.fetch_source_media(job_id)
            return [(path, mtype)]

        resolved: list[tuple[str, str]] = []
        for idx, ref in enumerate(refs[:max_clips]):
            murl = (ref.get("url") or "").strip()
            mtype = ref.get("type") or "image"
            if not murl:
                continue
            if murl.startswith("local://"):
                local_p = murl[len("local://"):]
                if Path(local_p).exists():
                    resolved.append((local_p, mtype))
                continue

            ext = ".mp4" if mtype == "video" else (Path(murl.split("?", 1)[0]).suffix or ".jpg")
            if ext.lower() not in (".mp4", ".mov", ".jpg", ".jpeg", ".png", ".webp"):
                ext = ".mp4" if mtype == "video" else ".jpg"
            out_path = self.assets_dir / f"{job_id}_broll_{idx}{ext}"
            if murl.startswith("telegram://") and self.context:
                file_id = murl.replace("telegram://", "")
                tg_file = await self.context.bot.get_file(file_id)
                await tg_file.download_to_drive(custom_path=out_path)
                resolved.append((str(out_path), mtype))
            elif murl.startswith("http"):
                try:
                    async with httpx.AsyncClient(timeout=45.0, follow_redirects=True) as client:
                        resp = await client.get(murl)
                        resp.raise_for_status()
                        out_path.write_bytes(resp.content)
                    resolved.append((str(out_path), mtype))
                except Exception as exc:
                    logger.warning(f"Skipping unreachable B-roll asset {murl}: {exc}")

        if not resolved:
            path, mtype = await self.fetch_source_media(job_id)
            return [(path, mtype)]
        return resolved
