"""
YouTube Source Adapter.

Implements the SourceAdapter interface for YouTube videos and Shorts.
Uses yt-dlp to extract metadata and video URL robustly.
"""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse

import yt_dlp

from src.adapters.base import SourceAdapter, SourceMetadata, ExtractedMedia, parse_ytdlp_duration
from src.logger import get_logger

logger = get_logger(__name__)


class YouTubeAdapter(SourceAdapter):
    """Adapter for extracting metadata and video files from YouTube."""

    @property
    def platform_name(self) -> str:
        return "youtube"

    async def extract(self, url: str) -> SourceMetadata:
        """Extract metadata and media from YouTube URL using yt-dlp."""
        clean_url = self._clean_url(url)
        logger.info(f"Extracting YouTube metadata using yt-dlp from: {clean_url}")
        
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'dump_single_json': True,
            'extract_flat': False,
            'extractor_args': {
                'youtube': {
                    'player_client': ['android']
                }
            }
        }
        
        try:
            def _extract():
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    return ydl.extract_info(clean_url, download=False)
                    
            info = await asyncio.to_thread(_extract)
            
            if not info:
                raise ValueError("yt-dlp returned no information for this URL.")
                
        except Exception as e:
            logger.error(f"yt-dlp extraction failed: {e}")
            raise ValueError(f"Failed to extract video using yt-dlp. Error: {str(e)}")

        title = info.get("title") or info.get("description", "")
        if title and len(title) > 100:
            title = title[:97] + "..."
            
        description = info.get("description", "")
        image_url = info.get("thumbnail")
        author = info.get("uploader") or info.get("channel") or "YouTube User"
        video_url = info.get("url")
        
        # If url is missing at root (common for DASH streams), pull from requested_formats
        if not video_url and info.get("requested_formats"):
            for f in info.get("requested_formats"):
                if f.get("vcodec") != "none" and f.get("url"):
                    video_url = f.get("url")
                    break
            # Fallback if vcodec check fails but formats exist
            if not video_url:
                video_url = info.get("requested_formats")[0].get("url")
                
        media = []
        if video_url:
            media.append(
                ExtractedMedia(
                    url=video_url,
                    media_type="video",
                    duration_seconds=parse_ytdlp_duration(info),
                )
            )
        elif image_url:
            media.append(ExtractedMedia(url=image_url, media_type="image"))

        if not video_url and not image_url:
            raise ValueError("Could not extract any metadata or media from YouTube post.")

        return SourceMetadata(
            platform=self.platform_name,
            original_url=clean_url,
            author=author,
            title=title or "YouTube Video",
            caption=description,
            media=media,
        )

    def _clean_url(self, url: str) -> str:
        """
        Clean the URL but preserve query parameters for YouTube 
        since /watch?v=ID relies on them.
        """
        return url
