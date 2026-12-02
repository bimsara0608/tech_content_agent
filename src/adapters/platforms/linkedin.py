"""
LinkedIn Source Adapter.

Implements the SourceAdapter interface for LinkedIn posts.
Uses yt-dlp to extract the video completely anonymously and free.
"""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse, urlunparse

import yt_dlp

from src.adapters.base import SourceAdapter, SourceMetadata, ExtractedMedia, parse_ytdlp_duration
from src.logger import get_logger

logger = get_logger(__name__)


class LinkedInAdapter(SourceAdapter):
    """Adapter for extracting metadata and video files from LinkedIn posts."""

    @property
    def platform_name(self) -> str:
        return "linkedin"

    async def extract(self, url: str) -> SourceMetadata:
        """
        Extract metadata and video from a LinkedIn URL using yt-dlp.
        This completely bypasses API limits and login walls!
        """
        clean_url = self._clean_url(url)
        logger.info(f"Extracting LinkedIn metadata using yt-dlp from: {clean_url}")
        
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'dump_single_json': True,
            'extract_flat': False,
        }
        
        try:
            # Run yt-dlp synchronously in a background thread to prevent blocking
            def _extract():
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    return ydl.extract_info(clean_url, download=False)
                    
            info = await asyncio.to_thread(_extract)
            
            if not info:
                raise ValueError("yt-dlp returned no information for this URL.")
                
        except Exception as e:
            logger.error(f"yt-dlp extraction failed: {e}")
            raise ValueError(f"Failed to extract video using yt-dlp. Error: {str(e)}")

        title = info.get("title")
        description = info.get("description", "")
        image_url = info.get("thumbnail")
        author = info.get("uploader") or info.get("channel") or "LinkedIn User"
        
        # Sometimes author is embedded in the title as "Author Name | LinkedIn"
        # or title is something like "Topic | 15 comments"
        if title and " | " in title:
            parts = title.split(" | ")
            potential_author = parts[-1].strip()
            # If the last part is clearly not a name (like '15 comments'), ignore it
            if "comment" not in potential_author.lower() and "reaction" not in potential_author.lower() and "linkedin" not in potential_author.lower():
                if author == "LinkedIn User":
                    author = potential_author
            title = parts[0].strip()

        # yt-dlp automatically resolves the best video URL natively!
        video_url = info.get("url")
        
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

        if not title and not video_url and not image_url:
            raise ValueError("Could not extract any metadata or media from LinkedIn post.")

        return SourceMetadata(
            platform=self.platform_name,
            original_url=clean_url,
            author=author,
            title=title or "LinkedIn Post",
            caption=description,
            media=media,
        )

    def _clean_url(self, url: str) -> str:
        """Remove query parameters from the URL."""
        parsed = urlparse(url)
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))
