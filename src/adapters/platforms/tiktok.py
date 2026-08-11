"""
TikTok Source Adapter.

Implements the SourceAdapter interface for TikTok videos.
Uses yt-dlp to extract metadata and video URL robustly.
"""

from __future__ import annotations

import asyncio
from urllib.parse import urlparse, urlunparse

import yt_dlp

from src.adapters.base import SourceAdapter, SourceMetadata, ExtractedMedia
from src.logger import get_logger

logger = get_logger(__name__)


class TikTokAdapter(SourceAdapter):
    """Adapter for extracting metadata and video files from TikTok."""

    @property
    def platform_name(self) -> str:
        return "tiktok"

    async def extract(self, url: str) -> SourceMetadata:
        """Extract metadata and media from TikTok URL using yt-dlp."""
        clean_url = self._clean_url(url)
        logger.info(f"Extracting TikTok metadata using yt-dlp from: {clean_url}")
        
        ydl_opts = {
            'quiet': True,
            'no_warnings': True,
            'dump_single_json': True,
            'extract_flat': False,
            'http_headers': {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-US,en;q=0.5',
            }
        }
        
        info = None
        last_error = None
        for attempt in range(3):
            try:
                def _extract():
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        return ydl.extract_info(clean_url, download=False)
                        
                info = await asyncio.to_thread(_extract)
                if info:
                    break
            except Exception as e:
                last_error = e
                logger.warning(f"yt-dlp TikTok extraction failed on attempt {attempt + 1}: {e}")
                await asyncio.sleep(2)
                
        if not info:
            raise ValueError(f"Failed to extract TikTok video after 3 attempts. Last error: {str(last_error)}")

        title = info.get("title") or info.get("description", "")
        if title and len(title) > 100:
            title = title[:97] + "..."
            
        description = info.get("description", "")
        image_url = info.get("thumbnail")
        author = info.get("uploader") or info.get("channel") or "TikTok User"
        video_url = info.get("url")
        
        media = []
        if video_url:
            media.append(ExtractedMedia(url=video_url, media_type="video"))
        elif image_url:
            media.append(ExtractedMedia(url=image_url, media_type="image"))

        if not video_url and not image_url:
            raise ValueError("Could not extract any metadata or media from TikTok post.")

        return SourceMetadata(
            platform=self.platform_name,
            original_url=clean_url,
            author=author,
            title=title or "TikTok Post",
            caption=description,
            media=media,
        )

    def _clean_url(self, url: str) -> str:
        """Remove query parameters from the URL."""
        parsed = urlparse(url)
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))
