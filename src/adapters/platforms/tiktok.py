"""
TikTok Source Adapter.
"""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urlunparse

from src.adapters.base import SourceAdapter, SourceMetadata, ExtractedMedia
from src.logger import get_logger

logger = get_logger(__name__)


class TikTokAdapter(SourceAdapter):
    """Adapter for extracting metadata from TikTok videos."""

    @property
    def platform_name(self) -> str:
        return "tiktok"

    async def extract(self, url: str) -> SourceMetadata:
        logger.info(f"Extracting TikTok metadata from: {url}")
        clean_url = self._clean_url(url)
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        }

        async with httpx.AsyncClient(follow_redirects=True) as client:
            try:
                response = await client.get(clean_url, headers=headers, timeout=15.0)
                response.raise_for_status()
                html = response.text
            except httpx.HTTPError as e:
                logger.error(f"Failed to fetch TikTok URL {clean_url}: {e}")
                raise ValueError(f"Could not access TikTok post. Error: {str(e)}")

        soup = BeautifulSoup(html, "html.parser")
        
        title = self._get_meta_content(soup, "og:title")
        description = self._get_meta_content(soup, "og:description")
        
        media = []
        # TikTok sometimes puts video URL in og:video:secure_url or just og:video
        video_url = self._get_meta_content(soup, "og:video:secure_url") or self._get_meta_content(soup, "og:video")
        image_url = self._get_meta_content(soup, "og:image")
        
        if video_url:
            media.append(ExtractedMedia(url=video_url, media_type="video"))
        elif image_url:
            media.append(ExtractedMedia(url=image_url, media_type="image"))

        return SourceMetadata(
            platform=self.platform_name,
            original_url=clean_url,
            title=title,
            caption=description,
            media=media,
        )

    def _get_meta_content(self, soup: BeautifulSoup, property_name: str) -> str | None:
        tag = soup.find("meta", property=property_name)
        return tag["content"] if tag and tag.get("content") else None

    def _clean_url(self, url: str) -> str:
        parsed = urlparse(url)
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))
