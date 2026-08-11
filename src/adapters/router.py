"""
URL Router for Source Adapters.

This module is responsible for analyzing incoming URLs, matching them to the
correct social media platform using regular expressions, and returning the
appropriate adapter instance.
"""

from __future__ import annotations

import re

from src.adapters.base import SourceAdapter
from src.adapters.platforms.linkedin import LinkedInAdapter
from src.adapters.platforms.facebook import FacebookAdapter
from src.adapters.platforms.instagram import InstagramAdapter
from src.adapters.platforms.tiktok import TikTokAdapter
from src.adapters.platforms.youtube import YouTubeAdapter
from src.logger import get_logger

logger = get_logger(__name__)


class URLRouter:
    """Routes URLs to their specific platform adapters."""

    def __init__(self):
        # Map Regex patterns to the corresponding adapter class.
        self._routes: dict[re.Pattern, type[SourceAdapter]] = {
            re.compile(r"https?://(?:www\.)?linkedin\.com/.*"): LinkedInAdapter,
            re.compile(r"https?://(?:www\.)?instagram\.com/.*"): InstagramAdapter,
            re.compile(r"https?://(?:www\.|vt\.|vm\.)?tiktok\.com/.*"): TikTokAdapter,
            re.compile(r"https?://(?:www\.)?facebook\.com/.*"): FacebookAdapter,
            re.compile(r"https?://fb\.watch/.*"): FacebookAdapter,
            re.compile(r"https?://(?:www\.)?youtube\.com/.*"): YouTubeAdapter,
            re.compile(r"https?://youtu\.be/.*"): YouTubeAdapter,
        }

    def get_adapter(self, url: str) -> SourceAdapter:
        """
        Identify the platform from the URL and return the correct adapter instance.
        
        Args:
            url: The URL to route.
            
        Returns:
            An instantiated SourceAdapter subclass.
            
        Raises:
            ValueError: If the URL doesn't match any supported platform.
        """
        for pattern, adapter_class in self._routes.items():
            if pattern.match(url):
                logger.info(f"Routed URL to {adapter_class.__name__}")
                return adapter_class()
                
        # If no regex matches, we throw an error. The bot will catch this 
        # and trigger the "Manual Fallback" flow!
        logger.warning(f"No adapter found for URL: {url}")
        raise ValueError("Unsupported or invalid URL.")

# Global instance of the router
router = URLRouter()
