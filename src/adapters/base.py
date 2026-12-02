"""
Base interface for Source Platform Adapters.

This module defines the abstract base class that all platform-specific adapters
(Facebook, Instagram, LinkedIn, TikTok) must inherit from. It ensures a consistent
API for the rest of the application regardless of where the data comes from.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


def parse_ytdlp_duration(info: Optional[dict]) -> Optional[float]:
    """Safely extract positive finite video duration in seconds from yt-dlp info."""
    if not isinstance(info, dict):
        return None
    raw = info.get("duration")
    if raw is None:
        return None
    try:
        val = float(raw)
        if math.isfinite(val) and val > 0:
            return val
    except (TypeError, ValueError):
        pass
    return None


@dataclass
class ExtractedMedia:
    """Represents a media asset extracted from a social media post."""
    url: str
    media_type: str  # 'video' or 'image'
    duration_seconds: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None


@dataclass
class SourceMetadata:
    """
    Standardized metadata extracted from any supported platform.
    This acts as a universal format so the Editorial Agent doesn't need
    to know if the source was LinkedIn or TikTok.
    """
    platform: str           # e.g., 'linkedin', 'tiktok'
    original_url: str
    author: Optional[str] = None
    title: Optional[str] = None
    caption: Optional[str] = None
    media: list[ExtractedMedia] = field(default_factory=list)
    
    # Any extra platform-specific data that might be useful
    raw_tags: dict[str, str] = field(default_factory=dict)


class SourceAdapter(ABC):
    """
    Abstract Base Class for all platform adapters.
    
    By inheriting from ABC and using @abstractmethod, we force every
    subclass (like LinkedInAdapter) to implement the 'extract' method.
    """
    
    @property
    @abstractmethod
    def platform_name(self) -> str:
        """Return the canonical name of the platform (e.g., 'linkedin')."""
        pass

    @abstractmethod
    async def extract(self, url: str) -> SourceMetadata:
        """
        Extract metadata and media links from the given URL.
        
        Args:
            url: The exact URL provided by the user.
            
        Returns:
            SourceMetadata object containing standardized extraction results.
            
        Raises:
            ValueError: If the URL is invalid or extraction fails completely.
        """
        pass
