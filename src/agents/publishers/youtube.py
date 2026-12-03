"""
YouTube Shorts Caption Agent.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field

from src.agents.editorial import StorySpec
from src.agents.llm_client import LLMClient
from src.agents.publishers import merge_official_url_into_first_comment
from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)


class YoutubeCaption(BaseModel):
    """Structured output for YouTube Shorts."""
    title: str = Field(description="Front-loaded SEO video title. Max 60 characters. Engaging, clickable, NO hashtags.")
    description: str = Field(description="A short 2-3 sentence keyword-rich description ending with 3-5 relevant hashtags including #Shorts.")
    tags: list[str] = Field(
        default_factory=list,
        description="5-12 concise search tags/keywords for YouTube metadata (without # prefix).",
    )
    first_comment: Optional[str] = Field(
        default=None,
        description=(
            "Optional pinned/first comment pointing to the official company or product page URL "
            "(NEVER an Instagram/TikTok/video link) plus a quick viewer question."
        ),
    )


def sanitize_youtube_caption(
    caption: YoutubeCaption,
    official_url: Optional[str] = None,
    org_or_product: Optional[str] = None,
) -> YoutubeCaption:
    """Clean hashtags out of tags, deduplicate preserving order, and normalize first_comment."""
    cleaned_tags: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    for raw in caption.tags or []:
        tag = str(raw).lstrip("#").strip()
        if not tag:
            continue
        key = tag.lower()
        if key in seen:
            continue
        # YouTube enforces a 500-character budget across all tags
        added_len = len(tag) + (2 if " " in tag else 0) + (1 if cleaned_tags else 0)
        if total_chars + added_len > 450:
            break
        seen.add(key)
        cleaned_tags.append(tag)
        total_chars += added_len
        if len(cleaned_tags) >= 12:
            break

    title = " ".join((caption.title or "").split())
    first_comment = (
        merge_official_url_into_first_comment(
            caption.first_comment,
            official_url=official_url,
            org_or_product=org_or_product,
        )
        if (caption.first_comment or official_url)
        else None
    )
    return YoutubeCaption(
        title=title,
        description=(caption.description or "").strip(),
        tags=cleaned_tags,
        first_comment=first_comment,
    )


class YoutubeCaptionAgent:
    """Expert agent for generating SEO-optimized YouTube Shorts titles, descriptions, and tags."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)
        
    async def generate_caption(self, spec: StorySpec) -> YoutubeCaption:
        """Generates a new SEO-optimized YouTube Shorts caption."""
        official_url = (
            getattr(spec.research_report, "official_product_url", None)
            if getattr(spec, "research_report", None)
            else None
        )
        org_or_product = (
            (getattr(spec.research_report, "official_creator_or_org", None) if getattr(spec, "research_report", None) else None)
            or spec.attribution.original_organization
            or spec.attribution.original_creator
            or spec.topic
        )
        system_prompt = (
            "You are an expert YouTube Shorts creator and search optimization strategist. "
            "Write a high-CTR title, concise searchable description, clean YouTube tags, and a helpful first comment.\n\n"
            "RULES:\n"
            "1. Title MUST be under 60 characters and FRONT-LOAD the core product or mechanism keyword in the first 3-5 words.\n"
            "2. Title MUST NOT contain hashtags or clickbait exaggeration.\n"
            "3. Description should be 2-3 sentences integrating verified technical keywords naturally.\n"
            "4. Description MUST end with 3-5 highly relevant hashtags including #Shorts.\n"
            "5. Provide 6-12 concise search keywords in `tags` (NO # symbols, mix specific tech terms and broader category terms).\n"
            "6. In `first_comment`, write a concise engagement question + include the Official Product/Company URL "
            "(if provided) so viewers can check the official specs. NEVER put Instagram/TikTok/reel video URLs or invent links."
        )
        
        research_block = (
            f"\n\n{spec.research_report.to_prompt_block()}"
            if getattr(spec, "research_report", None)
            else ""
        )
        script_text = " ".join(s.text for s in spec.script) if isinstance(spec.script, list) else str(spec.script)
        user_prompt = (
            f"Topic: {spec.topic}\n"
            f"Official Company / Product URL (for first_comment if present): {official_url or 'None found'}\n\n"
            f"Voiceover Script:\n{script_text}\n\n"
            f"Core Insight/Angle:\n{spec.editorial_angle}"
            f"{research_block}"
        )
        
        caption = await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=YoutubeCaption
        )
        return sanitize_youtube_caption(
            caption,
            official_url=official_url,
            org_or_product=org_or_product,
        )
        
    async def revise_caption(self, current_caption: YoutubeCaption, instructions: str) -> YoutubeCaption:
        """Revises an existing YouTube Shorts caption while keeping SEO rules intact."""
        system_prompt = (
            "You are an expert YouTube Shorts creator. You previously wrote a title, description, tags, and first_comment, "
            "but the user has requested some revisions. Apply their instructions precisely while maintaining "
            "the core rules: front-loaded Title < 60 chars (no hashtags), short Description with 3-5 hashtags "
            "including #Shorts, 6-12 clean `tags` without #, and preserve `first_comment` official link unless told otherwise."
        )
        
        user_prompt = (
            f"Current Title:\n{current_caption.title}\n\n"
            f"Current Description:\n{current_caption.description}\n\n"
            f"Current Tags:\n{', '.join(current_caption.tags or [])}\n\n"
            f"Current First Comment:\n{current_caption.first_comment or 'None'}\n\n"
            f"User Instructions for Revision:\n{instructions}"
        )
        
        caption = await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=YoutubeCaption
        )
        if not caption.first_comment:
            caption.first_comment = current_caption.first_comment
        return sanitize_youtube_caption(caption)
