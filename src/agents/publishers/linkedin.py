"""
LinkedIn Post Caption Agent.
"""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field

from src.agents.editorial import StorySpec
from src.agents.llm_client import LLMClient
from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)


class LinkedinCaption(BaseModel):
    """Structured output for a LinkedIn video post."""

    title: str = Field(
        description="Short video title for the LinkedIn media attachment (max 70 chars, no hashtags)."
    )
    commentary: str = Field(
        description=(
            "Concise LinkedIn post (50-85 words body + explicit original owner Credit line + 3-4 hashtags, "
            "plain text without markdown asterisks)."
        )
    )


def _format_attribution_context(
    spec: StorySpec,
    source_platform: Optional[str] = None,
    source_author: Optional[str] = None,
    source_url: Optional[str] = None,
) -> str:
    """Build explicit attribution instructions from StorySpec and source metadata."""
    attr = spec.attribution
    parts: list[str] = []
    if attr.original_creator:
        parts.append(f"Original Creator: {attr.original_creator}")
    if attr.original_organization:
        parts.append(f"Original Organization: {attr.original_organization}")
    if attr.post_uploader:
        parts.append(f"Source Post Uploader: {attr.post_uploader}")
    if source_author and source_author not in (attr.original_creator, attr.post_uploader):
        parts.append(f"Source Account: {source_author}")
    if source_platform:
        parts.append(f"Source Platform: {source_platform}")
    if source_url:
        parts.append(f"Source URL: {source_url}")
    if attr.evidence:
        parts.append(f"Attribution Evidence: {attr.evidence}")

    if not parts:
        return "No verified creator/organization metadata available (do NOT invent a name)."
    return "\n".join(parts)


class LinkedinCaptionAgent:
    """Generates and revises concise, attribution-first LinkedIn engineering posts."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)

    async def generate_caption(
        self,
        spec: StorySpec,
        source_platform: Optional[str] = None,
        source_author: Optional[str] = None,
        source_url: Optional[str] = None,
    ) -> LinkedinCaption:
        """Generate a short, attribution-first LinkedIn post from a StorySpec."""
        persona = self.settings.editorial.persona or "Mechatronics/Robotics engineer"
        attribution_context = _format_attribution_context(
            spec,
            source_platform=source_platform,
            source_author=source_author,
            source_url=source_url,
        )
        system_prompt = (
            f"You write short, high-signal LinkedIn posts for a personal engineering profile ({persona}).\n\n"
            "TOP PRIORITY — ORIGINAL OWNER CREDIT:\n"
            "1. Always credit the original creator/organization from the Verified Attribution block.\n"
            "2. Prioritize Original Creator / Original Organization over any reposter/uploader.\n"
            "3. Include a dedicated 'Credit: <Original Creator / Organization>' line right before the hashtags "
            "(and mention them naturally in the post if appropriate). Never invent or guess owners not listed.\n\n"
            "LENGTH & STYLE RULES (STRICT):\n"
            "1. Keep the post SHORT and punchy: 50 to 85 words total for the body (2-3 crisp sentences max — "
            "a 1-line hook + 1-2 sentences on the engineering insight). No long essays or multi-paragraph walls of text.\n"
            "2. Plain text only — NEVER use markdown formatting like **bold** or *italics*.\n"
            "3. Video Title: under 70 characters, descriptive, NO hashtags.\n"
            "4. End with 3-4 relevant hashtags on the last line (e.g. #Robotics #Engineering #Mechatronics)."
        )
        script_text = (
            " ".join(seg.text for seg in spec.script)
            if isinstance(spec.script, list)
            else str(spec.script)
        )
        user_prompt = (
            f"Verified Attribution (USE THIS FOR CREDIT):\n{attribution_context}\n\n"
            f"Topic: {spec.topic}\n\n"
            f"Voiceover Script:\n{script_text}\n\n"
            f"Core Insight/Angle:\n{spec.editorial_angle}"
        )
        return await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=LinkedinCaption,
        )

    async def revise_caption(
        self, current_caption: LinkedinCaption, instructions: str
    ) -> LinkedinCaption:
        """Revise an existing LinkedIn post while keeping it concise and preserving owner credit."""
        system_prompt = (
            "You are revising a short LinkedIn engineering video post based on user feedback. "
            "Apply the user's instructions precisely while keeping these rules:\n"
            "1. Keep the body short and concise (50-85 words).\n"
            "2. ALWAYS preserve the 'Credit: ...' attribution to the original owners unless the user explicitly changes it.\n"
            "3. Plain text only (no ** or *), title under 70 chars without hashtags, and 3-4 hashtags at the end."
        )
        user_prompt = (
            f"Current Title:\n{current_caption.title}\n\n"
            f"Current Post:\n{current_caption.commentary}\n\n"
            f"User Instructions:\n{instructions}"
        )
        return await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=LinkedinCaption,
        )
