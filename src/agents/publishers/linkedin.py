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
        description=(
            "Video title that directly matches the original owner's title or opening headline "
            "(max 70 chars, no hashtags)."
        )
    )
    commentary: str = Field(
        description=(
            "Short, clear summary of what the technology/solution offers (45-75 words body) "
            "+ explicit 'Credit: ...' line + 3-4 hashtags, plain text without markdown asterisks."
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
    """Generates and revises concise, context-aware, attribution-first LinkedIn posts."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)

    async def generate_caption(
        self,
        spec: StorySpec,
        source_platform: Optional[str] = None,
        source_author: Optional[str] = None,
        source_url: Optional[str] = None,
        source_caption: Optional[str] = None,
        source_title: Optional[str] = None,
        research_context: Optional[str] = None,
    ) -> LinkedinCaption:
        """Generate a concise LinkedIn summary post with owner-matched title and credit."""
        persona = self.settings.editorial.persona or "Mechatronics/Robotics engineer"
        attribution_context = _format_attribution_context(
            spec,
            source_platform=source_platform,
            source_author=source_author,
            source_url=source_url,
        )
        system_prompt = (
            f"You write concise, informative LinkedIn video posts for a personal engineering profile ({persona}).\n\n"
            "1. VIDEO TITLE (MATCH THE OWNER'S TITLE):\n"
            "- Directly match or closely echo the original owner's title or opening headline from "
            "Source Title / Original Owner Caption (e.g., if the owner wrote 'Redefining NDT Inspections', "
            "keep that exact framing/title or pair it cleanly like 'Redefining NDT Inspections with Ultrasonic Drones').\n"
            "- Keep under 70 characters, no hashtags, do NOT invent a disconnected generic title.\n\n"
            "2. CAPTION BODY (CONCISE SUMMARY OF WHAT THIS OFFERS):\n"
            "- Read the FULL context (original owner caption, novelty, visual beats, voiceover script, and engineering angle).\n"
            "- Summarize clearly what this technology/system offers: what it is, how it works, and the practical benefit it delivers.\n"
            "- Keep it SHORT and easy to scan: 45 to 75 words for the summary (2-3 crisp sentences, no rambling essay).\n"
            "- Plain text only — NEVER use markdown formatting like **bold** or *italics*.\n\n"
            "3. TOP PRIORITY — ORIGINAL OWNER CREDIT:\n"
            "- Always credit the original creator/organization from Verified Attribution.\n"
            "- Prioritize Original Creator / Original Organization over any reposter.\n"
            "- End the summary with a clear 'Credit: <Original Creator / Organization>' line, followed by 3-4 relevant hashtags."
        )

        script_text = (
            " ".join(seg.text for seg in spec.script)
            if isinstance(spec.script, list)
            else str(spec.script)
        )
        visuals_text = "; ".join(vb.description for vb in spec.visual_beats) if spec.visual_beats else "N/A"

        user_prompt = (
            f"Verified Attribution (TOP PRIORITY FOR CREDIT):\n{attribution_context}\n\n"
            f"Source Title (from owner metadata, if any):\n{source_title or 'N/A'}\n\n"
            f"Original Owner Caption / Post Text:\n{source_caption or 'N/A'}\n\n"
            f"{(research_context + chr(10) + chr(10)) if research_context else ''}"
            f"Topic: {spec.topic}\n"
            f"Novelty / Core Capability: {spec.novelty}\n"
            f"Engineering Angle: {spec.editorial_angle}\n"
            f"Target Audience: {spec.audience}\n"
            f"Visuals Shown: {visuals_text}\n\n"
            f"Voiceover Script:\n{script_text}"
        )
        return await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=LinkedinCaption,
        )

    async def revise_caption(
        self, current_caption: LinkedinCaption, instructions: str
    ) -> LinkedinCaption:
        """Revise an existing LinkedIn post while preserving summary clarity, owner title, and credit."""
        system_prompt = (
            "You are revising a short LinkedIn engineering video post based on user feedback. "
            "Apply the user's instructions precisely while keeping these rules:\n"
            "1. Keep the body a concise summary of what the tech offers (45-75 words).\n"
            "2. Keep the video title closely aligned with the original owner's title (under 70 chars, no hashtags).\n"
            "3. ALWAYS preserve the 'Credit: ...' attribution to the original owners unless the user explicitly changes it.\n"
            "4. Plain text only (no ** or *) and 3-4 hashtags at the end."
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
