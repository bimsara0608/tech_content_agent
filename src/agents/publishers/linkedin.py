"""
LinkedIn Post Caption Agent.
"""

from pydantic import BaseModel, Field

from src.agents.editorial import StorySpec
from src.agents.llm_client import LLMClient
from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)


class LinkedinCaption(BaseModel):
    """Structured output for a LinkedIn video post."""

    title: str = Field(
        description="Short video title for the LinkedIn media attachment (max 100 chars, no hashtags)."
    )
    commentary: str = Field(
        description="Full LinkedIn post text (hook, engineering insight, 3-5 hashtags at the end, max 3000 chars)."
    )


class LinkedinCaptionAgent:
    """Generates and revises LinkedIn posts tailored to an engineering audience."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)

    async def generate_caption(self, spec: StorySpec) -> LinkedinCaption:
        """Generate a LinkedIn post and video title from a StorySpec."""
        persona = self.settings.editorial.persona or "Mechatronics/Robotics engineer"
        system_prompt = (
            f"You are writing a LinkedIn post for a personal engineering profile ({persona}).\n\n"
            "RULES:\n"
            "1. Title: Concise, descriptive video title under 100 characters, NO hashtags.\n"
            "2. Commentary: Start with a strong 1-line engineering hook, follow with 2-3 short, "
            "high-signal paragraphs or takeaways explaining how the technology works and why it matters.\n"
            "3. Tone: Technically literate, insightful, authentic, non-hype. Do NOT use markdown "
            "formatting like **bold** or *italics* (LinkedIn posts are plain text).\n"
            "4. End with 3-5 relevant hashtags (e.g. #Robotics #Mechatronics #Engineering)."
        )
        script_text = (
            " ".join(seg.text for seg in spec.script)
            if isinstance(spec.script, list)
            else str(spec.script)
        )
        user_prompt = (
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
        """Revise an existing LinkedIn post based on user instructions."""
        system_prompt = (
            "You are revising a LinkedIn engineering video post based on user feedback. "
            "Apply the user's instructions precisely while keeping plain text (no markdown ** or *), "
            "title under 100 chars without hashtags, and 3-5 relevant hashtags at the end."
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
