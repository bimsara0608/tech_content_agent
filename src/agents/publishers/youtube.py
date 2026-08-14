"""
YouTube Shorts Caption Agent.
"""

from typing import Any
from pydantic import BaseModel, Field

from src.agents.editorial import StorySpec
from src.agents.llm_client import LLMClient
from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)


class YoutubeCaption(BaseModel):
    """Structured output for YouTube Shorts."""
    title: str = Field(description="The video title. Max 60 characters. Must be engaging and clickable. No hashtags in title.")
    description: str = Field(description="A short 2-3 sentence description. Must include 3-5 relevant hashtags at the bottom, including #Shorts.")


class YoutubeCaptionAgent:
    """Expert agent for generating YouTube Shorts titles and descriptions."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)
        
    async def generate_caption(self, spec: StorySpec) -> YoutubeCaption:
        """Generates a new YouTube Shorts caption."""
        system_prompt = (
            "You are an expert YouTube Shorts creator. Your job is to take a video script and its overarching topic, "
            "and write an incredibly engaging, high-CTR (click-through rate) title and a short description.\n\n"
            "RULES:\n"
            "1. Title MUST be under 60 characters so it doesn't get cut off in the Shorts feed.\n"
            "2. Title MUST NOT contain hashtags. It should be punchy and spark curiosity.\n"
            "3. Description should be 2-3 sentences max summarizing the value of the video.\n"
            "4. Description MUST end with exactly 3-5 highly relevant hashtags. One of them MUST be #Shorts."
        )
        
        user_prompt = (
            f"Topic: {spec.topic}\n\n"
            f"Voiceover Script:\n{spec.script}\n\n"
            f"Core Insight/Angle:\n{spec.editorial_angle}"
        )
        
        return await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=YoutubeCaption
        )
        
    async def revise_caption(self, current_caption: YoutubeCaption, instructions: str) -> YoutubeCaption:
        """Revises an existing YouTube Shorts caption."""
        system_prompt = (
            "You are an expert YouTube Shorts creator. You previously wrote a title and description, "
            "but the user has requested some revisions. Apply their instructions precisely while maintaining "
            "the core rules: Title < 60 chars, no hashtags in title, Description short, and exactly 3-5 hashtags including #Shorts."
        )
        
        user_prompt = (
            f"Current Title:\n{current_caption.title}\n\n"
            f"Current Description:\n{current_caption.description}\n\n"
            f"User Instructions for Revision:\n{instructions}"
        )
        
        return await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=YoutubeCaption
        )
