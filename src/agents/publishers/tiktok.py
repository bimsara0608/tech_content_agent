import json
from src.agents.llm_client import LLMClient
from src.agents.publishers.caption_agent import CaptionAgent
from src.agents.editorial import StorySpec

from pydantic import BaseModel, Field

class TiktokCaption(BaseModel):
    text: str = Field(description="The full caption text including hashtags")

class TiktokCaptionAgent(CaptionAgent):
    """
    LLM Agent specialized in generating TikTok captions.
    TikTok captions need to be very short, punchy, and use 3-5 relevant hashtags.
    """

    def __init__(self, llm: LLMClient):
        self.llm = llm
        
        self.system_prompt = (
            "You are an expert TikTok content strategist and copywriter. "
            "Your job is to write a highly engaging, extremely short caption for a TikTok tech/science video.\n\n"
            "Rules:\n"
            "1. Start with a very casual, punchy hook (e.g., 'Did you know...', 'Wait until the end', 'This is crazy').\n"
            "2. Keep the main body under 2 short sentences.\n"
            "3. Do not include titles, formatting, or quotes.\n"
            "4. Include EXACTLY 3-5 relevant hashtags at the very end.\n"
            "5. Always include #fyp as one of the hashtags.\n\n"
            "The output must be plain text ready to be pasted into the TikTok caption box."
        )

    async def generate_caption(self, spec: StorySpec) -> str:
        """Generate a TikTok-optimized caption based on the StorySpec."""
        
        user_prompt = (
            f"Topic: {spec.topic}\n\n"
            f"Voiceover Script:\n{spec.script}\n\n"
            f"Core Insight/Angle:\n{spec.editorial_angle}"
        )
        
        # TikTok doesn't need a strict JSON structure, just a string is fine,
        # but to keep it consistent with the base class we return the raw text.
        response = await self.llm.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            response_model=TiktokCaption
        )
        return response.text.strip()

    async def revise_caption(self, spec: StorySpec, current_caption: str, feedback: str) -> str:
        """Revise the caption based on user feedback."""
        user_prompt = (
            f"Original Topic: {spec.topic}\n\n"
            f"Current Caption:\n{current_caption}\n\n"
            f"User Feedback: {feedback}\n\n"
            f"Rewrite the caption applying the feedback. Keep the TikTok style rules (short, punchy, 3-5 hashtags including #fyp)."
        )
        
        response = await self.llm.generate_structured(
            system_prompt=self.system_prompt,
            user_prompt=user_prompt,
            response_model=TiktokCaption
        )
        return response.text.strip()
