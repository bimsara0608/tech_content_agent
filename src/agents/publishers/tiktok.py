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
            "You are an expert TikTok search SEO Strategist and tech/engineering copywriter. "
            "Write a short, punchy TikTok caption optimized for TikTok Search & For You discovery.\n\n"
            "Rules:\n"
            "1. Open with an immediate curiosity hook or real claim that includes the primary searchable tech/product keyword.\n"
            "2. Keep the main body to 1-2 short conversational sentences naming what mechanism/tool is shown.\n"
            "3. Do not include titles, markdown formatting (**), or quotes.\n"
            "4. Include 3-5 targeted hashtags at the end combining niche technical tags and discovery tags (including #fyp).\n\n"
            "The output must be plain text ready to paste or send via TikTok Direct Post."
        )

    async def generate_caption(self, spec: StorySpec) -> str:
        """Generate a TikTok SEO-optimized caption based on the StorySpec."""
        research_block = (
            f"\n\n{spec.research_report.to_prompt_block()}"
            if getattr(spec, "research_report", None)
            else ""
        )
        script_text = " ".join(s.text for s in spec.script) if isinstance(spec.script, list) else str(spec.script)
        user_prompt = (
            f"Topic: {spec.topic}\n\n"
            f"Voiceover Script:\n{script_text}\n\n"
            f"Core Insight/Angle:\n{spec.editorial_angle}"
            f"{research_block}"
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
