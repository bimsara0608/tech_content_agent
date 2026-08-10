"""
Editorial Agent.

This agent uses the LLM Client to read raw SourceMetadata and generate 
a structured StorySpec (the video script and visual plan).
"""

from __future__ import annotations

import json
import aiosqlite
from pydantic import BaseModel, Field
from datetime import datetime

from src.logger import get_logger
from src.config import Settings
from src.agents.llm_client import LLMClient

logger = get_logger(__name__)

# =============================================================================
# Pydantic Output Models (This forces the LLM to return this exact structure)
# =============================================================================

class ScriptSegment(BaseModel):
    speaker: str = Field(description="Who is speaking (e.g., 'NARRATOR' or 'HOST')")
    text: str = Field(description="The exact words to be spoken in the video")
    
class VisualBeat(BaseModel):
    timestamp_estimate: str = Field(description="Estimated timing (e.g., '0:00-0:05')")
    description: str = Field(description="What should be shown on screen during this part of the script")

class StorySpec(BaseModel):
    topic: str = Field(description="A 3-5 word summary of what this video is about")
    novelty: str = Field(description="Why is this interesting or new?")
    editorial_angle: str = Field(description="The unique perspective or take on this topic")
    audience: str = Field(description="Who is this video for?")
    hook: str = Field(description="The opening hook to grab attention in the first 3 seconds")
    script: list[ScriptSegment] = Field(description="The word-for-word voiceover script")
    visual_beats: list[VisualBeat] = Field(description="The visual plan corresponding to the script")


class EditorialAgent:
    """Agent responsible for writing the video script."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)
        self.db_path = settings.paths.db_file

    async def generate_draft(self, job_id: str, user_insight: str = None) -> StorySpec:
        """
        Reads the source metadata from the database, prompts the LLM to write a script,
        and saves the new StorySpec back to the database.
        """
        logger.info(f"EditorialAgent starting draft generation for Job {job_id}")
        
        # 1. Fetch the source metadata from the database
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT source_platform, source_author, source_caption FROM content_jobs WHERE id = ?",
                (job_id,)
            )
            job_row = await cursor.fetchone()
            
            if not job_row:
                raise ValueError(f"Job {job_id} not found in database.")
                
            platform = job_row["source_platform"]
            author = job_row["source_author"] or "Unknown"
            caption = job_row["source_caption"] or ""

        # 2. Construct the Prompt
        system_prompt = (
            "You are an expert tech content creator and scriptwriter for short-form video "
            "(TikTok, Instagram Reels, YouTube Shorts). Your goal is to take raw, messy input "
            "from social media posts and turn them into highly engaging and educational "
            "video scripts. Use a natural, conversational, and highly human tone. Do not sound like a robot. "
            "CRITICAL INSTRUCTION 1: Explain the practical mechanics of how the technology works in plain, casual language (e.g., 'it creates a hollow tube to reach tight locations'). "
            "Do NOT use generic hype words or theoretical fluff. "
            "CRITICAL INSTRUCTION 2: You MUST start by crediting the TRUE original creator, company, or university. "
            "Extract the exact name directly from the 'Original Caption'. If the institution's name is in a foreign language, you MUST translate it into its English equivalent (e.g., 'Italian Institute of Technology') to avoid voice pronunciation issues. You are strictly forbidden from hallucinating names not found in the caption. "
            "WARNING: The 'Author' field is often just a media curation channel. Credit the TRUE inventors found in the text of the caption. "
            "CRITICAL INSTRUCTION 3: Do NOT thank the researchers at the end of the video. Instead, casually end the script by stating how this technology will practically help solve a problem (e.g., 'This will help to [application]...')."
        )
        
        user_prompt = ""
        if user_insight:
            user_prompt += (
                f"*** CRITICAL USER DIRECTIVE ***\n"
                f"The user has provided the following specific instruction for this video:\n"
                f"\"{user_insight}\"\n"
                f"You MUST base your entire script around this directive. Do not ignore it.\n"
                f"***********************************\n\n"
            )

        user_prompt += (
            f"Please write a short-form video script based on the following source material:\n\n"
            f"Platform: {platform}\n"
            f"Author: {author}\n"
            f"Original Caption/Text:\n{caption}\n\n"
            f"CRITICAL REQUIREMENT: Write a script that is EXACTLY between 65 and 85 words long. Count your words carefully. Do not write a script shorter than 60 words! This exact length is required to fill 25 seconds of video."
        )
        
        # 3. Call the LLM (This automatically ensures the output matches StorySpec)
        story_spec = await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=StorySpec
        )
        
        # 4. Save the new StorySpec to the Database (Version 1)
        await self._save_story_spec(job_id, version=1, spec=story_spec)
        
        return story_spec

    async def revise_draft(self, job_id: str, revision_instructions: str) -> StorySpec:
        """
        Reads the latest StorySpec from the database, asks the LLM to revise it based on
        the user's instructions, and saves the new version.
        """
        logger.info(f"EditorialAgent starting revision for Job {job_id}")
        
        # 1. Fetch the latest StorySpec
        latest_spec, latest_version = await self._get_story_spec(job_id)
        if not latest_spec:
            raise ValueError(f"No existing StorySpec found for Job {job_id} to revise.")
            
        # 2. Construct the Prompt
        system_prompt = (
            "You are an expert tech content creator and scriptwriter for short-form video. "
            "Your goal is to revise an existing video script based on explicit user feedback. "
            "Keep the parts of the script that the user liked, and only change what they asked for. "
            "Ensure the final output is still highly engaging, concise, and educational."
        )
        
        user_prompt = (
            f"Here is the CURRENT script draft:\n"
            f"Topic: {latest_spec.topic}\n"
            f"Angle: {latest_spec.editorial_angle}\n"
            f"Hook: {latest_spec.hook}\n"
            f"Script:\n"
        )
        for seg in latest_spec.script:
            user_prompt += f"- {seg.speaker}: {seg.text}\n"
            
        user_prompt += (
            f"\n\nHere are the user's REVISION INSTRUCTIONS:\n"
            f"\"{revision_instructions}\"\n\n"
            f"Please rewrite the script incorporating these changes."
        )
        
        # 3. Call the LLM
        new_spec = await self.llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=StorySpec
        )
        
        # 4. Save the new version
        new_version = latest_version + 1
        await self._save_story_spec(job_id, version=new_version, spec=new_spec)
        
        return new_spec

    async def _get_story_spec(self, job_id: str) -> tuple[StorySpec | None, int]:
        """Fetch the latest StorySpec for a job from the database."""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                """
                SELECT version, topic, novelty, editorial_angle, audience, hook, script, visual_beats 
                FROM story_specs 
                WHERE job_id = ? 
                ORDER BY version DESC LIMIT 1
                """,
                (job_id,)
            )
            row = await cursor.fetchone()
            
            if not row:
                return None, 0
                
            # Parse JSON fields
            script_data = json.loads(row["script"])
            visual_beats_data = json.loads(row["visual_beats"])
            
            spec = StorySpec(
                topic=row["topic"],
                novelty=row["novelty"],
                editorial_angle=row["editorial_angle"],
                audience=row["audience"],
                hook=row["hook"],
                script=[ScriptSegment(**s) for s in script_data],
                visual_beats=[VisualBeat(**v) for v in visual_beats_data]
            )
            
            return spec, row["version"]

    async def _save_story_spec(self, job_id: str, version: int, spec: StorySpec) -> None:
        """Save the generated StorySpec to the SQLite database."""
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                """
                INSERT INTO story_specs (
                    job_id, version, topic, novelty, editorial_angle, 
                    audience, hook, script, visual_beats
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    version,
                    spec.topic,
                    spec.novelty,
                    spec.editorial_angle,
                    spec.audience,
                    spec.hook,
                    json.dumps([s.model_dump() for s in spec.script]),
                    json.dumps([v.model_dump() for v in spec.visual_beats])
                )
            )
            
            # Also update the job to point to this new spec version
            await db.execute(
                "UPDATE content_jobs SET story_spec_version = ?, updated_at = ? WHERE id = ?",
                (version, datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ'), job_id)
            )
            await db.commit()
            
        logger.info(f"Saved StorySpec v{version} for Job {job_id}")
