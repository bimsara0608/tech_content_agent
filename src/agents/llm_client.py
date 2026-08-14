"""
LLM Client for Tech Content Agent.

This module provides a provider-agnostic interface to Large Language Models.
By default, it uses the OpenAI API specification, which allows it to connect to:
- Local Ollama servers (http://localhost:11434/v1)
- Groq Cloud (https://api.groq.com/openai/v1)
- OpenAI API

It enforces structured JSON output using Pydantic schemas.
"""

from __future__ import annotations

import json
import re
from typing import Type, TypeVar, Any
from pydantic import BaseModel
import openai
from openai import AsyncOpenAI
import traceback

from src.logger import get_logger
from src.config import Settings

logger = get_logger(__name__)

T = TypeVar('T', bound=BaseModel)

class RateLimitFallbackError(Exception):
    """Raised when the LLM hits a rate limit and should fallback to another model."""
    def __init__(self, wait_seconds: float, fallback_model: str):
        self.wait_seconds = wait_seconds
        self.fallback_model = fallback_model
        super().__init__(f"Rate limit hit. Use fallback model {fallback_model} for {wait_seconds}s.")


class LLMClient:
    """Wrapper around AsyncOpenAI for structured JSON generation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        
        # We use the standard OpenAI client, but point it to wherever 
        # LLM_BASE_URL tells us to go (Ollama, Groq, etc.)
        self.client = AsyncOpenAI(
            base_url=settings.llm_api.base_url,
            api_key=settings.llm_api.api_key or "sk-dummy" # Ollama requires a string, even if dummy
        )
        self.model = settings.llm_api.model

    async def generate_structured(
        self, 
        system_prompt: str, 
        user_prompt: str, 
        response_model: Type[T]
    ) -> T:
        """
        Generate a strictly structured JSON response that matches the given Pydantic model.
        """
        
        # We append a strong instruction for the LLM to output pure JSON
        full_system_prompt = (
            f"{system_prompt}\n\n"
            f"IMPORTANT: You MUST respond with ONLY a valid JSON object containing the ACTUAL DATA.\n"
            f"Do NOT output the JSON schema definition itself (do not output 'type', 'properties', or '$defs'). "
            f"You must POPULATE the actual fields with your generated content.\n"
            f"Do NOT wrap it in Markdown formatting (no ```json or ```). "
            f"Your output must strictly adhere to the shape described in this schema:\n"
            f"{json.dumps(response_model.model_json_schema(), indent=2)}"
        )
        
        model_to_use = self.settings.llm_api.model
        logger.info(f"Sending request to LLM (Model: {model_to_use})")
        
        try:
            response = await self.client.chat.completions.create(
                model=model_to_use,
                messages=[
                    {"role": "system", "content": full_system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                # response_format={"type": "json_object"} ensures the LLM tries to output JSON
                response_format={"type": "json_object"},
                temperature=self.settings.llm.temperature,
                max_tokens=self.settings.llm.max_tokens
            )
            
            content = response.choices[0].message.content.strip()
            logger.info("Received response from LLM")
            
            # 1. Parse the string into a Python Dictionary
            data_dict = json.loads(content)
            
            # Handle the edge case where the LLM wrapped the JSON object in a list
            if isinstance(data_dict, list):
                # Find the first dictionary in the list
                dict_items = [item for item in data_dict if isinstance(item, dict)]
                if dict_items:
                    data_dict = dict_items[0]
                    
            if not isinstance(data_dict, dict):
                logger.error(f"LLM returned invalid JSON structure: {content}")
                raise ValueError(f"Expected a JSON object, but got {type(data_dict).__name__}: {content}")
                
            # 2. Validate the Dictionary against our Pydantic Model
            validated_data = response_model(**data_dict)
            return validated_data
            
        except json.JSONDecodeError as e:
            logger.error(f"LLM did not return valid JSON. Content received:\n{content}")
            raise ValueError(f"Failed to parse LLM output as JSON: {e}")
        except openai.RateLimitError as e:
            msg = str(e)
            wait_seconds = 60.0  # default 1 min
            match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", msg)
            if match:
                h = float(match.group(1)) if match.group(1) else 0.0
                m = float(match.group(2)) if match.group(2) else 0.0
                s = float(match.group(3)) if match.group(3) else 0.0
                wait_seconds = (h * 3600) + (m * 60) + s
            
            logger.warning(f"Rate limit hit on {model_to_use}. Parsing wait time: {wait_seconds}s")
            raise RateLimitFallbackError(wait_seconds, self.settings.llm_api.fallback_model) from e
        except Exception as e:
            logger.error(f"LLM generation failed: {traceback.format_exc()}")
            raise
