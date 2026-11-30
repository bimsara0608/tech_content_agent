"""
LLM Client for Tech Content Agent.

Provides a provider-agnostic interface to Large Language Models using the OpenAI
API specification (Ollama, Groq Cloud, Gemini OpenAI-compat, OpenAI) with strict
Pydantic JSON validation, automatic retries, and model fallback.
"""

from __future__ import annotations

import json
import re
import traceback
from typing import Optional, Type, TypeVar

import openai
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class RateLimitFallbackError(Exception):
    """Raised when the primary LLM hits a rate limit and should fall back."""

    def __init__(self, wait_seconds: float, fallback_model: str):
        self.wait_seconds = wait_seconds
        self.fallback_model = fallback_model
        super().__init__(
            f"Rate limit hit. Use fallback model {fallback_model} for {wait_seconds}s."
        )


def _strip_code_fences(content: str) -> str:
    """Remove optional markdown ```json ... ``` wrappers around JSON text."""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _parse_json_dict(content: str) -> dict:
    """Parse raw LLM text into a JSON object dict."""
    cleaned = _strip_code_fences(content)
    if not cleaned:
        raise ValueError("LLM returned empty content instead of JSON.")

    data = json.loads(cleaned)
    if isinstance(data, list):
        dict_items = [item for item in data if isinstance(item, dict)]
        if dict_items:
            data = dict_items[0]

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object, got {type(data).__name__}: {cleaned[:200]}")
    return data


def _parse_rate_limit_wait(err: openai.RateLimitError) -> float:
    msg = str(err)
    match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", msg)
    if not match:
        return 60.0
    h = float(match.group(1)) if match.group(1) else 0.0
    m = float(match.group(2)) if match.group(2) else 0.0
    s = float(match.group(3)) if match.group(3) else 0.0
    return (h * 3600) + (m * 60) + s


class LLMClient:
    """Wrapper around AsyncOpenAI for resilient structured JSON generation."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = AsyncOpenAI(
            base_url=settings.llm_api.base_url,
            api_key=settings.llm_api.api_key or "sk-dummy",
        )
        self.model = settings.llm_api.model

    async def _call_completion(
        self,
        client: AsyncOpenAI,
        model_name: str,
        full_system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
    ) -> T:
        response = await client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": full_system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            temperature=self.settings.llm.temperature,
            max_tokens=self.settings.llm.max_tokens,
        )
        content = (response.choices[0].message.content or "").strip()
        logger.info("Received response from LLM")
        data_dict = _parse_json_dict(content)
        return response_model(**data_dict)

    async def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        model_override: Optional[str] = None,
    ) -> T:
        """
        Generate a strictly structured JSON response matching response_model.

        Retries transient JSON/validation failures and falls back to fallback_model
        if the primary model fails JSON generation (e.g. token budget exhaustion).
        """
        full_system_prompt = (
            f"{system_prompt}\n\n"
            f"IMPORTANT: You MUST respond with ONLY a valid JSON object containing the ACTUAL DATA.\n"
            f"Do NOT output the JSON schema definition itself (do not output 'type', 'properties', or '$defs'). "
            f"You must POPULATE the actual fields with your generated content.\n"
            f"Do NOT wrap it in Markdown formatting (no ```json or ```). "
            f"Your output must strictly adhere to the shape described in this schema:\n"
            f"{json.dumps(response_model.model_json_schema(), indent=2)}"
        )

        primary = model_override or self.settings.llm_api.model
        fallback = self.settings.llm_api.fallback_model
        candidates = [primary]
        if fallback and fallback != primary:
            candidates.append(fallback)

        last_err: Exception | None = None
        for idx, model_name in enumerate(candidates):
            is_primary = idx == 0
            # Up to 2 attempts per model for transient malformed/empty JSON
            for attempt in range(2):
                logger.info(f"Sending request to LLM (Model: {model_name}, Attempt: {attempt + 1})")
                try:
                    return await self._call_completion(
                        self.client, model_name, full_system_prompt, user_prompt, response_model
                    )
                except openai.RateLimitError as e:
                    if is_primary:
                        wait_seconds = _parse_rate_limit_wait(e)
                        logger.warning(
                            f"Rate limit hit on {model_name}. Parsing wait time: {wait_seconds}s"
                        )
                        raise RateLimitFallbackError(wait_seconds, fallback) from e
                    last_err = e
                    break
                except (openai.BadRequestError, openai.NotFoundError) as e:
                    logger.warning(
                        f"Model {model_name} failed structured JSON request ({e}); "
                        f"retrying/falling back."
                    )
                    last_err = e
                    # Only retry once on same model for json_validate_failed; don't retry 404
                    if isinstance(e, openai.NotFoundError):
                        break
                except (json.JSONDecodeError, ValidationError, ValueError) as e:
                    logger.warning(
                        f"Model {model_name} returned invalid structured output on attempt "
                        f"{attempt + 1}: {e}"
                    )
                    last_err = e
                except Exception as e:
                    logger.error(f"LLM generation failed: {traceback.format_exc()}")
                    raise

        # Last-resort Gemini OpenAI-compatible rescue if GEMINI_API_KEY is configured
        gemini_key = getattr(self.settings, "gemini_api_key", "")
        if gemini_key:
            try:
                gemini_model = self.settings.research.gemini_model
                logger.info(f"Attempting Gemini fallback rescue (Model: {gemini_model})")
                gemini_client = AsyncOpenAI(
                    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                    api_key=gemini_key,
                )
                return await self._call_completion(
                    gemini_client, gemini_model, full_system_prompt, user_prompt, response_model
                )
            except Exception as gem_err:
                logger.warning(f"Gemini fallback rescue also failed: {gem_err}")

        if last_err:
            raise last_err
        raise RuntimeError("LLM generation failed with no specific error.")
