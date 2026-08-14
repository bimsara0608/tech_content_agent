"""
Base interface for Platform-Specific Caption Agents.
"""

from typing import Protocol, Any
from pydantic import BaseModel

from src.agents.editorial import StorySpec


class CaptionAgent(Protocol):
    """
    Interface that all platform caption experts must implement.
    """
    
    async def generate_caption(self, spec: StorySpec) -> Any:
        """
        Generate a brand new caption optimized for the target platform.
        """
        ...
        
    async def revise_caption(self, current_caption: Any, instructions: str) -> Any:
        """
        Revise an existing caption based on user instructions.
        """
        ...
