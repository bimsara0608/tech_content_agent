"""
Text-to-Speech Engine.

Uses Microsoft's edge-tts library to generate highly realistic voiceovers.
"""

from __future__ import annotations

import os
import uuid
import edge_tts
from pathlib import Path

from src.logger import get_logger
from src.config import Settings
from src.agents.editorial import ScriptSegment

logger = get_logger(__name__)

class VoiceEngine:
    """Handles generating TTS audio for script segments."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.output_dir = Path(settings.paths.renders_dir) / "audio"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    async def generate_audio(self, job_id: str, segments: list[ScriptSegment]) -> list[dict]:
        """
        Generates audio for each script segment.
        Returns a list of dictionaries containing the segment, audio path, and estimated duration.
        """
        logger.info(f"Generating TTS audio for Job {job_id}")
        
        results = []
        
        for idx, segment in enumerate(segments):
            # We skip non-spoken segments if any (e.g. VISUAL)
            if not segment.text.strip():
                continue
                
            # Create a unique filename for this clip
            filename = f"{job_id}_seg_{idx:03d}_{uuid.uuid4().hex[:6]}.mp3"
            filepath = self.output_dir / filename
            
            # Configure Edge TTS
            # Edge TTS requires async execution
            communicate = edge_tts.Communicate(
                text=segment.text,
                voice=self.settings.tts.voice,
                rate=self.settings.tts.rate,
                volume=self.settings.tts.volume,
                pitch=self.settings.tts.pitch
            )
            
            # Save to file
            await communicate.save(str(filepath))
            logger.info(f"Saved TTS audio to {filepath.name}")
            
            # We don't have the exact duration yet (FFmpeg will calculate it during planning)
            results.append({
                "segment_index": idx,
                "speaker": segment.speaker,
                "text": segment.text,
                "audio_path": str(filepath)
            })
            
        return results
