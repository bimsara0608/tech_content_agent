"""
Text-to-Speech Engine.

Uses Microsoft's edge-tts library to generate highly realistic voiceovers.
"""

from __future__ import annotations

import os
import uuid
import asyncio
import subprocess
import edge_tts
from pathlib import Path

from src.logger import get_logger
from src.config import Settings
from src.agents.editorial import ScriptSegment

logger = get_logger(__name__)


async def _get_audio_duration(filepath: str) -> float:
    """Use ffprobe to get actual audio duration in seconds."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        filepath,
    ]
    try:
        process = await asyncio.create_subprocess_exec(
            *cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        stdout, _ = await process.communicate()
        if process.returncode == 0:
            return float(stdout.decode().strip())
    except Exception:
        pass
    return 0.0


class VoiceEngine:
    """Handles generating TTS audio for script segments."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.output_dir = Path(settings.paths.renders_dir) / "audio"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    async def generate_audio(
        self,
        job_id: str,
        segments: list[ScriptSegment],
        custom_voice: str | None = None,
        rate_override: str | None = None,
    ) -> list[dict]:
        """
        Generates audio for each script segment.
        Returns a list of dictionaries containing the segment, audio path,
        and actual measured duration via ffprobe.
        """
        logger.info(f"Generating TTS audio for Job {job_id}")
        
        results = []
        active_rate = rate_override or self.settings.tts.rate
        
        for idx, segment in enumerate(segments):
            if not segment.text.strip():
                continue
                
            filename = f"{job_id}_seg_{idx:03d}_{uuid.uuid4().hex[:6]}.mp3"
            filepath = self.output_dir / filename
            
            voice_to_use = custom_voice if custom_voice else self.settings.tts.voice
            communicate = edge_tts.Communicate(
                text=segment.text,
                voice=voice_to_use,
                rate=active_rate,
                volume=self.settings.tts.volume,
                pitch=self.settings.tts.pitch
            )
            
            await communicate.save(str(filepath))
            
            # Measure actual audio duration via ffprobe
            actual_duration = await _get_audio_duration(str(filepath))
            logger.info(f"Saved TTS audio to {filepath.name} ({actual_duration:.2f}s)")
            
            results.append({
                "segment_index": idx,
                "speaker": segment.speaker,
                "text": segment.text,
                "audio_path": str(filepath),
                "actual_duration_seconds": actual_duration,
            })
            
        total_duration = sum(r["actual_duration_seconds"] for r in results)
        logger.info(f"TTS generation complete. Total audio duration: {total_duration:.2f}s")
        return results
