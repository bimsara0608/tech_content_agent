"""
Configuration management for Tech Content Agent.

Loads settings from:
1. config/settings.yaml (application config)
2. .env file (secrets and environment-specific overrides)

Usage:
    from src.config import get_settings
    settings = get_settings()
    print(settings.llm.model)
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


# =============================================================================
# Determine project root directory
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# Pydantic Settings Models
# =============================================================================

class AppConfig(BaseModel):
    """Top-level application settings."""
    name: str = "Tech Content Agent"
    version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"
    log_format: str = "json"


class PathsConfig(BaseModel):
    """File system paths."""
    data_dir: str = "data"
    assets_dir: str = "data/assets"
    renders_dir: str = "data/renders"
    db_dir: str = "data/db"
    brand_dir: str = "brand"
    db_file: str = "data/db/tech_content_agent.db"

    def resolve(self, project_root: Path) -> "PathsConfig":
        """Resolve all paths relative to project root."""
        return PathsConfig(
            data_dir=str(project_root / self.data_dir),
            assets_dir=str(project_root / self.assets_dir),
            renders_dir=str(project_root / self.renders_dir),
            db_dir=str(project_root / self.db_dir),
            brand_dir=str(project_root / self.brand_dir),
            db_file=str(project_root / self.db_file),
        )


class LLMConfig(BaseModel):
    """LLM / Ollama configuration."""
    provider: str = "ollama"
    model: str = "phi4-mini"
    fallback_model: str = "qwen3:4b"
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout_seconds: int = 120
    max_context_length: int = 4096


class ResearchConfig(BaseModel):
    """Live web research grounding configuration."""
    enabled: bool = True
    max_queries: int = 2
    max_results_per_query: int = 4
    timeout_seconds: int = 15
    gemini_model: str = "gemini-2.5-flash"


class PlatformScheduleConfig(BaseModel):
    """Peak posting preferences for a single platform (0=Mon .. 6=Sun)."""
    preferred_days: list[int] = Field(default_factory=lambda: [1, 2, 3])
    peak_hours: list[str] = Field(default_factory=lambda: ["09:00", "13:00", "18:00"])


def _default_schedule_platforms() -> dict[str, PlatformScheduleConfig]:
    return {
        "linkedin": PlatformScheduleConfig(
            preferred_days=[1, 2, 3],  # Tue, Wed, Thu
            peak_hours=["07:30", "08:30", "12:15", "17:00"],
        ),
        "youtube": PlatformScheduleConfig(
            preferred_days=[0, 4, 5, 6],  # Mon, Fri, Sat, Sun
            peak_hours=["16:30", "18:30", "20:00"],
        ),
        "tiktok": PlatformScheduleConfig(
            preferred_days=[1, 2, 3],  # Tue, Wed, Thu
            peak_hours=["09:00", "14:30", "18:00"],
        ),
    }


class SchedulingConfig(BaseModel):
    """Smart publish queue and peak-window scheduling configuration."""
    enabled: bool = True
    timezone: str = "Asia/Colombo"
    poll_interval_seconds: int = 30
    min_gap_minutes: int = 120
    platforms: dict[str, PlatformScheduleConfig] = Field(default_factory=_default_schedule_platforms)


class TTSConfig(BaseModel):
    """Text-to-Speech configuration."""
    provider: str = "edge-tts"
    voice: str = "en-US-SteffanNeural"
    rate: str = "+0%"
    volume: str = "+0%"
    pitch: str = "+0Hz"
    output_format: str = "audio-24khz-96kbitrate-mono-mp3"


class VideoConfig(BaseModel):
    """Video rendering configuration."""
    width: int = 1080
    height: int = 1920
    fps: int = 30
    aspect_ratio: str = "9:16"
    min_duration: int = 20
    max_duration: int = 60
    target_duration: int = 35
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    video_bitrate: str = "4M"
    audio_bitrate: str = "192k"
    pixel_format: str = "yuv420p"
    preset: str = "medium"
    safe_zone_top: int = 10
    safe_zone_bottom: int = 15
    safe_zone_left: int = 5
    safe_zone_right: int = 5
    font_size_title: int = 56
    font_size_body: int = 40
    font_size_caption: int = 36
    font_color: str = "#FFFFFF"
    font_outline_color: str = "#000000"
    font_outline_width: int = 2
    attribution_position: str = "bottom_left"
    attribution_font_size: int = 28
    attribution_opacity: float = 0.8
    # Background audio ducking (original video audio mixed under narration)
    enable_background_audio: bool = True
    background_audio_volume: float = 0.35  # 35% of original video volume
    # Hook banner & audio loudness normalization (Milestone 3)
    enable_visual_hook: bool = True
    visual_hook_duration_sec: float = 2.5
    enable_loudnorm: bool = True
    # B-Roll, Multi-Clip & Ken Burns motion (Milestone 5)
    enable_ken_burns: bool = True
    ken_burns_fps: int = 30
    ken_burns_zoom_step: float = 0.0012
    default_image_duration_sec: float = 20.0
    clip_crossfade_sec: float = 0.35


class BrandConfig(BaseModel):
    """Brand identity configuration."""
    channel_name: str = ""
    logo_path: str = "brand/logo/logo.png"
    watermark_opacity: float = 0.3
    watermark_position: str = "top_right"
    primary_color: str = "#E94560"
    secondary_color: str = "#1A1A2E"
    accent_color: str = "#0F3460"
    text_color: str = "#FFFFFF"
    background_color: str = "#16213E"


class EditorialConfig(BaseModel):
    """Editorial voice and guardrails (V1, kept for backward compat)."""
    persona: str = ""
    tone: str = "concise, technically literate, curious, natural, non-hype-driven"
    max_script_words: int = 150
    min_script_words: int = 50
    uncertainty_phrases: list[str] = Field(default_factory=lambda: [
        "appears to",
        "the demonstration shows",
        "according to the source",
        "based on the available information",
        "the creators claim",
    ])


class EditorialV2Config(BaseModel):
    """V2 duration-aware editorial configuration."""
    # Speech rate (words per minute) — controls narration length targeting
    target_wpm: int = 145
    min_wpm: int = 125
    max_wpm: int = 165

    # Timing validation tolerance (±10% of target word count)
    timing_tolerance_percent: int = 10

    # Automatic revision limit if LLM keeps missing timing
    max_timing_revisions: int = 3

    # For videos shorter than this threshold (seconds), we target a longer narration
    short_video_threshold: float = 20.0

    # Target narration range for short videos (seconds)
    min_short_video_target: float = 20.0
    max_short_video_target: float = 30.0


class PlatformAdapterConfig(BaseModel):
    """Configuration for a single source platform adapter."""
    enabled: bool = True
    capabilities: list[str] = Field(default_factory=lambda: ["metadata", "caption", "author"])


class AdaptersConfig(BaseModel):
    """Source adapter configuration."""
    user_agent: str = "TechContentAgent/0.1 (metadata-fetch)"
    request_timeout: int = 15
    max_retries: int = 3
    platforms: dict[str, PlatformAdapterConfig] = Field(default_factory=dict)


class YouTubePublishConfig(BaseModel):
    """YouTube publishing configuration."""
    enabled: bool = True
    default_privacy: str = "private"
    default_category: str = "28"
    shorts_hashtag: bool = True
    max_title_length: int = 100
    max_description_length: int = 5000
    auto_first_comment: bool = True


class LinkedInPublishConfig(BaseModel):
    """LinkedIn publishing configuration."""
    enabled: bool = True
    max_caption_length: int = 3000
    include_hashtags: bool = True
    max_hashtags: int = 5
    auto_first_comment: bool = True
    strip_urls_from_body: bool = True


class TikTokPublishConfig(BaseModel):
    """TikTok publishing configuration."""
    enabled: bool = True
    mode: Literal["inbox", "direct"] = "inbox"
    privacy_level: str = "SELF_ONLY"
    max_caption_length: int = 2200
    disable_duet: bool = False
    disable_comment: bool = False
    disable_stitch: bool = False


class PublishingConfig(BaseModel):
    """Publishing configuration."""
    youtube: YouTubePublishConfig = Field(default_factory=YouTubePublishConfig)
    linkedin: LinkedInPublishConfig = Field(default_factory=LinkedInPublishConfig)
    tiktok: TikTokPublishConfig = Field(default_factory=TikTokPublishConfig)


class ReviewConfig(BaseModel):
    """Review gate configuration."""
    gate_a_source_integrity: bool = True
    gate_b_editorial_integrity: bool = True
    gate_c_media_integrity: bool = True
    gate_d_platform_risk: bool = True
    gate_e_user_approval: bool = True
    max_source_overlap_percent: int = 30
    min_audio_level_db: int = -30
    max_audio_level_db: int = -3
    max_shorts_duration_sec: float = 180.0
    enable_volumedetect: bool = True


class JobsConfig(BaseModel):
    """Job management configuration."""
    max_concurrent: int = 1
    retention_days: int = -1
    auto_archive_after_days: int = 30


class AnalyticsConfig(BaseModel):
    """Analytics ingestion and self-improving optimization loop configuration."""
    enabled: bool = True
    poll_interval_seconds: int = 300
    youtube_checkpoints_hours: list[int] = Field(default_factory=lambda: [6, 24, 72, 168])
    tiktok_checkpoints_hours: list[int] = Field(default_factory=lambda: [6, 24, 72, 168])
    linkedin_checkin_hours: list[int] = Field(default_factory=lambda: [24, 72])
    weekly_digest_enabled: bool = True
    weekly_digest_day: int = 0  # 0 = Monday in local timezone
    weekly_digest_hour: int = 9
    min_samples_for_feedback: int = 3
    inject_learnings_into_prompts: bool = True


class ScoutConfig(BaseModel):
    """Daily Trend Scout Agent configuration (Phase 2 Milestone 5)."""
    enabled: bool = True
    daily_hour: int = 8
    daily_minute: int = 0
    poll_interval_seconds: int = 600
    max_ideas: int = 3
    topics: list[str] = Field(
        default_factory=lambda: ["robotics", "mechatronics", "drones", "physical ai", "engineering hardware"]
    )
    arxiv_categories: list[str] = Field(default_factory=lambda: ["cs.RO"])
    youtube_channel_ids: list[str] = Field(default_factory=list)
    max_items_per_source: int = 8


class LLMSettings(BaseModel):
    """Configuration for the LLM API (OpenAI compatible)."""
    base_url: str = "https://api.groq.com/openai/v1"
    api_key: str = ""
    model: str = "openai/gpt-oss-120b"
    fallback_model: str = "openai/gpt-oss-20b"


# =============================================================================
# Root Settings
# =============================================================================

class Settings(BaseModel):
    """Root settings object combining all configuration sections."""
    app: AppConfig = Field(default_factory=AppConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    llm_api: LLMSettings = Field(default_factory=LLMSettings)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    scheduling: SchedulingConfig = Field(default_factory=SchedulingConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    brand: BrandConfig = Field(default_factory=BrandConfig)
    editorial: EditorialConfig = Field(default_factory=EditorialConfig)
    editorial_v2: EditorialV2Config = Field(default_factory=EditorialV2Config)
    adapters: AdaptersConfig = Field(default_factory=AdaptersConfig)
    publishing: PublishingConfig = Field(default_factory=PublishingConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)
    jobs: JobsConfig = Field(default_factory=JobsConfig)
    analytics: AnalyticsConfig = Field(default_factory=AnalyticsConfig)
    scout: ScoutConfig = Field(default_factory=ScoutConfig)

    # --- Secrets (loaded from .env) ---
    telegram_bot_token: str = ""
    ollama_host: str = "http://ollama:11434"
    ollama_model: str = ""
    youtube_client_secrets_file: str = "client_secrets.json"
    youtube_api_key: str = ""
    linkedin_client_id: str = ""
    linkedin_client_secret: str = ""
    linkedin_access_token: str = ""
    rapidapi_key: str = ""
    rapidapi_host: str = ""
    gemini_api_key: str = ""
    authorized_user_ids: list[int] = Field(default_factory=list)
    app_secret_key: str = ""
    project_root: Path = PROJECT_ROOT


# =============================================================================
# Loading Logic
# =============================================================================

def _load_yaml(path: Path) -> dict[str, Any]:
    """Load and parse a YAML configuration file."""
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_env_secrets() -> dict[str, Any]:
    """Load secrets from .env file into a dict."""
    load_dotenv(PROJECT_ROOT / ".env")

    secrets: dict[str, Any] = {}

    if token := os.getenv("TELEGRAM_BOT_TOKEN"):
        secrets["telegram_bot_token"] = token
    if host := os.getenv("OLLAMA_HOST"):
        secrets["ollama_host"] = host
    if model := os.getenv("OLLAMA_MODEL"):
        secrets["ollama_model"] = model
    if yt_secrets := os.getenv("YOUTUBE_CLIENT_SECRETS_FILE"):
        secrets["youtube_client_secrets_file"] = yt_secrets
    if yt_api_key := os.getenv("YOUTUBE_API_KEY"):
        secrets["youtube_api_key"] = yt_api_key
    if li_id := os.getenv("LINKEDIN_CLIENT_ID"):
        secrets["linkedin_client_id"] = li_id
    if li_secret := os.getenv("LINKEDIN_CLIENT_SECRET"):
        secrets["linkedin_client_secret"] = li_secret
    if li_token := os.getenv("LINKEDIN_ACCESS_TOKEN"):
        secrets["linkedin_access_token"] = li_token
    if app_key := os.getenv("APP_SECRET_KEY"):
        secrets["app_secret_key"] = app_key
    if rapidapi_key := os.getenv("RAPIDAPI_KEY"):
        secrets["rapidapi_key"] = rapidapi_key
    if rapidapi_host := os.getenv("RAPIDAPI_HOST"):
        secrets["rapidapi_host"] = rapidapi_host
    if gemini_key := os.getenv("GEMINI_API_KEY"):
        secrets["gemini_api_key"] = gemini_key
    if schedule_tz := os.getenv("SCHEDULE_TIMEZONE"):
        secrets["_schedule_timezone"] = schedule_tz

    # Parse comma-separated user IDs
    if user_ids_str := os.getenv("AUTHORIZED_USER_IDS"):
        try:
            secrets["authorized_user_ids"] = [
                int(uid.strip()) for uid in user_ids_str.split(",") if uid.strip()
            ]
        except ValueError:
            secrets["authorized_user_ids"] = []

    # LLM API configuration
    llm_api_conf = {}
    if base_url := os.getenv("LLM_BASE_URL"):
        llm_api_conf["base_url"] = base_url
    if api_key := os.getenv("LLM_API_KEY"):
        llm_api_conf["api_key"] = api_key
    if model_name := os.getenv("LLM_MODEL"):
        llm_api_conf["model"] = model_name
        
    if llm_api_conf:
        secrets["llm_api"] = llm_api_conf

    return secrets


def load_settings(
    yaml_path: Path | None = None,
    project_root: Path | None = None,
) -> Settings:
    """
    Load settings from YAML config file and .env secrets.

    Args:
        yaml_path: Path to the YAML config file. Defaults to config/settings.yaml.
        project_root: Project root directory. Defaults to auto-detected.

    Returns:
        Fully populated Settings object.
    """
    root = project_root or PROJECT_ROOT

    if yaml_path is None:
        yaml_path = root / "config" / "settings.yaml"

    # Load YAML config
    yaml_data = _load_yaml(yaml_path)

    # Load .env secrets
    env_secrets = _load_env_secrets()

    # Merge: YAML config + env secrets + project root
    schedule_tz_override = env_secrets.pop("_schedule_timezone", None)
    merged = {**yaml_data, **env_secrets, "project_root": root}

    # Build settings
    settings = Settings(**merged)

    if schedule_tz_override:
        settings.scheduling.timezone = schedule_tz_override

    # Resolve paths to absolute
    settings.paths = settings.paths.resolve(root)

    # Override Ollama model from env if set
    if settings.ollama_model:
        settings.llm.model = settings.ollama_model

    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings singleton."""
    return load_settings()


def ensure_directories(settings: Settings) -> None:
    """Create all required data directories if they don't exist."""
    dirs = [
        settings.paths.data_dir,
        settings.paths.assets_dir,
        settings.paths.renders_dir,
        settings.paths.db_dir,
    ]
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
