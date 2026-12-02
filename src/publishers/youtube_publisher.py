"""
YouTube Shorts Publisher.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

from src.logger import get_logger
from src.config import Settings
from src.agents.publishers.youtube import YoutubeCaption

logger = get_logger(__name__)


class YoutubePublisher:
    """Handles uploading videos to YouTube Shorts via Data API v3."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.config_dir = Path("config")
        self.token_path = self.config_dir / "youtube_token.json"
        
    def _get_authenticated_service(self):
        """Loads credentials and returns the YouTube API service object."""
        if not self.token_path.exists():
            raise FileNotFoundError("youtube_token.json not found. Run setup_youtube.py first.")
            
        creds = Credentials.from_authorized_user_file(str(self.token_path))
        
        if creds.expired and creds.refresh_token:
            logger.info("Refreshing expired YouTube OAuth token...")
            creds.refresh(Request())
            # Save the refreshed token
            self.token_path.write_text(creds.to_json())
            
        return build("youtube", "v3", credentials=creds)

    async def upload_video(
        self,
        video_path: str,
        caption: YoutubeCaption,
        publish_at: Optional[datetime] = None,
    ) -> str:
        """
        Uploads the video as a YouTube Short.
        If publish_at is provided (UTC-aware or naive treated as UTC), schedules it as
        private with YouTube's native publishAt timestamp.
        Returns the URL of the published/scheduled video.
        """
        logger.info(f"Uploading to YouTube Shorts: {video_path}")

        youtube = self._get_authenticated_service()

        status_body: dict = {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        }
        if publish_at is not None:
            dt_utc = (
                publish_at.replace(tzinfo=timezone.utc)
                if publish_at.tzinfo is None
                else publish_at.astimezone(timezone.utc)
            )
            publish_at_iso = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            status_body["privacyStatus"] = "private"
            status_body["publishAt"] = publish_at_iso
            logger.info(f"Scheduling YouTube Short natively via publishAt={publish_at_iso}")

        snippet = {
            "title": caption.title[: self.settings.publishing.youtube.max_title_length],
            "description": caption.description[: self.settings.publishing.youtube.max_description_length],
            "categoryId": self.settings.publishing.youtube.default_category or "28",
        }
        tags = [
            str(t).lstrip("#").strip()
            for t in (getattr(caption, "tags", None) or [])
            if str(t).strip()
        ]
        if tags:
            snippet["tags"] = tags[:15]

        body = {
            "snippet": snippet,
            "status": status_body,
        }
        
        media = MediaFileUpload(
            video_path,
            chunksize=-1,
            resumable=True
        )
        
        request = youtube.videos().insert(
            part="snippet,status",
            body=body,
            media_body=media
        )
        
        response = None
        while response is None:
            status, response = request.next_chunk()
            if status:
                logger.info(f"Uploaded {int(status.progress() * 100)}%...")

        video_id = response.get("id")
        logger.info(f"Video uploaded successfully! ID: {video_id}")
        
        return f"https://youtube.com/shorts/{video_id}"
