"""
YouTube Shorts Publisher.
"""

import os
from pathlib import Path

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

    async def upload_video(self, video_path: str, caption: YoutubeCaption) -> str:
        """
        Uploads the video as a YouTube Short.
        Returns the URL of the published video.
        """
        logger.info(f"Uploading to YouTube Shorts: {video_path}")
        
        youtube = self._get_authenticated_service()
        
        body = {
            "snippet": {
                "title": caption.title,
                "description": caption.description,
                "categoryId": "28", # 28 = Science & Technology
            },
            "status": {
                "privacyStatus": "public",
                "selfDeclaredMadeForKids": False
            }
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
