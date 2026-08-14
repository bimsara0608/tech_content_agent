"""
TikTok Publisher.
"""

import os
import json
import requests
from pathlib import Path

from src.logger import get_logger
from src.config import Settings

logger = get_logger(__name__)


class TiktokPublisher:
    """Handles uploading videos to TikTok via the Content Posting API."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.config_dir = Path("config")
        self.token_path = self.config_dir / "tiktok_token.json"
        
    def _get_access_token(self) -> str:
        """Loads the access token from the saved JSON file."""
        if not self.token_path.exists():
            raise FileNotFoundError("tiktok_token.json not found. Run setup_tiktok.py first.")
            
        with open(self.token_path, "r") as f:
            creds = json.load(f)
            
        access_token = creds.get("access_token")
        if not access_token:
            raise ValueError("No access_token found in tiktok_token.json")
            
        # Note: A production implementation would check if the token is expired
        # and use the refresh_token to get a new one. For now, we assume it's valid.
        return access_token

    async def publish(self, video_path: str, caption: str) -> str:
        """
        Uploads a video to TikTok using the direct post API.
        
        Args:
            video_path: Absolute path to the finalized video file.
            caption: The text caption including hashtags.
            
        Returns:
            The URL or ID of the published video.
        """
        access_token = self._get_access_token()
        file_size = os.path.getsize(video_path)
        
        logger.info(f"Initializing TikTok upload for {video_path} ({file_size} bytes)...")
        
        # 1. Initialize the upload (using inbox/draft mode - works without app audit)
        init_url = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
        
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8"
        }
        
        payload = {
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": file_size,
                "chunk_size": file_size,
                "total_chunk_count": 1
            }
        }
        
        response = requests.post(init_url, headers=headers, json=payload)
        
        if not response.ok:
            error_msg = f"Failed to initialize TikTok upload: {response.text}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
            
        data = response.json().get("data", {})
        upload_url = data.get("upload_url")
        publish_id = data.get("publish_id")
        
        if not upload_url:
            raise RuntimeError(f"Did not receive an upload_url from TikTok. Response: {response.json()}")
            
        logger.info(f"Uploading file bytes to TikTok (publish_id: {publish_id})...")
        
        # 2. Upload the actual video bytes via PUT
        with open(video_path, 'rb') as f:
            video_data = f.read()
            
        put_headers = {
            "Content-Range": f"bytes 0-{file_size-1}/{file_size}",
            "Content-Type": "video/mp4"
        }
        
        upload_response = requests.put(upload_url, data=video_data, headers=put_headers)
        
        if not upload_response.ok:
            error_msg = f"Failed to upload video bytes to TikTok: {upload_response.text}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
            
        logger.info("TikTok video upload successfully transferred!")
        
        # Return a generic link since TikTok doesn't provide the final video URL immediately
        return "https://www.tiktok.com/profile"
