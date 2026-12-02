"""
TikTok Publisher.
"""

import os
import json
import time
import requests
from pathlib import Path
from typing import Optional

from src.logger import get_logger
from src.config import Settings

logger = get_logger(__name__)


class TiktokPublisher:
    """Handles uploading videos to TikTok via the Content Posting API."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.config_dir = Path("config")
        self.client_secret_path = self.config_dir / "tiktok_client_secret.json"
        self.token_path = self.config_dir / "tiktok_token.json"

    def _load_token_data(self) -> dict:
        if not self.token_path.exists():
            raise FileNotFoundError("tiktok_token.json not found. Run setup_tiktok.py first.")
        with open(self.token_path, "r") as f:
            return json.load(f)

    def _refresh_access_token(self, refresh_token: str) -> str:
        """Exchanges a TikTok refresh_token for a fresh access_token and saves it."""
        if not self.client_secret_path.exists():
            raise FileNotFoundError(
                "tiktok_client_secret.json not found; cannot refresh TikTok access token."
            )
        with open(self.client_secret_path, "r") as f:
            client_creds = json.load(f)

        client_key = client_creds.get("client_key")
        client_secret = client_creds.get("client_secret")
        if not client_key or not client_secret:
            raise ValueError("Invalid tiktok_client_secret.json: missing client_key or client_secret.")

        logger.info("Refreshing expired TikTok OAuth access token...")
        resp = requests.post(
            "https://open.tiktokapis.com/v2/oauth/token/",
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Cache-Control": "no-cache",
            },
            data={
                "client_key": client_key,
                "client_secret": client_secret,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
            timeout=30,
        )
        if not resp.ok:
            raise RuntimeError(f"Failed to refresh TikTok token: {resp.text}")

        new_data = resp.json()
        if "access_token" not in new_data:
            raise RuntimeError(f"TikTok refresh did not return access_token: {new_data}")

        new_data["obtained_at"] = time.time()
        with open(self.token_path, "w") as f:
            json.dump(new_data, f, indent=2)
        logger.info("TikTok OAuth access token refreshed and saved.")
        return new_data["access_token"]

    def _get_access_token(self, force_refresh: bool = False) -> str:
        """Loads the access token, refreshing proactively if expired."""
        creds = self._load_token_data()
        access_token = creds.get("access_token")
        refresh_token = creds.get("refresh_token")

        obtained_at = creds.get("obtained_at")
        expires_in = creds.get("expires_in", 86400)
        is_expired = (
            obtained_at is not None and (time.time() - float(obtained_at)) >= (float(expires_in) - 300)
        )

        if (force_refresh or is_expired) and refresh_token:
            return self._refresh_access_token(refresh_token)

        if not access_token:
            if refresh_token:
                return self._refresh_access_token(refresh_token)
            raise ValueError("No access_token found in tiktok_token.json")

        return access_token

    def _query_creator_info(self, access_token: str) -> dict:
        """Query creator privacy options required by TikTok Direct Post API."""
        try:
            resp = requests.post(
                "https://open.tiktokapis.com/v2/post/publish/creator_info/query/",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Content-Type": "application/json; charset=UTF-8",
                },
                timeout=15,
            )
            if resp.ok:
                return (resp.json() or {}).get("data") or {}
            logger.warning(f"TikTok creator_info query returned {resp.status_code}: {resp.text}")
        except Exception as exc:
            logger.warning(f"TikTok creator_info query failed (using config fallback): {exc}")
        return {}

    def _build_init_request(
        self,
        access_token: str,
        file_size: int,
        caption: Optional[str] = None,
    ) -> tuple[str, dict]:
        """Build TikTok Content Posting API endpoint and JSON payload for inbox or direct mode."""
        source_info = {
            "source": "FILE_UPLOAD",
            "video_size": file_size,
            "chunk_size": file_size,
            "total_chunk_count": 1,
        }
        tt_cfg = self.settings.publishing.tiktok
        if tt_cfg.mode == "direct":
            creator_data = self._query_creator_info(access_token)
            allowed_privacy = creator_data.get("privacy_level_options") or []
            privacy = tt_cfg.privacy_level
            if allowed_privacy and privacy not in allowed_privacy:
                privacy = "SELF_ONLY" if "SELF_ONLY" in allowed_privacy else allowed_privacy[0]

            init_url = "https://open.tiktokapis.com/v2/post/publish/video/init/"
            payload = {
                "post_info": {
                    "title": str(caption or "").strip()[: tt_cfg.max_caption_length],
                    "privacy_level": privacy,
                    "disable_duet": tt_cfg.disable_duet,
                    "disable_comment": tt_cfg.disable_comment,
                    "disable_stitch": tt_cfg.disable_stitch,
                },
                "source_info": source_info,
            }
            return init_url, payload

        # Default inbox/draft mode (works without Direct Post app audit)
        return (
            "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/",
            {"source_info": source_info},
        )

    async def publish(self, video_path: str, caption: Optional[str] = None) -> str:
        """
        Uploads a video to TikTok using the Content Posting API (inbox or direct mode).
        
        Args:
            video_path: Absolute path to the finalized video file.
            caption: The text caption including hashtags.
            
        Returns:
            The URL or ID of the published video.
        """
        access_token = self._get_access_token()
        file_size = os.path.getsize(video_path)
        
        logger.info(f"Initializing TikTok upload for {video_path} ({file_size} bytes)...")
        
        # 1. Initialize the upload (inbox draft mode by default, or direct post when configured)
        init_url, payload = self._build_init_request(access_token, file_size, caption=caption)

        def _init_upload(token: str):
            return requests.post(
                init_url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json; charset=UTF-8",
                },
                json=payload,
                timeout=30,
            )

        response = _init_upload(access_token)
        if not response.ok and "access_token_invalid" in response.text:
            access_token = self._get_access_token(force_refresh=True)
            response = _init_upload(access_token)
        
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
