"""
LinkedIn Personal Profile Video Publisher.

Uses LinkedIn's versioned REST Videos API + Posts API with w_member_social
to upload and publish videos to a personal LinkedIn profile (urn:li:person:...).
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import httpx

from src.agents.publishers.linkedin import LinkedinCaption
from src.config import Settings
from src.logger import get_logger

logger = get_logger(__name__)


def _linkedin_api_version() -> str:
    """Return a recent active LinkedIn-Version header (previous month YYYYMM)."""
    now = datetime.now(timezone.utc)
    prev_month_last_day = now.replace(day=1) - timedelta(days=1)
    return prev_month_last_day.strftime("%Y%m")


class LinkedinPublisher:
    """Uploads videos and publishes posts to a personal LinkedIn account."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.config_dir = Path("config")
        self.token_path = self.config_dir / "linkedin_token.json"
        self.client_secret_path = self.config_dir / "linkedin_client_secret.json"
        self.comment_settle_delay_sec: float = 2.0
        self.last_comment_posted: Optional[bool] = None
        self.last_comment_error: Optional[str] = None

    def _load_credentials(self) -> tuple[str, str]:
        """Return (access_token, person_urn) from config/linkedin_token.json or .env."""
        if self.token_path.exists():
            data = json.loads(self.token_path.read_text(encoding="utf-8"))
            access_token = data.get("access_token", "")
            person_urn = data.get("person_urn", "")

            obtained_at = data.get("obtained_at")
            expires_in = data.get("expires_in")
            if obtained_at and expires_in and (time.time() - float(obtained_at)) >= (float(expires_in) - 300):
                refresh_token = data.get("refresh_token")
                if refresh_token:
                    access_token = self._refresh_access_token(refresh_token, data)
                else:
                    raise RuntimeError(
                        "LinkedIn access token expired. Run `python -m src.setup_linkedin` to re-authenticate."
                    )

            if not access_token:
                raise ValueError("No access_token in config/linkedin_token.json. Run `python -m src.setup_linkedin`.")
            return access_token, person_urn

        if self.settings.linkedin_access_token and not self.settings.linkedin_access_token.startswith("your_"):
            return self.settings.linkedin_access_token, ""

        raise FileNotFoundError(
            "LinkedIn credentials not found. Run `python -m src.setup_linkedin` first."
        )

    def _refresh_access_token(self, refresh_token: str, existing_data: dict) -> str:
        """Refresh a LinkedIn access token if a refresh_token is available."""
        client_id = self.settings.linkedin_client_id
        client_secret = self.settings.linkedin_client_secret
        if self.client_secret_path.exists():
            sec = json.loads(self.client_secret_path.read_text(encoding="utf-8"))
            client_id = sec.get("client_id") or client_id
            client_secret = sec.get("client_secret") or client_secret

        if not client_id or not client_secret:
            raise RuntimeError(
                "LinkedIn token expired and client_id/client_secret are missing. Run `python -m src.setup_linkedin`."
            )

        resp = httpx.post(
            "https://www.linkedin.com/oauth/v2/accessToken",
            data={
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
            },
            timeout=30.0,
        )
        if not resp.is_success:
            raise RuntimeError(
                f"LinkedIn token refresh failed ({resp.status_code}): {resp.text}. "
                "Run `python -m src.setup_linkedin` to re-authenticate."
            )

        new_data = resp.json()
        existing_data.update(new_data)
        existing_data["obtained_at"] = time.time()
        self.token_path.write_text(json.dumps(existing_data, indent=2), encoding="utf-8")
        logger.info("Refreshed LinkedIn OAuth access token.")
        return existing_data["access_token"]

    async def _resolve_person_urn(self, client: httpx.AsyncClient, access_token: str, cached_urn: str) -> str:
        """Ensure we have the member's urn:li:person:{sub}."""
        if cached_urn:
            return cached_urn
        resp = await client.get(
            "https://api.linkedin.com/v2/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if not resp.is_success:
            raise RuntimeError(f"Failed to fetch LinkedIn userinfo ({resp.status_code}): {resp.text}")
        sub = resp.json().get("sub")
        if not sub:
            raise RuntimeError(f"LinkedIn /v2/userinfo did not return 'sub': {resp.text}")
        return f"urn:li:person:{sub}"

    async def publish(self, video_path: str, caption: LinkedinCaption) -> str:
        """Upload video and publish a post to the authenticated personal LinkedIn profile."""
        self.last_comment_posted = None
        self.last_comment_error = None
        access_token, cached_urn = self._load_credentials()
        file_size = os.path.getsize(video_path)
        api_version = _linkedin_api_version()

        rest_headers = {
            "Authorization": f"Bearer {access_token}",
            "Linkedin-Version": api_version,
            "X-Restli-Protocol-Version": "2.0.0",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            person_urn = await self._resolve_person_urn(client, access_token, cached_urn)
            logger.info(f"Initializing LinkedIn video upload for {person_urn} ({file_size} bytes)...")

            # 1. Initialize upload
            init_resp = await client.post(
                "https://api.linkedin.com/rest/videos?action=initializeUpload",
                headers=rest_headers,
                json={
                    "initializeUploadRequest": {
                        "owner": person_urn,
                        "fileSizeBytes": file_size,
                        "uploadCaptions": False,
                        "uploadThumbnail": False,
                    }
                },
            )
            if not init_resp.is_success:
                raise RuntimeError(f"LinkedIn initializeUpload failed ({init_resp.status_code}): {init_resp.text}")

            init_val = init_resp.json().get("value", {})
            video_urn = init_val.get("video")
            upload_token = init_val.get("uploadToken", "")
            instructions = init_val.get("uploadInstructions", [])
            if not video_urn or not instructions:
                raise RuntimeError(f"Unexpected LinkedIn initializeUpload response: {init_resp.text}")

            # 2. Upload binary chunks and collect stripped ETags
            uploaded_part_ids: list[str] = []
            with open(video_path, "rb") as f:
                for idx, part in enumerate(instructions, start=1):
                    first_byte = int(part["firstByte"])
                    last_byte = int(part["lastByte"])
                    upload_url = part["uploadUrl"]
                    f.seek(first_byte)
                    chunk = f.read(last_byte - first_byte + 1)

                    logger.info(f"Uploading LinkedIn video chunk {idx}/{len(instructions)} ({len(chunk)} bytes)...")
                    put_resp = await client.put(
                        upload_url,
                        content=chunk,
                        headers={"Content-Type": "application/octet-stream"},
                    )
                    if not put_resp.is_success:
                        raise RuntimeError(f"LinkedIn chunk {idx} upload failed ({put_resp.status_code}): {put_resp.text}")

                    etag = (put_resp.headers.get("ETag") or put_resp.headers.get("etag") or "").strip("\"'")
                    if not etag:
                        raise RuntimeError(f"LinkedIn chunk {idx} did not return an ETag header.")
                    uploaded_part_ids.append(etag)

            # 3. Finalize upload
            logger.info(f"Finalizing LinkedIn video upload ({video_urn})...")
            fin_resp = await client.post(
                "https://api.linkedin.com/rest/videos?action=finalizeUpload",
                headers=rest_headers,
                json={
                    "finalizeUploadRequest": {
                        "video": video_urn,
                        "uploadToken": upload_token,
                        "uploadedPartIds": uploaded_part_ids,
                    }
                },
            )
            if not fin_resp.is_success:
                raise RuntimeError(f"LinkedIn finalizeUpload failed ({fin_resp.status_code}): {fin_resp.text}")

            # 4. Poll until video status is AVAILABLE
            encoded_urn = urllib.parse.quote(video_urn, safe="")
            status_url = f"https://api.linkedin.com/rest/videos/{encoded_urn}"
            for attempt in range(30):
                status_resp = await client.get(status_url, headers=rest_headers)
                if status_resp.is_success:
                    video_status = status_resp.json().get("status", "")
                    logger.info(f"LinkedIn video processing status ({attempt + 1}/30): {video_status}")
                    if video_status == "AVAILABLE":
                        break
                    if video_status in ("PROCESSING_FAILED", "CLIENT_ERROR"):
                        raise RuntimeError(f"LinkedIn video processing failed: {status_resp.text}")
                await asyncio.sleep(3)
            else:
                raise RuntimeError("Timed out waiting for LinkedIn video to finish processing.")

            # 5. Publish post to personal profile feed (strip external URLs if configured)
            commentary = caption.commentary
            if self.settings.publishing.linkedin.strip_urls_from_body:
                from src.agents.publishers.linkedin import extract_and_strip_urls

                commentary, _ = extract_and_strip_urls(commentary)

            logger.info("Creating LinkedIn post on personal profile...")
            post_resp = await client.post(
                "https://api.linkedin.com/rest/posts",
                headers=rest_headers,
                json={
                    "author": person_urn,
                    "commentary": commentary[: self.settings.publishing.linkedin.max_caption_length],
                    "visibility": "PUBLIC",
                    "distribution": {
                        "feedDistribution": "MAIN_FEED",
                        "targetEntities": [],
                        "thirdPartyDistributionChannels": [],
                    },
                    "content": {
                        "media": {
                            "id": video_urn,
                            "title": caption.title[:100],
                        }
                    },
                    "lifecycleState": "PUBLISHED",
                    "isReshareDisabledByAuthor": False,
                },
            )
            if not post_resp.is_success:
                raise RuntimeError(f"LinkedIn post creation failed ({post_resp.status_code}): {post_resp.text}")

            post_id = post_resp.headers.get("x-restli-id") or post_resp.headers.get("X-RestLi-Id")
            logger.info(f"Published to LinkedIn successfully! Post ID: {post_id}")

            # 6. Post optional first comment (non-fatal if comment scope isn't enabled)
            first_comment = (getattr(caption, "first_comment", None) or "").strip()
            if (
                post_id
                and first_comment
                and self.settings.publishing.linkedin.auto_first_comment
            ):
                await self._post_first_comment(
                    client=client,
                    rest_headers=rest_headers,
                    person_urn=person_urn,
                    post_id=post_id,
                    comment_text=first_comment,
                )

            if post_id:
                return f"https://www.linkedin.com/feed/update/{post_id}/"
            return "https://www.linkedin.com/feed/"

    async def _post_first_comment(
        self,
        client,
        rest_headers: dict[str, str],
        person_urn: str,
        post_id: str,
        comment_text: str,
    ) -> bool:
        """
        Post an optional first comment on the newly published post without failing publication.

        Tries versioned `/rest/socialActions/.../comments` first (Community Management API),
        then automatically falls back to `/v2/socialActions/.../comments` which works with
        standard `w_member_social` Share-on-LinkedIn tokens, with a short settle delay for URN
        propagation.
        """
        encoded_post = urllib.parse.quote(post_id, safe="")
        text_body = comment_text[:1250]
        full_payload = {
            "actor": person_urn,
            "object": post_id,
            "message": {"text": text_body},
        }
        v2_headers = {
            "Authorization": rest_headers.get("Authorization", ""),
            "X-Restli-Protocol-Version": "2.0.0",
            "Content-Type": "application/json",
        }

        if self.comment_settle_delay_sec > 0:
            await asyncio.sleep(self.comment_settle_delay_sec)

        attempts: list[tuple[str, dict[str, str], dict]] = [
            (
                f"https://api.linkedin.com/rest/socialActions/{encoded_post}/comments",
                rest_headers,
                full_payload,
            ),
            (
                f"https://api.linkedin.com/v2/socialActions/{encoded_post}/comments",
                v2_headers,
                full_payload,
            ),
        ]

        last_err: str | None = None
        try:
            for idx, (url, headers, payload) in enumerate(attempts):
                resp = await client.post(url, headers=headers, json=payload)
                if resp.is_success:
                    logger.info(f"Posted LinkedIn first comment on {post_id} via {url}")
                    self.last_comment_posted = True
                    self.last_comment_error = None
                    return True

                last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                logger.warning(f"LinkedIn comment attempt {idx + 1} failed ({url}): {last_err}")

                # Newly created ugcPost URNs can take 2-3s to replicate to socialActions
                if resp.status_code == 404 and "/v2/" in url:
                    if self.comment_settle_delay_sec > 0:
                        await asyncio.sleep(self.comment_settle_delay_sec + 1.0)
                    retry_resp = await client.post(url, headers=headers, json=payload)
                    if retry_resp.is_success:
                        logger.info(f"Posted LinkedIn first comment on retry via {url}")
                        self.last_comment_posted = True
                        self.last_comment_error = None
                        return True
                    last_err = f"HTTP {retry_resp.status_code}: {retry_resp.text[:160]}"
                elif resp.status_code == 400 and "/v2/" in url:
                    # Some v2 UGC comment paths reject redundant 'object' field
                    minimal_payload = {"actor": person_urn, "message": {"text": text_body}}
                    retry_resp = await client.post(url, headers=headers, json=minimal_payload)
                    if retry_resp.is_success:
                        logger.info(f"Posted LinkedIn first comment (no object) via {url}")
                        self.last_comment_posted = True
                        self.last_comment_error = None
                        return True
                    last_err = f"HTTP {retry_resp.status_code}: {retry_resp.text[:160]}"

            self.last_comment_posted = False
            self.last_comment_error = last_err or "Unknown LinkedIn comment error"
            return False
        except Exception as exc:
            self.last_comment_posted = False
            self.last_comment_error = str(exc)[:160]
            logger.warning(f"LinkedIn auto first-comment error (non-fatal): {exc}")
            return False

    def format_comment_status_html(self, caption: LinkedinCaption) -> str:
        """Return an honest HTML status snippet for Telegram post confirmations."""
        first_comment = (getattr(caption, "first_comment", None) or "").strip()
        if not first_comment or self.last_comment_posted is None:
            return ""
        if self.last_comment_posted:
            return "\n💬 First comment posted automatically."
        err_note = f" ({html.escape(self.last_comment_error)})" if self.last_comment_error else ""
        return (
            f"\n⚠️ <b>Auto first comment skipped</b>{err_note}\n"
            f"<b>Tap to copy first comment:</b>\n"
            f"<pre>{html.escape(first_comment)}</pre>"
        )
