"""
LinkedIn Personal Account OAuth 2.0 Setup Script.

Run this ONCE to authorize posting to your personal LinkedIn profile.
Requires a LinkedIn Developer app with:
  - "Share on LinkedIn" (w_member_social)
  - "Sign In with LinkedIn using OpenID Connect" (openid, profile)
  - Authorized redirect URL: http://localhost:8765/callback

Usage:
    python -m src.setup_linkedin
"""

from __future__ import annotations

import json
import secrets
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import requests

from src.config import get_settings

DEFAULT_REDIRECT_URI = "http://localhost:8765/callback"
SCOPES = "openid profile w_member_social"


class _OAuthCallbackHandler(BaseHTTPRequestHandler):
    auth_code: str | None = None
    auth_error: str | None = None
    expected_state: str = ""

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        state = params.get("state", [None])[0]

        if state != self.expected_state:
            type(self).auth_error = "State mismatch."
            self._respond("<h2>Authentication failed: state mismatch.</h2>")
            return

        if "error" in params:
            desc = params.get("error_description", params["error"])[0]
            type(self).auth_error = desc
            self._respond(f"<h2>LinkedIn authorization failed: {desc}</h2>")
            return

        code = params.get("code", [None])[0]
        if code:
            type(self).auth_code = code
            self._respond(
                "<h2>LinkedIn authorized!</h2>"
                "<p>You can close this browser tab and return to your terminal.</p>"
            )
        else:
            type(self).auth_error = "Missing authorization code."
            self._respond("<h2>Missing authorization code.</h2>")

    def _respond(self, html_body: str):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html_body.encode("utf-8"))

    def log_message(self, format, *args):
        return  # Suppress HTTP server console noise


def _load_or_prompt_client_creds(config_dir: Path) -> tuple[str, str, str]:
    secret_path = config_dir / "linkedin_client_secret.json"
    settings = get_settings()

    if secret_path.exists():
        data = json.loads(secret_path.read_text(encoding="utf-8"))
        cid = data.get("client_id", "")
        csec = data.get("client_secret", "")
        ruri = data.get("redirect_uri") or DEFAULT_REDIRECT_URI
        if cid and csec and not cid.startswith("PASTE_") and not csec.startswith("PASTE_"):
            return cid, csec, ruri

    if (
        settings.linkedin_client_id
        and not settings.linkedin_client_id.startswith("your_")
        and settings.linkedin_client_secret
        and not settings.linkedin_client_secret.startswith("your_")
    ):
        return settings.linkedin_client_id, settings.linkedin_client_secret, DEFAULT_REDIRECT_URI

    print("\nNo LinkedIn client credentials found yet.")
    print("From your LinkedIn Developer App -> Auth tab:")
    cid = input("Enter LinkedIn Client ID: ").strip()
    csec = input("Enter LinkedIn Client Secret: ").strip()
    ruri = input(f"Redirect URI [{DEFAULT_REDIRECT_URI}]: ").strip() or DEFAULT_REDIRECT_URI

    if not cid or not csec:
        raise ValueError("Client ID and Client Secret are required.")

    secret_path.write_text(
        json.dumps({"client_id": cid, "client_secret": csec, "redirect_uri": ruri}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved client credentials to {secret_path.absolute()}")
    return cid, csec, ruri


def setup_linkedin():
    import sys

    sys.stdout.reconfigure(encoding="utf-8")
    config_dir = Path("config")
    config_dir.mkdir(parents=True, exist_ok=True)
    token_path = config_dir / "linkedin_token.json"

    print("\n" + "=" * 55)
    print("LinkedIn Personal Account -- OAuth Setup")
    print("=" * 55)

    try:
        client_id, client_secret, redirect_uri = _load_or_prompt_client_creds(config_dir)
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        return

    parsed_redirect = urllib.parse.urlparse(redirect_uri)
    host = parsed_redirect.hostname or "localhost"
    port = parsed_redirect.port or 8080

    state = secrets.token_urlsafe(16)
    _OAuthCallbackHandler.auth_code = None
    _OAuthCallbackHandler.auth_error = None
    _OAuthCallbackHandler.expected_state = state

    auth_url = (
        "https://www.linkedin.com/oauth/v2/authorization?"
        + urllib.parse.urlencode(
            {
                "response_type": "code",
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "state": state,
                "scope": SCOPES,
            }
        )
    )

    print(f"\nMake sure '{redirect_uri}' is added under Authorized redirect URLs in your LinkedIn app.")
    print("I am about to open your browser to sign in with your personal LinkedIn account.\n")
    input(">>> PRESS ENTER TO OPEN THE BROWSER <<<")

    try:
        server = HTTPServer((host, port), _OAuthCallbackHandler)
    except OSError as e:
        print(f"⚠️ Port {port} is busy ({e}). Using manual URL paste fallback.")
        print(
            f"   (Tip: switch redirect_uri to http://localhost:8765/callback in LinkedIn & "
            f"config/linkedin_client_secret.json for automatic capture.)\n"
        )
        webbrowser.open(auth_url)
        print(f"If the browser didn't open, visit:\n{auth_url}\n")
        redirected_url = input("🔗 After authorizing, paste the full redirected URL from your browser's address bar:\n> ").strip()
        parsed_cb = urllib.parse.urlparse(redirected_url)
        params = urllib.parse.parse_qs(parsed_cb.query)
        if params.get("state", [None])[0] != state:
            print("\n❌ Authorization failed: state mismatch.")
            return
        if "error" in params:
            desc = params.get("error_description", params["error"])[0]
            print(f"\n❌ LinkedIn authorization failed: {desc}")
            return
        _OAuthCallbackHandler.auth_code = params.get("code", [None])[0]
        if not _OAuthCallbackHandler.auth_code:
            print("\n❌ Could not find 'code' parameter in the pasted URL.")
            return
    else:
        webbrowser.open(auth_url)
        print(f"Waiting for LinkedIn callback on {redirect_uri} ...")
        print(f"(If the browser didn't open, visit:\n{auth_url}\n)")

        while _OAuthCallbackHandler.auth_code is None and _OAuthCallbackHandler.auth_error is None:
            server.handle_request()
        server.server_close()

        if _OAuthCallbackHandler.auth_error:
            print(f"\n❌ Authorization failed: {_OAuthCallbackHandler.auth_error}")
            return

    print("\n🔄 Exchanging authorization code for access token...")
    token_resp = requests.post(
        "https://www.linkedin.com/oauth/v2/accessToken",
        data={
            "grant_type": "authorization_code",
            "code": _OAuthCallbackHandler.auth_code,
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
        },
        timeout=30,
    )
    if not token_resp.ok:
        print(f"\n❌ Token exchange failed ({token_resp.status_code}): {token_resp.text}")
        return

    token_data = token_resp.json()
    access_token = token_data.get("access_token")
    if not access_token:
        print(f"\n❌ No access_token returned: {token_data}")
        return

    userinfo_resp = requests.get(
        "https://api.linkedin.com/v2/userinfo",
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=30,
    )
    if not userinfo_resp.ok:
        print(f"\n❌ Failed to fetch LinkedIn profile (/v2/userinfo): {userinfo_resp.text}")
        return

    userinfo = userinfo_resp.json()
    sub = userinfo.get("sub")
    if not sub:
        print(f"\n❌ Missing 'sub' in userinfo response: {userinfo}")
        return

    token_data["person_urn"] = f"urn:li:person:{sub}"
    token_data["name"] = userinfo.get("name", "")
    token_data["obtained_at"] = time.time()

    token_path.write_text(json.dumps(token_data, indent=2), encoding="utf-8")
    print(f"\n✅ Success! Authenticated as: {token_data['name']} ({token_data['person_urn']})")
    print(f"   Token saved to: {token_path.absolute()}")
    print("\nThe bot can now post videos directly to your personal LinkedIn feed!")


if __name__ == "__main__":
    setup_linkedin()
