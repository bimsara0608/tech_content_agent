"""
YouTube OAuth Setup Script.

Run this ONCE to authenticate with your YouTube channel.
It will open a browser window for you to sign in with Google.
After sign-in, it saves a token file that the bot will use permanently
to upload Shorts without requiring you to log in again.

Usage:
    python -m src.setup_youtube
"""

from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request

SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
    "https://www.googleapis.com/auth/youtube.force-ssl",
]


def setup_youtube():
    config_dir = Path("config")
    client_secret_path = config_dir / "youtube_client_secret.json"
    token_path = config_dir / "youtube_token.json"

    print("\n" + "=" * 55)
    print("YouTube Shorts -- Authentication Setup")
    print("=" * 55)

    if not client_secret_path.exists():
        print(f"\n❌ ERROR: Could not find client secrets file at:")
        print(f"   {client_secret_path.absolute()}")
        print("\nPlease download it from Google Cloud Console and place it there.")
        return

    # Load WITHOUT passing SCOPES so creds.scopes reflects what the token actually has
    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path))

    granted_scopes = set(getattr(creds, "scopes", None) or [])
    has_required_scopes = bool(creds and set(SCOPES).issubset(granted_scopes))

    if creds and creds.valid and has_required_scopes:
        print("\n✅ You are already authenticated! Token and scopes are valid.")
        print(f"   Token file: {token_path.absolute()}")
        return

    if creds and not has_required_scopes:
        print("\n🔄 Existing YouTube token is missing analytics/comment permissions (youtube.readonly, youtube.force-ssl).")
        print("   Re-authorizing in browser to grant upload, readonly, and comment scopes...")
        creds = None

    # Refresh if expired; fall back to full OAuth if refresh token is revoked/expired
    if creds and creds.expired and creds.refresh_token:
        print("\n🔄 Token expired — refreshing...")
        try:
            creds.refresh(Request())
        except Exception as e:
            print(f"⚠️ Token refresh failed ({e}). Starting fresh browser authentication...")
            creds = None

    if not creds or not creds.valid:
        # Full OAuth flow — opens the browser
        print("\nI am about to open a browser window.")
        print("Please sign in with the Google account that OWNS your YouTube channel.")
        print("After signing in and granting permission, come back to this terminal.\n")
        input(">>> PRESS ENTER TO OPEN THE BROWSER <<<")

        flow = InstalledAppFlow.from_client_secrets_file(
            str(client_secret_path), SCOPES
        )
        creds = flow.run_local_server(port=0)

    # Save the token
    token_path.write_text(creds.to_json())
    print(f"\n✅ Success! Authentication token saved to:")
    print(f"   {token_path.absolute()}")
    print("\nThe bot will use this token to upload YouTube Shorts automatically.")
    print("You should NOT need to run this script again unless you revoke access.")


if __name__ == "__main__":
    setup_youtube()
