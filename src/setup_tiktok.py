"""
TikTok API OAuth Setup Script.

Run this ONCE to authenticate with your TikTok Sandbox account.
It will open a browser window for you to log in and authorize the app.
After authorizing, it saves the access token so the bot can upload videos automatically.

Usage:
    python -m src.setup_tiktok
"""

import json
import time
import urllib.parse
import webbrowser
import requests
from pathlib import Path
from src.logger import get_logger

logger = get_logger(__name__)

# The redirect URI we set in the TikTok Developer Portal
REDIRECT_URI = "https://example.com/callback"
# Required scopes for direct posting
SCOPES = "video.upload,video.publish,user.info.basic"


def setup_tiktok():
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    config_dir = Path("config")
    config_dir.mkdir(parents=True, exist_ok=True)
    
    client_secret_path = config_dir / "tiktok_client_secret.json"
    token_path = config_dir / "tiktok_token.json"

    print("\n" + "=" * 55)
    print("TikTok Publishing -- Authentication Setup")
    print("=" * 55)

    if not client_secret_path.exists():
        print(f"\n❌ ERROR: Could not find client secrets file at:")
        print(f"   {client_secret_path.absolute()}")
        print("\nPlease save your Sandbox Client Key and Secret there first.")
        return

    # Load credentials
    with open(client_secret_path, "r") as f:
        creds = json.load(f)
    
    client_key = creds.get("client_key")
    client_secret = creds.get("client_secret")

    if not client_key or not client_secret:
        print("\n❌ ERROR: Invalid credentials format in tiktok_client_secret.json")
        print("Expected format:")
        print('{\n  "client_key": "YOUR_KEY",\n  "client_secret": "YOUR_SECRET"\n}')
        return

    # Step 1: Generate Authorization URL
    auth_url = (
        f"https://www.tiktok.com/v2/auth/authorize/"
        f"?client_key={client_key}"
        f"&response_type=code"
        f"&scope={SCOPES}"
        f"&redirect_uri={urllib.parse.quote_plus(REDIRECT_URI)}"
        f"&state=tech_content_agent"
    )

    print("\nI am about to open a browser window.")
    print("Please authorize the app using the Sandbox target account you added.")
    print(f"\nAfter authorizing, your browser will try to go to {REDIRECT_URI} and will probably show a 'Not Found' error. This is normal!")
    print("\nSimply COPY the entire URL from the browser's address bar (it will contain your authorization code) and paste it back here.")
    
    input("\n>>> PRESS ENTER TO OPEN THE BROWSER <<<")
    webbrowser.open(auth_url)

    # Step 2: Get the code from the redirected URL
    redirected_url = input("\n🔗 Paste the exact URL from your browser's address bar here:\n> ").strip()

    try:
        parsed_url = urllib.parse.urlparse(redirected_url)
        query_params = urllib.parse.parse_qs(parsed_url.query)
        auth_code = query_params.get("code", [None])[0]
        
        if not auth_code:
            print("\n❌ ERROR: Could not find the 'code' parameter in the URL you pasted.")
            return
            
    except Exception as e:
        print(f"\n❌ ERROR: Failed to parse URL. Make sure you copy the entire URL. ({e})")
        return

    # Step 3: Exchange code for access token
    print("\n🔄 Exchanging code for access token...")
    token_url = "https://open.tiktokapis.com/v2/oauth/token/"
    
    headers = {
        "Content-Type": "application/x-www-form-urlencoded",
        "Cache-Control": "no-cache"
    }
    
    data = {
        "client_key": client_key,
        "client_secret": client_secret,
        "code": auth_code,
        "grant_type": "authorization_code",
        "redirect_uri": REDIRECT_URI
    }

    try:
        response = requests.post(token_url, headers=headers, data=data)
        response.raise_for_status()
        token_data = response.json()
        token_data["obtained_at"] = time.time()

        # Save the token
        with open(token_path, "w") as f:
            json.dump(token_data, f, indent=2)
            
        print(f"\n✅ Success! Authentication token saved to:")
        print(f"   {token_path.absolute()}")
        print("\nThe bot will use this token to upload TikTok videos automatically.")
        
    except requests.exceptions.RequestException as e:
        print(f"\n❌ ERROR: Failed to get access token from TikTok.")
        print(f"Details: {e}")
        if e.response is not None:
            print(f"Response: {e.response.text}")


if __name__ == "__main__":
    setup_tiktok()
