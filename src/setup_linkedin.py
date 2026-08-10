import asyncio
import os
from pathlib import Path
from playwright.async_api import async_playwright

from src.config import get_settings
from src.logger import get_logger

logger = get_logger(__name__)

async def setup_linkedin():
    settings = get_settings()
    state_file = Path(settings.paths.data_dir) / "linkedin_state.json"
    
    print("\n" + "="*50)
    print("🤖 LinkedIn Authentication Setup")
    print("="*50)
    print("\nI am about to open a visible browser window.")
    print("Please log in to your LinkedIn account normally.")
    print("Once you are logged in and see your feed, DO NOT close the window.")
    print("Go back to this terminal and press ENTER.")
    print("\nStarting browser...")

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context()
        page = await context.new_page()
        
        await page.goto("https://www.linkedin.com/login")
        
        input("\n>>> PRESS ENTER HERE AFTER YOU HAVE LOGGED IN SUCCESSFULLY <<<")
        
        # Save the authenticated state
        await context.storage_state(path=str(state_file))
        print(f"\n✅ Success! Your login session has been saved to: {state_file}")
        print("The bot will now use this session to securely download LinkedIn videos without getting blocked!")
        
        await browser.close()

if __name__ == "__main__":
    asyncio.run(setup_linkedin())
