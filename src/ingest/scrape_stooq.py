import asyncio
import random
from datetime import date
from pathlib import Path

from playwright.async_api import TimeoutError as PlaywrightTimeout
from playwright.async_api import async_playwright

# --- Configuration ---
TICKERS = ["JPM", "KO"]
BASE_OUTPUT_DIR = Path("data/raw")
DEBUG_MODE = True  # Set to False to run invisibly (headless)


async def download_ticker_data(context, ticker: str):
    """
    Downloads daily data for a single ticker.
    Returns True if successful (or skipped), False if failed.
    """
    # 1. Prepare Directory: data/raw/JPM/
    ticker_dir = BASE_OUTPUT_DIR / ticker
    ticker_dir.mkdir(parents=True, exist_ok=True)

    # 2. Check Idempotency (Skip if we already have today's file)
    today_str = date.today().strftime("%Y-%m-%d")
    filename = f"{ticker}_{today_str}.csv"
    file_path = ticker_dir / filename

    if file_path.exists() and file_path.stat().st_size > 0:
        print(f"⏭️  [SKIP] {ticker}: File for {today_str} already exists.")
        return True

    # 3. Setup Page
    page = await context.new_page()

    # URL for Historical Data (Stooq)
    url = f"https://stooq.com/q/d/?s={ticker}.us"
    print(f"🔍 [FETCH] {ticker}: Navigating to {url}...")

    try:
        await page.goto(url, wait_until="domcontentloaded")

        # 4. Trigger Download
        # We look for the link that contains "csv".
        # We increase timeout to 10s just in case the page is slow.
        async with page.expect_download(timeout=10000) as download_info:
            # This selector looks for an anchor tag <a> with 'csv' in the href attribute
            download_button = page.get_by_text("Download data in csv file")

            # Check if button is actually there before clicking
            if await download_button.count() == 0:
                print(
                    f"❌ [ERROR] {ticker}: Could not find the CSV download button on the page."
                )
                # Optional: Take a screenshot to debug
                await page.screenshot(path=f"debug_error_{ticker}.png")
                return False

            await download_button.click()

        download = await download_info.value

        # 5. Save File
        await download.save_as(file_path)
        print(f"✅ [SUCCESS] {ticker}: Saved to {file_path}")
        return True

    except PlaywrightTimeout:
        print(f"❌ [TIMEOUT] {ticker}: The download didn't start within 10 seconds.")
        return False
    except Exception as e:
        print(f"❌ [ERROR] {ticker}: Unexpected error: {e}")
        return False
    finally:
        await page.close()


async def main():
    print("--- Starting Stooq Ingestion ---")

    async with async_playwright() as p:
        # Launch Browser
        # headless=False lets you watch it work (good for debugging)
        # slow_mo=250 adds a delay between clicks so you can see what's happening
        browser = await p.chromium.launch(
            headless=not DEBUG_MODE, slow_mo=250 if DEBUG_MODE else 0
        )

        # Create a context (like a fresh browser session)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        )

        for ticker in TICKERS:
            await download_ticker_data(context, ticker)

            # Polite Delay between requests (2 to 5 seconds)
            # This prevents Stooq from blocking your IP
            sleep_time = random.uniform(2, 5)
            print(f"⏳ Sleeping for {sleep_time:.2f}s...")
            await asyncio.sleep(sleep_time)

        await browser.close()

    print("--- Ingestion Complete ---")


if __name__ == "__main__":
    asyncio.run(main())
