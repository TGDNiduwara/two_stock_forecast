import polars as pl
import torch
from playwright.sync_api import sync_playwright


def main():
    print("--- 1. Checking Data Libraries ---")
    df = pl.DataFrame({"stock": ["AAPL", "GOOGL"], "price": [150, 2800]})
    print(f"Polars DataFrame created:\n{df}")

    print("\n--- 2. Checking PyTorch & CUDA ---")
    print(f"PyTorch Version: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"CUDA is available! Device: {torch.cuda.get_device_name(0)}")
        t = torch.tensor([1, 2, 3]).cuda()
        print(f"Tensor on GPU: {t}")
    else:
        print("CUDA is NOT available. Running on CPU.")

    print("\n--- 3. Checking Playwright ---")
    try:
        with sync_playwright() as p:
            # Running headless=True is safer on WSL unless you have a display server configured
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto("https://example.com")
            print(f"Page Title: {page.title()}")
            browser.close()
        print("Playwright launched successfully.")
    except Exception as e:
        print(f"Playwright Error: {e}")
        print(
            "Note: On WSL, you may need to install system dependencies via `sudo npx playwright install-deps` if this failed."
        )


if __name__ == "__main__":
    main()
