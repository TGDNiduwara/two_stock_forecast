import subprocess
import sys
import time
from datetime import datetime


def run_step(script_path, step_name):
    print(f"\n🚀 [STEP: {step_name}] Running {script_path}...")
    start = time.time()

    try:
        # "uv run" ensures we use the correct virtual environment environment
        result = subprocess.run(
            ["uv", "run", script_path],
            check=True,  # Raise error if script fails
            capture_output=True,  # Capture logs
            text=True,  # Logs are text, not bytes
        )
        print(result.stdout)  # Print the script's output
        print(f"✅ {step_name} completed in {time.time() - start:.2f}s")

    except subprocess.CalledProcessError as e:
        print(f"❌ {step_name} FAILED!")
        print("--- Error Logs ---")
        print(e.stderr)
        print(e.stdout)
        sys.exit(1)  # Stop the whole pipeline


def main():
    print(f"=== 🌅 Starting Daily Pipeline: {datetime.now()} ===")

    # Use paths relative to the PROJECT ROOT
    run_step("src/ingest/scrape_stooq.py", "Ingest Data")
    run_step("src/data/build_ohlcv.py", "Build OHLCV")
    run_step("src/features/build_features.py", "Feature Engineering")
    run_step("src/models/predict.py", "Model Inference")

    print("\n🎉 === Pipeline Finished Successfully ===")


if __name__ == "__main__":
    main()
