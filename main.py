"""
main.py - Entry point for AI-FileFlow
Run with: streamlit run main.py
"""

import sys
import subprocess
from pathlib import Path


def check_dependencies():
    """Check all required packages are installed."""
    required = [
        ("anthropic",             "anthropic"),
        ("streamlit",             "streamlit"),
        ("fitz",                  "pymupdf"),
        ("docx",                  "python-docx"),
        ("faiss",                 "faiss-cpu"),
        ("sentence_transformers", "sentence-transformers"),
        ("dotenv",                "python-dotenv"),
    ]

    missing = []
    for module, package in required:
        try:
            __import__(module)
        except ImportError:
            missing.append(package)

    if missing:
        print("\n❌ Missing dependencies:")
        for pkg in missing:
            print(f"   - {pkg}")
        print(f"\nRun: pip install {' '.join(missing)}")
        sys.exit(1)

    print("✅ All dependencies found.")


def check_env():
    """Check ..env file and API key exist."""
    from dotenv import load_dotenv
    import os

    load_dotenv()
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        print("\n❌ ANTHROPIC_API_KEY not found!")
        print("   Create a ..env file in the project root:")
        print("   ANTHROPIC_API_KEY=your-key-here")
        sys.exit(1)

    print(f"✅ API Key found: {api_key[:12]}...")


def check_sandbox():
    """Create sandbox folder if it doesn't exist."""
    from config import ensure_sandbox_exists
    sandbox = ensure_sandbox_exists()
    print(f"✅ Sandbox ready: {sandbox}")


def run_app():
    """Launch the Streamlit app."""
    app_path = Path(__file__).parent / "ui" / "chat_ui.py"

    if not app_path.exists():
        print(f"❌ UI file not found: {app_path}")
        sys.exit(1)

    print("\n🚀 Launching AI-FileFlow...\n")

    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        str(app_path),
        "--server.headless", "false",
        "--browser.gatherUsageStats", "false",
        "--theme.base", "dark",
        "--theme.primaryColor", "#4f46e5",
        "--theme.backgroundColor", "#0f1117",
        "--theme.secondaryBackgroundColor", "#1a1d2e",
        "--theme.textColor", "#ffffff",
    ])


def main():
    print("=" * 50)
    print("  🗂️  AI-FileFlow — Smart File Manager")
    print("=" * 50)

    print("\n[1/3] Checking dependencies...")
    check_dependencies()

    print("\n[2/3] Checking environment...")
    check_env()

    print("\n[3/3] Setting up sandbox...")
    check_sandbox()

    run_app()


if __name__ == "__main__":
    main()