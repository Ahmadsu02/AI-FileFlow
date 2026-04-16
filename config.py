"""
config.py - Central configuration for AI-FileFlow project
All other files import from here
"""

import os
from pathlib import Path

# ============================================================
# 1. Claude API
# ============================================================
ANTHROPIC_API_KEY = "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"
CLAUDE_MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024

# ============================================================
# 2. Sandbox folders - the system will never touch anything outside
# ============================================================
DEFAULT_SANDBOX = Path.home() / "AI-FileFlow-Sandbox"

ALLOWED_FOLDERS = [
    DEFAULT_SANDBOX,
    # Path("D:/MyDocuments"),  # add your folders here
]

# ============================================================
# 3. RAG settings
# ============================================================
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MAX_RETRIEVED_CHUNKS = 5

FAISS_INDEX_PATH = Path("data/faiss_index")

SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt", ".md"]

# ============================================================
# 4. Security settings
# ============================================================
FORBIDDEN_NAMES = [
    "System32", "Windows", "Program Files",
    ".git", "venv", "__pycache__",
    "config.py",
]

REQUIRE_DELETE_CONFIRMATION = True

# ============================================================
# 5. UI settings
# ============================================================
APP_NAME = "AI-FileFlow"
VERSION = "1.0.0"


# ============================================================
# Helper: create sandbox folder if it does not exist
# ============================================================
def ensure_sandbox_exists():
    DEFAULT_SANDBOX.mkdir(parents=True, exist_ok=True)
    print(f"[+] Sandbox ready: {DEFAULT_SANDBOX}")
    return DEFAULT_SANDBOX


if __name__ == "__main__":
    ensure_sandbox_exists()
    print(f"Model: {CLAUDE_MODEL}")
    print(f"Allowed folders: {ALLOWED_FOLDERS}")