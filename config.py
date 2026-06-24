"""
config.py - Central configuration for AI-FileFlow project
All other files import from here
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
MAX_FILE_SIZE_MB = 50
FORBIDDEN_FILENAME_CHARS = set('<>:"/\\|?!*')
load_dotenv()

# ============================================================
# 1. LLM Providers (multi-provider with automatic fallback)
#    Order: Anthropic -> Groq -> Ollama (local)
# ============================================================

# --- Primary: Anthropic Claude ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = "claude-sonnet-4-6"

# --- Fallback 1: Groq (cloud, fast) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.3-70b-versatile"

# --- Fallback 2: Ollama (local, no internet needed) ---
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

MAX_TOKENS = 2048

# At least one cloud provider OR Ollama must be available.
# We do not exit if Anthropic is missing - Groq or Ollama can take over.
if not ANTHROPIC_API_KEY and not GROQ_API_KEY:
    print("[!] Warning: No cloud API key found (Anthropic / Groq).")
    print("    The system will rely on Ollama running locally.")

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

SUPPORTED_EXTENSIONS = [
    # Documents
    ".pdf", ".docx", ".txt", ".md",
    # Code files
    ".py", ".js", ".ts", ".java", ".cpp", ".c", ".cs",
    ".html", ".css", ".json", ".yaml", ".yml", ".xml", ".sql",
]
# ============================================================
# 4. Security settings
# ============================================================
FORBIDDEN_NAMES = [
    "System32", "Windows", "Program Files",
    ".git", "venv", "__pycache__",
    "config.py", ".undo_temp",
]
FORBIDDEN_EXTENSIONS = [
    ".exe", ".dll", ".sys", ".bat",
    ".reg", ".ps1", ".cmd", ".msi", ".vbs", ".sh",
]
EXCLUDED_DIR_NAMES = {
    ".undo_temp", ".git", "__pycache__", "venv", ".venv", "node_modules",
}
MAX_BATCH_SIZE = 100
REQUIRE_DELETE_CONFIRMATION = True

# ============================================================
# 5. UI settings
# ============================================================
APP_NAME = "AI-FileFlow"
VERSION = "1.0.0"


# ============================================================
# Helper functions
# ============================================================
def ensure_sandbox_exists():
    """Create the Sandbox folder if it does not exist."""
    DEFAULT_SANDBOX.mkdir(parents=True, exist_ok=True)
    print(f"[+] Sandbox ready: {DEFAULT_SANDBOX}")
    return DEFAULT_SANDBOX


def is_path_allowed(path: Path) -> bool:
    """Check that the path is inside an allowed Sandbox folder."""
    path = path.resolve()
    return any(
        str(path).startswith(str(folder.resolve()))
        for folder in ALLOWED_FOLDERS
    )


def is_forbidden(path: Path) -> bool:
    """Check that the file is not in the forbidden list."""
    return any(name in str(path) for name in FORBIDDEN_NAMES)

def is_excluded(path: Path) -> bool:
    """True if any part of the path is an internal/system folder
    that should never show up in scans or get indexed."""
    return any(part in EXCLUDED_DIR_NAMES for part in path.parts)

if __name__ == "__main__":
    ensure_sandbox_exists()
    print(f"\n[Configured LLM Providers]")
    print(f"  Anthropic : {'OK (' + CLAUDE_MODEL + ')' if ANTHROPIC_API_KEY else 'not configured'}")
    print(f"  Groq      : {'OK (' + GROQ_MODEL + ')' if GROQ_API_KEY else 'not configured'}")
    print(f"  Ollama    : {OLLAMA_HOST} (model: {OLLAMA_MODEL})")
    print(f"\n[Sandbox] {DEFAULT_SANDBOX}")