# AI-FileFlow 🗂️🤖

**An AI-Powered Local File Management System with Natural Language Commands**

Developed by: **Ahmad Sublaban & Leen Alwawi**
Supervised by: **Dr. Yoram Yakutieli**

---

## Overview

AI-FileFlow is an intelligent file management system that lets users manage local files using natural language commands in **Arabic, Hebrew, and English**. Instead of manually browsing folders, users simply type what they want — for example: *"Move all PDF files larger than 5MB to the Archive folder"* — and the system plans and executes the operations safely inside a sandboxed environment.

The system combines **LLM orchestration**, **RAG-based semantic search**, and a **sandboxed execution engine**, all exposed through an interactive **Streamlit** web interface.

## Key Features

- **Natural language commands** in Arabic, Hebrew, and English
- **File operations:** create, write, append, overwrite, move, copy, delete, rename
- **Batch operations** with filtering (name, extension, size, date) and rate limiting
- **Smart Rename** — AI-suggested filenames based on file content
- **Multi-step plan execution** with reference resolution between steps
- **Full undo system** (LIFO) with "Undo to here" and batch undo support
- **Semantic search (RAG)** — find files by meaning, not just by name
- **Windows Search integration** via PowerShell
- **Fuzzy filename matching** with ambiguity and conflict handling
- **PDF-to-DOCX conversion** and file content preview
- **Auto-README generation** for any folder
- **Before/after folder visualization**

## Architecture

| Layer | Technology |
|---|---|
| **LLM Providers** | Anthropic Claude (primary) → Groq Llama 3.3-70B (fallback) → Ollama llama3.2 (local fallback) |
| **RAG / Semantic Search** | FAISS (`IndexIDMap2`, incremental sync) + `sentence-transformers all-MiniLM-L6-v2` |
| **UI** | Streamlit |
| **File Handling** | PyMuPDF, python-docx |
| **Platform** | Windows 10/11 (PowerShell integration) |

## Security

- All operations restricted to a **sandboxed directory** with strict path validation
- Forbidden file extensions blocked
- Batch size limit (`MAX_BATCH_SIZE = 100`) and file size limit (`MAX_FILE_SIZE_MB = 50`)
- Prompt injection protection
- Friendly error handling for permission issues

## Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd AI-FileFlow

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up your API keys in a .env file
#    ANTHROPIC_API_KEY=...
#    GROQ_API_KEY=...

# 4. Run the application
streamlit run chat_ui.py
```

## Testing

The project includes **78 automated tests**, all passing:

```bash
pytest test_agent.py        # 43 tests — agent & file operations
pytest test_rag.py          # 23 tests — RAG & semantic search
pytest test_performance.py  # 12 tests — performance benchmarks
```

## Future Work

- File content preview in the UI, folder statistics, and batch rename
- OCR support for scanned PDFs
- Cross-session memory and multi-user permissions
- ZIP and image file support

---

*This project was developed as part of an advanced AI programming lab course.*
