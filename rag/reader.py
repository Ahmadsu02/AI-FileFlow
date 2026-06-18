"""
rag/reader.py - File Reader for AI-FileFlow
Reads different file types and converts them to plain text.
Supported: PDF, DOCX, TXT, MD, and code files (py, js, ts, java, cpp, etc.)
"""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import SUPPORTED_EXTENSIONS


class UnsupportedFileType(Exception):
    pass


# Code extensions that are read as plain text with a language header
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".java", ".cpp", ".c", ".cs",
    ".html", ".css", ".json", ".yaml", ".yml", ".xml", ".sql",
}


class FileReader:

    def __init__(self):
        self._readers = {
            ".pdf":  self._read_pdf,
            ".docx": self._read_docx,
            ".txt":  self._read_txt,
            ".md":   self._read_txt,
        }
        # Register all code extensions with the code reader
        for ext in CODE_EXTENSIONS:
            self._readers[ext] = self._read_code

    # ============================================================
    # Main method: read any supported file
    # ============================================================
    def read(self, file_path) -> dict:
        path = Path(file_path)
        ext  = path.suffix.lower()

        result = {
            "path":      str(path),
            "name":      path.name,
            "extension": ext,
            "text":      "",
            "num_chars": 0,
            "success":   False,
            "error":     None
        }

        if ext not in SUPPORTED_EXTENSIONS:
            result["error"] = f"Unsupported file type: {ext}"
            return result

        if not path.exists():
            result["error"] = f"File not found: {path}"
            return result

        try:
            from typing import Callable
            reader_fn: Callable[[Path], str] = self._readers[ext]
            text = reader_fn(path)
            result["text"]      = text.strip()
            result["num_chars"] = len(result["text"])
            result["success"]   = True
        except Exception as e:
            result["error"] = f"Failed to read {path.name}: {str(e)}"

        return result

    # ============================================================
    # Read multiple files in parallel (ThreadPoolExecutor)
    # ============================================================
    def read_folder(self, folder_path) -> list:
        from config import is_excluded
        folder = Path(folder_path)
        files  = []
        for ext in SUPPORTED_EXTENSIONS:
            for file in folder.rglob(f"*{ext}"):
                if is_excluded(file):
                    continue
                files.append(file)

        if not files:
            return []

        results = [None] * len(files)

        def _read(args):
            idx, file = args
            result = self.read(file)
            status = "OK" if result["success"] else f"FAILED: {result['error']}"
            print(f"  [{status}] {file.name} ({result['num_chars']} chars)")
            return idx, result

        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(_read, (i, f)) for i, f in enumerate(files)]
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result

        return [r for r in results if r is not None]

    # ============================================================
    # PDF reader
    # ============================================================
    def _read_pdf(self, path: Path) -> str:
        try:
            import fitz
        except ImportError:
            raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

        doc   = fitz.open(str(path))
        pages = []
        for page_num in range(len(doc)):
            text = doc[page_num].get_text()
            if text.strip():
                pages.append(f"[Page {page_num + 1}]\n{text}")
        doc.close()

        if not pages:
            return f"[No readable text found in {path.name}. May be a scanned PDF.]"
        return "\n\n".join(pages)

    # ============================================================
    # DOCX reader
    # ============================================================
    def _read_docx(self, path: Path) -> str:
        try:
            from docx import Document
        except ImportError:
            raise ImportError("python-docx not installed. Run: pip install python-docx")

        doc        = Document(str(path))
        paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    paragraphs.append(row_text)
        return "\n\n".join(paragraphs)

    # ============================================================
    # TXT / MD reader
    # ============================================================
    def _read_txt(self, path: Path) -> str:
        return path.read_text(encoding="utf-8", errors="ignore")

    # ============================================================
    # Code reader — plain text with a language header
    # Adds file path + language as context so Claude understands
    # what it's reading during RAG queries.
    # ============================================================
    def _read_code(self, path: Path) -> str:
        ext      = path.suffix.lower()
        lang_map = {
            ".py": "Python", ".js": "JavaScript", ".ts": "TypeScript",
            ".java": "Java", ".cpp": "C++", ".c": "C", ".cs": "C#",
            ".html": "HTML", ".css": "CSS", ".json": "JSON",
            ".yaml": "YAML", ".yml": "YAML", ".xml": "XML", ".sql": "SQL",
        }
        language = lang_map.get(ext, ext.lstrip(".").upper())
        code     = path.read_text(encoding="utf-8", errors="ignore")

        # Header gives Claude context: what file, what language, where it lives
        header = (
            f"File: {path.name}\n"
            f"Language: {language}\n"
            f"Path: {path}\n"
            f"{'=' * 60}\n"
        )
        return header + code


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists

    ensure_sandbox_exists()
    reader = FileReader()

    test_file = DEFAULT_SANDBOX / "test_read.txt"
    test_file.write_text(
        "This is a test file.\nAI-FileFlow can read this content.\nLine three.",
        encoding="utf-8"
    )

    test_py = DEFAULT_SANDBOX / "test_script.py"
    test_py.write_text(
        "def hello():\n    print('Hello, World!')\n\nhello()\n",
        encoding="utf-8"
    )

    print("\n[TEST 1] Reading TXT file:")
    r = reader.read(test_file)
    print(f"  Success: {r['success']} | Chars: {r['num_chars']}")

    print("\n[TEST 2] Reading Python file:")
    r = reader.read(test_py)
    print(f"  Success: {r['success']} | Chars: {r['num_chars']}")
    print(f"  Preview:\n{r['text'][:200]}")

    print("\n[TEST 3] Reading unsupported file:")
    r = reader.read(DEFAULT_SANDBOX / "image.png")
    print(f"  Error: {r['error']}")

    print("\n[TEST 4] Reading entire sandbox folder (parallel):")
    results = reader.read_folder(DEFAULT_SANDBOX)
    ok = sum(1 for r in results if r["success"])
    print(f"  {ok} / {len(results)} files read successfully")

    test_file.unlink()
    test_py.unlink()