"""
rag/reader.py - File Reader for AI-FileFlow
Reads different file types and converts them to plain text.
Supported: PDF, DOCX, TXT, MD
"""

from pathlib import Path
from config import SUPPORTED_EXTENSIONS


class UnsupportedFileType(Exception):
    """Raised when the file type is not supported."""
    pass


class FileReader:

    def __init__(self):
        # Map each extension to its reader method
        self._readers = {
            ".pdf":  self._read_pdf,
            ".docx": self._read_docx,
            ".txt":  self._read_txt,
            ".md":   self._read_txt,
        }

    # ============================================================
    # Main method: read any supported file
    # ============================================================
    def read(self, file_path) -> dict:
        """
        Reads a file and returns:
        {
            "path": str,
            "name": str,
            "extension": str,
            "text": str,
            "num_chars": int,
            "success": bool,
            "error": str or None
        }
        """
        path = Path(file_path)
        ext = path.suffix.lower()

        result = {
            "path": str(path),
            "name": path.name,
            "extension": ext,
            "text": "",
            "num_chars": 0,
            "success": False,
            "error": None
        }

        if ext not in SUPPORTED_EXTENSIONS:
            result["error"] = f"Unsupported file type: {ext}"
            return result

        if not path.exists():
            result["error"] = f"File not found: {path}"
            return result

        try:
            reader_fn = self._readers[ext]
            text = reader_fn(path)
            result["text"] = text.strip()
            result["num_chars"] = len(result["text"])
            result["success"] = True

        except Exception as e:
            result["error"] = f"Failed to read {path.name}: {str(e)}"

        return result

    # ============================================================
    # Read multiple files at once
    # ============================================================
    def read_folder(self, folder_path) -> list:
        """
        Reads all supported files in a folder.
        Returns a list of result dicts.
        """
        folder = Path(folder_path)
        results = []

        for ext in SUPPORTED_EXTENSIONS:
            for file in folder.rglob(f"*{ext}"):
                result = self.read(file)
                results.append(result)
                status = "OK" if result["success"] else f"FAILED: {result['error']}"
                print(f"  [{status}] {file.name} ({result['num_chars']} chars)")

        return results

    # ============================================================
    # PDF reader
    # ============================================================
    def _read_pdf(self, path: Path) -> str:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

        doc = fitz.open(str(path))
        pages = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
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

        doc = Document(str(path))
        paragraphs = []

        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)

        # Also read tables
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
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists

    ensure_sandbox_exists()
    reader = FileReader()

    # Create a test .txt file
    test_file = DEFAULT_SANDBOX / "test_read.txt"
    test_file.write_text(
        "This is a test file.\nAI-FileFlow can read this content.\nLine three.",
        encoding="utf-8"
    )

    print("\n[TEST 1] Reading single TXT file:")
    result = reader.read(test_file)
    print(f"  Name    : {result['name']}")
    print(f"  Chars   : {result['num_chars']}")
    print(f"  Success : {result['success']}")
    print(f"  Text    :\n{result['text']}")

    print("\n[TEST 2] Reading unsupported file type:")
    result = reader.read(DEFAULT_SANDBOX / "image.png")
    print(f"  Error: {result['error']}")

    print("\n[TEST 3] Reading entire sandbox folder:")
    results = reader.read_folder(DEFAULT_SANDBOX)
    print(f"\n  Total files read: {len(results)}")
    ok = sum(1 for r in results if r["success"])
    print(f"  Successful: {ok} / {len(results)}")

    # Cleanup
    test_file.unlink()