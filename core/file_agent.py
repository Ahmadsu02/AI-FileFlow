"""
file_agent.py - Executes all file system operations.
Every operation passes through Sandbox first, then executes.
"""

import shutil
from pathlib import Path
from core.sandbox import Sandbox, SandboxViolation
from core.undo_manager import UndoManager
from config import REQUIRE_DELETE_CONFIRMATION


class FileAgent:

    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox
        self.log = []
        self.undo_manager = UndoManager()

    # ================================================
    # List folder contents
    # ================================================
    def list_folder(self, folder_path) -> list:
        path = self.sandbox.validate(folder_path, "read")

        if not path.exists():
            raise FileNotFoundError(f"Folder not found: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        items = list(path.iterdir())
        self._log("list", path)
        return items

    # ================================================
    # Create folder
    # ================================================
    def create_folder(self, folder_path) -> Path:
        path = self.sandbox.validate(folder_path, "create folder")
        path.mkdir(parents=True, exist_ok=True)
        self._log("create_folder", path)
        print(f"[+] Folder created: {path}")
        return path

    # ================================================
    # Move file
    # ================================================
    def move_file(self, source, destination) -> Path:
        src = self.sandbox.validate(source, "move (source)")
        dst = self.sandbox.validate(destination, "move (destination)")

        if not src.exists():
            raise FileNotFoundError(f"File not found: {src}")

        if dst.is_dir():
            dst = dst / src.name

        shutil.move(str(src), str(dst))
        self.undo_manager.record_move(src, dst)
        self._log("move", src, dst)
        print(f"[+] Moved: {src.name} -> {dst}")
        return dst

    # ================================================
    # Copy file
    # ================================================
    def copy_file(self, source, destination) -> Path:
        src = self.sandbox.validate(source, "copy (source)")
        dst = self.sandbox.validate(destination, "copy (destination)")

        if not src.exists():
            raise FileNotFoundError(f"File not found: {src}")

        if dst.is_dir():
            dst = dst / src.name

        shutil.copy2(str(src), str(dst))
        self.undo_manager.record_copy(src, dst)
        self._log("copy", src, dst)
        print(f"[+] Copied: {src.name} -> {dst}")
        return dst

    # ================================================
    # Delete file OR folder (requires confirmation)
    # ================================================
    def delete_file(self, file_path, confirmed: bool = False) -> bool:
        """
        Deletes a file or folder.
        If REQUIRE_DELETE_CONFIRMATION is True, confirmed=True must be
        passed from the UI after asking the user.
        """
        path = self.sandbox.validate(file_path, "delete")

        if not path.exists():
            raise FileNotFoundError(f"Not found: {path}")

        if REQUIRE_DELETE_CONFIRMATION and not confirmed:
            return False  # UI must ask the user first
        self.undo_manager.record_delete(path)
        if path.is_dir():
            shutil.rmtree(str(path))  # حذف مجلد كامل مع محتواه
            print(f"[+] Deleted folder: {path.name}")
        else:
            path.unlink()             # حذف ملف عادي
            print(f"[+] Deleted file: {path.name}")

        self._log("delete", path)
        return True

    # ================================================
    # Rename file
    # ================================================
    def rename_file(self, file_path, new_name: str) -> Path:
        path = self.sandbox.validate(file_path, "rename")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        new_path = path.parent / new_name
        if not new_path.suffix and path.is_file():
            new_path = new_path.with_suffix(path.suffix)

        path.rename(new_path)
        self.undo_manager.record_rename(path, new_path)
        self._log("rename", path, new_path)
        print(f"[+] Renamed: {path.name} -> {new_path.name}")
        return new_path

    # ================================================
    # Smart rename based on file content
    # ================================================
    def smart_rename(self, file_path, suggested_name: str) -> Path:
        """
        Renames a file using a name suggested by the LLM
        based on the file's content.
        The suggested_name comes from the orchestrator after
        reading the file content.
        """
        path = self.sandbox.validate(file_path, "smart rename")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        # Keep original extension
        extension = path.suffix

        # Clean the suggested name
        clean_name = suggested_name.strip()
        clean_name = "".join(
            c for c in clean_name
            if c.isalnum() or c in (" ", "-", "_")
        ).strip()
        clean_name = clean_name.replace(" ", "_")

        if not clean_name:
            raise ValueError("Could not generate a valid name.")

        new_path = path.parent / f"{clean_name}{extension}"

        # Avoid overwriting existing files
        counter = 1
        while new_path.exists() and new_path != path:
            new_path = path.parent / f"{clean_name}_{counter}{extension}"
            counter += 1

        path.rename(new_path)
        self._log("smart_rename", path, new_path)
        print(f"[+] Smart renamed: {path.name} -> {new_path.name}")
        return new_path
    # ================================================
    # Get file info
    # ================================================
    def get_file_info(self, file_path) -> dict:
        path = self.sandbox.validate(file_path, "info")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        stat = path.stat()
        return {
            "name": path.name,
            "extension": path.suffix,
            "size_bytes": stat.st_size,
            "size_kb": round(stat.st_size / 1024, 2),
            "is_file": path.is_file(),
            "is_folder": path.is_dir(),
            "parent": str(path.parent),
            "full_path": str(path),
        }

    # ================================================
    # Search files by extension
    # ================================================
    def find_files(self, folder_path, extension: str = None) -> list:
        """بدور على ملفات بمجلد، مع فلتر اختياري بالامتداد"""
        path = self.sandbox.validate(folder_path, "search")

        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        if extension:
            results = list(path.rglob(f"*{extension}"))
        else:
            results = list(path.rglob("*"))

        self._log("search", path)
        return [f for f in results if f.is_file()]

    # ================================================
    # Advanced file search with filters
    # ================================================
    def find_files_advanced(self, folder_path, extension: str = None,
                            min_size_kb: float = None, max_size_kb: float = None,
                            modified_within_days: int = None,
                            name_contains: str = None) -> list:
        """
        Advanced file search with multiple filters:
        - extension     : filter by file extension e.g. ".pdf"
        - min_size_kb   : minimum file size in KB
        - max_size_kb   : maximum file size in KB
        - modified_within_days: files modified in the last N days
        - name_contains : filter by substring in filename
        """
        from datetime import datetime, timedelta

        path = self.sandbox.validate(folder_path, "advanced search")

        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        # Start with all files
        if extension:
            files = list(path.rglob(f"*{extension}"))
        else:
            files = list(path.rglob("*"))

        files = [f for f in files if f.is_file()]

        # Filter by size
        if min_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 >= min_size_kb]
        if max_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 <= max_size_kb]

        # Filter by modification date
        if modified_within_days is not None:
            cutoff = datetime.now() - timedelta(days=modified_within_days)
            files = [
                f for f in files
                if datetime.fromtimestamp(f.stat().st_mtime) >= cutoff
            ]

        # Filter by name
        if name_contains:
            files = [f for f in files if name_contains.lower() in f.name.lower()]

        self._log("advanced_search", path)
        return files
    # ================================================
    # Batch operations on multiple files
    # ================================================
    def batch_operation(self, folder_path, operation: str,
                        extension: str = None, destination: str = None,
                        new_extension: str = None, confirmed: bool = False,
                        min_size_kb: float = None, max_size_kb: float = None) -> dict:
        """
        Performs an operation on multiple files at once.
        operation: "delete", "move", "copy", "list"
        extension : filter by extension e.g. ".pdf"
        """
        path = self.sandbox.validate(folder_path, "batch")

        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        # Find matching files
        if extension:
            files = list(path.rglob(f"*{extension}"))
        else:
            files = [f for f in path.rglob("*") if f.is_file()]

        files = [f for f in files if f.is_file()]

        # Filter by size if specified
        if max_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 <= max_size_kb]
        if min_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 >= min_size_kb]
        # Rate limit
        from config import MAX_BATCH_SIZE
        if len(files) > MAX_BATCH_SIZE:
            raise ValueError(
                f"Batch too large: {len(files)} files. "
                f"Maximum allowed is {MAX_BATCH_SIZE} files per operation."
            )
        if not files:
            return {"count": 0, "files": [], "message": "No matching files found."}

        results = []

        if operation == "list":
            return {
                "count": len(files),
                "files": [str(f) for f in files],
                "message": f"Found {len(files)} file(s)."
            }

        if operation == "delete":
            if REQUIRE_DELETE_CONFIRMATION and not confirmed:
                return {
                    "count": len(files),
                    "files": [str(f) for f in files],
                    "needs_confirmation": True,
                    "message": f"Found {len(files)} file(s) to delete."
                }
            for f in files:
                try:
                    f.unlink()
                    results.append(str(f))
                    self._log("delete", f)
                except Exception as e:
                    print(f"[!] Could not delete {f.name}: {e}")

        elif operation == "move":
            if not destination:
                raise ValueError("destination is required for move operation.")
            dst = self.sandbox.validate(destination, "batch move destination")
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                try:
                    new_path = dst / f.name
                    shutil.move(str(f), str(new_path))
                    results.append(str(new_path))
                    self._log("move", f, new_path)
                except Exception as e:
                    print(f"[!] Could not move {f.name}: {e}")

        elif operation == "copy":
            if not destination:
                raise ValueError("destination is required for copy operation.")
            dst = self.sandbox.validate(destination, "batch copy destination")
            dst.mkdir(parents=True, exist_ok=True)
            for f in files:
                try:
                    new_path = dst / f.name
                    shutil.copy2(str(f), str(new_path))
                    results.append(str(new_path))
                    self._log("copy", f, new_path)
                except Exception as e:
                    print(f"[!] Could not copy {f.name}: {e}")

        return {
            "count": len(results),
            "files": results,
            "message": f"{operation} completed on {len(results)} file(s)."
        }
    # ================================================
    # Read file content (for RAG)
    # ================================================
    def read_text_file(self, file_path) -> str:
        """بقرأ محتوى ملف نصي — بتستخدمه الـ RAG Engine"""
        path = self.sandbox.validate(file_path, "read")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        return path.read_text(encoding="utf-8", errors="ignore")

    # ================================================
    # Create file with content (overwrites if exists)
    # ================================================
    def create_file(self, file_path, content: str = "") -> Path:
        path = self.sandbox.validate(file_path, "create file")
        path.write_text(content, encoding="utf-8")
        self.undo_manager.record_create(path)
        self._log("create_file", path)
        print(f"[+] File created: {path}")
        return path

    # ================================================
    # Append content to existing file
    # ================================================
    def append_to_file(self, file_path, content: str) -> Path:
        path = self.sandbox.validate(file_path, "append")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        with open(path, "a", encoding="utf-8") as f:
            f.write("\n" + content)

        self._log("append", path)
        print(f"[+] Appended to: {path}")
        return path

    # ================================================
    # Overwrite existing file content
    # ================================================
    def overwrite_file(self, file_path, content: str) -> Path:
        path = self.sandbox.validate(file_path, "overwrite")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        path.write_text(content, encoding="utf-8")
        self._log("overwrite", path)
        print(f"[+] Overwritten: {path}")
        return path
    # ================================================
    # Convert PDF to DOCX
    # ================================================
    def convert_pdf_to_docx(self, pdf_path, output_path=None) -> Path:
        import fitz
        from docx import Document as DocxDocument
        from docx.shared import Pt, Inches

        pdf = self.sandbox.validate(pdf_path, "convert pdf (source)")
        if not pdf.exists():
            raise FileNotFoundError(f"PDF not found: {pdf}")
        if pdf.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {pdf.name}")

        if output_path:
            docx_path = self.sandbox.validate(output_path, "convert pdf (destination)")
        else:
            docx_path = pdf.parent / (pdf.stem + ".docx")
            docx_path = self.sandbox.validate(docx_path, "convert pdf (destination)")

        doc_pdf = fitz.open(str(pdf))
        doc_word = DocxDocument()
        for section in doc_word.sections:
            section.top_margin = Inches(1)
            section.bottom_margin = Inches(1)
            section.left_margin = Inches(1.2)
            section.right_margin = Inches(1.2)

        for page_num in range(len(doc_pdf)):
            page = doc_pdf[page_num]
            if page_num > 0:
                doc_word.add_page_break()
            blocks = page.get_text("dict")["blocks"]
            for block in blocks:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_text = ""
                    is_bold = False
                    font_size = 12.0
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        line_text += text + " "
                        font_size = max(font_size, span.get("size", 12.0))
                        if span.get("flags", 0) & 2**4:
                            is_bold = True
                    line_text = line_text.strip()
                    if not line_text:
                        continue
                    if font_size >= 18 or (is_bold and font_size >= 15):
                        doc_word.add_heading(line_text, level=1)
                    elif font_size >= 14 or (is_bold and font_size >= 12):
                        doc_word.add_heading(line_text, level=2)
                    else:
                        para = doc_word.add_paragraph()
                        run = para.add_run(line_text)
                        run.font.size = Pt(11)
                        if is_bold:
                            run.bold = True

        doc_pdf.close()
        doc_word.save(str(docx_path))
        self.undo_manager.record_create(docx_path)
        self._log("convert_pdf", pdf, docx_path)
        print(f"[+] Converted: {pdf.name} -> {docx_path.name}")
        return docx_path

    # ================================================
    # Preview file content
    # ================================================
    def preview_file(self, file_path, max_chars: int = 2000) -> dict:
            from rag.reader import FileReader
            path = self.sandbox.validate(file_path, "preview")
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            reader = FileReader()
            result = reader.read(path)
            if not result["success"]:
                raise ValueError(result["error"])
            content = result["text"]
            truncated = len(content) > max_chars
            return {
                "path": str(path),
                "name": path.name,
                "content": content[:max_chars],
                "truncated": truncated,
                "total_chars": len(content),
            }
    # ================================================
    # Internal log
    # ================================================
    def _log(self, operation: str, source: Path, destination: Path = None):
        entry = {"op": operation, "src": str(source)}
        if destination:
            entry["dst"] = str(destination)
        self.log.append(entry)

    def get_log(self) -> list:
        return self.log

    def clear_log(self):
        self.log.clear()


# ============================================================
# Direct test
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists

    ensure_sandbox_exists()
    sb = Sandbox()
    agent = FileAgent(sb)

    # Create test file
    test_file = DEFAULT_SANDBOX / "test.txt"
    test_file.write_text("test content", encoding="utf-8")

    # Create test folder
    test_folder = DEFAULT_SANDBOX / "TestFolder"
    test_folder.mkdir(exist_ok=True)
    (test_folder / "inside.txt").write_text("inside file", encoding="utf-8")

    # Test list
    print("\n[TEST] Sandbox contents:")
    items = agent.list_folder(DEFAULT_SANDBOX)
    for item in items:
        print(f"  - {item.name}")

    # Test copy
    agent.copy_file(test_file, DEFAULT_SANDBOX / "test_copy.txt")

    # Test rename
    agent.rename_file(DEFAULT_SANDBOX / "test_copy.txt", "test_renamed.txt")

    # Test delete file without confirmation (should be rejected)
    result = agent.delete_file(DEFAULT_SANDBOX / "test_renamed.txt", confirmed=False)
    print(f"\n[TEST] Delete file without confirmation: {'executed' if result else 'rejected (correct!)'}")

    # Test delete file with confirmation
    result = agent.delete_file(DEFAULT_SANDBOX / "test_renamed.txt", confirmed=True)
    print(f"[TEST] Delete file with confirmation: {'executed' if result else 'rejected'}")

    # Test delete folder with confirmation
    result = agent.delete_file(test_folder, confirmed=True)
    print(f"[TEST] Delete folder with confirmation: {'executed' if result else 'rejected'}")

    # Test forbidden path
    print("\n[TEST] Accessing forbidden path:")
    try:
        agent.list_folder("C:/Windows")
    except SandboxViolation as e:
        print(e)

    print("\n[LOG] Operation log:")
    for entry in agent.get_log():
        print(f"  {entry}")