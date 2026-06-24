"""
file_agent.py - Executes all file system operations.
Every operation passes through Sandbox first, then executes.
"""

import shutil
from pathlib import Path
from core.sandbox import Sandbox, SandboxViolation
from core.undo_manager import UndoManager
from config import REQUIRE_DELETE_CONFIRMATION
from config import is_excluded
import uuid
from core.undo_manager import UNDO_TEMP_DIR
class AmbiguousFileError(Exception):
    """Raised when a bare filename matches more than one file/folder
    in the sandbox — the user needs to specify which one they mean."""
    def __init__(self, name, candidates):
        self.name = name
        self.candidates = candidates
        super().__init__(
            f"Found {len(candidates)} files named '{name}' — which one did you mean?\n" +
            "\n".join(f"  - {c}" for c in candidates)
        )
class FileConflictError(Exception):
    """Raised when a file already exists at the destination.
    The UI should ask the user: Replace or Rename with (2)?"""
    def __init__(self, path: Path):
        self.path = path
        super().__init__(
            f"A file named '{path.name}' already exists at:\n{path}\n"
            f"What would you like to do?\n"
            f"- **Replace** — overwrite the existing file\n"
            f"- **Keep both** — save as '{path.stem} (2){path.suffix}'"
        )
class FileAgent:

    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox
        self.log = []
        self.undo_manager = UndoManager()

    def _resolve_or_raise(self, path: Path, operation: str) -> Path:
        """If path doesn't exist, search recursively by exact name first.
        If still not found, try fuzzy matching and suggest the closest file."""
        if path.exists():
            return path

        from config import is_excluded
        name = path.name

        # ── Exact name search (recursive) ──
        matches = []
        for root in self.sandbox.allowed:
            matches.extend(
                p for p in root.rglob(name)
                if p.name == name and not is_excluded(p)
            )

        if len(matches) == 1:
            print(f"[*] '{name}' resolved to: {matches[0]}")
            return matches[0]
        if len(matches) > 1:
            raise AmbiguousFileError(name, [str(m) for m in matches])

        # ── Fuzzy matching fallback ──
        all_files = []
        for root in self.sandbox.allowed:
            all_files.extend(
                p for p in root.rglob("*")
                if p.is_file() and not is_excluded(p)
            )

        best_match  = None
        best_score  = 0.0
        name_lower  = name.lower()

        for candidate in all_files:
            score = self._similarity(name_lower, candidate.name.lower())
            if score > best_score:
                best_score = score
                best_match = candidate

        FUZZY_THRESHOLD = 0.6
        if best_match and best_score >= FUZZY_THRESHOLD:
            raise FileNotFoundError(
                f"{operation}: '{name}' not found. "
                f"Did you mean '{best_match.name}'? "
                f"(at {best_match})\n"
                f"Please confirm by using the exact name or full path."
            )

        raise FileNotFoundError(
            f"{operation}: '{name}' not found anywhere in the sandbox."
        )

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        """Simple character-level similarity score between two strings (0-1).
        Uses longest common subsequence length normalized by max string length.
        No external libraries needed."""
        if not a or not b:
            return 0.0
        # Strip extensions for comparison to catch "compter" → "computer.txt"
        a_stem = a.rsplit(".", 1)[0] if "." in a else a
        b_stem = b.rsplit(".", 1)[0] if "." in b else b
        # LCS dynamic programming
        la, lb = len(a_stem), len(b_stem)
        dp = [[0] * (lb + 1) for _ in range(la + 1)]
        for i in range(1, la + 1):
            for j in range(1, lb + 1):
                if a_stem[i-1] == b_stem[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        lcs = dp[la][lb]
        return lcs / max(la, lb)

    @staticmethod
    def _resolve_conflict(path: Path) -> Path:
        """If path already exists, return next available name with (2), (3)..."""
        if not path.exists():
            return path
        stem = path.stem
        suffix = path.suffix
        parent = path.parent
        counter = 2
        while True:
            candidate = parent / f"{stem} ({counter}){suffix}"
            if not candidate.exists():
                return candidate
            counter += 1

    @staticmethod
    def _validate_filename(name: str):
        """Raise ValueError if name contains characters forbidden on Windows."""
        from config import FORBIDDEN_FILENAME_CHARS
        bad = [c for c in name if c in FORBIDDEN_FILENAME_CHARS]
        if bad:
            raise ValueError(
                f"Invalid filename '{name}' — contains forbidden character(s): "
                f"{' '.join(repr(c) for c in bad)}\n"
                f"Forbidden characters on Windows: < > : \" / \\ | ? *"
            )
    def _fuzzy_find(self, query: str, folder_path) -> list:
        """Return files whose name is similar to query (fuzzy match).
        Used as fallback when exact/contains search returns nothing."""
        from config import is_excluded
        folder = Path(folder_path)
        all_files = [
            f for f in folder.rglob("*")
            if f.is_file() and not is_excluded(f)
        ]
        FUZZY_THRESHOLD = 0.5
        matches = []
        for f in all_files:
            score = self._similarity(query.lower(), f.name.lower())
            if score >= FUZZY_THRESHOLD:
                matches.append((score, f))
        matches.sort(key=lambda x: x[0], reverse=True)
        return [f for _, f in matches[:5]]
    # ================================================
    # List folder contents
    # ================================================
    def list_folder(self, folder_path) -> list:
        path = self.sandbox.validate(folder_path, "read")
        path = self._resolve_or_raise(path, "list")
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
    # Create file with content
    # ================================================
    def create_file(self, file_path, content: str = "",
                    on_conflict: str = "ask") -> Path:
        path = self.sandbox.validate(file_path, "create file")
        self._validate_filename(path.name)
        if path.exists():
            if on_conflict == "ask":
                raise FileConflictError(path)
            elif on_conflict == "rename":
                path = self._resolve_conflict(path)
            # on_conflict == "replace" → just overwrite, fall through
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
        path = self._resolve_or_raise(path, "append")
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
        path = self._resolve_or_raise(path, "overwrite")
        path.write_text(content, encoding="utf-8")
        self._log("overwrite", path)
        print(f"[+] Overwritten: {path}")
        return path

    # ================================================
    # Move file
    # ================================================
    def move_file(self, source, destination) -> Path:
        src = self.sandbox.validate(source, "move (source)")
        dst = self.sandbox.validate(destination, "move (destination)")
        src = self._resolve_or_raise(src, "move (source)")
        if dst.is_dir():
            dst = dst / src.name
        if dst.exists():
            raise FileConflictError(dst)
        try:
            shutil.move(str(src), str(dst))
        except PermissionError:
            raise PermissionError(
                f"Cannot move '{src.name}' — the file is open in another program. "
                f"Please close it and try again."
            )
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
        src = self._resolve_or_raise(src, "copy (source)")
        if dst.is_dir():
            dst = dst / src.name
        if dst.exists():
            raise FileConflictError(dst)
        try:
            shutil.copy2(str(src), str(dst))
        except PermissionError:
            raise PermissionError(
                f"Cannot copy '{src.name}' — the file is open in another program. "
                f"Please close it and try again."
            )
        self.undo_manager.record_copy(src, dst)
        self._log("copy", src, dst)
        print(f"[+] Copied: {src.name} -> {dst}")
        return dst

    # ================================================
    # Delete file or folder (requires confirmation)
    # ================================================
    def delete_file(self, file_path, confirmed: bool = False) -> bool:
        path = self.sandbox.validate(file_path, "delete")
        path = self._resolve_or_raise(path, "delete")
        if REQUIRE_DELETE_CONFIRMATION and not confirmed:
            return False
        self.undo_manager.record_delete(path)
        if path.is_dir():
            shutil.rmtree(str(path))
            print(f"[+] Deleted folder: {path.name}")
        else:
            try:
                if path.is_dir():
                    shutil.rmtree(str(path))
                    print(f"[+] Deleted folder: {path.name}")
                else:
                    path.unlink()
                    print(f"[+] Deleted file: {path.name}")
            except PermissionError:
                raise PermissionError(
                    f"Cannot delete '{path.name}' — the file is open in another program. "
                    f"Please close it and try again."
                )
            print(f"[+] Deleted file: {path.name}")
        self._log("delete", path)
        return True

    # ================================================
    # Rename file
    # ================================================
    def rename_file(self, file_path, new_name: str) -> Path:
        path = self.sandbox.validate(file_path, "rename")
        path = self._resolve_or_raise(path, "rename")
        self._validate_filename(new_name)
        new_path = path.parent / new_name
        if not new_path.suffix and path.is_file():
            new_path = new_path.with_suffix(path.suffix)
        try:
            path.rename(new_path)
        except PermissionError:
            raise PermissionError(
                f"Cannot rename '{path.name}' — the file is open in another program. "
                f"Please close it and try again."
            )
        self.undo_manager.record_rename(path, new_path)
        self._log("rename", path, new_path)
        print(f"[+] Renamed: {path.name} -> {new_path.name}")
        return new_path

    # ================================================
    # Smart rename based on file content
    # ================================================
    def smart_rename(self, file_path, suggested_name: str) -> Path:
        path = self.sandbox.validate(file_path, "smart rename")
        path = self._resolve_or_raise(path, "smart rename")
        extension  = path.suffix
        clean_name = suggested_name.strip()
        clean_name = "".join(
            c for c in clean_name if c.isalnum() or c in (" ", "-", "_")
        ).strip().replace(" ", "_")
        if not clean_name:
            raise ValueError("Could not generate a valid name.")
        new_path = path.parent / f"{clean_name}{extension}"
        counter  = 1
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
        path = self._resolve_or_raise(path, "info")
        stat = path.stat()
        return {
            "name":       path.name,
            "extension":  path.suffix,
            "size_bytes": stat.st_size,
            "size_kb":    round(stat.st_size / 1024, 2),
            "is_file":    path.is_file(),
            "is_folder":  path.is_dir(),
            "parent":     str(path.parent),
            "full_path":  str(path),
        }

    # ================================================
    # Preview file content
    # ================================================
    def preview_file(self, file_path, max_chars: int = 2000) -> dict:
        from rag.reader import FileReader
        path = self.sandbox.validate(file_path, "preview")
        path = self._resolve_or_raise(path, "preview")
        reader = FileReader()
        result = reader.read(path)
        if not result["success"]:
            raise ValueError(result["error"])
        content   = result["text"]
        truncated = len(content) > max_chars
        return {
            "path":        str(path),
            "name":        path.name,
            "content":     content[:max_chars],
            "truncated":   truncated,
            "total_chars": len(content),
        }

    # ================================================
    # Read file content (for RAG)
    # ================================================
    def read_text_file(self, file_path) -> str:
        path = self.sandbox.validate(file_path, "read")
        path = self._resolve_or_raise(path, "read")
        return path.read_text(encoding="utf-8", errors="ignore")

    # ================================================
    # Search files by extension
    # ================================================
    def find_files(self, folder_path, extension: str = None) -> list:
        path = self.sandbox.validate(folder_path, "search")
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        if extension:
            results = list(path.rglob(f"*{extension}"))
        else:
            results = list(path.rglob("*"))
        self._log("search", path)
        return [f for f in results if f.is_file() and not is_excluded(f)]

    # ================================================
    # Advanced file search with filters
    # ================================================
    def find_files_advanced(self, folder_path, extension: str = None,
                            min_size_kb: float = None, max_size_kb: float = None,
                            modified_within_days: int = None,
                            name_contains: str = None) -> list:
        from datetime import datetime, timedelta
        path = self.sandbox.validate(folder_path, "advanced search")
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        files = list(path.rglob(f"*{extension}")) if extension else list(path.rglob("*"))
        files = [f for f in files if f.is_file() and not is_excluded(f)]
        if min_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 >= min_size_kb]
        if max_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 <= max_size_kb]
        if modified_within_days is not None:
            cutoff = datetime.now() - timedelta(days=modified_within_days)
            files  = [f for f in files if datetime.fromtimestamp(f.stat().st_mtime) >= cutoff]
        if name_contains:
            files = [f for f in files if name_contains.lower() in f.name.lower()]
        self._log("advanced_search", path)
        if not files and name_contains:
            return self._fuzzy_find(name_contains, str(path))
        return files

    # ================================================
    # Windows Search (fast filename search via PowerShell)
    # ================================================
    def find_files_windows_search(self, query: str, folder_path=None) -> list:
        import subprocess
        search_root = str(folder_path or self.sandbox.allowed[0])
        try:
            ps_command = (
                f"Get-ChildItem -Path '{search_root}' -Recurse -ErrorAction SilentlyContinue "
                f"| Where-Object {{ $_.Name -like '*{query}*' }} "
                f"| Select-Object -ExpandProperty FullName"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_command],
                capture_output=True, text=True, timeout=10
            )
            if result.returncode == 0 and result.stdout.strip():
                paths = [
                    Path(p.strip()) for p in result.stdout.strip().splitlines()
                    if p.strip()
                ]
                valid = []
                for p in paths:
                    try:
                        self.sandbox.validate(p, "windows_search")
                        if not is_excluded(p):
                            valid.append(p)
                    except Exception:
                        pass
                print(f"[+] Windows Search found {len(valid)} result(s) for: {query}")
                return valid
        except Exception as e:
            print(f"[!] Windows Search failed, falling back: {e}")
        results = self.find_files_advanced(folder_path=search_root, name_contains=query)
        if not results:
            return self._fuzzy_find(query, search_root)
        return results

    # ================================================
    # Batch operations on multiple files
    # ================================================
    def batch_operation(self, folder_path, operation: str,
                        extension: str = None, destination: str = None,
                        new_extension: str = None, confirmed: bool = False,
                        min_size_kb: float = None, max_size_kb: float = None,
                        name_contains: str = None) -> dict:
        path = self.sandbox.validate(folder_path, "batch")
        if not path.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")
        files = list(path.glob(f"*{extension}")) if extension else [f for f in path.glob("*") if f.is_file()]
        files = [f for f in files if f.is_file() and not is_excluded(f)]
        if name_contains:
            files = [f for f in files if name_contains.lower() in f.name.lower()]
        if max_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 <= max_size_kb]
        if min_size_kb is not None:
            files = [f for f in files if f.stat().st_size / 1024 >= min_size_kb]
        from config import MAX_BATCH_SIZE
        if len(files) > MAX_BATCH_SIZE:
            raise ValueError(f"Batch too large: {len(files)} files. Max is {MAX_BATCH_SIZE}.")
        if not files:
            return {"count": 0, "files": [], "message": "No matching files found."}
        if operation == "list":
            return {"count": len(files), "files": [str(f) for f in files], "message": f"Found {len(files)} file(s)."}
        results = []
        if operation == "delete":
            if REQUIRE_DELETE_CONFIRMATION and not confirmed:
                return {"count": len(files), "files": [str(f) for f in files], "needs_confirmation": True, "message": f"Found {len(files)} file(s) to delete."}
            files_data = []
            for f in files:
                try:
                    temp_path = UNDO_TEMP_DIR / f"{str(uuid.uuid4())[:8]}_{f.name}"
                    shutil.copy2(str(f), str(temp_path))
                    f.unlink()
                    results.append(str(f))
                    files_data.append({"original_path": str(f), "temp_path": str(temp_path)})
                    self._log("delete", f)
                except Exception as e:
                    print(f"[!] Could not delete {f.name}: {e}")
            self.undo_manager.record_batch("delete", files_data)
        elif operation == "move":
            if not destination:
                raise ValueError("destination is required for move operation.")
            dst = self.sandbox.validate(destination, "batch move destination")
            dst.mkdir(parents=True, exist_ok=True)
            files_data = []
            for f in files:
                try:
                    new_path = dst / f.name
                    shutil.move(str(f), str(new_path))
                    results.append(str(new_path))
                    files_data.append({"original_path": str(f), "new_path": str(new_path)})
                    self._log("move", f, new_path)
                except Exception as e:
                    print(f"[!] Could not move {f.name}: {e}")
            self.undo_manager.record_batch("move", files_data)
        elif operation == "copy":
            if not destination:
                raise ValueError("destination is required for copy operation.")
            dst = self.sandbox.validate(destination, "batch copy destination")
            dst.mkdir(parents=True, exist_ok=True)
            files_data = []
            for f in files:
                try:
                    new_path = dst / f.name
                    shutil.copy2(str(f), str(new_path))
                    results.append(str(new_path))
                    files_data.append({"copied_path": str(new_path)})
                    self._log("copy", f, new_path)
                except Exception as e:
                    print(f"[!] Could not copy {f.name}: {e}")
            self.undo_manager.record_batch("copy", files_data)
        return {"count": len(results), "files": results, "message": f"{operation} completed on {len(results)} file(s)."}

    # ================================================
    # Convert PDF to DOCX
    # ================================================
    def convert_pdf_to_docx(self, pdf_path, output_path=None) -> Path:
        import fitz
        from docx import Document as DocxDocument
        from docx.shared import Pt, Inches

        pdf = self.sandbox.validate(pdf_path, "convert pdf (source)")
        pdf = self._resolve_or_raise(pdf, "convert pdf (source)")
        if pdf.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {pdf.name}")
        if output_path:
            docx_path = self.sandbox.validate(output_path, "convert pdf (destination)")
        else:
            docx_path = pdf.parent / (pdf.stem + ".docx")
            docx_path = self.sandbox.validate(docx_path, "convert pdf (destination)")

        doc_pdf  = fitz.open(str(pdf))
        doc_word = DocxDocument()
        for section in doc_word.sections:
            section.top_margin    = Inches(1)
            section.bottom_margin = Inches(1)
            section.left_margin   = Inches(1.2)
            section.right_margin  = Inches(1.2)

        for page_num in range(len(doc_pdf)):
            page = doc_pdf[page_num]
            if page_num > 0:
                doc_word.add_page_break()
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    line_text = ""
                    is_bold   = False
                    font_size = 12.0
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        line_text += text + " "
                        font_size  = max(font_size, span.get("size", 12.0))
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
                        para     = doc_word.add_paragraph()
                        run      = para.add_run(line_text)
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
    # Generate README.md for a project folder
    # ================================================
    def generate_readme(self, folder_path, author: str = None, extra_instructions: str = None) -> Path:
        import anthropic
        from rag.reader import FileReader
        from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

        path = self.sandbox.validate(folder_path, "generate readme")
        path = self._resolve_or_raise(path, "generate readme")
        if not path.is_dir():
            raise NotADirectoryError(f"Not a valid folder: {path}")

        reader     = FileReader()
        results    = reader.read_folder(path)
        successful = [r for r in results if r["success"] and r["text"]]

        if not successful:
            raise ValueError("No readable files found in this folder.")

        context_parts = []
        for r in successful:
            try:
                rel_path = Path(r["path"]).relative_to(path)
            except ValueError:
                rel_path = Path(r["path"]).name
            context_parts.append(
                f"### File: {rel_path}\n```\n{r['text'][:1500]}\n```"
            )
        context = "\n\n".join(context_parts)

        if author:
            if isinstance(author, list):
                authors_str = ", ".join(author)
            else:
                authors_str = author
            author_line = f"\n8. **Authors** — {authors_str}"
        else:
            author_line = ""
        extra_line = f"\n\nAdditional instructions: {extra_instructions}" if extra_instructions else ""

        prompt = f"""You are a technical documentation expert.
Analyze the following project files and generate a professional README.md.

The README must include:
1. **Project Title** — infer from the project name/content
2. **Description** — what the project does
3. **Project Structure** — list the main files/folders and their purpose
4. **Technologies Used** — programming languages, frameworks, libraries
5. **Features** — main features/functionality
6. **How to Run** — setup and run instructions (infer from code)
7. **Notes** — any important observations{author_line}

Use proper Markdown formatting. Be concise but comprehensive.

Project folder: {path.name}

Files:
{context}{extra_line}

Generate the README.md content:"""
        client   = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}]
        )

        readme_content = response.content[0].text.strip()
        readme_path    = self.sandbox.validate(path / "README.md", "generate readme (write)")
        readme_path.write_text(readme_content, encoding="utf-8")
        self.undo_manager.record_create(readme_path)
        self._log("generate_readme", path, readme_path)
        print(f"[+] README.md generated: {readme_path}")
        return readme_path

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
    sb    = Sandbox()
    agent = FileAgent(sb)

    test_file = DEFAULT_SANDBOX / "test.txt"
    test_file.write_text("test content", encoding="utf-8")

    test_folder = DEFAULT_SANDBOX / "TestFolder"
    test_folder.mkdir(exist_ok=True)
    (test_folder / "inside.txt").write_text("inside file", encoding="utf-8")

    print("\n[TEST] Sandbox contents:")
    for item in agent.list_folder(DEFAULT_SANDBOX):
        print(f"  - {item.name}")

    agent.copy_file(test_file, DEFAULT_SANDBOX / "test_copy.txt")
    agent.rename_file(DEFAULT_SANDBOX / "test_copy.txt", "test_renamed.txt")

    result = agent.delete_file(DEFAULT_SANDBOX / "test_renamed.txt", confirmed=False)
    print(f"\n[TEST] Delete without confirmation: {'executed' if result else 'rejected (correct!)'}")

    result = agent.delete_file(DEFAULT_SANDBOX / "test_renamed.txt", confirmed=True)
    print(f"[TEST] Delete with confirmation: {'executed' if result else 'rejected'}")

    result = agent.delete_file(test_folder, confirmed=True)
    print(f"[TEST] Delete folder: {'executed' if result else 'rejected'}")

    print("\n[TEST] Accessing forbidden path:")
    try:
        agent.list_folder("C:/Windows")
    except SandboxViolation as e:
        print(e)

    print("\n[LOG]")
    for entry in agent.get_log():
        print(f"  {entry}")