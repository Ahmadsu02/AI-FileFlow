"""
file_agent.py - Executes all file system operations.
Every operation passes through Sandbox first, then executes.
"""

import shutil
from pathlib import Path
from core.sandbox import Sandbox, SandboxViolation
from config import REQUIRE_DELETE_CONFIRMATION


class FileAgent:

    def __init__(self, sandbox: Sandbox):
        self.sandbox = sandbox
        self.log = []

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
        self._log("copy", src, dst)
        print(f"[+] Copied: {src.name} -> {dst}")
        return dst

    # ================================================
    # Delete file (requires confirmation)
    # ================================================
    def delete_file(self, file_path, confirmed: bool = False) -> bool:
        """
        Deletes a file.
        If REQUIRE_DELETE_CONFIRMATION is True, confirmed=True must be
        passed from the UI after asking the user.
        """
        path = self.sandbox.validate(file_path, "delete")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        if REQUIRE_DELETE_CONFIRMATION and not confirmed:
            return False  # UI must ask the user first

        path.unlink()
        self._log("delete", path)
        print(f"[+] Deleted: {path.name}")
        return True

    # ================================================
    # Rename file
    # ================================================
    def rename_file(self, file_path, new_name: str) -> Path:
        path = self.sandbox.validate(file_path, "rename")

        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        new_path = path.parent / new_name
        if not new_path.suffix:
            new_path = new_path.with_suffix(path.suffix)

        path.rename(new_path)
        self._log("rename", path, new_path)
        print(f"[+] Renamed: {path.name} -> {new_path.name}")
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

    # Test list
    print("\n[TEST] Sandbox contents:")
    items = agent.list_folder(DEFAULT_SANDBOX)
    for item in items:
        print(f"  - {item.name}")

    # Test copy
    agent.copy_file(test_file, DEFAULT_SANDBOX / "test_copy.txt")

    # Test rename
    agent.rename_file(DEFAULT_SANDBOX / "test_copy.txt", "test_renamed.txt")

    # Test delete without confirmation (should be rejected)
    result = agent.delete_file(DEFAULT_SANDBOX / "test_renamed.txt", confirmed=False)
    print(f"\n[TEST] Delete without confirmation: {'executed' if result else 'rejected (correct!)'}")

    # Test delete with confirmation
    result = agent.delete_file(DEFAULT_SANDBOX / "test_renamed.txt", confirmed=True)
    print(f"[TEST] Delete with confirmation: {'executed' if result else 'rejected'}")

    # Test forbidden path
    print("\n[TEST] Accessing forbidden path:")
    try:
        agent.list_folder("C:/Windows")
    except SandboxViolation as e:
        print(e)

    print("\n[LOG] Operation log:")
    for entry in agent.get_log():
        print(f"  {entry}")