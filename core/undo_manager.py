"""
undo_manager.py - Manages operation history and undo functionality.
Supports undo for: rename, move, copy, create_file, delete
"""

import shutil
import uuid
from pathlib import Path
from datetime import datetime
from config import DEFAULT_SANDBOX


# Temp folder to store deleted files for recovery
UNDO_TEMP_DIR = DEFAULT_SANDBOX / ".undo_temp"


class UndoManager:

    def __init__(self):
        self.history = []  # list of operation records
        UNDO_TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # ================================================
    # Record operations
    # ================================================
    def record_rename(self, original_path: Path, new_path: Path):
        self.history.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "operation": "rename",
            "description": f"{original_path.name} → {new_path.name}",
            "undo_data": {
                "type": "rename",
                "current_path": str(new_path),
                "original_path": str(original_path),
            }
        })

    def record_move(self, original_path: Path, new_path: Path):
        self.history.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "operation": "move",
            "description": f"{original_path.name}: {original_path.parent.name} → {new_path.parent.name}",
            "undo_data": {
                "type": "move",
                "current_path": str(new_path),
                "original_path": str(original_path),
            }
        })

    def record_copy(self, original_path: Path, copied_path: Path):
        self.history.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "operation": "copy",
            "description": f"{original_path.name} → {copied_path.parent.name}/",
            "undo_data": {
                "type": "copy",
                "copied_path": str(copied_path),
            }
        })

    def record_create(self, created_path: Path):
        self.history.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "operation": "create",
            "description": f"Created: {created_path.name}",
            "undo_data": {
                "type": "create",
                "created_path": str(created_path),
            }
        })

    def record_delete(self, original_path: Path):
        """Save file content to temp folder before deletion."""
        temp_path = UNDO_TEMP_DIR / f"{str(uuid.uuid4())[:8]}_{original_path.name}"
        try:
            if original_path.is_dir():
                shutil.copytree(str(original_path), str(temp_path))
            else:
                shutil.copy2(str(original_path), str(temp_path))
        except Exception as e:
            print(f"[!] Could not backup for undo: {e}")
            temp_path = None

        self.history.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "operation": "delete",
            "description": f"Deleted: {original_path.name}",
            "undo_data": {
                "type": "delete",
                "original_path": str(original_path),
                "temp_path": str(temp_path) if temp_path else None,
            }
        })

    def _trigger_reindex(self):
        """Re-index after undo to keep RAG in sync."""
        try:
            from rag.reader import FileReader
            from rag.indexer import Indexer
            from config import DEFAULT_SANDBOX, FAISS_INDEX_PATH

            reader = FileReader()
            results = reader.read_folder(DEFAULT_SANDBOX)
            successful = [r for r in results if r["success"]]

            if not successful:
                return

            indexer = Indexer()
            indexer.index_documents(results)
            indexer.build_index()
            indexer.save()

            print(f"[*] Index refreshed after undo: {len(successful)} file(s).")
        except Exception as e:
            print(f"[!] Index refresh after undo failed (non-fatal): {e}")
    # ================================================
    # Undo a specific operation by ID
    # ================================================
    def undo(self, operation_id: str) -> dict:
        """
        Undo a specific operation by its ID.
        Returns: { "success": bool, "message": str }
        """
        record = next((r for r in self.history if r["id"] == operation_id), None)

        if not record:
            return {"success": False, "message": f"Operation {operation_id} not found."}

        data = record["undo_data"]
        op_type = data["type"]

        try:
            if op_type == "rename":
                current = Path(data["current_path"])
                original = Path(data["original_path"])
                if not current.exists():
                    return {"success": False, "message": f"File not found: {current.name}"}
                current.rename(original)
                message = f"Renamed back: {current.name} → {original.name}"

            elif op_type == "move":
                current = Path(data["current_path"])
                original = Path(data["original_path"])
                if not current.exists():
                    return {"success": False, "message": f"File not found: {current.name}"}
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(current), str(original))
                message = f"Moved back: {current.name} → {original.parent.name}/"

            elif op_type == "copy":
                copied = Path(data["copied_path"])
                if not copied.exists():
                    return {"success": False, "message": f"File not found: {copied.name}"}
                copied.unlink()
                message = f"Deleted copy: {copied.name}"

            elif op_type == "create":
                created = Path(data["created_path"])
                if not created.exists():
                    return {"success": False, "message": f"File not found: {created.name}"}
                created.unlink()
                message = f"Deleted created file: {created.name}"

            elif op_type == "delete":
                original = Path(data["original_path"])
                temp = Path(data["temp_path"]) if data.get("temp_path") else None
                if not temp or not temp.exists():
                    return {"success": False, "message": "Backup not found, cannot restore."}
                original.parent.mkdir(parents=True, exist_ok=True)
                if temp.is_dir():
                    shutil.copytree(str(temp), str(original))
                else:
                    shutil.copy2(str(temp), str(original))
                message = f"Restored: {original.name}"

            else:
                return {"success": False, "message": f"Unknown operation type: {op_type}"}

            # Re-index after undo to keep RAG in sync
            self._trigger_reindex()

            # Remove from history after successful undo
            self.history = [r for r in self.history if r["id"] != operation_id]
            return {"success": True, "message": message}

        except Exception as e:
            return {"success": False, "message": f"Undo failed: {e}"}

    # ================================================
    # Get history for display
    # ================================================
    def get_history(self) -> list:
        return list(reversed(self.history))  # newest first

    def clear_history(self):
        self.history.clear()