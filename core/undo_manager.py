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

    def __init__(self, retriever_provider=None):
        self.history = []  # list of operation records
        self.retriever_provider = retriever_provider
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

    def record_batch(self, operation: str, files_data: list):
        """Record a batch operation as a single undoable entry.
        files_data: list of dicts with keys depending on operation:
          - move:   {original_path, new_path}
          - copy:   {copied_path}
          - delete: {original_path, temp_path}
        """
        if not files_data:
            return
        count = len(files_data)
        self.history.append({
            "id": str(uuid.uuid4())[:8],
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "operation": f"batch_{operation}",
            "description": f"Batch {operation}: {count} file(s)",
            "undo_data": {
                "type": f"batch_{operation}",
                "files_data": files_data,
            }
        })
    def _trigger_reindex(self, before_paths: dict, after_paths: dict):
        """
        Incrementally sync the index after an undo operation.
        before_paths: {old_path: True} -> paths that existed BEFORE the undo
                       and should be removed from the index if gone now
        after_paths:  {new_path: True} -> paths that exist AFTER the undo
                       and should be (re)added to the index
        """
        if self.retriever_provider is None:
            return
        retriever = self.retriever_provider()
        if retriever is None:
            return

        try:
            from rag.reader import FileReader
            reader = FileReader()

            for path in before_paths:
                if not Path(path).exists():
                    retriever.indexer.remove_document(str(path))

            for path in after_paths:
                p = Path(path)
                if p.exists() and p.is_file():
                    retriever.indexer.remove_document(str(path))  # avoid dup
                    result = reader.read(p)
                    if result["success"] and result["text"]:
                        retriever.indexer.add_document(result["text"], str(path))

            retriever.indexer.save()
            print("[*] Index synced after undo.")
        except Exception as e:
            print(f"[!] Index sync after undo failed (non-fatal): {e}")

        # ================================================
        # Collect affected paths for incremental reindex
        # ================================================
    def _collect_undo_paths(self, data: dict, op_type: str):
        """
        Returns (before_paths, after_paths) — the file paths affected
        by undoing this operation, used for incremental index sync.
        """
        before, after = set(), set()

        if op_type == "rename":
            before.add(data["current_path"])
            after.add(data["original_path"])
        elif op_type == "move":
            before.add(data["current_path"])
            after.add(data["original_path"])
        elif op_type == "copy":
            before.add(data["copied_path"])
        elif op_type == "create":
            before.add(data["created_path"])
        elif op_type == "delete":
            after.add(data["original_path"])
        elif op_type == "batch_move":
            for f in data["files_data"]:
                before.add(f["new_path"])
                after.add(f["original_path"])
        elif op_type == "batch_copy":
            for f in data["files_data"]:
                before.add(f["copied_path"])
        elif op_type == "batch_delete":
            for f in data["files_data"]:
                after.add(f["original_path"])

        return before, after

        return before, after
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


            elif op_type == "batch_move":

                failed = []

                for f in data["files_data"]:

                    try:

                        current = Path(f["new_path"])

                        original = Path(f["original_path"])

                        if current.exists():
                            original.parent.mkdir(parents=True, exist_ok=True)

                            shutil.move(str(current), str(original))

                    except Exception as ex:

                        failed.append(f"{Path(f['new_path']).name}: {ex}")

                message = f"Batch move undone: {len(data['files_data'])} file(s)"

                if failed:
                    message += f" ({len(failed)} failed)"


            elif op_type == "batch_copy":

                for f in data["files_data"]:

                    try:

                        copied = Path(f["copied_path"])

                        if copied.exists():
                            copied.unlink()

                    except Exception as ex:

                        print(f"[!] Could not undo copy of {f['copied_path']}: {ex}")

                message = f"Batch copy undone: {len(data['files_data'])} file(s)"


            elif op_type == "batch_delete":

                failed = []

                for f in data["files_data"]:

                    try:

                        original = Path(f["original_path"])

                        temp = Path(f["temp_path"]) if f.get("temp_path") else None

                        if temp and temp.exists():

                            original.parent.mkdir(parents=True, exist_ok=True)

                            shutil.copy2(str(temp), str(original))

                        else:

                            failed.append(f"{original.name}: backup not found")

                    except Exception as ex:

                        failed.append(f"{f['original_path']}: {ex}")

                message = f"Batch delete undone: {len(data['files_data'])} file(s)"

                if failed:
                    message += f" ({len(failed)} failed)"


            else:

                return {"success": False, "message": f"Unknown operation type: {op_type}"}

                # Re-index after undo to keep RAG in sync
            before_paths, after_paths = self._collect_undo_paths(data, op_type)
            self._trigger_reindex(before_paths, after_paths)

            # Remove from history after successful undo
            self.history = [r for r in self.history if r["id"] != operation_id]
            return {"success": True, "message": message}

        except Exception as e:
            return {"success": False, "message": f"Undo failed: {e}"}

    # ================================================
    # Undo all operations up to and including a target operation (LIFO)
    # ================================================
    def undo_to(self, operation_id: str) -> dict:
        """
        Undo all operations from the most recent one back to (and including)
        the operation with the given ID, in reverse chronological order.

        Returns:
        {
            "success": bool,
            "undone": [ {"id":..., "description":..., "message":...}, ... ],
            "failed": [ {"id":..., "description":..., "message":...}, ... ],
            "message": str
        }
        """
        # Find the target operation's position
        target_index = next(
            (i for i, r in enumerate(self.history) if r["id"] == operation_id), None
        )

        if target_index is None:
            return {
                "success": False,
                "undone": [],
                "failed": [],
                "message": f"Operation {operation_id} not found."
            }

        # Operations to undo: from the last one back to target_index (inclusive)
        # self.history is oldest -> newest, so reverse this slice
        to_undo = self.history[target_index:][::-1]

        undone = []
        failed = []

        for record in to_undo:
            data = record["undo_data"]
            op_type = data["type"]
            description = record["description"]

            try:
                if op_type == "rename":
                    current = Path(data["current_path"])
                    original = Path(data["original_path"])
                    if not current.exists():
                        failed.append({"id": record["id"], "description": description,
                                       "message": f"File not found: {current.name}"})
                        continue
                    current.rename(original)
                    message = f"Renamed back: {current.name} → {original.name}"

                elif op_type == "move":
                    current = Path(data["current_path"])
                    original = Path(data["original_path"])
                    if not current.exists():
                        failed.append({"id": record["id"], "description": description,
                                       "message": f"File not found: {current.name}"})
                        continue
                    original.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(current), str(original))
                    message = f"Moved back: {current.name} → {original.parent.name}/"

                elif op_type == "copy":
                    copied = Path(data["copied_path"])
                    if not copied.exists():
                        failed.append({"id": record["id"], "description": description,
                                       "message": f"File not found: {copied.name}"})
                        continue
                    copied.unlink()
                    message = f"Deleted copy: {copied.name}"

                elif op_type == "create":
                    created = Path(data["created_path"])
                    if not created.exists():
                        failed.append({"id": record["id"], "description": description,
                                       "message": f"File not found: {created.name}"})
                        continue
                    created.unlink()
                    message = f"Deleted created file: {created.name}"

                elif op_type == "delete":
                    original = Path(data["original_path"])
                    temp = Path(data["temp_path"]) if data.get("temp_path") else None
                    if not temp or not temp.exists():
                        failed.append({"id": record["id"], "description": description,
                                       "message": "Backup not found, cannot restore."})
                        continue
                    original.parent.mkdir(parents=True, exist_ok=True)
                    if temp.is_dir():
                        shutil.copytree(str(temp), str(original))
                    else:
                        shutil.copy2(str(temp), str(original))
                    message = f"Restored: {original.name}"

                else:
                    failed.append({"id": record["id"], "description": description,
                                   "message": f"Unknown operation type: {op_type}"})
                    continue

                undone.append({"id": record["id"], "description": description, "message": message})

            except Exception as e:
                failed.append({"id": record["id"], "description": description, "message": str(e)})

            # Remove all successfully-undone (and attempted) records from history
            undone_ids = {u["id"] for u in undone}
            failed_ids = {f["id"] for f in failed}
            remove_ids = undone_ids | failed_ids
            self.history = [r for r in self.history if r["id"] not in remove_ids]

            # Collect all affected paths across undone operations, then sync once
            all_before, all_after = set(), set()
            for record in to_undo:
                if record["id"] in undone_ids:
                    b, a = self._collect_undo_paths(record["undo_data"], record["undo_data"]["type"])
                    all_before |= b
                    all_after |= a
            self._trigger_reindex(all_before, all_after)

        total = len(undone) + len(failed)
        summary = f"Undid {len(undone)}/{total} operation(s)."
        if failed:
            summary += f" {len(failed)} failed."

        return {
            "success": len(failed) == 0,
            "undone": undone,
            "failed": failed,
            "message": summary
        }
    # ================================================
    # Get history for display
    # ================================================
    def get_history(self) -> list:
        return list(reversed(self.history))  # newest first

    def clear_history(self):
        self.history.clear()