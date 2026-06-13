"""
core/plan_executor.py - Executes multi-step plans returned by the Orchestrator.

Handles:
- Resolving references like "$found.path" using results from earlier steps
- Pausing the plan when a step needs user confirmation (e.g. delete)
- Collecting outputs and producing a clean summary
- Auto re-indexing after any operation that changes the file system
  (fixes the "Stale Index" problem where RAG returns outdated file paths)
"""

import re
from pathlib import Path


# Pattern: $name.field         -- e.g. $found.path
# Pattern: $name.field[index]  -- e.g. $found.files[0]
REFERENCE_PATTERN = re.compile(r"^\$(\w+)\.(\w+)$")
REFERENCE_INDEX_PATTERN = re.compile(r"^\$(\w+)\.(\w+)\[(\d+)\]$")

# Tools that change the file system and require a re-index afterward
FILE_CHANGING_TOOLS = {"rename_file", "move_file", "copy_file", "delete_file", "create_folder"}


class PlanExecutor:

    def __init__(self, file_agent, retriever_provider):
        """
        file_agent        : a FileAgent instance for file operations
        retriever_provider: a callable returning the current Retriever
                            (passed as callable so we always get the latest
                             one after the user re-indexes from the sidebar)
        """
        self.file_agent = file_agent
        self.retriever_provider = retriever_provider

    # ============================================================
    # Resolve $ref values in params using context
    # ============================================================
    def _resolve_value(self, value, context: dict):
        """
        If value is a string of the form "$name.field", look it up in context.
        Otherwise return value as-is.
        Recursively handles dicts and lists.
        """
        if isinstance(value, dict):
            return {k: self._resolve_value(v, context) for k, v in value.items()}

        if isinstance(value, list):
            return [self._resolve_value(v, context) for v in value]

        if isinstance(value, str):
            stripped = value.strip()

            # Try $name.field[index] first  (e.g. $found.files[0])
            match_idx = REFERENCE_INDEX_PATTERN.match(stripped)
            if match_idx:
                ref_name, field, idx = match_idx.group(1), match_idx.group(2), int(match_idx.group(3))
                if ref_name not in context:
                    raise ValueError(f"Reference '${ref_name}' not found in earlier steps")
                ref_result = context[ref_name]
                if not isinstance(ref_result, dict) or field not in ref_result:
                    raise ValueError(
                        f"Field '{field}' not found in step '{ref_name}'. "
                        f"Available: {list(ref_result.keys()) if isinstance(ref_result, dict) else 'not a dict'}"
                    )
                arr = ref_result[field]
                if not isinstance(arr, list):
                    raise ValueError(f"Field '{field}' in '{ref_name}' is not a list")
                if idx >= len(arr):
                    raise ValueError(
                        f"Index [{idx}] out of range for '{ref_name}.{field}' "
                        f"(list has {len(arr)} items)"
                    )
                return arr[idx]

            # Try $name.field  (e.g. $found.path)
            stripped = value.strip()
            match_idx = REFERENCE_INDEX_PATTERN.match(stripped)
            if match_idx:
                ref_name, field, idx = match_idx.group(1), match_idx.group(2), int(match_idx.group(3))
                if ref_name not in context:
                    raise ValueError(f"Reference '${ref_name}' not found in earlier steps")
                ref_result = context[ref_name]
                if not isinstance(ref_result, dict) or field not in ref_result:
                    raise ValueError(f"Field '{field}' not found in step '{ref_name}'.")
                arr = ref_result[field]
                if not isinstance(arr, list):
                    raise ValueError(f"Field '{field}' in '{ref_name}' is not a list")
                if idx >= len(arr):
                    raise ValueError(f"Index [{idx}] out of range (list has {len(arr)} items)")
                return arr[idx]
            match = REFERENCE_PATTERN.match(stripped)
            if match:
                ref_name, field = match.group(1), match.group(2)
                if ref_name not in context:
                    raise ValueError(f"Reference '${ref_name}' not found in earlier steps")
                ref_result = context[ref_name]
                if not isinstance(ref_result, dict) or field not in ref_result:
                    raise ValueError(
                        f"Field '{field}' not found in step '{ref_name}'. "
                        f"Available: {list(ref_result.keys()) if isinstance(ref_result, dict) else 'not a dict'}"
                    )
                return ref_result[field]
            return value

        return value


    # ============================================================
    # Incremental index update after file system changes
    # ============================================================
    def _reindex_remove(self, path):
        """Remove a file's chunks from the index (e.g. after delete)."""
        retriever = self.retriever_provider()
        if retriever is None:
            return
        try:
            retriever.indexer.remove_document(str(path))
            retriever.indexer.save()
            print(f"[*] Index updated: removed {Path(path).name}")
        except Exception as e:
            print(f"[!] Index remove failed (non-fatal): {e}")

    def _reindex_add(self, path):
        """Add a new file's chunks to the index (e.g. after create/copy)."""
        retriever = self.retriever_provider()
        if retriever is None:
            return
        try:
            from rag.reader import FileReader
            reader = FileReader()
            result = reader.read(path)
            if result["success"] and result["text"]:
                retriever.indexer.add_document(result["text"], str(path))
                retriever.indexer.save()
                print(f"[*] Index updated: added {Path(path).name}")
        except Exception as e:
            print(f"[!] Index add failed (non-fatal): {e}")

    def _reindex_update(self, old_path, new_path):
        """Update index for a renamed/moved file (remove old, add new)."""
        retriever = self.retriever_provider()
        if retriever is None:
            return
        try:
            from rag.reader import FileReader
            reader = FileReader()
            result = reader.read(new_path)
            retriever.indexer.remove_document(str(old_path))
            if result["success"] and result["text"]:
                retriever.indexer.add_document(result["text"], str(new_path))
            retriever.indexer.save()
            print(f"[*] Index updated: {Path(old_path).name} -> {Path(new_path).name}")
        except Exception as e:
            print(f"[!] Index update failed (non-fatal): {e}")

    # ============================================================
    # Execute a single tool with resolved params
    # ============================================================
    def _execute_tool(self, tool: str, params: dict) -> dict:
        """
        Run a single tool and return a normalized result dict.
        Each tool MUST return a dict so it can be referenced later.

        After any file-changing tool, the FAISS index is incrementally
        updated (add/remove/update) so subsequent search_content steps
        see the new state, without rebuilding the whole index.
        """
        agent = self.file_agent

        if tool == "list_folder":
            items = agent.list_folder(params["path"])
            return {
                "items": [str(i) for i in items],
                "count": len(items),
                "path": params["path"],
            }

        elif tool == "move_file":
            old_path = params["source"]
            new_path = agent.move_file(params["source"], params["destination"])
            self._reindex_update(old_path, new_path)
            return {"path": str(new_path)}

        elif tool == "copy_file":
            new_path = agent.copy_file(params["source"], params["destination"])
            self._reindex_add(new_path)
            return {"path": str(new_path)}

        elif tool == "delete_file":
            # Confirmation is enforced at the plan level (not here).
            # Once we reach this point, confirmation already happened.
            target_path = params["path"]
            agent.delete_file(target_path, confirmed=True)
            self._reindex_remove(target_path)
            return {"deleted": True, "path": target_path}

        elif tool == "rename_file":
            old_path = params["path"]
            new_path = agent.rename_file(params["path"], params["new_name"])
            self._reindex_update(old_path, new_path)
            return {"path": str(new_path)}

        elif tool == "create_folder":
            new_path = agent.create_folder(params["path"])
            # Creating an empty folder doesn't affect the index
            return {"path": str(new_path)}

        elif tool == "create_file":
            new_path = agent.create_file(params["path"], params.get("content", ""))
            self._reindex_add(new_path)
            return {"path": str(new_path)}

        elif tool == "append_to_file":
            path = agent.append_to_file(params["path"], params["content"])
            self._reindex_update(path, path)
            return {"path": str(path)}

        elif tool == "overwrite_file":
            path = agent.overwrite_file(params["path"], params["content"])
            self._reindex_update(path, path)
            return {"path": str(path)}

        elif tool == "batch_operation":

            result = agent.batch_operation(
                folder_path=params["folder_path"],
                operation=params["operation"],
                extension=params.get("extension"),
                destination=params.get("destination"),
                min_size_kb=params.get("min_size_kb"),
                max_size_kb=params.get("max_size_kb"),
                confirmed=True,
            )

            op = params["operation"]
            if op == "delete":
                for f in result.get("files", []):
                    self._reindex_remove(f)
            elif op == "copy":
                for f in result.get("files", []):
                    self._reindex_add(f)
            elif op == "move":
                # result["files"] contains the NEW paths after the move;
                # the original path = source folder + same filename
                for new_f in result.get("files", []):
                    old_f = Path(params["folder_path"]) / Path(new_f).name
                    self._reindex_update(old_f, new_f)

            return result

        elif tool == "find_files_advanced":
            files = agent.find_files_advanced(
                folder_path=params["folder_path"],
                extension=params.get("extension"),
                min_size_kb=params.get("min_size_kb"),
                max_size_kb=params.get("max_size_kb"),
                modified_within_days=params.get("modified_within_days"),
                name_contains=params.get("name_contains"),
            )
            return {
                "count": len(files),
                "files": [str(f) for f in files],
                "message": f"Found {len(files)} file(s)."
            }

        elif tool == "smart_rename":
            # Step 1: read file content
            try:
                from rag.reader import FileReader
                reader = FileReader()
                result = reader.read(params["path"])
                content = result.get("text", "")
            except Exception:
                content = ""

            # Step 2: ask Claude to suggest a name based on content
            if content:
                try:
                    import anthropic
                    from config import ANTHROPIC_API_KEY, CLAUDE_MODEL
                    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
                    response = client.messages.create(
                        model=CLAUDE_MODEL,
                        max_tokens=50,
                        messages=[{
                            "role": "user",
                            "content": (
                                f"Based on this file content, suggest a short descriptive filename "
                                f"(2-4 words max, no extension, use underscores between words, English only):\n\n"
                                f"{content[:500]}\n\n"
                                f"Reply with ONLY the filename, nothing else."
                            )
                        }]
                    )
                    suggested_name = response.content[0].text.strip()
                except Exception:
                    suggested_name = Path(params["path"]).stem
            else:
                suggested_name = Path(params["path"]).stem

            # Step 3: rename the file
            old_path = params["path"]
            new_path = agent.smart_rename(params["path"], suggested_name)
            self._reindex_update(old_path, new_path)
            return {
                "path": str(new_path),
                "old_name": Path(old_path).name,
                "new_name": new_path.name,
                "suggested_by": "Claude AI"
            }

        elif tool == "get_file_info":
            return agent.get_file_info(params["path"])

        elif tool == "convert_pdf":
            new_path = agent.convert_pdf_to_docx(
                params["path"],
                params.get("output_path")
            )
            self._reindex_add(new_path)
            return {
                "path": str(new_path),
                "original": Path(params["path"]).name,
                "output": new_path.name,
            }

        elif tool == "preview_file":
            result = agent.preview_file(params["path"])
            return result

        elif tool == "search_content":
            retriever = self.retriever_provider()
            if retriever is None:
                raise RuntimeError(
                    "No files indexed yet. Please index a folder first."
                )
            result = retriever.ask(params["query"])
            # Normalize so multi-step can reference $found.path
            return {
                "path": result.get("best_match_path"),
                "answer": result.get("answer", ""),
                "sources": result.get("sources", []),
                "file_paths": result.get("file_paths", []),
                "chunks_used": result.get("chunks_used", 0),
            }

        else:
            raise ValueError(f"Unknown tool: {tool}")

    # ============================================================
    # Run a plan from the start until it ends or hits confirmation
    # ============================================================
    def run_plan(self, steps: list, start_index: int = 0,
                 context: dict = None, log_fn=None) -> dict:
        """
        Run steps[start_index:] until done OR until a step that
        requires confirmation is encountered.

        Args:
            steps      : list of step dicts from the Orchestrator
            start_index: where to resume (used after user confirms)
            context    : dict of stored results from earlier runs
            log_fn     : optional callable(op, src, dst) to log each operation

        Returns one of:
        {
            "status": "completed",
            "results": [...],
            "context": {...}
        }
        OR:
        {
            "status": "needs_confirmation",
            "results": [...],
            "context": {...},
            "pending_step_index": int,
            "pending_step": {...}
        }
        OR:
        {
            "status": "failed",
            "results": [...],
            "context": {...},
            "error": str,
            "failed_step_index": int
        }
        """
        if context is None:
            context = {}

        results = []

        for i in range(start_index, len(steps)):
            step = steps[i]

            # Pause for confirmation BEFORE running this step
            if step.get("requires_confirmation"):
                return {
                    "status": "needs_confirmation",
                    "results": results,
                    "context": context,
                    "pending_step_index": i,
                    "pending_step": step,
                }

            # Resolve references like $found.path
            try:
                resolved_params = self._resolve_value(step.get("params", {}), context)
            except ValueError as e:
                return {
                    "status": "failed",
                    "results": results,
                    "context": context,
                    "error": str(e),
                    "failed_step_index": i,
                }

            # Execute the tool
            try:
                output = self._execute_tool(step["tool"], resolved_params)
            except Exception as e:
                return {
                    "status": "failed",
                    "results": results,
                    "context": context,
                    "error": f"Step {i+1} ({step['tool']}) failed: {e}",
                    "failed_step_index": i,
                }

            # Log to UI if requested
            if log_fn is not None:
                src = resolved_params.get("path") or resolved_params.get("source") or ""
                dst = output.get("path") if isinstance(output, dict) else None
                log_fn(step["tool"], str(src), str(dst) if dst else None)

            results.append({
                "step_index": i,
                "tool": step["tool"],
                "params": resolved_params,
                "output": output,
            })

            # Save under "store_as" name if provided
            if step.get("store_as"):
                context[step["store_as"]] = output

        return {
            "status": "completed",
            "results": results,
            "context": context,
        }

    # ============================================================
    # Resume a paused plan after user confirmed (or skipped) a step
    # ============================================================
    def resume_plan(self, steps: list, paused_state: dict,
                    confirmed: bool, log_fn=None) -> dict:
        """
        Resume a plan that paused at 'pending_step_index'.

        If confirmed=True, runs the pending step then continues.
        If confirmed=False, skips the pending step and continues from the next one.
        """
        idx = paused_state["pending_step_index"]
        context = paused_state["context"]
        prior_results = paused_state["results"]

        if not confirmed:
            # Skip this step entirely and resume after it
            cont = self.run_plan(steps, start_index=idx + 1,
                                 context=context, log_fn=log_fn)
            cont["results"] = prior_results + cont.get("results", [])
            return cont

        # Confirmed: run this single step (without re-checking confirmation),
        # then continue from idx+1.
        step = steps[idx]
        try:
            resolved_params = self._resolve_value(step.get("params", {}), context)
        except ValueError as e:
            return {
                "status": "failed",
                "results": prior_results,
                "context": context,
                "error": str(e),
                "failed_step_index": idx,
            }

        try:
            output = self._execute_tool(step["tool"], resolved_params)
        except Exception as e:
            return {
                "status": "failed",
                "results": prior_results,
                "context": context,
                "error": f"Step {idx+1} ({step['tool']}) failed: {e}",
                "failed_step_index": idx,
            }

        if log_fn is not None:
            src = resolved_params.get("path") or resolved_params.get("source") or ""
            dst = output.get("path") if isinstance(output, dict) else None
            log_fn(step["tool"], str(src), str(dst) if dst else None)

        prior_results.append({
            "step_index": idx,
            "tool": step["tool"],
            "params": resolved_params,
            "output": output,
        })
        if step.get("store_as"):
            context[step["store_as"]] = output

        # Continue with the rest
        cont = self.run_plan(steps, start_index=idx + 1,
                             context=context, log_fn=log_fn)
        cont["results"] = prior_results + cont.get("results", [])
        return cont