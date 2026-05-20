"""
ui/chat_ui.py - Main UI for AI-FileFlow
Professional chat interface for file management using Claude API.

Now supports:
- Single-action commands (existing behavior)
- Multi-step plans with reference resolution and per-step confirmation
"""

import streamlit as st
import sys
from pathlib import Path
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from config import (
    APP_NAME, VERSION, DEFAULT_SANDBOX,
    SUPPORTED_EXTENSIONS, ensure_sandbox_exists
)
from core.sandbox import Sandbox
from core.file_agent import FileAgent
from core.orchestrator import Orchestrator
from core.plan_executor import PlanExecutor
from rag.reader import FileReader
from rag.indexer import Indexer
from rag.retriever import Retriever

# ============================================================
# Page config - must be first Streamlit call
# ============================================================
st.set_page_config(
    page_title=APP_NAME,
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS - professional dark theme
# ============================================================
st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #ffffff; }
    [data-testid="stSidebar"] { background-color: #1a1d2e; border-right: 1px solid #2d2f3e; }
    [data-testid="stChatMessage"] {
        background-color: #1e2130; border-radius: 12px; padding: 12px;
        margin-bottom: 8px; border: 1px solid #2d2f3e;
    }
    [data-testid="stChatInput"] {
        background-color: #1e2130; border: 1px solid #4a4f6e;
        border-radius: 12px; color: white;
    }
    .stButton > button {
        background-color: #4f46e5; color: white; border: none;
        border-radius: 8px; padding: 8px 16px; font-weight: 600;
        transition: background 0.2s;
    }
    .stButton > button:hover { background-color: #6366f1; }
    .stSuccess { border-radius: 8px; }
    .stError   { border-radius: 8px; }

    .file-card {
        background: #1e2130; border: 1px solid #2d2f3e; border-radius: 10px;
        padding: 10px 14px; margin: 4px 0; font-size: 13px;
    }
    .log-entry {
        background: #12151f; border-left: 3px solid #4f46e5;
        padding: 6px 10px; margin: 3px 0; border-radius: 0 6px 6px 0;
        font-size: 12px; font-family: monospace;
    }
    .plan-step {
        background: #1a1d2e; border: 1px solid #2d2f3e; border-radius: 8px;
        padding: 10px 14px; margin: 6px 0; font-size: 13px;
    }
    .plan-step-done    { border-left: 3px solid #10b981; }
    .plan-step-pending { border-left: 3px solid #f59e0b; }
    .plan-step-future  { border-left: 3px solid #4b5563; opacity: 0.7; }

    .main-header { font-size: 28px; font-weight: 700; color: #818cf8; margin-bottom: 0; }
    .sub-header  { font-size: 13px; color: #6b7280; margin-top: 0; }

    .badge-green { background: #065f46; color: #6ee7b7; padding: 2px 10px;
                   border-radius: 20px; font-size: 12px; font-weight: 600; }
    .badge-red   { background: #7f1d1d; color: #fca5a5; padding: 2px 10px;
                   border-radius: 20px; font-size: 12px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Initialize session state
# ============================================================
def init_session():
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "sandbox" not in st.session_state:
        ensure_sandbox_exists()
        st.session_state.sandbox = Sandbox()
    if "file_agent" not in st.session_state:
        st.session_state.file_agent = FileAgent(st.session_state.sandbox)
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = Orchestrator(DEFAULT_SANDBOX)
    if "indexer" not in st.session_state:
        st.session_state.indexer = Indexer()
    if "retriever" not in st.session_state:
        st.session_state.retriever = None
    if "index_ready" not in st.session_state:
        st.session_state.index_ready = False
    if "pending_delete" not in st.session_state:
        st.session_state.pending_delete = None
    if "op_log" not in st.session_state:
        st.session_state.op_log = []
    if "pending_batch" not in st.session_state:
        st.session_state.pending_batch = None
    if "undo_manager" not in st.session_state:
        st.session_state.undo_manager = st.session_state.file_agent.undo_manager
    # --- multi-step plan state ---
    if "plan_executor" not in st.session_state:
        st.session_state.plan_executor = PlanExecutor(
            file_agent=st.session_state.file_agent,
            retriever_provider=lambda: st.session_state.retriever,
        )
    if "active_plan" not in st.session_state:
        st.session_state.active_plan = None


# ============================================================
# Log operations
# ============================================================
def log_operation(op: str, source: str, dest: str = None):
    entry = f"[{op.upper()}] {Path(source).name if source else '-'}"
    if dest:
        entry += f" -> {Path(dest).name}"
    st.session_state.op_log.append(entry)


# ============================================================
# Format a single step for display
# ============================================================
def format_step(step: dict, status: str = "future") -> str:
    icon = {"done": "✅", "pending": "⏸️", "future": "⬜"}.get(status, "⬜")
    css_class = f"plan-step plan-step-{status}"
    tool = step.get("tool", "?")
    params = step.get("params", {})
    confirm = " 🔒" if step.get("requires_confirmation") else ""
    params_str = ", ".join(f"{k}={v}" for k, v in params.items())
    if len(params_str) > 80:
        params_str = params_str[:77] + "..."
    return (
        f"<div class='{css_class}'>"
        f"{icon} <b>{tool}</b>{confirm}<br>"
        f"<span style='color:#6b7280; font-size:12px; font-family:monospace'>{params_str}</span>"
        f"</div>"
    )


# ============================================================
# Render the plan with statuses
# ============================================================
def render_plan_state(plan_steps: list, completed_count: int = 0,
                      pending_index: int = None) -> str:
    lines = ["**📋 Plan:**"]
    for i, step in enumerate(plan_steps):
        if i < completed_count:
            status = "done"
        elif i == pending_index:
            status = "pending"
        else:
            status = "future"
        lines.append(format_step(step, status))
    return "\n".join(lines)


# ============================================================
# Format the final result of a single tool for chat display
# ============================================================
def format_tool_result(tool: str, output: dict) -> str:
    if tool == "list_folder":
        items = output.get("items", [])
        if not items:
            return "📂 Empty folder."
        names = "\n".join(f"  - {Path(p).name}" for p in items[:20])
        more = f"\n  ... and {len(items)-20} more" if len(items) > 20 else ""
        return f"📂 **{output.get('count', len(items))} item(s):**\n{names}{more}"

    if tool == "move_file":
        return f"✅ Moved to `{output.get('path')}`"

    if tool == "copy_file":
        return f"✅ Copied to `{output.get('path')}`"

    if tool == "delete_file":
        return f"🗑️ Deleted: `{output.get('path')}`"

    if tool == "rename_file":
        return f"✅ Renamed to `{Path(output.get('path', '')).name}`"

    if tool == "create_folder":
        return f"✅ Folder created: `{output.get('path')}`"

    if tool == "get_file_info":
        return (
            f"📄 **{output.get('name')}**\n"
            f"- Size: `{output.get('size_kb')} KB`\n"
            f"- Type: `{output.get('extension')}`\n"
            f"- Location: `{output.get('parent')}`"
        )

    if tool == "search_content":
        sources = ", ".join(f"`{s}`" for s in output.get("sources", [])) or "—"
        return (
            f"🔍 **Answer:** {output.get('answer', '')}\n\n"
            f"📎 **Sources:** {sources}\n"
            f"📊 Chunks used: {output.get('chunks_used', 0)}"
        )
    if tool == "create_file":
        return f"✅ File created: `{output.get('path')}`"

    if tool == "append_to_file":
        return f"✅ Content appended to: `{Path(output.get('path', '')).name}`"

    if tool == "overwrite_file":
        return f"✅ File overwritten: `{Path(output.get('path', '')).name}`"

    if tool == "batch_operation":
        files = output.get("files", [])
        count = output.get("count", 0)
        message = output.get("message", "")
        if not files:
            return f"📂 {message}"
        names = "\n".join(f"  - {Path(p).name}" for p in files[:10])
        more = f"\n  ... and {len(files) - 10} more" if len(files) > 10 else ""
        return f"✅ **{message}**\n{names}{more}"
    if tool == "find_files_advanced":
        files = output.get("files", [])
        count = output.get("count", 0)
        message = output.get("message", "")
        if not files:
            return f"🔍 No files found matching your criteria."
        names = "\n".join(f"  - {Path(p).name}" for p in files[:15])
        more = f"\n  ... and {len(files) - 15} more" if len(files) > 15 else ""
        return f"🔍 **{message}**\n{names}{more}"
    if tool == "smart_rename":
        return (
            f"✅ Smart renamed:\n"
            f"- **Before:** `{output.get('old_name')}`\n"
            f"- **After:** `{output.get('new_name')}`\n"
            f"- **Suggested by:** {output.get('suggested_by')}"
        )
    return f"✅ {tool} completed."



# ============================================================
# Format the whole plan result
# ============================================================
def format_plan_result(plan_steps: list, plan_state: dict) -> str:
    parts = []
    completed = len(plan_state.get("results", []))
    pending = plan_state.get("pending_step_index")

    parts.append(render_plan_state(plan_steps, completed, pending))

    if plan_state.get("results"):
        parts.append("\n**Results:**\n")
        for r in plan_state["results"]:
            tool = r["tool"]
            output = r["output"] if isinstance(r["output"], dict) else {}
            parts.append(format_tool_result(tool, output))
            parts.append("")

    if plan_state["status"] == "needs_confirmation":
        parts.append(
            "\n⚠️ **Confirmation needed for next step.** "
            "Use the buttons below to continue."
        )
    elif plan_state["status"] == "failed":
        parts.append(f"\n❌ **Plan failed:** {plan_state.get('error', 'unknown error')}")
    else:
        parts.append("\n🎉 **Plan completed.**")

    return "\n".join(parts)
# ============================================================
# Run a plan or a single action
# ============================================================
def execute_action(action_result: dict) -> str:
    agent = st.session_state.file_agent
    action = action_result.get("action", "unknown")
    params = action_result.get("params", {})
    message = action_result.get("message", "")

    # ----- Multi-step plan -----
    if action == "multi_step":
        steps = action_result["steps"]
        st.session_state.active_plan = {
            "steps": steps,
            "paused_state": None,
        }
        plan_state = st.session_state.plan_executor.run_plan(
            steps=steps,
            start_index=0,
            context={},
            log_fn=log_operation,
        )
        # Store for visualization
        st.session_state._last_plan_results = plan_state.get("results", [])
        if plan_state["status"] == "needs_confirmation":
            st.session_state.active_plan["paused_state"] = plan_state
        else:
            st.session_state.active_plan = None

        # Show before/after visualization for completed steps
        if plan_state["status"] == "completed":
            for r in plan_state.get("results", []):
                if "before_items" in r and "after_items" in r:
                    from ui.visualizer import render_before_after
                    render_before_after(
                        r["before_items"],
                        r["after_items"],
                        Path(str(DEFAULT_SANDBOX)).name
                    )

        return format_plan_result(steps, plan_state)

    # ----- Single actions -----
    try:
        if action == "list_folder":
            path = params.get("path", str(DEFAULT_SANDBOX))
            items = agent.list_folder(path)
            if not items:
                return f"📂 **{Path(path).name}** is empty."
            file_list = "\n".join(
                f"{'📁' if i.is_dir() else '📄'} {i.name}" for i in items
            )
            return f"📂 **Contents of {Path(path).name}:**\n\n{file_list}"

        elif action == "move_file":
            dst = agent.move_file(params["source"], params["destination"])
            log_operation("move", params["source"], str(dst))
            return f"✅ Moved **{Path(params['source']).name}** -> `{dst}`"

        elif action == "copy_file":
            dst = agent.copy_file(params["source"], params["destination"])
            log_operation("copy", params["source"], str(dst))
            return f"✅ Copied **{Path(params['source']).name}** -> `{dst}`"

        elif action == "delete_file":
            path = params.get("path", "")
            st.session_state.pending_delete = path
            return (
                f"⚠️ **Confirm Delete:** Are you sure you want to delete "
                f"`{Path(path).name}`?\n\nUse the confirmation buttons below."
            )

        elif action == "rename_file":
            new_path = agent.rename_file(params["path"], params["new_name"])
            log_operation("rename", params["path"], str(new_path))
            return f"✅ Renamed to **{new_path.name}**"

        elif action == "create_folder":
            folder = agent.create_folder(params["path"])
            log_operation("create_folder", str(folder))
            return f"✅ Folder created: **{folder.name}**"
        elif action == "create_file":
            file = agent.create_file(params["path"], params.get("content", ""))
            log_operation("create_file", str(file))
            return f"✅ File created: **{file.name}**"

        elif action == "append_to_file":
            file = agent.append_to_file(params["path"], params["content"])
            log_operation("append", str(file))
            return f"✅ Content appended to: **{Path(str(file)).name}**"

        elif action == "overwrite_file":
            file = agent.overwrite_file(params["path"], params["content"])
            log_operation("overwrite", str(file))
            return f"✅ File overwritten: **{Path(str(file)).name}**"

        elif action == "batch_operation":
            result = agent.batch_operation(
                folder_path=params["folder_path"],
                operation=params["operation"],
                extension=params.get("extension"),
                destination=params.get("destination"),
                confirmed=params.get("operation") != "delete",
            )
            if result.get("needs_confirmation"):
                st.session_state.pending_batch = {
                    "params": params,
                    "files": result["files"],
                    "count": result["count"],
                }
                names = "\n".join(f"- {Path(p).name}" for p in result["files"][:10])
                more = f"\n... and {result['count'] - 10} more" if result['count'] > 10 else ""
                return (
                    f"⚠️ **Confirm Batch Delete:** {result['count']} file(s) will be deleted:\n\n"
                    f"{names}{more}\n\nUse the confirmation buttons below."
                )
            log_operation("batch_" + params["operation"], params["folder_path"])
            return f"✅ {result['message']}"

        elif action == "find_files_advanced":
            files = agent.find_files_advanced(
                folder_path=params.get("folder_path", str(DEFAULT_SANDBOX)),
                extension=params.get("extension"),
                min_size_kb=params.get("min_size_kb"),
                max_size_kb=params.get("max_size_kb"),
                modified_within_days=params.get("modified_within_days"),
                name_contains=params.get("name_contains"),
            )
            if not files:
                return "🔍 No files found matching your criteria."
            names = "\n".join(f"{'📁' if Path(p).is_dir() else '📄'} {Path(p).name}" for p in files[:15])
            more = f"\n... and {len(files) - 15} more" if len(files) > 15 else ""
            return f"🔍 **Found {len(files)} file(s):**\n\n{names}{more}"
        elif action == "smart_rename":
            from rag.reader import FileReader
            import anthropic
            from config import ANTHROPIC_API_KEY, CLAUDE_MODEL

            path = params.get("path", "")

            # Read file content
            try:
                reader = FileReader()
                result = reader.read(path)
                content = result.get("text", "")
            except Exception:
                content = ""

            # Ask Claude for a name
            if content:
                try:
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
                    suggested_name = Path(path).stem
            else:
                suggested_name = Path(path).stem

            # Rename
            try:
                new_path = agent.smart_rename(path, suggested_name)
                log_operation("smart_rename", path, str(new_path))
                return (
                    f"✅ **Smart Rename Complete:**\n\n"
                    f"- **Before:** `{Path(path).name}`\n"
                    f"- **After:** `{new_path.name}`\n"
                    f"- **Suggested by:** Claude AI"
                )
            except Exception as e:
                return f"❌ Smart rename failed: {e}"

        elif action == "get_file_info":
            info = agent.get_file_info(params["path"])
            return (
                f"📄 **{info['name']}**\n\n"
                f"- Size: `{info['size_kb']} KB`\n"
                f"- Type: `{info['extension']}`\n"
                f"- Location: `{info['parent']}`"
            )

        elif action == "search_content":
            if not st.session_state.index_ready:
                return "⚠️ No files indexed yet. Please index a folder first using the sidebar."
            query = params.get("query", "")
            result = st.session_state.retriever.ask(query)
            sources = ", ".join(f"`{s}`" for s in result["sources"]) or "unknown"
            return (
                f"🔍 **Answer:**\n\n{result['answer']}\n\n"
                f"📎 **Sources:** {sources}\n"
                f"📊 Chunks used: {result['chunks_used']}"
            )

        elif action == "error":
            return f"❌ **Error:** {message}"

        else:
            return f"🤔 {message or 'I could not understand that request. Please try again.'}"

    except Exception as e:
        return f"❌ **Error during {action}:** {str(e)}"


# ============================================================
# Sidebar
# ============================================================
# ============================================================
# Sidebar
# ============================================================
def render_sidebar():
    with st.sidebar:
        # Header
        st.markdown(f"""
        <div style='text-align:center; padding: 10px 0'>
            <span style='font-size:40px'>🗂️</span>
            <h2 style='color:#818cf8; margin:0'>{APP_NAME}</h2>
            <p style='color:#6b7280; font-size:12px'>v{VERSION}</p>
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # Sandbox path
        st.markdown("#### 📁 Sandbox Folder")
        st.code(str(DEFAULT_SANDBOX), language=None)

        st.divider()

        # RAG indexing
        st.markdown("#### 🔍 Index Files for RAG")
        if st.button("📂 Index Sandbox Folder", use_container_width=True):
            with st.spinner("Reading and indexing files..."):
                try:
                    reader = FileReader()
                    results = reader.read_folder(DEFAULT_SANDBOX)
                    successful = [r for r in results if r["success"]]
                    if not successful:
                        st.warning("No supported files found in sandbox.")
                    else:
                        indexer = st.session_state.indexer
                        indexer.index_documents(results)
                        indexer.build_index()
                        indexer.save()
                        retriever = Retriever(indexer)
                        st.session_state.retriever = retriever
                        st.session_state.index_ready = True
                        st.success(f"✅ Indexed {len(successful)} files!")
                except Exception as e:
                    st.error(f"Indexing failed: {e}")

        if st.session_state.index_ready:
            stats = st.session_state.indexer.get_stats()
            st.markdown(f"""
            <span class='badge-green'>● Index Ready</span>
            <p style='font-size:12px; color:#6b7280; margin-top:6px'>
            {stats['total_chunks']} chunks · {stats['total_documents']} files
            </p>
            """, unsafe_allow_html=True)
        else:
            st.markdown("<span class='badge-red'>● Not Indexed</span>", unsafe_allow_html=True)

        st.divider()

        # Supported types
        st.markdown("#### 📋 Supported Types")
        st.markdown(" ".join(f"`{ext}`" for ext in SUPPORTED_EXTENSIONS))

        st.divider()

        # Operation log
        st.markdown("#### 🕓 Operation Log")
        if st.session_state.op_log:
            for entry in reversed(st.session_state.op_log[-8:]):
                st.markdown(f"<div class='log-entry'>{entry}</div>", unsafe_allow_html=True)
        else:
            st.markdown(
                "<p style='color:#6b7280; font-size:12px'>No operations yet.</p>",
                unsafe_allow_html=True
            )

        st.divider()

        # Operation history (undo)
        st.markdown("#### ↩️ Operation History")
        history = st.session_state.undo_manager.get_history()

        if not history:
            st.markdown(
                "<p style='color:#6b7280; font-size:12px'>No operations yet.</p>",
                unsafe_allow_html=True
            )
        else:
            for record in history:
                icons = {
                    "rename": "✏️", "move": "🔀", "copy": "📋",
                    "create": "📄", "delete": "🗑️",
                }
                icon = icons.get(record["operation"], "⚡")
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(
                        f"<div style='background:#12151f; border-left:3px solid #4f46e5; "
                        f"padding:4px 8px; border-radius:0 6px 6px 0; font-size:11px; "
                        f"font-family:monospace; color:#e5e7eb'>"
                        f"{icon} {record['description']}<br>"
                        f"<span style='color:#6b7280'>{record['timestamp']}</span>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                with col2:
                    if st.button("↩️", key=f"undo_{record['id']}", help="Undo this operation"):
                        result = st.session_state.undo_manager.undo(record["id"])
                        if result["success"]:
                            # Reload indexer from disk to sync UI with new index
                            try:
                                from rag.indexer import Indexer as _Indexer
                                from rag.retriever import Retriever as _Retriever
                                from config import FAISS_INDEX_PATH
                                new_indexer = _Indexer()
                                if new_indexer.load(FAISS_INDEX_PATH):
                                    st.session_state.indexer = new_indexer
                                    st.session_state.retriever = _Retriever(new_indexer)
                                    st.session_state.index_ready = True
                            except Exception:
                                pass
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": f"↩️ **Undo successful:** {result['message']}"
                            })
                        else:
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": f"❌ **Undo failed:** {result['message']}"
                            })
                        st.rerun()

            if st.button("🗑️ Clear History", key="clear_undo_history", use_container_width=True):
                st.session_state.undo_manager.clear_history()
                st.rerun()

        st.divider()

        # Clear chat
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.orchestrator.reset()
            st.session_state.active_plan = None
            st.session_state.pending_delete = None
            st.session_state.pending_batch = None
            st.rerun()
# ============================================================
# Plan confirmation handler (multi-step)
# ============================================================
def handle_plan_confirmation():
    plan = st.session_state.active_plan
    if not plan or not plan.get("paused_state"):
        return

    paused_state = plan["paused_state"]
    pending_step = paused_state["pending_step"]
    tool = pending_step.get("tool", "?")

    try:
        resolved = st.session_state.plan_executor._resolve_value(
            pending_step.get("params", {}),
            paused_state["context"],
        )
    except Exception:
        resolved = pending_step.get("params", {})

    target = resolved.get("path") or resolved.get("source") or "?"

    st.markdown(
        f"⚠️ **Confirm step:** `{tool}` on **`{Path(str(target)).name}`**?",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Yes, continue", type="primary", key="plan_confirm"):
            new_state = st.session_state.plan_executor.resume_plan(
                steps=plan["steps"],
                paused_state=paused_state,
                confirmed=True,
                log_fn=log_operation,
            )
            response = format_plan_result(plan["steps"], new_state)
            st.session_state.messages.append({"role": "assistant", "content": response})

            if new_state["status"] == "needs_confirmation":
                plan["paused_state"] = new_state
            else:
                st.session_state.active_plan = None
            st.rerun()

    with col2:
        if st.button("❌ Skip this step", key="plan_skip"):
            new_state = st.session_state.plan_executor.resume_plan(
                steps=plan["steps"],
                paused_state=paused_state,
                confirmed=False,
                log_fn=log_operation,
            )
            response = format_plan_result(plan["steps"], new_state)
            st.session_state.messages.append({"role": "assistant", "content": response})

            if new_state["status"] == "needs_confirmation":
                plan["paused_state"] = new_state
            else:
                st.session_state.active_plan = None
            st.rerun()


# ============================================================
# Single-action delete confirmation handler (existing)
# ============================================================
def handle_single_delete_confirmation():
    if not st.session_state.pending_delete:
        return

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Yes, Delete", type="primary", key="single_delete_yes"):
            try:
                path = st.session_state.pending_delete
                st.session_state.file_agent.delete_file(path, confirmed=True)
                log_operation("delete", path)
                response = f"🗑️ Deleted **{Path(path).name}** successfully."
            except Exception as e:
                response = f"❌ Delete failed: {e}"
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.pending_delete = None
            st.rerun()
    with col2:
        if st.button("❌ Cancel", key="single_delete_cancel"):
            st.session_state.messages.append({
                "role": "assistant",
                "content": "🚫 Delete cancelled."
            })
            st.session_state.pending_delete = None
            st.rerun()

def handle_batch_delete_confirmation():
    if not st.session_state.pending_batch:
        return

    batch = st.session_state.pending_batch
    st.markdown(
        f"⚠️ **Confirm deleting {batch['count']} file(s)?**",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ Yes, Delete All", type="primary", key="batch_delete_yes"):
            try:
                result = st.session_state.file_agent.batch_operation(
                    folder_path=batch["params"]["folder_path"],
                    operation="delete",
                    extension=batch["params"].get("extension"),
                    confirmed=True,
                )
                log_operation("batch_delete", batch["params"]["folder_path"])
                response = f"🗑️ Deleted **{result['count']}** file(s) successfully."
            except Exception as e:
                response = f"❌ Batch delete failed: {e}"
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.session_state.pending_batch = None
            st.rerun()
    with col2:
        if st.button("❌ Cancel", key="batch_delete_cancel"):
            st.session_state.messages.append({
                "role": "assistant",
                "content": "🚫 Batch delete cancelled."
            })
            st.session_state.pending_batch = None
            st.rerun()

# ============================================================
# Main chat area
# ============================================================
def render_chat():
    st.markdown(f"""
    <p class='main-header'>🗂️ {APP_NAME}</p>
    <p class='sub-header'>AI-powered file manager · Powered by Claude API</p>
    """, unsafe_allow_html=True)

    st.divider()

    if not st.session_state.messages:
        st.markdown("""
        <div style='text-align:center; padding: 40px 20px; color:#6b7280'>
            <span style='font-size:48px'>👋</span>
            <h3 style='color:#818cf8'>Welcome to AI-FileFlow!</h3>
            <p>Try commands like:</p>
            <p>📂 <i>"Show me what's in my sandbox folder"</i></p>
            <p>📁 <i>"Create a folder called Projects"</i></p>
            <p>🔍 <i>"Find the file that mentions invoices and delete it"</i></p>
            <p>❓ <i>"Search for the report, then copy it to Backup"</i></p>
        </div>
        """, unsafe_allow_html=True)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    # Show plan-level confirmation (multi-step)
    handle_plan_confirmation()

    # Show single-action delete confirmation
    handle_single_delete_confirmation()
    handle_batch_delete_confirmation()

    if prompt := st.chat_input("Type a command or ask a question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                action_result = st.session_state.orchestrator.process(prompt)
                response = execute_action(action_result)
            st.markdown(response, unsafe_allow_html=True)

            # Show before/after visualization
            if action_result.get("action") == "multi_step":
                plan_results = st.session_state.get("_last_plan_results", [])
                for r in plan_results:
                    if "before_items" in r and "after_items" in r:
                        from ui.visualizer import render_before_after
                        render_before_after(
                            r["before_items"],
                            r["after_items"],
                            Path(str(DEFAULT_SANDBOX)).name
                        )


        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun()


# ============================================================
# Main entry point
# ============================================================
def main():
    init_session()
    render_sidebar()
    render_chat()


if __name__ == "__main__":
    main()