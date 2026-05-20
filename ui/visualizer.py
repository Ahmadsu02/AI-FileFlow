"""
ui/visualizer.py - Visual components for AI-FileFlow
Shows file tree, operation history, and folder structure changes.
"""

import streamlit as st
from pathlib import Path
from datetime import datetime
import sys

sys.path.append(str(Path(__file__).parent.parent))

from config import SUPPORTED_EXTENSIONS


# ============================================================
# File tree renderer
# ============================================================
def render_file_tree(folder_path, max_depth: int = 3, _depth: int = 0):
    """
    Renders a visual file tree for a given folder.
    """
    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        st.markdown(
            "<p style='color:#ef4444; font-size:13px'>⚠️ Folder not found.</p>",
            unsafe_allow_html=True
        )
        return

    if _depth > max_depth:
        return

    try:
        items = sorted(folder.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
    except PermissionError:
        st.markdown(
            "<p style='color:#f59e0b; font-size:12px'>🔒 Permission denied.</p>",
            unsafe_allow_html=True
        )
        return

    for item in items:
        indent = "&nbsp;" * (_depth * 6)
        size_str = ""
        color = "#a5b4fc"  # folder color

        if item.is_file():
            size_kb = round(item.stat().st_size / 1024, 1)
            size_str = f"<span style='color:#4b5563; font-size:11px'> ({size_kb} KB)</span>"
            ext = item.suffix.lower()

            # Color by file type
            if ext == ".pdf":
                color = "#f87171"
                icon = "📕"
            elif ext == ".docx":
                color = "#60a5fa"
                icon = "📘"
            elif ext in [".txt", ".md"]:
                color = "#86efac"
                icon = "📄"
            elif ext in [".py", ".js", ".ts"]:
                color = "#fbbf24"
                icon = "💻"
            elif ext in [".png", ".jpg", ".jpeg"]:
                color = "#e879f9"
                icon = "🖼️"
            else:
                color = "#9ca3af"
                icon = "📎"

        else:
            icon = "📁"
            color = "#a5b4fc"

        st.markdown(
            f"<div style='font-family:monospace; font-size:13px; line-height:1.8'>"
            f"{indent}{icon} "
            f"<span style='color:{color}'>{item.name}</span>"
            f"{size_str}"
            f"</div>",
            unsafe_allow_html=True
        )

        # Recurse into subdirectories
        if item.is_dir():
            render_file_tree(item, max_depth, _depth + 1)


# ============================================================
# Folder stats card
# ============================================================
def render_folder_stats(folder_path):
    """
    Shows summary statistics for a folder:
    total files, total size, file type breakdown.
    """
    folder = Path(folder_path)

    if not folder.exists():
        return

    all_files = [f for f in folder.rglob("*") if f.is_file()]
    total_size_kb = sum(f.stat().st_size for f in all_files) / 1024

    # Count by extension
    ext_counts = {}
    for f in all_files:
        ext = f.suffix.lower() or "other"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1

    # Display metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📄 Total Files", len(all_files))
    with col2:
        st.metric("💾 Total Size", f"{total_size_kb:.1f} KB")
    with col3:
        st.metric("📂 Subfolders", sum(1 for f in folder.iterdir() if f.is_dir()))

    # File type breakdown
    if ext_counts:
        st.markdown("**File types:**")
        for ext, count in sorted(ext_counts.items(), key=lambda x: -x[1]):
            bar_width = int((count / len(all_files)) * 100)
            st.markdown(
                f"<div style='margin:3px 0'>"
                f"<span style='color:#a5b4fc; font-size:13px; width:60px; display:inline-block'>{ext}</span>"
                f"<span style='background:#4f46e5; display:inline-block; "
                f"width:{bar_width}px; height:10px; border-radius:4px; vertical-align:middle'></span>"
                f"<span style='color:#6b7280; font-size:12px; margin-left:6px'>{count} file(s)</span>"
                f"</div>",
                unsafe_allow_html=True
            )


# ============================================================
# Operation log visualizer
# ============================================================
def render_operation_log(log: list):
    """
    Renders the operation log with icons and timestamps.
    """
    if not log:
        st.markdown(
            "<p style='color:#6b7280; font-size:13px'>No operations yet.</p>",
            unsafe_allow_html=True
        )
        return

    op_icons = {
        "MOVE":          ("🔀", "#818cf8"),
        "COPY":          ("📋", "#60a5fa"),
        "DELETE":        ("🗑️", "#f87171"),
        "RENAME":        ("✏️", "#fbbf24"),
        "CREATE_FOLDER": ("📁", "#86efac"),
        "LIST":          ("👁️", "#9ca3af"),
        "INDEX":         ("🔍", "#a78bfa"),
    }

    for entry in reversed(log):
        op = entry.split("]")[0].replace("[", "").strip()
        icon, color = op_icons.get(op, ("⚡", "#9ca3af"))
        detail = entry.split("]")[-1].strip() if "]" in entry else entry

        st.markdown(
            f"<div style='"
            f"background:#12151f; border-left:3px solid {color}; "
            f"padding:6px 12px; margin:3px 0; border-radius:0 8px 8px 0; "
            f"font-size:13px; font-family:monospace'>"
            f"{icon} <span style='color:{color}'>[{op}]</span> "
            f"<span style='color:#e5e7eb'>{detail}</span>"
            f"</div>",
            unsafe_allow_html=True
        )


# ============================================================
# Before / After comparison
# ============================================================
def render_before_after(before_items: list, after_items: list, folder_name: str):
    """
    Shows a side-by-side before/after view of folder contents.
    """
    st.markdown(f"#### 🔄 Changes in **{folder_name}**")

    col1, col2 = st.columns(2)

    before_names = {i.name for i in before_items}
    after_names  = {i.name for i in after_items}

    added   = after_names  - before_names
    removed = before_names - after_names
    kept    = before_names & after_names

    with col1:
        st.markdown("**Before:**")
        for name in sorted(before_names):
            color = "#f87171" if name in removed else "#9ca3af"
            icon  = "📄" if "." in name else "📁"
            st.markdown(
                f"<div style='color:{color}; font-size:13px; font-family:monospace'>"
                f"{icon} {name}</div>",
                unsafe_allow_html=True
            )

    with col2:
        st.markdown("**After:**")
        for name in sorted(after_names):
            color = "#86efac" if name in added else "#9ca3af"
            icon  = "📄" if "." in name else "📁"
            st.markdown(
                f"<div style='color:{color}; font-size:13px; font-family:monospace'>"
                f"{icon} {name}</div>",
                unsafe_allow_html=True
            )

    # Summary
    st.markdown(
        f"<p style='font-size:12px; color:#6b7280; margin-top:8px'>"
        f"🟢 Added: {len(added)} &nbsp;|&nbsp; "
        f"🔴 Removed: {len(removed)} &nbsp;|&nbsp; "
        f"⚪ Unchanged: {len(kept)}"
        f"</p>",
        unsafe_allow_html=True
    )


# ============================================================
# RAG sources display
# ============================================================
def render_rag_sources(sources: list, chunks_used: int):
    """
    Shows which files were used to answer a RAG query.
    """
    if not sources:
        return

    st.markdown(
        f"<div style='background:#1e2130; border:1px solid #2d2f3e; "
        f"border-radius:8px; padding:10px 14px; margin-top:8px'>"
        f"<p style='color:#818cf8; font-size:12px; margin:0 0 6px 0'>"
        f"🔍 Answer based on {chunks_used} chunk(s) from:</p>",
        unsafe_allow_html=True
    )
    for src in sources:
        st.markdown(
            f"<p style='color:#86efac; font-size:13px; margin:2px 0; font-family:monospace'>"
            f"📄 {src}</p>",
            unsafe_allow_html=True
        )
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# Direct test / preview
# ============================================================
if __name__ == "__main__":
    from config import DEFAULT_SANDBOX, ensure_sandbox_exists

    st.set_page_config(page_title="Visualizer Test", layout="wide")

    ensure_sandbox_exists()

    st.title("🗂️ Visualizer Test")

    st.subheader("📁 File Tree")
    render_file_tree(DEFAULT_SANDBOX)

    st.subheader("📊 Folder Stats")
    render_folder_stats(DEFAULT_SANDBOX)

    st.subheader("🕓 Operation Log")
    sample_log = [
        "[MOVE] document.pdf → Projects/document.pdf",
        "[COPY] notes.txt → Backup/notes.txt",
        "[DELETE] old_file.txt",
        "[CREATE_FOLDER] Projects",
    ]
    render_operation_log(sample_log)

    st.subheader("🔍 RAG Sources")
    render_rag_sources(["invoice_2024.pdf", "notes.txt"], chunks_used=3)