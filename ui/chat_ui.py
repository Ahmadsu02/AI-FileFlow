"""
ui/chat_ui.py - AI-FileFlow UI
Redesigned with intro page, animations, glowing effects, file tree sidebar, quick actions.
"""

import streamlit as st
import sys
from pathlib import Path
import logging
logging.getLogger("transformers").setLevel(logging.ERROR)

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
# Page config
# ============================================================
st.set_page_config(
    page_title=APP_NAME,
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CSS + Animations
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, .stApp { background-color: #080c14 !important; color: #e2e8f0; font-family: 'Inter', sans-serif; }
[data-testid="stSidebar"] { background: #0d1117 !important; border-right: 1px solid #1e2a3a !important; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #2d3a4a; border-radius: 3px; }

#particles-canvas {
    position: fixed; top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none; z-index: 0; opacity: 0.4;
}

.intro-wrapper {
    position: relative; z-index: 1;
    min-height: 90vh; display: flex; align-items: center;
    justify-content: center; flex-direction: column;
    gap: 40px; padding: 40px 20px;
}
.intro-logo {
    font-size: 72px;
    filter: drop-shadow(0 0 30px #6366f1aa);
    animation: pulse-glow 3s ease-in-out infinite;
}
@keyframes pulse-glow {
    0%, 100% { filter: drop-shadow(0 0 20px #6366f1aa); }
    50%       { filter: drop-shadow(0 0 50px #818cf8cc); }
}
.intro-title {
    font-size: 56px; font-weight: 700; text-align: center;
    background: linear-gradient(135deg, #818cf8, #a78bfa, #60a5fa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: fade-in-up 0.8s ease both;
}
.intro-subtitle {
    font-size: 18px; color: #64748b; text-align: center;
    animation: fade-in-up 0.8s 0.2s ease both;
}
@keyframes fade-in-up {
    from { opacity: 0; transform: translateY(20px); }
    to   { opacity: 1; transform: translateY(0); }
}

.bubbles-row {
    display: flex; flex-wrap: wrap; gap: 12px;
    justify-content: center; max-width: 720px;
    animation: fade-in-up 0.8s 0.4s ease both;
}
.bubble {
    background: #0d1f35; border: 1px solid #1e3a5f;
    border-radius: 24px; padding: 10px 20px;
    font-size: 13px; color: #93c5fd;
    white-space: nowrap; transition: all 0.25s ease;
}
.bubble:hover {
    background: #1e3a5f; border-color: #60a5fa;
    box-shadow: 0 0 18px #3b82f640; transform: translateY(-2px);
}

.chat-header {
    display: flex; align-items: center; gap: 12px;
    padding: 16px 0 8px 0; border-bottom: 1px solid #1e2a3a; margin-bottom: 16px;
}
.chat-title {
    font-size: 22px; font-weight: 700;
    background: linear-gradient(135deg, #818cf8, #60a5fa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.chat-badge     { background:#0f2a1f; color:#34d399; border:1px solid #064e3b; border-radius:20px; padding:3px 10px; font-size:11px; font-weight:600; }
.chat-badge-off { background:#2a0f0f; color:#f87171; border:1px solid #7f1d1d; border-radius:20px; padding:3px 10px; font-size:11px; font-weight:600; }

[data-testid="stChatMessage"] {
    background: #0d1520 !important; border: 1px solid #1e2a3a !important;
    border-radius: 16px !important; padding: 14px 18px !important;
    margin-bottom: 10px !important; animation: msg-in 0.3s ease;
    box-shadow: 0 2px 12px #00000030;
}
@keyframes msg-in {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

[data-testid="stChatInput"] textarea {
    background: #0d1520 !important; border: 1px solid #2d3a4a !important;
    border-radius: 14px !important; color: #e2e8f0 !important;
    transition: border-color 0.3s, box-shadow 0.3s !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px #6366f120, 0 0 20px #6366f130 !important;
}

.plan-step { background:#0d1520; border:1px solid #1e2a3a; border-radius:10px; padding:10px 14px; margin:5px 0; font-size:13px; }
.plan-step-done    { border-left:3px solid #10b981; }
.plan-step-pending { border-left:3px solid #f59e0b; }
.plan-step-future  { border-left:3px solid #334155; opacity:0.6; }

.stButton > button {
    background: #0d1a2a !important; color: #94a3b8 !important;
    border: 1px solid #1e2a3a !important; border-radius: 10px !important;
    font-size: 12px !important; font-weight: 500 !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: #1e2a3a !important; color: #e2e8f0 !important;
    border-color: #6366f1 !important; box-shadow: 0 0 12px #6366f130 !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
    color: white !important; border-color: #6366f1 !important;
    box-shadow: 0 0 20px #6366f150 !important;
}

.sidebar-title { font-size:11px; font-weight:600; letter-spacing:0.08em; color:#475569; text-transform:uppercase; margin:16px 0 8px 0; }
.file-tree-item {
    display:flex; align-items:center; gap:6px; padding:4px 8px; border-radius:8px;
    font-size:12px; font-family:'JetBrains Mono',monospace; color:#94a3b8; transition:background 0.15s;
}
.file-tree-item:hover { background:#0d1a2a; color:#e2e8f0; }
.ft-folder { color:#a78bfa; } .ft-pdf { color:#f87171; }
.ft-docx   { color:#60a5fa; } .ft-txt  { color:#86efac; } .ft-other { color:#64748b; }

.log-entry {
    background:#0a0f1a; border-left:2px solid #4f46e5; padding:5px 10px; margin:3px 0;
    border-radius:0 6px 6px 0; font-size:11px; font-family:'JetBrains Mono',monospace; color:#94a3b8;
}
.badge-on  { background:#0f2a1f; color:#34d399; border:1px solid #064e3b; border-radius:20px; padding:3px 12px; font-size:12px; font-weight:600; }
.badge-off { background:#2a0f0f; color:#f87171; border:1px solid #7f1d1d; border-radius:20px; padding:3px 12px; font-size:12px; font-weight:600; }

.welcome-empty { text-align:center; padding:60px 20px; color:#475569; animation:fade-in-up 0.6s ease; }
.welcome-empty h3 { color:#818cf8; font-size:20px; margin-bottom:8px; }
.welcome-empty p  { font-size:14px; margin:4px 0; }
</style>

<canvas id="particles-canvas"></canvas>
<script>
(function() {
    const canvas = document.getElementById('particles-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let W = window.innerWidth, H = window.innerHeight;
    canvas.width = W; canvas.height = H;
    window.addEventListener('resize', () => { W = canvas.width = window.innerWidth; H = canvas.height = window.innerHeight; });
    const pts = Array.from({length:55}, () => ({
        x:Math.random()*W, y:Math.random()*H,
        vx:(Math.random()-0.5)*0.4, vy:(Math.random()-0.5)*0.4,
        r:Math.random()*1.5+0.5
    }));
    function draw() {
        ctx.clearRect(0,0,W,H);
        pts.forEach(p => {
            p.x+=p.vx; p.y+=p.vy;
            if(p.x<0||p.x>W) p.vx*=-1;
            if(p.y<0||p.y>H) p.vy*=-1;
            ctx.beginPath(); ctx.arc(p.x,p.y,p.r,0,Math.PI*2);
            ctx.fillStyle='#6366f1'; ctx.fill();
        });
        pts.forEach((a,i) => pts.slice(i+1).forEach(b => {
            const d=Math.hypot(a.x-b.x,a.y-b.y);
            if(d<120){
                ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y);
                ctx.strokeStyle=`rgba(99,102,241,${0.15*(1-d/120)})`; ctx.lineWidth=0.5; ctx.stroke();
            }
        }));
        requestAnimationFrame(draw);
    }
    draw();
})();
</script>
""", unsafe_allow_html=True)


# ============================================================
# Session state
# ============================================================
def init_session():
    defaults = {
        "page": "intro", "messages": [], "pending_delete": None,
        "pending_batch": None, "op_log": [], "active_plan": None,
        "index_ready": False, "retriever": None, "quick_prompt": None,
        "undo_to_target": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "sandbox" not in st.session_state:
        ensure_sandbox_exists()
        st.session_state.sandbox = Sandbox()
    if "file_agent" not in st.session_state:
        st.session_state.file_agent = FileAgent(st.session_state.sandbox)
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = Orchestrator(DEFAULT_SANDBOX)
    if "indexer" not in st.session_state:
        st.session_state.indexer = Indexer()
    if "undo_manager" not in st.session_state:
        st.session_state.undo_manager = st.session_state.file_agent.undo_manager
        st.session_state.undo_manager.retriever_provider = lambda: st.session_state.retriever
    if "plan_executor" not in st.session_state:
        st.session_state.plan_executor = PlanExecutor(
            file_agent=st.session_state.file_agent,
            retriever_provider=lambda: st.session_state.retriever,
        )

    # --- Auto-index on first launch ---
    if not st.session_state.get("_auto_indexed", False):
        st.session_state._auto_indexed = True
        from config import FAISS_INDEX_PATH
        idx = st.session_state.indexer
        try:
            if idx.load(FAISS_INDEX_PATH):
                st.session_state.retriever = Retriever(idx)
                st.session_state.index_ready = True
                print("[*] Loaded existing index from disk.")
            else:
                reader = FileReader()
                results = reader.read_folder(DEFAULT_SANDBOX)
                successful = [r for r in results if r["success"]]
                if successful:
                    idx.index_documents(results)
                    idx.build_index()
                    idx.save()
                    st.session_state.retriever = Retriever(idx)
                    st.session_state.index_ready = True
                    print(f"[*] Built initial index: {len(successful)} file(s).")
        except Exception as e:
            print(f"[!] Auto-index failed (non-fatal): {e}")


# ============================================================
# Intro page
# ============================================================
def render_intro():
    bubbles = [
        "📂 List my files", "🔍 Find invoice file", "📄 Convert PDF to Word",
        "✏️ Smart rename files", "🗑️ Delete old TXTs",
        "📁 Create backup folder", "🔎 Search file content", "↩️ Undo last action",
    ]
    st.markdown(
        f"<div class='intro-wrapper'>"
        f"<div class='intro-logo'>🗂️</div>"
        f"<div><div class='intro-title'>{APP_NAME}</div>"
        f"<div class='intro-subtitle'>AI-powered file manager &nbsp;·&nbsp; Powered by Claude</div></div>"
        f"<div class='bubbles-row'>{''.join(f'<div class=bubble>{b}</div>' for b in bubbles)}</div>"
        f"</div>",
        unsafe_allow_html=True
    )
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        if st.button("🚀  Get Started", use_container_width=True, type="primary"):
            st.session_state.page = "chat"
            st.rerun()


# ============================================================
# File tree in sidebar
# ============================================================
def render_file_tree_sidebar():
    ext_map = {".pdf":("📕","ft-pdf"), ".docx":("📘","ft-docx"),
               ".txt":("📄","ft-txt"), ".md":("📄","ft-txt")}
    try:
        items = sorted(DEFAULT_SANDBOX.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
    except Exception:
        return
    lines = []
    for item in items:
        if item.name.startswith("."): continue
        if item.is_dir():
            lines.append(f"<div class='file-tree-item'><span class='ft-folder'>📁</span> {item.name}/</div>")
        else:
            icon, cls = ext_map.get(item.suffix.lower(), ("📎","ft-other"))
            kb = round(item.stat().st_size/1024, 1)
            lines.append(
                f"<div class='file-tree-item'><span class='{cls}'>{icon}</span> {item.name}"
                f"<span style='margin-left:auto;color:#334155;font-size:10px'>{kb}KB</span></div>"
            )
    st.markdown("".join(lines) or "<div style='font-size:11px;color:#334155'>Empty folder.</div>",
                unsafe_allow_html=True)


# ============================================================
# Sidebar
# ============================================================
def render_sidebar():
    with st.sidebar:
        st.markdown(
            f"<div style='text-align:center;padding:16px 0 8px 0'>"
            f"<span style='font-size:36px;filter:drop-shadow(0 0 12px #6366f1aa)'>🗂️</span>"
            f"<div style='font-size:16px;font-weight:700;color:#818cf8;margin-top:4px'>{APP_NAME}</div>"
            f"<div style='font-size:11px;color:#334155'>v{VERSION}</div></div>",
            unsafe_allow_html=True
        )
        if st.session_state.page == "chat":
            if st.button("← Home", use_container_width=True):
                st.session_state.page = "intro"; st.rerun()

        st.divider()

        st.markdown("<div class='sidebar-title'>📁 Sandbox Files</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:10px;color:#334155;margin-bottom:6px;word-break:break-all'>{DEFAULT_SANDBOX}</div>", unsafe_allow_html=True)
        render_file_tree_sidebar()
        if st.button("🔄 Refresh tree", use_container_width=True): st.rerun()

        st.divider()

        st.markdown("<div class='sidebar-title'>🔍 RAG Index</div>", unsafe_allow_html=True)
        if st.button("⚡ Index Files", use_container_width=True):
            with st.spinner("Indexing..."):
                try:
                    reader = FileReader()
                    results = reader.read_folder(DEFAULT_SANDBOX)
                    successful = [r for r in results if r["success"]]
                    if not successful:
                        st.warning("No supported files found.")
                    else:
                        idx = st.session_state.indexer
                        idx.index_documents(results); idx.build_index(); idx.save()
                        st.session_state.retriever = Retriever(idx)
                        st.session_state.index_ready = True
                        st.success(f"✅ {len(successful)} files indexed!")
                except Exception as e:
                    st.error(f"Failed: {e}")

        if st.session_state.index_ready:
            stats = st.session_state.indexer.get_stats()
            st.markdown(f"<span class='badge-on'>● Index Ready</span>"
                        f"<div style='font-size:11px;color:#475569;margin-top:4px'>"
                        f"{stats['total_chunks']} chunks · {stats['total_documents']} files</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown("<span class='badge-off'>● Not Indexed</span>", unsafe_allow_html=True)

        st.divider()

        st.markdown("<div class='sidebar-title'>🕓 Recent Operations</div>", unsafe_allow_html=True)
        if st.session_state.op_log:
            for e in reversed(st.session_state.op_log[-6:]):
                st.markdown(f"<div class='log-entry'>{e}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='font-size:11px;color:#334155'>No operations yet.</div>", unsafe_allow_html=True)

        st.divider()

        st.markdown("<div class='sidebar-title'>↩️ Undo History</div>", unsafe_allow_html=True)
        history = st.session_state.undo_manager.get_history()  # newest first
        if not history:
            st.markdown("<div style='font-size:11px;color:#334155'>Nothing to undo.</div>", unsafe_allow_html=True)
        else:
            icons = {"rename": "✏️", "move": "🔀", "copy": "📋", "create": "📄", "delete": "🗑️"}
            for i, record in enumerate(history):
                icon = icons.get(record["operation"], "⚡")
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.markdown(f"<div class='log-entry'>{icon} {record['description']}<br>"
                                f"<span style='color:#334155'>{record['timestamp']}</span></div>",
                                unsafe_allow_html=True)
                with c2:
                    if st.button("⏪", key=f"undoto_{record['id']}", help="Undo everything up to and including this"):
                        st.session_state.undo_to_target = record["id"]
                        st.rerun()

            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.undo_manager.clear_history();
                st.rerun()

        # --- Undo-to confirmation ---
        target_id = st.session_state.get("undo_to_target")
        if target_id:
            target_index = next((i for i, r in enumerate(history) if r["id"] == target_id), None)
            if target_index is None:
                st.session_state.undo_to_target = None
            else:
                count = target_index + 1
                st.warning(f"⏪ This will undo **{count}** operation(s), back to: "
                           f"*{history[target_index]['description']}*")
                cc1, cc2 = st.columns(2)
                with cc1:
                    if st.button("✅ Confirm", key="confirm_undo_to", type="primary", use_container_width=True):
                        res = st.session_state.undo_manager.undo_to(target_id)
                        msg = f"⏪ **Undo to here:** {res['message']}"
                        if res["failed"]:
                            msg += "\n\n**Failed:**\n" + "\n".join(
                                f"- {f['description']}: {f['message']}" for f in res["failed"])
                        st.session_state.messages.append({"role": "assistant", "content": msg})
                        st.session_state.undo_to_target = None
                        st.rerun()
                with cc2:
                    if st.button("❌ Cancel", key="cancel_undo_to", use_container_width=True):
                        st.session_state.undo_to_target = None
                        st.rerun()

        st.divider()

        if st.session_state.page == "chat":
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.session_state.orchestrator.reset()
                st.session_state.active_plan = None
                st.session_state.pending_delete = None
                st.session_state.pending_batch = None
                st.rerun()


# ============================================================
# Format helpers
# ============================================================
def log_operation(op, source, dest=None):
    entry = f"[{op.upper()}] {Path(source).name if source else '-'}"
    if dest: entry += f" → {Path(dest).name}"
    st.session_state.op_log.append(entry)

def format_step(step, status="future"):
    icon = {"done":"✅","pending":"⏸️","future":"⬜"}.get(status,"⬜")
    ps = ", ".join(f"{k}={v}" for k,v in step.get("params",{}).items())
    if len(ps)>80: ps=ps[:77]+"..."
    conf = " 🔒" if step.get("requires_confirmation") else ""
    return (f"<div class='plan-step plan-step-{status}'>{icon} <b>{step.get('tool','?')}</b>{conf}<br>"
            f"<span style='color:#475569;font-size:11px;font-family:monospace'>{ps}</span></div>")

def render_plan_state(steps, completed=0, pending=None):
    lines = ["**📋 Plan:**"]
    for i,s in enumerate(steps):
        status = "done" if i<completed else ("pending" if i==pending else "future")
        lines.append(format_step(s,status))
    return "\n".join(lines)

def format_tool_result(tool, output):
    if tool=="list_folder":
        items=output.get("items",[])
        if not items: return "📂 Empty folder."
        names="\n".join(f"  - {Path(p).name}" for p in items[:20])
        more=f"\n  ... and {len(items)-20} more" if len(items)>20 else ""
        return f"📂 **{output.get('count',len(items))} item(s):**\n{names}{more}"
    if tool=="move_file":    return f"✅ Moved to `{output.get('path')}`"
    if tool=="copy_file":    return f"✅ Copied to `{output.get('path')}`"
    if tool=="delete_file":  return f"🗑️ Deleted: `{output.get('path')}`"
    if tool=="rename_file":  return f"✅ Renamed to `{Path(output.get('path','')).name}`"
    if tool=="create_folder":return f"✅ Folder created: `{output.get('path')}`"
    if tool=="get_file_info":
        return (f"📄 **{output.get('name')}**\n- Size: `{output.get('size_kb')} KB`\n"
                f"- Type: `{output.get('extension')}`\n- Location: `{output.get('parent')}`")
    if tool=="search_content":
        src=", ".join(f"`{s}`" for s in output.get("sources",[])) or "—"
        return f"🔍 **Answer:** {output.get('answer','')}\n\n📎 **Sources:** {src}\n📊 Chunks: {output.get('chunks_used',0)}"
    if tool=="create_file":     return f"✅ File created: `{output.get('path')}`"
    if tool=="append_to_file":  return f"✅ Appended to: `{Path(output.get('path','')).name}`"
    if tool=="overwrite_file":  return f"✅ Overwritten: `{Path(output.get('path','')).name}`"
    if tool=="batch_operation":
        files=output.get("files",[]); msg=output.get("message","")
        if not files: return f"📂 {msg}"
        names="\n".join(f"  - {Path(p).name}" for p in files[:10])
        more=f"\n  ... and {len(files)-10} more" if len(files)>10 else ""
        return f"✅ **{msg}**\n{names}{more}"
    if tool=="find_files_advanced":
        files=output.get("files",[]); msg=output.get("message","")
        if not files: return "🔍 No files found."
        names = "\n".join(f"📄 `{p}`" for p in files[:15])
        more=f"\n  ... and {len(files)-15} more" if len(files)>15 else ""
        return f"🔍 **{msg}**\n{names}{more}"
    if tool=="smart_rename":
        return (f"✅ Smart renamed:\n- **Before:** `{output.get('old_name')}`\n"
                f"- **After:** `{output.get('new_name')}`\n- **By:** {output.get('suggested_by')}")
    if tool=="convert_pdf":
        return f"✅ PDF → Word:\n- **From:** `{output.get('original')}`\n- **To:** `{output.get('output')}`"
    if tool=="preview_file":
        note = f"\n\n*... (showing first 2000 of {output.get('total_chars')} chars)*" if output.get("truncated") else ""
        return f"📄 **{output.get('name')}**\n\n```\n{output.get('content','')}\n```{note}"
    if tool == "generate_readme":
        return f"✅ README.md generated for `{output.get('folder')}`\n- **Path:** `{output.get('path')}`"
    return f"✅ {tool} completed."

def format_plan_result(steps, state):
    parts=[render_plan_state(steps, len(state.get("results",[])), state.get("pending_step_index"))]
    if state.get("results"):
        parts.append("\n**Results:**\n")
        for r in state["results"]:
            parts.append(format_tool_result(r["tool"], r["output"] if isinstance(r["output"],dict) else {}))
            parts.append("")
    if state["status"]=="needs_confirmation": parts.append("\n⚠️ **Confirmation needed.** Use the buttons below.")
    elif state["status"]=="failed": parts.append(f"\n❌ **Plan failed:** {state.get('error','unknown')}")
    else: parts.append("\n🎉 **Plan completed.**")
    return "\n".join(parts)

# ============================================================
# Incremental index helpers for single actions from the UI
# ============================================================
def _reindex_add_ui(path):
    retriever = st.session_state.get("retriever")
    if retriever is None:
        return
    try:
        result = FileReader().read(path)
        if result["success"] and result["text"]:
            retriever.indexer.add_document(result["text"], str(path))
            retriever.indexer.save()
    except Exception as e:
        print(f"[!] UI reindex add failed: {e}")

def _reindex_remove_ui(path):
    retriever = st.session_state.get("retriever")
    if retriever is None:
        return
    try:
        retriever.indexer.remove_document(str(path))
        retriever.indexer.save()
    except Exception as e:
        print(f"[!] UI reindex remove failed: {e}")

def _reindex_update_ui(old_path, new_path):
    retriever = st.session_state.get("retriever")
    if retriever is None:
        return
    try:
        result = FileReader().read(new_path)
        retriever.indexer.remove_document(str(old_path))
        if result["success"] and result["text"]:
            retriever.indexer.add_document(result["text"], str(new_path))
        retriever.indexer.save()
    except Exception as e:
        print(f"[!] UI reindex update failed: {e}")
# ============================================================
# Execute action
# ============================================================
def execute_action(action_result):
    agent  = st.session_state.file_agent
    action = action_result.get("action","unknown")
    params = action_result.get("params",{})
    message= action_result.get("message","")

    if action=="multi_step":
        steps=action_result["steps"]
        st.session_state.active_plan={"steps":steps,"paused_state":None}
        state=st.session_state.plan_executor.run_plan(steps=steps,start_index=0,context={},log_fn=log_operation)
        if state["status"]=="needs_confirmation": st.session_state.active_plan["paused_state"]=state
        else: st.session_state.active_plan=None
        return format_plan_result(steps,state)

    try:
        if action=="list_folder":
            path=params.get("path",str(DEFAULT_SANDBOX)); items=agent.list_folder(path)
            if not items: return f"📂 **{Path(path).name}** is empty."
            return f"📂 **Contents of {Path(path).name}:**\n\n"+"".join(f"{'📁' if i.is_dir() else '📄'} {i.name}\n" for i in items)
        elif action == "move_file":
            dst = agent.move_file(params["source"], params["destination"])
            log_operation("move", params["source"], str(dst))
            _reindex_update_ui(params["source"], dst)
            return f"✅ Moved **{Path(params['source']).name}** → `{dst}`"
        elif action == "copy_file":
            dst = agent.copy_file(params["source"], params["destination"])
            log_operation("copy", params["source"], str(dst))
            _reindex_add_ui(dst)
            return f"✅ Copied **{Path(params['source']).name}** → `{dst}`"
        elif action=="delete_file":
            st.session_state.pending_delete=params.get("path","")
            return f"⚠️ **Confirm Delete:** `{Path(params.get('path','')).name}`?\n\nUse the buttons below."
        elif action == "rename_file":
            new = agent.rename_file(params["path"], params["new_name"])
            log_operation("rename", params["path"], str(new))
            _reindex_update_ui(params["path"], new)
            return f"✅ Renamed to **{new.name}**"
        elif action=="create_folder":
            f=agent.create_folder(params["path"]); log_operation("create_folder",str(f))
            return f"✅ Folder created: **{f.name}**"
        elif action == "create_file":
            f = agent.create_file(params["path"], params.get("content", ""))
            log_operation("create_file", str(f))
            _reindex_add_ui(f)
            return f"✅ File created: **{f.name}**"
        elif action == "append_to_file":
            f = agent.append_to_file(params["path"], params["content"])
            log_operation("append", str(f))
            _reindex_update_ui(f, f)
            return f"✅ Content appended to: **{Path(str(f)).name}**"
        elif action == "overwrite_file":
            f = agent.overwrite_file(params["path"], params["content"])
            log_operation("overwrite", str(f))
            _reindex_update_ui(f, f)
            return f"✅ File overwritten: **{Path(str(f)).name}**"
        elif action=="batch_operation":
            result=agent.batch_operation(
                folder_path=params["folder_path"],operation=params["operation"],
                extension=params.get("extension"),destination=params.get("destination"),
                confirmed=params.get("operation")!="delete")
            if result.get("needs_confirmation"):
                st.session_state.pending_batch={"params":params,"files":result["files"],"count":result["count"]}
                names="\n".join(f"- {Path(p).name}" for p in result["files"][:10])
                more=f"\n... and {result['count']-10} more" if result['count']>10 else ""
                return f"⚠️ **Confirm Batch Delete:** {result['count']} file(s):\n\n{names}{more}\n\nUse buttons below."
            log_operation("batch_"+params["operation"],params["folder_path"])
            return f"✅ {result['message']}"
        elif action=="find_files_advanced":
            files=agent.find_files_advanced(
                folder_path=params.get("folder_path",str(DEFAULT_SANDBOX)),
                extension=params.get("extension"),min_size_kb=params.get("min_size_kb"),
                max_size_kb=params.get("max_size_kb"),modified_within_days=params.get("modified_within_days"),
                name_contains=params.get("name_contains"))
            if not files: return "🔍 No files found."
            names="\n".join(f"{'📁' if Path(p).is_dir() else '📄'} {Path(p).name}" for p in files[:15])
            more=f"\n... and {len(files)-15} more" if len(files)>15 else ""
            return f"🔍 **Found {len(files)} file(s):**\n\n{names}{more}"
        elif action == "find_files_windows":
            files = agent.find_files_windows_search(
                query=params["query"],
                folder_path=params.get("folder_path", DEFAULT_SANDBOX)
            )
            if not files: return "🔍 No files found."
            names = "\n".join(f"📄 `{p}`" for p in files[:15])
            more = f"\n... and {len(files) - 15} more" if len(files) > 15 else ""
            return f"🔍 **Found {len(files)} file(s):**\n\n{names}{more}"
        elif action=="smart_rename":
            from rag.reader import FileReader as FR
            import anthropic; from config import ANTHROPIC_API_KEY, CLAUDE_MODEL
            path=params.get("path","")
            try: content=FR().read(path).get("text","")
            except: content=""
            if content:
                try:
                    resp=anthropic.Anthropic(api_key=ANTHROPIC_API_KEY).messages.create(
                        model=CLAUDE_MODEL,max_tokens=50,
                        messages=[{"role":"user","content":f"Suggest a short filename (2-4 words, underscores, English, no extension):\n\n{content[:500]}\n\nReply ONLY with the filename."}])
                    suggested=resp.content[0].text.strip()
                except: suggested=Path(path).stem
            else: suggested=Path(path).stem
            try:
                new=agent.smart_rename(path,suggested); log_operation("smart_rename",path,str(new))
                return f"✅ **Smart Rename:**\n- **Before:** `{Path(path).name}`\n- **After:** `{new.name}`\n- **By:** Claude AI"
            except Exception as e: return f"❌ Smart rename failed: {e}"
        elif action=="get_file_info":
            info=agent.get_file_info(params["path"])
            return f"📄 **{info['name']}**\n\n- Size: `{info['size_kb']} KB`\n- Type: `{info['extension']}`\n- Location: `{info['parent']}`"
        elif action=="preview_file":
            result=agent.preview_file(params["path"])
            note=f"\n\n*... (showing first 2000 of {result['total_chars']} chars)*" if result["truncated"] else ""
            return f"📄 **{result['name']}**\n\n```\n{result['content']}\n```{note}"
        elif action == "convert_pdf":
            docx = agent.convert_pdf_to_docx(params["path"], params.get("output_path"))
            log_operation("convert_pdf", params["path"], str(docx))
            _reindex_add_ui(docx)
            return f"✅ **PDF → Word:**\n- **From:** `{Path(params['path']).name}`\n- **To:** `{docx.name}`\n- **Saved in:** `{docx.parent}`"
        elif action == "generate_readme":
            readme = agent.generate_readme(params["folder_path"])
            log_operation("generate_readme", params["folder_path"], str(readme))
            _reindex_add_ui(readme)
            return (
                f"✅ **README.md Generated!**\n\n"
                f"- **Project:** `{Path(params['folder_path']).name}`\n"
                f"- **Saved to:** `{readme}`"
            )
        elif action=="search_content":
            if not st.session_state.index_ready:
                return "⚠️ No files indexed yet. Click **⚡ Index Files** in the sidebar first."
            result=st.session_state.retriever.ask(params.get("query",""))
            src=", ".join(f"`{s}`" for s in result["sources"]) or "unknown"
            return f"🔍 **Answer:**\n\n{result['answer']}\n\n📎 **Sources:** {src}\n📊 Chunks: {result['chunks_used']}"
        elif action=="error": return f"❌ **Error:** {message}"
        else: return f"🤔 {message or 'Could not understand. Please try again.'}"
    except Exception as e:
        return f"❌ **Error during {action}:** {str(e)}"


# ============================================================
# Confirmation handlers
# ============================================================
def handle_plan_confirmation():
    plan=st.session_state.active_plan
    if not plan or not plan.get("paused_state"): return
    paused=plan["paused_state"]; step=paused["pending_step"]; tool=step.get("tool","?")
    try: resolved=st.session_state.plan_executor._resolve_value(step.get("params",{}),paused["context"])
    except: resolved=step.get("params",{})
    target=resolved.get("path") or resolved.get("source") or "?"
    st.markdown(f"⚠️ **Confirm:** `{tool}` on **`{Path(str(target)).name}`**?")
    c1,c2=st.columns(2)
    with c1:
        if st.button("✅ Yes, continue",type="primary",key="plan_confirm"):
            ns=st.session_state.plan_executor.resume_plan(steps=plan["steps"],paused_state=paused,confirmed=True,log_fn=log_operation)
            st.session_state.messages.append({"role":"assistant","content":format_plan_result(plan["steps"],ns)})
            plan["paused_state"]=ns if ns["status"]=="needs_confirmation" else None
            if not plan["paused_state"]: st.session_state.active_plan=None
            st.rerun()
    with c2:
        if st.button("❌ Skip",key="plan_skip"):
            ns=st.session_state.plan_executor.resume_plan(steps=plan["steps"],paused_state=paused,confirmed=False,log_fn=log_operation)
            st.session_state.messages.append({"role":"assistant","content":format_plan_result(plan["steps"],ns)})
            plan["paused_state"]=ns if ns["status"]=="needs_confirmation" else None
            if not plan["paused_state"]: st.session_state.active_plan=None
            st.rerun()

def handle_single_delete_confirmation():
    if not st.session_state.pending_delete: return
    c1,c2=st.columns(2)
    with c1:
        if st.button("✅ Yes, Delete",type="primary",key="single_delete_yes"):
            try:
                path=st.session_state.pending_delete
                st.session_state.file_agent.delete_file(path,confirmed=True)
                log_operation("delete",path)
                _reindex_remove_ui(path)
                resp=f"🗑️ Deleted **{Path(path).name}** successfully."
            except Exception as e: resp=f"❌ Delete failed: {e}"
            st.session_state.messages.append({"role":"assistant","content":resp})
            st.session_state.pending_delete=None; st.rerun()
    with c2:
        if st.button("❌ Cancel",key="single_delete_cancel"):
            st.session_state.messages.append({"role":"assistant","content":"🚫 Delete cancelled."})
            st.session_state.pending_delete=None; st.rerun()

def handle_batch_delete_confirmation():
    if not st.session_state.pending_batch: return
    batch=st.session_state.pending_batch
    st.markdown(f"⚠️ **Confirm deleting {batch['count']} file(s)?**")
    c1,c2=st.columns(2)
    with c1:
        if st.button("✅ Yes, Delete All",type="primary",key="batch_delete_yes"):
            try:
                result=st.session_state.file_agent.batch_operation(
                    folder_path=batch["params"]["folder_path"],operation="delete",
                    extension=batch["params"].get("extension"),confirmed=True)
                log_operation("batch_delete",batch["params"]["folder_path"])
                resp=f"🗑️ Deleted **{result['count']}** file(s)."
            except Exception as e: resp=f"❌ Batch delete failed: {e}"
            st.session_state.messages.append({"role":"assistant","content":resp})
            st.session_state.pending_batch=None; st.rerun()
    with c2:
        if st.button("❌ Cancel",key="batch_delete_cancel"):
            st.session_state.messages.append({"role":"assistant","content":"🚫 Batch delete cancelled."})
            st.session_state.pending_batch=None; st.rerun()


# ============================================================
# Quick action buttons
# ============================================================
QUICK_ACTIONS = [
    ("📂", "List my files"),
    ("⚡", "Index files"),
    ("🔍", "Search content"),
    ("📄", "Convert PDF to Word"),
    ("✏️", "Smart rename"),
    ("🗑️", "Clear chat"),
]

def render_quick_actions():
    cols = st.columns(len(QUICK_ACTIONS))
    for i, (col, (emoji, label)) in enumerate(zip(cols, QUICK_ACTIONS)):
        with col:
            if st.button(f"{emoji} {label}", key=f"qa_{i}", use_container_width=True):
                if label == "Clear chat":
                    st.session_state.messages = []
                    st.session_state.orchestrator.reset()
                    st.rerun()
                elif label == "Index files":
                    with st.spinner("Indexing..."):
                        try:
                            reader = FileReader()
                            results = reader.read_folder(DEFAULT_SANDBOX)
                            successful = [r for r in results if r["success"]]
                            if successful:
                                idx = st.session_state.indexer
                                idx.index_documents(results); idx.build_index(); idx.save()
                                st.session_state.retriever = Retriever(idx)
                                st.session_state.index_ready = True
                        except Exception:
                            pass
                    st.rerun()
                else:
                    st.session_state.quick_prompt = label
                    st.rerun()


# ============================================================
# Chat page
# ============================================================
def render_chat():
    idx_badge = ("<span class='chat-badge'>● Indexed</span>"
                 if st.session_state.index_ready
                 else "<span class='chat-badge-off'>● Not Indexed</span>")
    st.markdown(
        f"<div class='chat-header'><span style='font-size:28px'>🗂️</span>"
        f"<span class='chat-title'>{APP_NAME}</span>{idx_badge}</div>",
        unsafe_allow_html=True
    )

    render_quick_actions()
    st.markdown("<div style='margin-bottom:8px'></div>", unsafe_allow_html=True)

    if not st.session_state.messages:
        st.markdown("""
        <div class='welcome-empty'>
            <h3>What would you like to do?</h3>
            <p>Try: <i>"Find all PDF files"</i> &nbsp;·&nbsp; <i>"Convert report.pdf to Word"</i> &nbsp;·&nbsp; <i>"Show content of notes.txt"</i></p>
        </div>
        """, unsafe_allow_html=True)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)

    handle_plan_confirmation()
    handle_single_delete_confirmation()
    handle_batch_delete_confirmation()

    # Quick prompt injection
    injected = st.session_state.get("quick_prompt")
    if injected:
        st.session_state.quick_prompt = None
        st.session_state.messages.append({"role":"user","content":injected})
        with st.chat_message("user"): st.markdown(injected)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                action_result = st.session_state.orchestrator.process(injected)
                response = execute_action(action_result)
            st.markdown(response, unsafe_allow_html=True)
        st.session_state.messages.append({"role":"assistant","content":response})
        st.rerun()

    if prompt := st.chat_input("Type a command or ask a question..."):
        st.session_state.messages.append({"role":"user","content":prompt})
        with st.chat_message("user"): st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                action_result = st.session_state.orchestrator.process(prompt)
                response = execute_action(action_result)
            st.markdown(response, unsafe_allow_html=True)
        st.session_state.messages.append({"role":"assistant","content":response})
        st.rerun()


# ============================================================
# Main
# ============================================================
def main():
    init_session()
    render_sidebar()
    if st.session_state.page == "intro":
        render_intro()
    else:
        render_chat()

if __name__ == "__main__":
    main()