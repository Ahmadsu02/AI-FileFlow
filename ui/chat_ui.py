"""
ui/chat_ui.py - AI-FileFlow UI
Redesigned with intro page, animations, glowing effects, file tree sidebar, quick actions.
"""

import streamlit as st
import sys
from pathlib import Path
import logging
import time

logging.getLogger("transformers").setLevel(logging.ERROR)
SYNC_INTERVAL_SECONDS = 10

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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Base ── */
html, body, .stApp {
    background: #0f0d1a !important;
    color: #ddd8f0;
    font-family: 'Inter', sans-serif;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #13101f !important;
    border-right: 1px solid #251f3d !important;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #3d3464; border-radius: 4px; }

/* ── Particles canvas ── */
#particles-canvas {
    position: fixed; top: 0; left: 0;
    width: 100%; height: 100%;
    pointer-events: none; z-index: 0; opacity: 0.35;
}

/* ── Intro page ── */
.intro-wrapper {
    position: relative; z-index: 1;
    min-height: 90vh; display: flex; align-items: center;
    justify-content: center; flex-direction: column;
    gap: 36px; padding: 60px 20px;
}
.intro-logo {
    font-size: 80px;
    filter: drop-shadow(0 0 40px #7c6af780);
    animation: float-glow 4s ease-in-out infinite;
}
@keyframes float-glow {
    0%, 100% { transform: translateY(0);   filter: drop-shadow(0 0 24px #7c6af780); }
    50%       { transform: translateY(-8px); filter: drop-shadow(0 0 56px #a78bfaaa); }
}
.intro-title {
    font-size: 52px; font-weight: 700; text-align: center; letter-spacing: -1px;
    background: linear-gradient(135deg, #a78bfa 0%, #c4b5fd 40%, #818cf8 80%, #60a5fa 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    animation: fade-up 0.7s ease both;
}
.intro-subtitle {
    font-size: 16px; color: #5a5272; text-align: center; letter-spacing: 0.02em;
    animation: fade-up 0.7s 0.15s ease both;
}
@keyframes fade-up {
    from { opacity: 0; transform: translateY(16px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ── Idea bubbles ── */
.bubbles-row {
    display: flex; flex-wrap: wrap; gap: 10px;
    justify-content: center; max-width: 700px;
    animation: fade-up 0.7s 0.3s ease both;
}
.bubble {
    background: rgba(124, 106, 247, 0.08);
    border: 1px solid rgba(124, 106, 247, 0.25);
    border-radius: 999px; padding: 9px 18px;
    font-size: 13px; color: #a78bfa; white-space: nowrap;
    cursor: default; transition: all 0.2s ease;
}
.bubble:hover {
    background: rgba(124, 106, 247, 0.18);
    border-color: rgba(167, 139, 250, 0.5);
    box-shadow: 0 0 20px rgba(124, 106, 247, 0.2);
    transform: translateY(-2px);
}

/* ── Chat header ── */
.chat-header {
    display: flex; align-items: center; gap: 14px;
    padding: 20px 0 12px 0;
    border-bottom: 1px solid #1e1a33;
    margin-bottom: 20px;
}
.chat-title {
    font-size: 20px; font-weight: 600; letter-spacing: -0.3px;
    background: linear-gradient(135deg, #a78bfa, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
}
.chat-badge {
    background: rgba(16, 185, 129, 0.1); color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.25);
    border-radius: 999px; padding: 3px 12px;
    font-size: 11px; font-weight: 600; letter-spacing: 0.03em;
}
.chat-badge-off {
    background: rgba(239, 68, 68, 0.1); color: #f87171;
    border: 1px solid rgba(239, 68, 68, 0.25);
    border-radius: 999px; padding: 3px 12px;
    font-size: 11px; font-weight: 600; letter-spacing: 0.03em;
}

/* ── Chat messages ── */
[data-testid="stChatMessage"] {
    background: #17142a !important;
    border: 1px solid #231f3a !important;
    border-radius: 18px !important;
    padding: 18px 22px !important;
    margin-bottom: 12px !important;
    animation: msg-slide 0.25s ease;
    box-shadow: 0 4px 24px rgba(0,0,0,0.25);
}
@keyframes msg-slide {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* user bubble accent */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #1a1535 0%, #1e1640 100%) !important;
    border-color: #352d5a !important;
}

/* ── Chat input ── */
[data-testid="stChatInput"] textarea {
    background: #17142a !important;
    border: 1px solid #2d2748 !important;
    border-radius: 16px !important;
    color: #ddd8f0 !important;
    font-size: 14px !important;
    transition: border-color 0.25s, box-shadow 0.25s !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #7c6af7 !important;
    box-shadow: 0 0 0 3px rgba(124,106,247,0.12), 0 0 24px rgba(124,106,247,0.1) !important;
}
[data-testid="stChatInput"] textarea::placeholder { color: #4a4268 !important; }

/* ── Plan steps ── */
.plan-step {
    background: #17142a; border: 1px solid #231f3a;
    border-radius: 12px; padding: 10px 16px;
    margin: 6px 0; font-size: 13px; line-height: 1.5;
}
.plan-step-done    { border-left: 3px solid #34d399; }
.plan-step-pending { border-left: 3px solid #fbbf24; }
.plan-step-future  { border-left: 3px solid #2d2748; opacity: 0.55; }

/* ── Buttons ── */
.stButton > button {
    background: rgba(124, 106, 247, 0.06) !important;
    color: #8b80c8 !important;
    border: 1px solid #2a2448 !important;
    border-radius: 12px !important;
    font-size: 12px !important; font-weight: 500 !important;
    letter-spacing: 0.01em !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: rgba(124, 106, 247, 0.14) !important;
    color: #c4b5fd !important;
    border-color: rgba(124, 106, 247, 0.45) !important;
    box-shadow: 0 0 16px rgba(124,106,247,0.15) !important;
    transform: translateY(-1px) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #5b45e0, #7c6af7) !important;
    color: #fff !important;
    border-color: transparent !important;
    box-shadow: 0 4px 20px rgba(124,106,247,0.35) !important;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #6b55f0, #8c7af7) !important;
    box-shadow: 0 6px 28px rgba(124,106,247,0.5) !important;
    transform: translateY(-1px) !important;
}

/* ── Sidebar sections ── */
.sidebar-title {
    font-size: 10px; font-weight: 600;
    letter-spacing: 0.1em; color: #3d3464;
    text-transform: uppercase; margin: 20px 0 10px 0;
}

/* ── File tree ── */
.file-tree-item {
    display: flex; align-items: center; gap: 8px;
    padding: 5px 10px; border-radius: 10px;
    font-size: 12px; font-family: 'JetBrains Mono', monospace;
    color: #6b6090; transition: all 0.15s ease; cursor: default;
}
.file-tree-item:hover { background: rgba(124,106,247,0.08); color: #c4b5fd; }
.ft-folder { color: #a78bfa; }
.ft-pdf    { color: #f87171; }
.ft-docx   { color: #60a5fa; }
.ft-txt    { color: #86efac; }
.ft-other  { color: #4a4268; }

/* ── Log entries ── */
.log-entry {
    background: rgba(124,106,247,0.05);
    border-left: 2px solid #4a3f82;
    padding: 6px 12px; margin: 4px 0;
    border-radius: 0 8px 8px 0;
    font-size: 11px; font-family: 'JetBrains Mono', monospace;
    color: #6b6090; line-height: 1.5;
}

/* ── Index badges ── */
.badge-on {
    display: inline-block;
    background: rgba(16,185,129,0.1); color: #34d399;
    border: 1px solid rgba(16,185,129,0.25);
    border-radius: 999px; padding: 4px 14px;
    font-size: 12px; font-weight: 600;
}
.badge-off {
    display: inline-block;
    background: rgba(239,68,68,0.1); color: #f87171;
    border: 1px solid rgba(239,68,68,0.25);
    border-radius: 999px; padding: 4px 14px;
    font-size: 12px; font-weight: 600;
}

/* ── Welcome empty state ── */
.welcome-empty {
    text-align: center; padding: 80px 20px;
    color: #3d3464; animation: fade-up 0.6s ease;
}
.welcome-empty h3 { color: #7c6af7; font-size: 22px; margin-bottom: 10px; font-weight: 600; }
.welcome-empty p  { font-size: 14px; margin: 6px 0; color: #4a4268; }

/* ── Streamlit misc cleanup ── */
[data-testid="stMarkdownContainer"] p { line-height: 1.7; }
.stAlert { border-radius: 12px !important; }
hr { border-color: #1e1a33 !important; margin: 12px 0 !important; }
</style>

<canvas id="particles-canvas"></canvas>
<script>
(function() {
    const canvas = document.getElementById('particles-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let W = window.innerWidth, H = window.innerHeight;
    canvas.width = W; canvas.height = H;
    window.addEventListener('resize', () => {
        W = canvas.width = window.innerWidth;
        H = canvas.height = window.innerHeight;
    });
    const COLOR = '139, 124, 248';
    const pts = Array.from({length: 45}, () => ({
        x: Math.random() * W, y: Math.random() * H,
        vx: (Math.random() - 0.5) * 0.3,
        vy: (Math.random() - 0.5) * 0.3,
        r: Math.random() * 1.2 + 0.4
    }));
    function draw() {
        ctx.clearRect(0, 0, W, H);
        pts.forEach(p => {
            p.x += p.vx; p.y += p.vy;
            if (p.x < 0 || p.x > W) p.vx *= -1;
            if (p.y < 0 || p.y > H) p.vy *= -1;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(${COLOR}, 0.6)`;
            ctx.fill();
        });
        pts.forEach((a, i) => pts.slice(i + 1).forEach(b => {
            const d = Math.hypot(a.x - b.x, a.y - b.y);
            if (d < 130) {
                ctx.beginPath();
                ctx.moveTo(a.x, a.y);
                ctx.lineTo(b.x, b.y);
                ctx.strokeStyle = `rgba(${COLOR}, ${0.12 * (1 - d / 130)})`;
                ctx.lineWidth = 0.6;
                ctx.stroke();
            }
        }));
        requestAnimationFrame(draw);
    }
    draw();
})();
</script>
""", unsafe_allow_html=True)

def maybe_auto_sync_index():
    idx  = st.session_state.indexer
    now  = time.time()
    last = st.session_state.get("_last_sync_time", 0)
    if now - last < SYNC_INTERVAL_SECONDS:
        return
    st.session_state._last_sync_time = now
    try:
        summary = idx.sync_with_folder(DEFAULT_SANDBOX)
        st.session_state.retriever   = Retriever(idx)
        st.session_state.index_ready = idx.is_ready()
        if summary["added"] or summary["updated"] or summary["removed"]:
            print(f"[*] Background sync: {summary}")
    except Exception as e:
        print(f"[!] Background sync failed (non-fatal): {e}")
# ============================================================
# Session state
# ============================================================
def init_session():
    defaults = {
        "page": "intro", "messages": [], "pending_delete": None,
        "pending_batch": None, "op_log": [], "active_plan": None,
        "index_ready": False, "retriever": None, "quick_prompt": None,
        "undo_to_target": None,"pending_conflict": None,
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

        # --- Load saved index once, then keep it in sync on every rerun ---
    if not st.session_state.get("_index_loaded", False):
        st.session_state._index_loaded = True
        from config import FAISS_INDEX_PATH
        try:
            st.session_state.indexer.load(FAISS_INDEX_PATH)
        except Exception as e:
            print(f"[!] Index load failed: {e}")
            # Corrupt or incompatible index — wipe and start fresh
            try:
                import shutil
                if Path(FAISS_INDEX_PATH).exists():
                    shutil.rmtree(FAISS_INDEX_PATH)
                    print("[*] Corrupt index deleted — will rebuild on next sync.")
                st.session_state._show_index_warning = True
            except Exception as cleanup_err:
                print(f"[!] Could not clean up corrupt index: {cleanup_err}")

    maybe_auto_sync_index()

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
            with st.spinner("Syncing index..."):
                try:
                    idx = st.session_state.indexer
                    summary = idx.sync_with_folder(DEFAULT_SANDBOX)
                    st.session_state.retriever = Retriever(idx)
                    st.session_state.index_ready = idx.is_ready()
                    if not (summary["added"] or summary["updated"] or summary["removed"]):
                        st.info("Already up to date — nothing changed.")
                    else:
                        st.success(f"✅ +{summary['added']} new · ~{summary['updated']} updated · "
                                   f"-{summary['removed']} removed ({summary['unchanged']} unchanged)")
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
                st.session_state.undo_manager.clear_history()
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
    if tool == "search_content":
        return f"🔍 **Answer:** {output.get('answer', '')}"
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
    if tool == "search_content":
        return f"🔍 **Answer:** {output.get('answer', '')}"
    return f"✅ {tool} completed."

def format_plan_result(steps, state):
    parts=[render_plan_state(steps, len(state.get("results",[])), state.get("pending_step_index"))]
    if state.get("results"):
        parts.append("\n**Results:**\n")
        for r in state["results"]:
            parts.append(format_tool_result(r["tool"], r["output"] if isinstance(r["output"],dict) else {}))
            parts.append("")
    if state["status"] == "needs_confirmation":
        parts.append("\n⚠️ **Confirmation needed.** Use the buttons below.")
    elif state["status"] == "needs_clarification":
        parts.append(f"\n❓ **Clarification needed:**\n\n{state.get('error', '')}")
    elif state["status"] == "failed":
        parts.append(f"\n❌ **Plan failed:** {state.get('error', 'unknown')}")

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
            result = agent.batch_operation(
                folder_path=params["folder_path"], operation=params["operation"],
                extension=params.get("extension"), destination=params.get("destination"),
                min_size_kb=params.get("min_size_kb"), max_size_kb=params.get("max_size_kb"),
                name_contains=params.get("name_contains"),
                confirmed=params.get("operation") != "delete")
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
            readme = agent.generate_readme(
                params["folder_path"],
                author=params.get("author"),
                extra_instructions=params.get("extra_instructions"),
            )
            log_operation("generate_readme", params["folder_path"], str(readme))
            _reindex_add_ui(readme)
            return (
                f"✅ **README.md Generated!**\n\n"
                f"- **Project:** `{Path(params['folder_path']).name}`\n"
                f"- **Saved to:** `{readme}`"
            )
        elif action == "search_content":
            if not st.session_state.index_ready:
                return "⚠️ No files indexed yet. Click **⚡ Index Files** in the sidebar first."
            result = st.session_state.retriever.ask(params.get("query", ""))
            return f"🔍 **Answer:**\n\n{result['answer']}"
        elif action=="error": return f"❌ **Error:** {message}"
        else: return f"🤔 {message or 'Could not understand. Please try again.'}"
    except FileNotFoundError as e:
        msg = str(e)
        if "Did you mean" in msg:
            parts = msg.split("Did you mean")
            return (f"🔍 **File not found:** {parts[0].strip()}\n\n"
                    f"❓ **Did you mean** {parts[1].strip()}")
        return f"❌ **Error during {action}:** {msg}"
    except Exception as e:
        from core.file_agent import FileConflictError
        if isinstance(e, FileConflictError):
            st.session_state.pending_conflict = {
                "action": action, "params": params, "path": str(e.path)
            }
            return str(e)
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
def handle_conflict_confirmation():
    if not st.session_state.pending_conflict:
        return
    conflict = st.session_state.pending_conflict
    c1, c2 = st.columns(2)
    with c1:
        if st.button("🔄 Replace", type="primary", key="conflict_replace"):
            try:
                action = conflict["action"]
                params = conflict["params"]
                agent  = st.session_state.file_agent
                if action == "create_file":
                    f = agent.create_file(params["path"], params.get("content",""), on_conflict="replace")
                    resp = f"✅ File replaced: **{f.name}**"
                elif action == "move_file":
                    Path(conflict["path"]).unlink()
                    dst = agent.move_file(params["source"], params["destination"])
                    resp = f"✅ Moved and replaced: **{dst.name}**"
                elif action == "copy_file":
                    Path(conflict["path"]).unlink()
                    dst = agent.copy_file(params["source"], params["destination"])
                    resp = f"✅ Copied and replaced: **{dst.name}**"
                else:
                    resp = "❌ Replace not supported for this action."
            except Exception as ex:
                resp = f"❌ Replace failed: {ex}"
            st.session_state.messages.append({"role":"assistant","content":resp})
            st.session_state.pending_conflict = None
            st.rerun()
    with c2:
        if st.button("📋 Keep Both", key="conflict_rename"):
            try:
                action = conflict["action"]
                params = conflict["params"]
                agent  = st.session_state.file_agent
                if action == "create_file":
                    f = agent.create_file(params["path"], params.get("content",""), on_conflict="rename")
                    resp = f"✅ File saved as: **{f.name}**"
                elif action == "move_file":
                    new_dst = agent._resolve_conflict(Path(conflict["path"]))
                    dst = agent.move_file(params["source"], str(new_dst))
                    resp = f"✅ Moved as: **{dst.name}**"
                elif action == "copy_file":
                    new_dst = agent._resolve_conflict(Path(conflict["path"]))
                    dst = agent.copy_file(params["source"], str(new_dst))
                    resp = f"✅ Copied as: **{dst.name}**"
                else:
                    resp = "❌ Keep Both not supported for this action."
            except Exception as ex:
                resp = f"❌ Keep Both failed: {ex}"
            st.session_state.messages.append({"role":"assistant","content":resp})
            st.session_state.pending_conflict = None
            st.rerun()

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
                    with st.spinner("Syncing index..."):
                        try:
                            idx = st.session_state.indexer
                            idx.sync_with_folder(DEFAULT_SANDBOX)
                            st.session_state.retriever = Retriever(idx)
                            st.session_state.index_ready = idx.is_ready()
                        except Exception as e:
                            print(f"[!] Quick-action index failed: {e}")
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
    if st.session_state.pop("_show_index_warning", False):
        st.warning("⚠️ Previous index was corrupted and was reset. Click **⚡ Index Files** to rebuild.")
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
    handle_conflict_confirmation()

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