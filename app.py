"""
Qwen Multimodal RAG — Streamlit App
No tiktoken. Uses Qwen1.5 + sentencepiece.
"""
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg

st.set_page_config(page_title="Qwen Multimodal RAG", page_icon="🔍", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root {
    --c1:#6C63FF; --c2:#3DD68C; --c3:#FF6B6B;
    --bg1:#0F1117; --bg2:#1B1D2A; --bg3:#262840;
    --tx:#EAEAF2; --tx2:#8B8DA6; --bd:#2F3150;
}
.stApp { font-family: 'DM Sans', sans-serif !important; }

.hero {
    background: linear-gradient(135deg, #151728 0%, #1F2240 60%, #151728 100%);
    border: 1px solid var(--bd); border-radius: 16px;
    padding: 2.2rem 2.5rem; margin-bottom: 1.5rem;
    position: relative; overflow: hidden;
}
.hero::after {
    content: ''; position: absolute; top: -60%; right: -15%;
    width: 350px; height: 350px;
    background: radial-gradient(circle, rgba(108,99,255,0.12), transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 2.1rem; font-weight: 700; margin: 0 0 6px;
    background: linear-gradient(135deg, #6C63FF, #3DD68C);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: var(--tx2); font-size: .93rem; margin: 0; }

.card {
    background: var(--bg2); border: 1px solid var(--bd);
    border-radius: 14px; padding: 1.2rem 1.4rem; margin-bottom: .75rem;
    transition: border-color .2s, box-shadow .2s;
}
.card:hover { border-color: var(--c1); box-shadow: 0 0 24px rgba(108,99,255,.12); }
.card-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: .5rem; }
.card-src {
    font-family: 'JetBrains Mono', monospace; font-size: .76rem;
    color: var(--c1); background: rgba(108,99,255,.08);
    padding: 3px 10px; border-radius: 6px;
}
.card-score { font-family: 'JetBrains Mono', monospace; font-size: .8rem; font-weight: 600; }
.s-hi { color: var(--c2); } .s-md { color: #FFB347; } .s-lo { color: var(--c3); }
.card-text { font-size: .88rem; line-height: 1.65; color: var(--tx); }
.card-foot { font-size: .72rem; color: var(--tx2); margin-top: .4rem; }

.stats { display: flex; gap: .6rem; margin-bottom: 1.2rem; flex-wrap: wrap; }
.stat {
    flex: 1; min-width: 110px; background: var(--bg2);
    border: 1px solid var(--bd); border-radius: 10px;
    padding: .9rem; text-align: center;
}
.stat b { display: block; font-family: 'JetBrains Mono', monospace; font-size: 1.4rem; color: var(--c1); }
.stat span { font-size: .7rem; color: var(--tx2); text-transform: uppercase; letter-spacing: .5px; }

.badge {
    display: inline-flex; align-items: center; gap: 5px;
    font-size: .76rem; font-weight: 500;
    padding: 3px 11px; border-radius: 20px; margin: 2px 4px 2px 0;
}
.b-ok { background: rgba(61,214,140,.1); color: var(--c2); border: 1px solid rgba(61,214,140,.2); }
.b-no { background: rgba(255,179,71,.1); color: #FFB347; border: 1px solid rgba(255,179,71,.2); }

.pills { display: flex; gap: .4rem; flex-wrap: wrap; margin: .4rem 0 .9rem; }
.pill {
    font-family: 'JetBrains Mono', monospace; font-size: .7rem;
    background: var(--bg3); color: var(--tx2);
    padding: 2px 9px; border-radius: 6px; border: 1px solid var(--bd);
}

.answer {
    background: linear-gradient(135deg, rgba(108,99,255,.06), rgba(61,214,140,.06));
    border: 1px solid var(--c1); border-radius: 14px;
    padding: 1.4rem; margin: .8rem 0; line-height: 1.7;
    font-size: .93rem; color: var(--tx); white-space: pre-wrap;
}

.cmp { width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: .87rem; }
.cmp th {
    background: var(--bg3); color: var(--c1); padding: 10px 14px;
    text-align: left; border-bottom: 2px solid var(--bd);
    font-family: 'JetBrains Mono', monospace; font-size: .75rem;
    text-transform: uppercase;
}
.cmp td { padding: 10px 14px; border-bottom: 1px solid var(--bd); color: var(--tx); }
.cmp .win { color: var(--c2); font-weight: 600; }

.empty { text-align: center; padding: 2.5rem 1rem; color: var(--tx2); }
.empty p { max-width: 360px; margin: .5rem auto; font-size: .88rem; }

section[data-testid="stSidebar"] { background: var(--bg1) !important; }
section[data-testid="stSidebar"] h3 {
    font-size: .82rem; text-transform: uppercase;
    letter-spacing: 1px; color: var(--tx2); margin-top: 1.4rem;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 0; background: var(--bg2); border-radius: 10px;
    padding: 4px; border: 1px solid var(--bd);
}
.stTabs [data-baseweb="tab"] { border-radius: 8px; font-weight: 500; font-size: .84rem; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Escape HTML helper ────────────────────────────────────────
def esc(text: str) -> str:
    """Escape text for safe HTML insertion."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


# ── Pipeline ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_pipeline():
    from core.pipeline import Pipeline
    return Pipeline()


def get_pipe():
    if "pipe" not in st.session_state:
        try:
            with st.spinner("⏳ Loading models (first run takes ~60s) …"):
                st.session_state.pipe = load_pipeline()
        except Exception as e:
            st.error(f"**Failed to load pipeline.** The error was:\n\n`{e}`")
            st.info(
                "Common fixes:\n"
                "- Run `pip install -r requirements.txt` again\n"
                "- Make sure torch, faiss-cpu, sentence-transformers are installed\n"
                "- On Windows: install Visual C++ Redistributable from https://aka.ms/vs/17/release/vc_redist.x64.exe"
            )
            st.stop()
    return st.session_state.pipe


# ── Helpers ───────────────────────────────────────────────────
def h(s):
    st.markdown(s, unsafe_allow_html=True)


def show_hero():
    h('<div class="hero"><h1>🔍 Qwen Multimodal RAG</h1>'
      '<p>Search text, images &amp; PDFs with natural language — powered by Qwen1.5, 100% local.</p></div>')


def show_stats(p):
    h(f'<div class="stats">'
      f'<div class="stat"><b>{p.n_docs}</b><span>Documents</span></div>'
      f'<div class="stat"><b>{p.n_text}</b><span>Text chunks</span></div>'
      f'<div class="stat"><b>{p.n_img}</b><span>Image chunks</span></div>'
      f'<div class="stat"><b>{p.total_vectors}</b><span>Vectors</span></div></div>')


def sc(s):
    return "s-hi" if s >= 0.55 else ("s-md" if s >= 0.3 else "s-lo")


def show_result(r):
    pg = f" · p.{r.page}" if r.page else ""
    ic = "📝" if r.kind == "text" else "🖼️"
    txt = esc(r.text[:350])
    if len(r.text) > 350:
        txt += " …"
    h(f'<div class="card"><div class="card-head">'
      f'<span class="card-src">{ic} {esc(r.source)}{pg}</span>'
      f'<span class="card-score {sc(r.score)}">{r.score:.3f}</span>'
      f'</div><div class="card-text">{txt}</div>'
      f'<div class="card-foot">Kind: {r.kind}</div></div>')
    if r.image:
        st.image(r.image, width=280)


def show_timing(t):
    pills = "".join(f'<span class="pill">{k}: {v}ms</span>' for k, v in t.items())
    h(f'<div class="pills">{pills}</div>')


def show_empty(icon, msg):
    h(f'<div class="empty"><p style="font-size:2.5rem;opacity:.4">{icon}</p><p>{msg}</p></div>')


# ── Sidebar ───────────────────────────────────────────────────
def sidebar(pipe):
    with st.sidebar:
        st.markdown("### Status")
        b = ""
        # BUG FIX: use total_vectors > 0 as proxy for embedder being ready
        # instead of pipe.embedder.ready which triggers a model load
        embed_ok = pipe.total_vectors > 0 or pipe.embedder.ready
        b += '<span class="badge b-ok">● Embeddings OK</span>' if embed_ok else '<span class="badge b-no">○ Embeddings loading…</span>'
        # BUG FIX: only check llm.available once (it's cached after first call)
        llm_ok = pipe.llm.available
        b += '<span class="badge b-ok">● Qwen loaded</span>' if llm_ok else '<span class="badge b-no">◐ Qwen offline</span>'
        b += f'<span class="badge b-ok">● {pipe.total_vectors} vectors</span>' if pipe.total_vectors else '<span class="badge b-no">○ Empty index</span>'
        h(b)

        st.markdown("### Upload Documents")
        files = st.file_uploader("Drop files", type=["pdf", "png", "jpg", "jpeg", "txt", "md", "csv", "json"], accept_multiple_files=True)
        if files:
            if st.button("⚡ Ingest Files", type="primary", use_container_width=True):
                with st.spinner("Processing …"):
                    n = 0
                    for f in files:
                        # BUG FIX: read bytes fresh per file (buffer resets on rerun)
                        data = f.read()
                        if not data:
                            continue
                        dest = cfg.UPLOAD_DIR / f.name
                        dest.write_bytes(data)
                        n += pipe.ingest_file(dest)
                st.success(f"Added {n} chunks")
                st.rerun()

        st.markdown("### Sample Documents")
        samples = [f for f in cfg.SAMPLE_DIR.glob("*") if f.is_file()]
        if samples:
            st.caption(f"{len(samples)} files in sample_docs/")
            if st.button("📂 Load Samples", use_container_width=True):
                with st.spinner("Ingesting …"):
                    n = pipe.ingest_folder(cfg.SAMPLE_DIR)
                st.success(f"Added {n} chunks")
                st.rerun()

        st.markdown("### Manage")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🗑️ Clear", use_container_width=True):
                pipe.clear()
                st.rerun()
        with c2:
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()

        st.markdown("### Model Info")
        st.caption(f"LLM: {cfg.QWEN_MODEL_ID}")
        st.caption(f"Embed: {cfg.EMBED_MODEL_ID}")
        st.caption("Tokenizer: sentencepiece (no tiktoken)")


# ── Tab: Search ───────────────────────────────────────────────
def tab_search(pipe):
    st.markdown("#### Semantic Search")
    q = st.text_input("search", placeholder="e.g. What are the hardware requirements?", label_visibility="collapsed")
    c1, _ = st.columns([1, 4])
    with c1:
        go = st.button("🔍 Search", type="primary", use_container_width=True)
    if go and q.strip():
        with st.spinner("Searching …"):
            results, timing = pipe.search(q.strip())
        show_timing(timing)
        if results:
            st.markdown(f'**{len(results)} results** for *"{esc(q)}"*')
            for r in results:
                show_result(r)
        else:
            show_empty("🔎", "No matches. Try different words or index more docs.")
    elif go:
        st.warning("Enter a query first.")
    if not pipe.total_vectors:
        show_empty("📁", "Index is empty. Upload files or load samples from the sidebar.")


# ── Tab: Q&A ─────────────────────────────────────────────────
def tab_qa(pipe):
    st.markdown("#### Ask a Question")
    q = st.text_area("qa", placeholder="e.g. How does multimodal RAG compare to text-only?", height=80, label_visibility="collapsed")
    if st.button("💡 Get Answer", type="primary"):
        if not q.strip():
            st.warning("Enter a question.")
            return
        if not pipe.total_vectors:
            st.warning("Index is empty — load documents first.")
            return
        with st.spinner("Thinking …"):
            answer, results, timing = pipe.ask(q.strip())
        show_timing(timing)
        # BUG FIX: escape LLM output before injecting into HTML
        h(f'<div class="answer">{esc(answer)}</div>')
        with st.expander(f"📚 Sources ({len(results)} chunks)", expanded=False):
            for r in results:
                show_result(r)


# ── Tab: Evaluation ───────────────────────────────────────────
def tab_eval(pipe):
    st.markdown("#### Qwen Multimodal vs Text-Only")
    if not pipe.total_vectors:
        show_empty("📊", "Index some documents first.")
        return
    from core.evaluation import TEST_QUERIES, compare
    chosen = st.multiselect("Pick queries", TEST_QUERIES, default=TEST_QUERIES[:4])
    extra = st.text_input("Custom query (optional)", key="eq")
    if extra.strip():
        chosen.append(extra.strip())
    if st.button("▶️  Run Comparison", type="primary"):
        if not chosen:
            st.warning("Select at least one query.")
            return
        with st.spinner("Running …"):
            m = compare(pipe, chosen)
        qw, tx = m["qwen"], m["text_only"]

        def w(k):
            return "win" if qw.get(k, 0) > tx.get(k, 0) else ""

        h(f'''<table class="cmp">
<tr><th>Metric</th><th>Text-Only</th><th>Qwen + Rerank</th></tr>
<tr><td>Avg Top Score</td><td>{tx["avg_top_score"]}</td><td class="{w("avg_top_score")}">{qw["avg_top_score"]}</td></tr>
<tr><td>Image Hit Ratio</td><td>{tx["image_ratio"]}</td><td class="{w("image_ratio")}">{qw["image_ratio"]}</td></tr>
<tr><td>Avg Latency (ms)</td><td>{tx["avg_latency"]}</td><td>{qw["avg_latency"]}</td></tr>
</table>''')


# ── Tab: Documents ────────────────────────────────────────────
def tab_docs(pipe):
    st.markdown("#### Document Library")
    if not pipe.total_vectors:
        show_empty("📚", "Nothing indexed yet.")
        return
    show_stats(pipe)
    files = {}
    for m in pipe.index.metas:
        f = m.get("source", "?")
        if f not in files:
            files[f] = {"text": 0, "image": 0}
        files[f][m.get("kind", "text")] += 1
    for fname, info in sorted(files.items()):
        total = info["text"] + info["image"]
        with st.expander(f"📄 **{fname}** — {total} chunks ({info['text']} text, {info['image']} image)"):
            samples = [m for m in pipe.index.metas if m.get("source") == fname][:5]
            for s in samples:
                ic = "📝" if s.get("kind") == "text" else "🖼️"
                st.markdown(f"{ic} `{s.get('chunk_id','')}` — {s.get('text','')[:180]}")


# ── Main ──────────────────────────────────────────────────────
def main():
    pipe = get_pipe()
    show_hero()
    sidebar(pipe)
    t1, t2, t3, t4 = st.tabs(["🔍  Search", "💡  Q & A", "📊  Eval", "📚  Docs"])
    with t1: tab_search(pipe)
    with t2: tab_qa(pipe)
    with t3: tab_eval(pipe)
    with t4: tab_docs(pipe)


main()
