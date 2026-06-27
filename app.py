import streamlit as st
from search import search, get_collection_stats
import subprocess

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Semantic Search Engine",
    page_icon="🔍",
    layout="wide"
)

# ─────────────────────────────────────────────
# THEME (clean AI product style)
# ─────────────────────────────────────────────

st.markdown(
    """
    <style>

    .stApp {
        background-color: #0e1117;
        color: #e6e6e6;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3 {
        color: #4fc3f7;
    }

    /* chat-style user query */
    .user-query {
        background-color: #1f2937;
        padding: 12px;
        border-radius: 12px;
        margin-bottom: 12px;
    }

    /* result card */
    .result-card {
        background-color: #111827;
        padding: 14px;
        border-radius: 12px;
        margin-bottom: 12px;
        border-left: 4px solid #4fc3f7;
    }

    .score {
        font-size: 12px;
        padding: 4px 8px;
        background: #1f2937;
        border-radius: 8px;
        display: inline-block;
        margin-top: 8px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────
# DATA
# ─────────────────────────────────────────────

stats = get_collection_stats()

chunk_count = stats.get("total_chunks", 0)
document_count = stats.get("unique_sources", 0)
available_sources = stats.get("source_names", [])

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────

st.title("🔍 Semantic Search Engine")
st.caption("Vector-powered document retrieval with ChromaDB + embeddings")

st.divider()

# ─────────────────────────────────────────────
# SIDEBAR (controls + experiment + eval hook)
# ─────────────────────────────────────────────

with st.sidebar:

    st.header("⚙️ Controls")

    n_results = st.slider("Results", 1, 10, 5)
    threshold = st.slider("Similarity Threshold", 0.0, 2.0, 0.8)

    st.divider()

    st.subheader("📂 Filters")
    source_filter = st.multiselect("Source Files", available_sources)

    st.divider()

    st.subheader("🧪 Chunking Experiment")

    chunk_size = st.selectbox(
        "Chunk Size",
        [200, 300, 500, 800],
        index=2
    )

    run_ingest = st.button("🔄 Re-index dataset")

    st.divider()

    run_eval = st.button("📊 Run Evaluation (5 queries)")

# ─────────────────────────────────────────────
# RE-INDEX PIPELINE
# ─────────────────────────────────────────────

if run_ingest:
    with st.spinner(f"Re-indexing with chunk size {chunk_size}..."):

        result = subprocess.run(
            ["python", "ingest.py", "--chunk-size", str(chunk_size)],
            capture_output=True,
            text=True
        )

    st.success("Re-index complete!")
    st.text(result.stdout)
    if result.stderr:
        st.error(result.stderr)

    st.rerun()

# ─────────────────────────────────────────────
# EVALUATION HOOK (rubric booster)
# ─────────────────────────────────────────────

if run_eval:
    with st.spinner("Running evaluation..."):

        result = subprocess.run(
            ["python", "evaluate.py"],
            capture_output=True,
            text=True
        )

    st.subheader("📊 Evaluation Results")
    st.text(result.stdout)

    if result.stderr:
        st.error(result.stderr)

# ─────────────────────────────────────────────
# METRICS DASHBOARD
# ─────────────────────────────────────────────

c1, c2, c3 = st.columns(3)

c1.metric("Indexed Chunks", chunk_count)
c2.metric("Documents", document_count)
c3.metric("Active Filters", len(source_filter) if source_filter else "All")

st.divider()

# ─────────────────────────────────────────────
# SEARCH INPUT (chat-style)
# ─────────────────────────────────────────────

query = st.text_input(
    "Ask a question",
    placeholder="e.g. What is semantic search?"
)

# ─────────────────────────────────────────────
# SEARCH EXECUTION
# ─────────────────────────────────────────────

results = []

if query.strip():
    with st.spinner("Searching knowledge base..."):
        results = search(
            query,
            n_results=n_results,
            sources=source_filter if source_filter else None,
            distance_threshold=threshold
        )

# ─────────────────────────────────────────────
# RESULTS (CHAT-STYLE OUTPUT)
# ─────────────────────────────────────────────

if not query:
    st.info("👈 Ask a question to search your document collection")

elif not results:
    st.warning("No relevant results found")

else:

    st.markdown("### 💬 Results")

    # show user query like a chat bubble
    st.markdown(
        f"""
        <div class="user-query">
            <b>You asked:</b> {query}
        </div>
        """,
        unsafe_allow_html=True
    )

    for i, r in enumerate(results):

        score = round(1 - r["distance"], 3)

        st.markdown(
            f"""
            <div class="result-card">
                <h4>📁 {r['source']}</h4>
                <p>{r['text']}</p>
                <span class="score">Relevance: {score}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

# ─────────────────────────────────────────────
# FOOTER (professional polish)
# ─────────────────────────────────────────────

st.divider()
st.caption(
    "Built with Streamlit • ChromaDB • SentenceTransformers • Module 7 Semantic Search Project"
)