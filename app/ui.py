"""Streamlit Chat UI for Labor Law RAG."""

import asyncio
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.indexing.embedder import embed_single
from app.indexing.vdb_manager import query_collection, get_or_create_collection
from app.retrieval.context_builder import build_naive_context
from app.generation.answer_generator import generate_answer


def run_async(coro):
    """Run async function in sync context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import nest_asyncio
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


async def rag_pipeline(query: str, top_k: int = 10) -> dict:
    """Full RAG pipeline returning answer + sources."""
    q_embedding = await embed_single(query)
    results = query_collection("chunk_vdb", q_embedding, top_k=top_k)

    chunks_for_context = []
    sources = []
    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        chunks_for_context.append({
            "content": doc,
            "doc_name": meta.get("doc_name", ""),
            "article": meta.get("article", ""),
        })
        sources.append({
            "doc_name": meta.get("doc_name", ""),
            "article": meta.get("article", ""),
            "distance": results["distances"][0][i],
            "preview": doc[:150],
        })

    context = build_naive_context(chunks_for_context)
    answer = await generate_answer(query, context)

    return {"answer": answer, "sources": sources[:5], "context_length": len(context)}


# ─── Streamlit UI ────────────────────────────────────────────

st.set_page_config(
    page_title="Tra cứu Pháp luật Lao động",
    page_icon="⚖️",
    layout="wide",
)

st.title("⚖️ Tra cứu Pháp luật Lao động Việt Nam")
st.caption(f"RAG Pipeline | {settings.llm_model} | {settings.embedding_model}")

# Sidebar
with st.sidebar:
    st.header("Cấu hình")
    top_k = st.slider("Số chunks retrieve (top_k)", 3, 20, 10)
    show_sources = st.checkbox("Hiện nguồn tham khảo", value=True)
    st.divider()
    st.markdown("**Corpus:**")
    try:
        col = get_or_create_collection("chunk_vdb")
        st.write(f"- {col.count()} chunks indexed")
    except Exception:
        st.write("- ChromaDB chưa sẵn sàng")
    st.markdown(f"**Model:** {settings.llm_model}")
    st.markdown(f"**Embedding:** {settings.embedding_model}")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources") and show_sources:
            with st.expander("📚 Nguồn tham khảo"):
                for s in msg["sources"]:
                    st.markdown(f"- **{s['doc_name']}** — {s['article']} (distance: {s['distance']:.3f})")
                    st.caption(s["preview"][:100] + "...")

# Chat input
if prompt := st.chat_input("Nhập câu hỏi pháp luật lao động..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Đang tìm kiếm và phân tích..."):
            result = run_async(rag_pipeline(prompt, top_k=top_k))

        st.markdown(result["answer"])

        if show_sources:
            with st.expander("📚 Nguồn tham khảo"):
                for s in result["sources"]:
                    st.markdown(f"- **{s['doc_name']}** — {s['article']} (distance: {s['distance']:.3f})")
                    st.caption(s["preview"][:100] + "...")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"],
    })
