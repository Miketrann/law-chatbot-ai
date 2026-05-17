"""
Streamlit Interactive QA Demo — So sánh 3 phương pháp RAG
Chạy: streamlit run app/demo.py
"""

import sys
import time
import asyncio
from pathlib import Path

import streamlit as st

asyncio.set_event_loop_policy(asyncio.DefaultEventLoopPolicy())
try:
    import nest_asyncio
    nest_asyncio.apply()
except (ValueError, ImportError):
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.indexing.vdb_manager import query_collection
from app.indexing.embedder import embed_single
from app.retrieval.bm25_search import BM25Retriever
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.context_builder import build_naive_context
from app.generation.answer_generator import generate_answer


@st.cache_resource
def load_chunks():
    import json
    from app.config import settings
    chunks_path = settings.data_index_dir / "chunks_2level.json"
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks_map = json.load(f)
    chunks_list = list(chunks_map.values())
    return chunks_map, chunks_list


@st.cache_resource
def load_bm25(_chunks_list):
    return BM25Retriever(_chunks_list)


async def run_dense(query: str, top_k: int) -> dict:
    q_emb = await embed_single(query)
    results = query_collection("chunk_vdb", q_emb, top_k=top_k)
    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        chunks.append({
            "content": doc,
            "doc_name": meta.get("doc_name", ""),
            "article": meta.get("article", ""),
        })
    context = build_naive_context(chunks)
    answer = await generate_answer(query, context)
    return {"answer": answer, "chunks": chunks}


async def run_hybrid(query: str, bm25: BM25Retriever, top_k: int) -> dict:
    chunks = await hybrid_search(query, bm25, top_k=top_k)
    context = build_naive_context(chunks)
    answer = await generate_answer(query, context)
    return {"answer": answer, "chunks": chunks}


async def run_self_reflection(query: str, top_k: int) -> dict:
    from app.generation.self_reflection import self_reflection_answer
    q_emb = await embed_single(query)
    results = query_collection("chunk_vdb", q_emb, top_k=top_k)
    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        meta = results["metadatas"][0][i]
        chunks.append({
            "content": doc,
            "doc_name": meta.get("doc_name", ""),
            "article": meta.get("article", ""),
        })
    context = build_naive_context(chunks)
    result = await self_reflection_answer(query, context)
    return {"answer": result["answer"], "chunks": chunks}


METHODS = {
    "Dense RAG": run_dense,
    "Hybrid (RRF)": run_hybrid,
    "Dense + Self-Reflection": run_self_reflection,
}


def main():
    st.set_page_config(
        page_title="Labor Law RAG Demo",
        page_icon="⚖️",
        layout="wide",
    )

    st.title("⚖️ Vietnamese Labor Law — RAG Demo")
    st.caption("So sánh 3 phương pháp Retrieval-Augmented Generation cho hỏi đáp pháp luật lao động")

    with st.sidebar:
        st.header("Cấu hình")
        st.markdown(f"**LLM:** `{settings.llm_model}`")
        st.markdown(f"**Embedding:** `{settings.embedding_model}`")

        top_k = st.slider("TOP_K (số chunks retrieve)", 3, 20, 15)

        st.divider()
        st.subheader("Chọn methods")

        selected_methods = []
        for m in METHODS:
            if st.checkbox(m, value=True, key=f"cb_{m}"):
                selected_methods.append(m)

        st.divider()
        st.info("Mỗi method = 1-2 API calls (embedding + generation).")

    chunks_map, chunks_list = load_chunks()
    bm25 = load_bm25(chunks_list)

    query = st.text_area(
        "Nhập câu hỏi pháp luật lao động:",
        height=100,
        placeholder="Ví dụ: Người lao động bị sa thải vì vi phạm kỷ luật có được hưởng trợ cấp thôi việc không?",
    )

    col_btn, col_info = st.columns([1, 4])
    with col_btn:
        run_button = st.button("Chạy", type="primary", disabled=not query.strip())
    with col_info:
        if not selected_methods:
            st.error("Vui lòng chọn ít nhất 1 method ở sidebar.")

    if run_button and query.strip() and selected_methods:
        results = {}
        progress = st.progress(0, text="Đang xử lý...")

        for idx, method_name in enumerate(selected_methods):
            progress.progress(idx / len(selected_methods), text=f"Đang chạy: {method_name}...")

            start = time.time()
            try:
                method_fn = METHODS[method_name]
                if method_name == "Hybrid (RRF)":
                    res = asyncio.get_event_loop().run_until_complete(
                        method_fn(query, bm25, top_k)
                    )
                else:
                    res = asyncio.get_event_loop().run_until_complete(
                        method_fn(query, top_k)
                    )
            except Exception as e:
                res = {"answer": f"Lỗi: {e}", "chunks": []}

            elapsed = time.time() - start
            results[method_name] = {**res, "time": elapsed}

        progress.progress(1.0, text="Hoàn tất!")

        st.divider()
        st.subheader("Kết quả so sánh")

        tabs = st.tabs(list(results.keys()))
        for tab, (method_name, res) in zip(tabs, results.items()):
            with tab:
                st.markdown(f"**Thời gian:** {res['time']:.1f}s")
                st.markdown("---")
                st.markdown(res["answer"])

                with st.expander(f"Chunks đã retrieve ({len(res['chunks'])} chunks)", expanded=False):
                    for i, chunk in enumerate(res["chunks"]):
                        doc = chunk.get("doc_name", "N/A")
                        article = chunk.get("article", "N/A")
                        content = chunk.get("content", "")[:300]
                        st.markdown(f"**[{i+1}] {doc} — {article}**")
                        st.text(content + ("..." if len(chunk.get("content", "")) > 300 else ""))
                        st.markdown("---")

        st.subheader("Tổng hợp thời gian xử lý")
        time_data = {m: f"{r['time']:.1f}s" for m, r in results.items()}
        st.table(time_data)


if __name__ == "__main__":
    main()
