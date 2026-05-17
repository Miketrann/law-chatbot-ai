"""Hybrid retrieval combining BM25 + Dense search via Reciprocal Rank Fusion.

RRF merges ranked lists from keyword (BM25) and semantic (dense vector) search
into a single ranking that benefits from both lexical and semantic matching.

Reference: Cormack et al., 2009 — Reciprocal Rank Fusion.
"""

from __future__ import annotations

from app.retrieval.bm25_search import BM25Retriever
from app.indexing.vdb_manager import query_collection
from app.indexing.embedder import embed_single


def reciprocal_rank_fusion(
    *ranked_lists: list[str],
    k: int = 60,
) -> list[str]:
    """Merge multiple ranked lists of chunk_ids using RRF.

    RRF score for document d = sum over all lists: 1 / (k + rank(d))
    k=60 is the standard constant from the original RRF paper.
    """
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


async def hybrid_search(
    query: str,
    bm25_retriever: BM25Retriever,
    top_k: int = 10,
    pre_fetch: int = 30,
) -> list[dict]:
    """Hybrid retrieval: BM25 + Dense vector search merged with RRF.

    1. BM25 retrieves top pre_fetch keyword matches
    2. Dense search retrieves top pre_fetch semantic matches
    3. RRF fuses both ranked lists
    4. Return top_k chunks from the fused ranking
    """
    bm25_ranked = [
        cid for cid, _ in bm25_retriever.search_with_ids(query, top_k=pre_fetch)
    ]

    q_embedding = await embed_single(query)
    dense_results = query_collection("chunk_vdb", q_embedding, top_k=pre_fetch)
    dense_ranked = []
    if dense_results and dense_results.get("ids"):
        dense_ranked = dense_results["ids"][0]

    fused_ids = reciprocal_rank_fusion(bm25_ranked, dense_ranked)[:top_k]

    chunks = []
    for chunk_id in fused_ids:
        chunk = bm25_retriever.get_chunk(chunk_id)
        if chunk:
            chunks.append(chunk)
        else:
            idx = dense_ranked.index(chunk_id) if chunk_id in dense_ranked else -1
            if idx >= 0 and dense_results.get("documents"):
                meta = dense_results["metadatas"][0][idx] if dense_results.get("metadatas") else {}
                chunks.append({
                    "chunk_id": chunk_id,
                    "content": dense_results["documents"][0][idx],
                    "doc_name": meta.get("doc_name", ""),
                    "article": meta.get("article", ""),
                })
    return chunks
