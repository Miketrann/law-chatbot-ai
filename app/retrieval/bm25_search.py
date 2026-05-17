"""BM25 keyword-based retrieval for legal document search.

Uses Okapi BM25 ranking on Vietnamese text with simple whitespace tokenization.
No embedding or API calls required.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi


_VN_STOPWORDS = {
    "và", "của", "là", "có", "được", "cho", "các", "này", "đó", "với",
    "theo", "trong", "từ", "đến", "về", "tại", "một", "những", "để",
    "do", "khi", "nếu", "hoặc", "nhưng", "mà", "thì", "đã", "sẽ",
    "đang", "cũng", "như", "không", "còn", "hay", "vì", "nên", "bởi",
    "trên", "dưới", "sau", "trước", "ra", "vào", "lên", "xuống",
}


def _tokenize_vn(text: str) -> list[str]:
    """Lowercase, remove punctuation, split whitespace, drop stopwords."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t and t not in _VN_STOPWORDS]


class BM25Retriever:
    """BM25-based retrieval over pre-chunked documents."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self._chunk_id_map = {c["chunk_id"]: c for c in chunks}
        corpus = [_tokenize_vn(c["content"]) for c in chunks]
        self.bm25 = BM25Okapi(corpus)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """Return top-k chunks ranked by BM25 score."""
        tokenized_query = _tokenize_vn(query)
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                chunk = dict(self.chunks[idx])
                chunk["bm25_score"] = float(scores[idx])
                results.append(chunk)
        return results

    def search_with_ids(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Return (chunk_id, score) pairs — used by hybrid RRF fusion."""
        tokenized_query = _tokenize_vn(query)
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = scores.argsort()[::-1][:top_k]
        return [
            (self.chunks[idx]["chunk_id"], float(scores[idx]))
            for idx in top_indices
            if scores[idx] > 0
        ]

    def get_chunk(self, chunk_id: str) -> dict | None:
        return self._chunk_id_map.get(chunk_id)
