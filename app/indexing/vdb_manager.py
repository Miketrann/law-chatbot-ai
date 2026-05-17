"""Vector database management using ChromaDB.

Stores text chunks with embeddings for cosine similarity retrieval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import chromadb

from app.config import settings

_chroma_client: Optional[chromadb.PersistentClient] = None


def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        persist_dir = str(settings.data_index_dir / "chromadb")
        _chroma_client = chromadb.PersistentClient(path=persist_dir)
    return _chroma_client


def get_or_create_collection(name: str) -> chromadb.Collection:
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


async def upsert_chunks(
    chunks: list[dict],
    embeddings: list[list[float]],
) -> None:
    """Store chunks with their embeddings in chunk_vdb."""
    collection = get_or_create_collection("chunk_vdb")

    seen = set()
    deduped_chunks = []
    deduped_embeddings = []
    for c, e in zip(chunks, embeddings):
        if c["chunk_id"] not in seen:
            seen.add(c["chunk_id"])
            deduped_chunks.append(c)
            deduped_embeddings.append(e)

    batch_size = 100
    for i in range(0, len(deduped_chunks), batch_size):
        batch_chunks = deduped_chunks[i : i + batch_size]
        batch_embeddings = deduped_embeddings[i : i + batch_size]

        collection.upsert(
            ids=[c["chunk_id"] for c in batch_chunks],
            embeddings=batch_embeddings,
            documents=[c["content"] for c in batch_chunks],
            metadatas=[
                {
                    "doc_name": c["doc_name"],
                    "article": c.get("article", ""),
                    "chunk_order": c["chunk_order"],
                }
                for c in batch_chunks
            ],
        )

    print(f"Upserted {len(deduped_chunks)} chunks to chunk_vdb (deduped from {len(chunks)})")


def query_collection(
    collection_name: str,
    query_embedding: list[float],
    top_k: int = 10,
) -> dict:
    """Query a collection by embedding vector."""
    collection = get_or_create_collection(collection_name)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return results


def save_chunks_json(chunks: list[dict], path: Path | None = None) -> Path:
    """Save chunks metadata as JSON for quick lookup."""
    path = path or (settings.data_index_dir / "chunks.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    chunk_map = {c["chunk_id"]: c for c in chunks}
    path.write_text(json.dumps(chunk_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(chunk_map)} chunks to {path}")
    return path


def load_chunks_json(path: Path | None = None) -> dict:
    path = path or (settings.data_index_dir / "chunks.json")
    return json.loads(path.read_text(encoding="utf-8"))
