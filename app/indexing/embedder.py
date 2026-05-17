"""Embedding wrapper using OpenAI API.

Uses text-embedding-3-small (1536 dims) for vector embeddings.
Supports saving/resuming progress to survive rate limits and crashes.
"""

import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from app.config import settings

_client = AsyncOpenAI(api_key=settings.openai_api_key)

BATCH_SIZE = 20
MAX_RETRIES = 8


def _checkpoint_path(name: str) -> Path:
    return settings.data_index_dir / f"embedding_checkpoint_{name}.json"


def _save_checkpoint(embeddings: list, total: int, name: str):
    """Save embedding progress to disk."""
    path = _checkpoint_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"done": len(embeddings), "total": total, "embeddings": embeddings}
    path.write_text(json.dumps(data), encoding="utf-8")


def _load_checkpoint(name: str) -> list | None:
    """Load saved embedding progress."""
    path = _checkpoint_path(name)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"    Resuming from checkpoint '{name}': {data['done']}/{data['total']} embeddings")
        return data["embeddings"]
    return None


async def _embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a batch with retry on rate limit."""
    for attempt in range(MAX_RETRIES):
        try:
            response = await _client.embeddings.create(
                model=settings.embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower() or "insufficient_quota" in str(e).lower():
                wait = 15 * (attempt + 1)
                print(f"    Rate limited, waiting {wait}s (attempt {attempt+1}/{MAX_RETRIES}): {str(e)[:150]}")
                await asyncio.sleep(wait)
            else:
                raise
    raise RuntimeError("Max retries exceeded for embedding")


async def embed_texts(texts: list[str], checkpoint_name: str = "chunks") -> list[list[float]]:
    """Embed a list of texts with checkpoint/resume support."""
    existing = _load_checkpoint(checkpoint_name)
    if existing and len(existing) == len(texts):
        print(f"    All {len(texts)} embeddings already cached, skipping.")
        return existing

    start_idx = 0
    all_embeddings: list[list[float]] = []
    if existing and len(existing) < len(texts):
        all_embeddings = existing
        start_idx = len(existing)

    for i in range(start_idx, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        batch = [t[:8000] if t else " " for t in batch]

        batch_embeddings = await _embed_batch(batch)
        all_embeddings.extend(batch_embeddings)

        done = len(all_embeddings)
        batch_num = (i - start_idx) // BATCH_SIZE + 1
        if batch_num % 5 == 0 or done == len(texts):
            print(f"    Embedded {done}/{len(texts)} texts")

        if batch_num % 10 == 0:
            _save_checkpoint(all_embeddings, len(texts), checkpoint_name)

    _save_checkpoint(all_embeddings, len(texts), checkpoint_name)
    return all_embeddings


async def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a small batch of texts directly (no checkpoint)."""
    cleaned = [t[:8000] if t else " " for t in texts]
    return await _embed_batch(cleaned)


async def embed_single(text: str) -> list[float]:
    """Embed a single text string."""
    response = await _client.embeddings.create(
        model=settings.embedding_model,
        input=[text[:8000] if text else " "],
    )
    return response.data[0].embedding
