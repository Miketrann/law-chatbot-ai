"""Build context string for LLM generation from retrieved chunks.

Assembles retrieved text chunks into a formatted context within a token budget.
"""

import tiktoken

_tokenizer = tiktoken.get_encoding("cl100k_base")


def _count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


def build_naive_context(
    chunks: list[dict],
    token_budget: int = 10000,
) -> str:
    """Build context from retrieved chunks within token budget."""
    chunk_text = _format_chunks(chunks, token_budget)
    return f"### Văn bản luật liên quan:\n{chunk_text}"


def _format_chunks(chunks: list[dict], budget: int) -> str:
    parts = []
    tokens_used = 0
    for c in chunks:
        header = f"[{c.get('doc_name', '')} - {c.get('article', '')}]"
        content = c["content"]
        block = f"{header}\n{content}\n"
        block_tokens = _count_tokens(block)
        if tokens_used + block_tokens > budget:
            remaining = budget - tokens_used - 50
            if remaining > 100:
                truncated = _tokenizer.decode(_tokenizer.encode(content)[:remaining])
                parts.append(f"{header}\n{truncated}...\n")
                tokens_used = budget
            continue
        parts.append(block)
        tokens_used += block_tokens
    return "\n".join(parts) if parts else "(không có)"
