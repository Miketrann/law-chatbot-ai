"""Chunking strategies for legal documents.

Two strategies following LightRAG pattern (lightrag/operate.py -> chunking_by_token_size):
1. Legal chunking: split by "Điều X." boundaries (domain-specific)
2. Token-size chunking: sliding window with overlap (generic, LightRAG default)
"""

import hashlib
import re
from pathlib import Path

import tiktoken

from app.config import settings

_tokenizer = tiktoken.get_encoding("cl100k_base")

ARTICLE_PATTERN = re.compile(
    r"^(Điều\s+\d+[a-z]?)\.\s*",
    re.MULTILINE,
)


def compute_chunk_id(content: str) -> str:
    return "chunk-" + hashlib.md5(content.encode()).hexdigest()[:12]


def _count_tokens(text: str) -> int:
    return len(_tokenizer.encode(text))


def chunk_by_legal_article(
    text: str,
    doc_name: str,
) -> list[dict]:
    """Split text by 'Điều X.' boundaries. Each chunk = one article."""
    splits = ARTICLE_PATTERN.split(text)

    chunks = []
    # splits[0] is preamble (before first Điều), then pairs of (header, body)
    preamble = splits[0].strip()
    if preamble and _count_tokens(preamble) > 50:
        chunks.append(
            {
                "chunk_id": compute_chunk_id(preamble),
                "content": preamble,
                "tokens": _count_tokens(preamble),
                "doc_name": doc_name,
                "article": "Phần mở đầu",
                "chunk_order": 0,
            }
        )

    for i in range(1, len(splits) - 1, 2):
        header = splits[i].strip()
        body = splits[i + 1].strip() if i + 1 < len(splits) else ""
        content = f"{header}. {body}".strip()

        if not content or _count_tokens(content) < 10:
            continue

        # If article is too long (>2x chunk size), sub-split by Khoản
        if _count_tokens(content) > settings.chunk_token_size * 2:
            sub_chunks = _split_long_article(content, doc_name, header, len(chunks))
            chunks.extend(sub_chunks)
        else:
            chunks.append(
                {
                    "chunk_id": compute_chunk_id(content),
                    "content": content,
                    "tokens": _count_tokens(content),
                    "doc_name": doc_name,
                    "article": header,
                    "chunk_order": len(chunks),
                }
            )

    return chunks


def _split_long_article(
    content: str, doc_name: str, article: str, start_order: int
) -> list[dict]:
    """Sub-split a long article by Khoản or by token window."""
    khoan_pattern = re.compile(r"(?=\n\d+\.\s)")
    parts = khoan_pattern.split(content)

    result = []
    for j, part in enumerate(parts):
        part = part.strip()
        if not part or _count_tokens(part) < 10:
            continue
        result.append(
            {
                "chunk_id": compute_chunk_id(part),
                "content": part,
                "tokens": _count_tokens(part),
                "doc_name": doc_name,
                "article": f"{article} (phần {j + 1})",
                "chunk_order": start_order + j,
            }
        )
    return result if result else [
        {
            "chunk_id": compute_chunk_id(content),
            "content": content,
            "tokens": _count_tokens(content),
            "doc_name": doc_name,
            "article": article,
            "chunk_order": start_order,
        }
    ]


def chunk_by_token_size(
    text: str,
    doc_name: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict]:
    """Sliding window chunking (LightRAG default strategy)."""
    chunk_size = chunk_size or settings.chunk_token_size
    overlap = overlap or settings.chunk_overlap
    step = chunk_size - overlap

    tokens = _tokenizer.encode(text)
    chunks = []

    for i, start in enumerate(range(0, len(tokens), step)):
        chunk_tokens = tokens[start : start + chunk_size]
        content = _tokenizer.decode(chunk_tokens).strip()
        if not content:
            continue
        chunks.append(
            {
                "chunk_id": compute_chunk_id(content),
                "content": content,
                "tokens": len(chunk_tokens),
                "doc_name": doc_name,
                "article": "",
                "chunk_order": i,
            }
        )

    return chunks


def chunk_all_documents(
    txt_dir: Path | None = None,
    strategy: str = "legal",
) -> list[dict]:
    """Chunk all .txt files in the processed directory."""
    txt_dir = txt_dir or (settings.data_processed_dir / "txt")
    txt_files = sorted(txt_dir.glob("*.txt"))

    chunk_fn = chunk_by_legal_article if strategy == "legal" else chunk_by_token_size
    all_chunks = []

    for txt_path in txt_files:
        text = txt_path.read_text(encoding="utf-8")
        doc_name = txt_path.stem
        doc_chunks = chunk_fn(text, doc_name)
        print(f"  {doc_name}: {len(doc_chunks)} chunks")
        all_chunks.extend(doc_chunks)

    print(f"\nTotal: {len(all_chunks)} chunks ({strategy} strategy)")
    return all_chunks
