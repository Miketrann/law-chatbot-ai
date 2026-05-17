"""Parse data_1000_final.csv into chunks for indexing."""

import csv
from pathlib import Path

from app.config import settings
from app.data_pipeline.chunker import compute_chunk_id, _count_tokens


def parse_qa_csv(
    csv_path: Path | None = None,
) -> list[dict]:
    """Parse Q&A CSV into formatted text chunks.

    Each row becomes a chunk with format:
        Câu hỏi: {question}
        Trả lời: {answer}
        Căn cứ: {legal_basis}
    """
    csv_path = csv_path or (settings.data_raw_dir / "data_1000_final.csv")

    chunks = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            question = row.get("Câu hỏi", "").strip()
            answer = row.get("Trả lời", "").strip()
            basis = row.get("Căn cứ", "").strip()

            if not question or not answer:
                continue

            content = f"Câu hỏi: {question}\nTrả lời: {answer}"
            if basis:
                content += f"\nCăn cứ: {basis}"

            chunks.append(
                {
                    "chunk_id": compute_chunk_id(content),
                    "content": content,
                    "tokens": _count_tokens(content),
                    "doc_name": "data_1000_QA",
                    "article": f"QA_{i + 1}",
                    "chunk_order": i,
                }
            )

    print(f"Parsed {len(chunks)} Q&A pairs from {csv_path.name}")
    return chunks
