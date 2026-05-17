"""Self-Reflection mechanism for RAG answer quality improvement.

Implements an iterative generate-evaluate-refine loop that scores each draft
answer using LLM confidence (self-rating), and regenerates if the score is
below a quality threshold.

Reference: Pham et al. (2026) — "A Self-Reflection Mechanism for Reducing
Hallucination in Vietnamese Legal Question Answering Systems"
"""

from __future__ import annotations

import json
import numpy as np

from openai import AsyncOpenAI

from app.config import settings
from app.generation.answer_generator import generate_answer

_client = AsyncOpenAI(api_key=settings.openai_api_key)


CONFIDENCE_PROMPT = """Bạn là giám khảo đánh giá câu trả lời pháp luật.

Ngữ cảnh pháp luật đã cung cấp:
{context}

Câu hỏi: {query}

Câu trả lời: {answer}

Đánh giá mức độ tin cậy của câu trả lời trên thang -5 đến 5:
- -5: Hoàn toàn không được hỗ trợ bởi ngữ cảnh, bịa đặt
- 0: Một phần được hỗ trợ, thiếu nhiều
- 5: Hoàn toàn chính xác, đầy đủ, có căn cứ rõ ràng

Kiểm tra:
1. Câu trả lời có bám sát nội dung ngữ cảnh không?
2. Các trích dẫn pháp lý có chính xác không?
3. Có thông tin nào bị bịa ra không?

Trả về JSON: {{"logit": <số từ -5 đến 5>, "issues": "<vấn đề nếu có>"}}"""


async def get_confidence_score(query: str, context: str, answer: str) -> float:
    """Ask LLM to self-rate confidence, normalize with sigmoid."""
    try:
        response = await _client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "user", "content": CONFIDENCE_PROMPT.format(
                    context=context[:3000],
                    query=query,
                    answer=answer[:2000],
                )},
            ],
            temperature=0.0,
            max_tokens=150,
        )
        text = response.choices[0].message.content or "{}"
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        data = json.loads(text)
        logit = float(data.get("logit", 0))
        logit = max(-5.0, min(5.0, logit))
        confidence = 1.0 / (1.0 + np.exp(-logit))
        return float(confidence)
    except Exception:
        return 0.5


REFINE_PROMPT_ADDITION = """

[PHẢN HỒI TỰ ĐÁNH GIÁ]
Câu trả lời trước đó chưa đạt chất lượng. Hãy cải thiện:
- Bám sát hơn vào nội dung luật được cung cấp
- Trích dẫn chính xác Điều/Khoản/Điểm
- Không thêm thông tin không có trong ngữ cảnh
- Trả lời đầy đủ và rõ ràng hơn"""


async def self_reflection_answer(
    query: str,
    context: str,
    max_iterations: int = 3,
    threshold: float = 0.75,
) -> dict:
    """Generate answer with self-reflection quality loop.

    Args:
        query: User question
        context: Retrieved legal context
        max_iterations: Maximum generation attempts
        threshold: Quality score threshold (0-1) to accept answer

    Returns:
        {
            "answer": str,
            "score": float,
            "attempts": int,
            "confidence": float,
            "history": list of per-attempt scores,
        }
    """
    history = []
    current_context = context
    best_answer = ""
    best_score = 0.0

    for attempt in range(max_iterations):
        if attempt > 0:
            current_context = context + REFINE_PROMPT_ADDITION

        answer = await generate_answer(query, current_context)

        confidence = await get_confidence_score(query, context, answer)
        score = confidence

        history.append({
            "attempt": attempt + 1,
            "score": round(score, 4),
            "confidence": round(confidence, 4),
        })

        if score > best_score:
            best_score = score
            best_answer = answer

        if score >= threshold:
            return {
                "answer": answer,
                "score": round(score, 4),
                "attempts": attempt + 1,
                "confidence": round(confidence, 4),
                "history": history,
            }

    return {
        "answer": best_answer,
        "score": round(best_score, 4),
        "attempts": max_iterations,
        "confidence": round(history[-1]["confidence"], 4),
        "history": history,
    }
