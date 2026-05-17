"""Answer generation using LLM with retrieved context.

Uses OpenAI API.
"""

from openai import AsyncOpenAI

from app.config import settings

_client = AsyncOpenAI(api_key=settings.openai_api_key)

SYSTEM_PROMPT = """Bạn là trợ lý pháp luật lao động Việt Nam chuyên nghiệp.

Quy tắc trả lời:
1. Trả lời chính xác, đầy đủ, bằng tiếng Việt
2. CHỈ dựa trên dữ liệu được cung cấp bên dưới, KHÔNG tự suy đoán
3. Luôn trích dẫn Căn cứ pháp lý cụ thể (Điều/Khoản/Điểm + tên văn bản luật)
4. Nếu thông tin không đủ để trả lời, nói rõ ràng
5. Cấu trúc trả lời: Trả lời ngắn gọn → Giải thích chi tiết → Căn cứ pháp lý

{context_data}"""


async def generate_answer(
    query: str,
    context: str,
) -> str:
    """Generate answer from query and context using LLM."""
    system = SYSTEM_PROMPT.format(context_data=context)

    response = await _client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": query},
        ],
        temperature=0.1,
        max_tokens=3000,
    )

    return response.choices[0].message.content or ""
