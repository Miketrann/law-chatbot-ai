"""Evaluation metrics for legal QA system.

Metrics:
- Token F1: SQuAD-style token overlap between prediction and gold answer
- ROUGE-1: Unigram overlap F-measure (content words only)
- ROUGE-L: Longest common subsequence F-measure
- Citation Precision/Recall/F1: Legal reference accuracy
- Context Precision: Fraction of retrieved chunks that are relevant
- Context Recall: Fraction of ground truth statements covered by retrieved chunks
- Correctness (LLM-as-judge): Semantic quality score 1-5
"""

import re
import json

from openai import AsyncOpenAI

from app.config import settings

_client = AsyncOpenAI(api_key=settings.openai_api_key)


# Vietnamese stopwords for content-focused metrics
# NOTE: Chỉ giữ function words (hư từ). KHÔNG loại thuật ngữ pháp lý
# vì chúng mang ý nghĩa chuyên ngành quan trọng cho domain luật.
_VN_STOPWORDS = frozenset([
    "là", "và", "của", "có", "được", "cho", "một", "không", "các", "trong",
    "này", "đó", "với", "những", "để", "theo", "từ", "tại", "về", "do",
    "khi", "thì", "đã", "sẽ", "bị", "phải", "nếu", "hoặc", "cũng", "nhưng",
    "hay", "đến", "như", "trên", "mà", "ra", "còn", "vào", "sau", "đều",
])


# ============================================================
# TEXT METRICS (deterministic, no API cost)
# ============================================================

def _normalize_vn(text: str) -> str:
    """Normalize Vietnamese text for metric computation."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _tokenize(text: str) -> list[str]:
    """Simple whitespace tokenization after normalization."""
    return _normalize_vn(text).split()


def _tokenize_content(text: str) -> list[str]:
    """Tokenize and remove stopwords — focus on content words only."""
    tokens = _tokenize(text)
    return [t for t in tokens if t not in _VN_STOPWORDS and len(t) > 1]


def token_f1(prediction: str, gold: str) -> dict:
    """SQuAD-style token-level F1 score using ALL tokens (no stopword removal).

    Standard SQuAD metric: includes all words for broader overlap measurement.
    Differs from ROUGE-1 which filters stopwords.
    """
    pred_tokens = _tokenize(prediction)
    gold_tokens = _tokenize(gold)

    if not gold_tokens and not pred_tokens:
        return {"token_f1": 1.0, "token_precision": 1.0, "token_recall": 1.0}
    if not gold_tokens or not pred_tokens:
        return {"token_f1": 0.0, "token_precision": 0.0, "token_recall": 0.0}

    common = set(pred_tokens) & set(gold_tokens)
    num_common = sum(min(pred_tokens.count(t), gold_tokens.count(t)) for t in common)

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"token_f1": round(f1, 4), "token_precision": round(precision, 4), "token_recall": round(recall, 4)}


def rouge_1(prediction: str, gold: str) -> dict:
    """ROUGE-1 F-measure based on unigram overlap (content words only).

    Higher scores than ROUGE-L because word order is not considered.
    """
    pred_tokens = _tokenize_content(prediction)
    gold_tokens = _tokenize_content(gold)

    if not gold_tokens and not pred_tokens:
        return {"rouge_1": 1.0}
    if not gold_tokens or not pred_tokens:
        return {"rouge_1": 0.0}

    common = set(pred_tokens) & set(gold_tokens)
    num_common = sum(min(pred_tokens.count(t), gold_tokens.count(t)) for t in common)

    precision = num_common / len(pred_tokens) if pred_tokens else 0
    recall = num_common / len(gold_tokens) if gold_tokens else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"rouge_1": round(f1, 4)}


def rouge_l(prediction: str, gold: str) -> dict:
    """ROUGE-L F-measure based on longest common subsequence.

    Measures structural similarity (word order matters).
    """
    pred_tokens = _tokenize(prediction)
    gold_tokens = _tokenize(gold)

    if not gold_tokens and not pred_tokens:
        return {"rouge_l": 1.0}
    if not gold_tokens or not pred_tokens:
        return {"rouge_l": 0.0}

    m, n = len(pred_tokens), len(gold_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i - 1] == gold_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs_len = dp[m][n]
    precision = lcs_len / m if m > 0 else 0
    recall = lcs_len / n if n > 0 else 0
    beta = 1.2
    f_score = ((1 + beta**2) * precision * recall / (beta**2 * precision + recall)
               if (precision + recall) > 0 else 0.0)

    return {"rouge_l": round(f_score, 4)}


# ============================================================
# CITATION METRICS
# ============================================================

LEGAL_REF_PATTERN = re.compile(
    r"(?:Điều|Khoản|Điểm|Nghị định|Thông tư|Luật|Bộ luật)"
    r"[\s\w/\-]+(?:\d{4})?",
    re.IGNORECASE,
)


def _normalize_citation(text: str) -> str:
    """Normalize a citation for comparison."""
    text = re.sub(r"\s+", " ", text.strip().rstrip("."))
    text = re.sub(r"(\d+)\s*/\s*(\d+)", r"\1/\2", text)
    return text.lower()


def extract_citations(text: str) -> set[str]:
    """Extract legal citations from text (Điều X, Khoản Y, etc.)."""
    raw_matches = LEGAL_REF_PATTERN.findall(text)
    normalized = set()
    for m in raw_matches:
        clean = _normalize_citation(m)
        if len(clean) > 5:
            normalized.add(clean)
    return normalized


def _citation_match(pred_cite: str, gold_cite: str) -> bool:
    """Check if two citations refer to the same legal reference.

    Uses number extraction for boundary-safe matching instead of substring.
    """
    pred_nums = re.findall(r"\d+", pred_cite)
    gold_nums = re.findall(r"\d+", gold_cite)

    if not pred_nums or not gold_nums:
        return pred_cite in gold_cite or gold_cite in pred_cite

    # Both must share the same key number (article/decree number)
    # and have similar legal reference type
    pred_types = set(re.findall(r"(điều|khoản|điểm|nghị định|thông tư|luật|bộ luật)", pred_cite))
    gold_types = set(re.findall(r"(điều|khoản|điểm|nghị định|thông tư|luật|bộ luật)", gold_cite))

    if not pred_types & gold_types:
        return False

    # For "Điều X": compare the article number specifically
    if "điều" in pred_types & gold_types:
        pred_dieu = re.search(r"điều\s+(\d+)", pred_cite)
        gold_dieu = re.search(r"điều\s+(\d+)", gold_cite)
        if pred_dieu and gold_dieu:
            if pred_dieu.group(1) != gold_dieu.group(1):
                return False

    # For decree/law numbers: compare full number (e.g., 145/2020)
    pred_decree = re.findall(r"\d+/\d+", pred_cite)
    gold_decree = re.findall(r"\d+/\d+", gold_cite)
    if pred_decree and gold_decree:
        if not set(pred_decree) & set(gold_decree):
            return False

    return True


def citation_precision_recall_f1(
    predicted_text: str,
    ground_truth_basis: str,
) -> dict:
    """Compute citation precision, recall, F1 between predicted and ground truth."""
    pred_citations = extract_citations(predicted_text)
    gt_citations = extract_citations(ground_truth_basis)

    if not gt_citations:
        return {"precision": 1.0 if not pred_citations else 0.0, "recall": 1.0, "f1": 1.0 if not pred_citations else 0.0}
    if not pred_citations:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Count predictions that match any gold citation
    pred_matches = 0
    for pc in pred_citations:
        for gc in gt_citations:
            if _citation_match(pc, gc):
                pred_matches += 1
                break

    # Count gold citations that match any prediction
    gold_matches = 0
    for gc in gt_citations:
        for pc in pred_citations:
            if _citation_match(pc, gc):
                gold_matches += 1
                break

    precision = pred_matches / len(pred_citations)
    recall = gold_matches / len(gt_citations)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


# ============================================================
# LLM-AS-JUDGE (semantic, costs API)
# ============================================================

JUDGE_PROMPT = """Bạn là giám khảo đánh giá chất lượng trả lời câu hỏi pháp luật.

Câu hỏi: {question}

Đáp án chuẩn: {ground_truth}

Câu trả lời cần đánh giá: {prediction}

Đánh giá theo thang điểm 1-5:
1 = Sai hoàn toàn hoặc không liên quan
2 = Đúng một phần nhỏ, thiếu nhiều thông tin quan trọng
3 = Đúng hướng nhưng thiếu chi tiết hoặc có sai sót
4 = Đúng phần lớn, chỉ thiếu vài chi tiết nhỏ
5 = Đúng hoàn toàn, đầy đủ và chính xác

Trả về JSON duy nhất: {{"score": <1-5>, "reason": "<giải thích ngắn>"}}"""


async def judge_correctness(
    question: str,
    ground_truth: str,
    prediction: str,
) -> dict:
    """Use LLM-as-judge to score answer correctness (1-5)."""
    try:
        response = await _client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(
                        question=question,
                        ground_truth=ground_truth[:2000],
                        prediction=prediction[:2000],
                    ),
                }
            ],
            temperature=0.0,
            max_tokens=200,
        )
        text = response.choices[0].message.content or "{}"
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        data = json.loads(text)
        return {"score": data.get("score", 0), "reason": data.get("reason", "")}
    except Exception as e:
        return {"score": 0, "reason": f"Judge error: {e}"}


# ============================================================
# CONTEXT PRECISION & RECALL (RAGAS-style, costs API)
# ============================================================

CONTEXT_PRECISION_PROMPT = """Bạn là giám khảo đánh giá chất lượng retrieval cho hệ thống QA pháp luật.

Câu hỏi: {question}

Đoạn văn bản (chunk) được retrieve:
---
{chunk}
---

Đoạn văn bản này CÓ HỮU ÍCH để trả lời câu hỏi trên không?
Trả về JSON: {{"relevant": true/false}}"""


CONTEXT_RECALL_PROMPT = """Bạn là giám khảo đánh giá độ bao phủ retrieval cho hệ thống QA pháp luật.

Câu hỏi: {question}

Đáp án chuẩn (ground truth): {ground_truth}

Tất cả các đoạn văn bản (chunks) đã retrieve:
---
{context}
---

Hãy tách đáp án chuẩn thành các mệnh đề (statements) riêng biệt.
Với MỖI mệnh đề, xác định xem nó có thể suy ra từ các chunks đã retrieve hay không.

Trả về JSON: {{"total_statements": <số mệnh đề>, "covered_statements": <số mệnh đề được cover>}}"""


async def context_precision(
    question: str,
    retrieved_chunks: list[str],
) -> dict:
    """Compute Context Precision: fraction of retrieved chunks that are relevant.

    Uses LLM to judge each chunk's relevance to the question.
    """
    if not retrieved_chunks:
        return {"context_precision": 0.0}

    relevant_count = 0
    weighted_sum = 0.0
    hits_at_k = 0

    for i, chunk in enumerate(retrieved_chunks):
        try:
            response = await _client.chat.completions.create(
                model=settings.llm_model,
                messages=[{
                    "role": "user",
                    "content": CONTEXT_PRECISION_PROMPT.format(
                        question=question,
                        chunk=chunk[:1500],
                    ),
                }],
                temperature=0.0,
                max_tokens=50,
            )
            text = response.choices[0].message.content or "{}"
            text = text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
            data = json.loads(text)
            is_relevant = data.get("relevant", False)
        except Exception:
            is_relevant = False

        if is_relevant:
            hits_at_k += 1
            relevant_count += 1
            weighted_sum += hits_at_k / (i + 1)

    if relevant_count == 0:
        return {"context_precision": 0.0}

    precision = weighted_sum / relevant_count
    return {"context_precision": round(precision, 4)}


async def context_recall(
    question: str,
    ground_truth: str,
    retrieved_chunks: list[str],
) -> dict:
    """Compute Context Recall: fraction of ground truth statements covered by retrieved chunks.

    Uses LLM to decompose ground truth into statements and check attribution.
    """
    if not retrieved_chunks or not ground_truth:
        return {"context_recall": 0.0}

    # Use ALL retrieved chunks with higher char limit per chunk
    context_text = "\n---\n".join(c[:1500] for c in retrieved_chunks)

    try:
        response = await _client.chat.completions.create(
            model=settings.llm_model,
            messages=[{
                "role": "user",
                    "content": CONTEXT_RECALL_PROMPT.format(
                        question=question,
                        ground_truth=ground_truth[:2000],
                        context=context_text[:8000],
                    ),
            }],
            temperature=0.0,
            max_tokens=100,
        )
        text = response.choices[0].message.content or "{}"
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        data = json.loads(text)
        total = data.get("total_statements", 1)
        covered = data.get("covered_statements", 0)
        if total <= 0:
            total = 1
        recall = min(covered / total, 1.0)
        return {"context_recall": round(recall, 4)}
    except Exception:
        return {"context_recall": 0.0}


# ============================================================
# AGGREGATION
# ============================================================

def compute_aggregate_metrics(results: list[dict]) -> dict:
    """Compute aggregate metrics across all evaluation results."""
    n = len(results)
    if n == 0:
        return {}

    avg_token_f1 = sum(r.get("token_f1", 0) for r in results) / n
    avg_rouge_1 = sum(r.get("rouge_1", 0) for r in results) / n

    ctx_p_values = [r["context_precision"] for r in results if r.get("context_precision") is not None]
    ctx_r_values = [r["context_recall"] for r in results if r.get("context_recall") is not None]
    avg_ctx_precision = sum(ctx_p_values) / len(ctx_p_values) if ctx_p_values else None
    avg_ctx_recall = sum(ctx_r_values) / len(ctx_r_values) if ctx_r_values else None

    avg_citation_p = sum(r["citation_precision"] for r in results) / n
    avg_citation_r = sum(r["citation_recall"] for r in results) / n
    avg_citation_f1 = sum(r["citation_f1"] for r in results) / n

    return {
        "num_questions": n,
        "token_f1_mean": round(avg_token_f1, 4),
        "rouge_1_mean": round(avg_rouge_1, 4),
        "context_precision_mean": round(avg_ctx_precision, 4) if avg_ctx_precision is not None else None,
        "context_recall_mean": round(avg_ctx_recall, 4) if avg_ctx_recall is not None else None,
        "citation_precision_macro": round(avg_citation_p, 4),
        "citation_recall_macro": round(avg_citation_r, 4),
        "citation_f1_macro": round(avg_citation_f1, 4),
    }
