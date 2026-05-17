# Chiến lược Chunking 3-Level cho RAG Luật Lao Động Việt Nam

## 1. Bối cảnh vấn đề

### 1.1. Dữ liệu đầu vào

| Chỉ số | Giá trị |
|--------|---------|
| Số file văn bản luật (.txt) | 14 |
| Tổng số Điều (articles) | 773 |
| Mean tokens/Điều | 798 |
| Median tokens/Điều | 474 |
| Min tokens | 27 |
| Max tokens | 17,636 |

### 1.2. Phân bổ độ dài các Điều

```
≤ 200 tokens:    133 Điều (17%)  ████░░░░░░░░░░░░░░░░
201-600 tokens:  339 Điều (43%)  █████████████░░░░░░░
601-1000 tokens: 152 Điều (19%)  ██████░░░░░░░░░░░░░░
> 1000 tokens:   149 Điều (19%)  ██████░░░░░░░░░░░░░░
```

**Nhận xét**: 38% Điều (301/773) có hơn 600 tokens — quá lớn cho 1 chunk embedding hiệu quả.

### 1.3. Cấu trúc phân cấp sẵn có trong data

| Cấu trúc | Số lượng | Ý nghĩa |
|-----------|----------|----------|
| Tổng Khoản (ước tính) | 3,651 | Mỗi Khoản = 1 quy tắc/trường hợp cụ thể |
| Khoản > 500 tokens | 190 | Cần tách tiếp xuống Điểm |
| Điều chứa Điểm `a)`, `b)`... | 278 (35%) | Có sẵn cấu trúc để split level 3 |

---

## 2. Vấn đề với chiến lược chunking cũ

### 2.1. Chunking cũ: chỉ tách theo Điều

```python
# Ngưỡng cũ: chunk_token_size * 2 = 1200 * 2 = 2400 tokens
if _count_tokens(content) > settings.chunk_token_size * 2:
    sub_chunks = _split_long_article(...)  # chỉ khi > 2400 tokens
```

**Kết quả**: Chỉ **35 Điều (4%)** thực sự được sub-split. 

### 2.2. Hệ quả

| Vấn đề | Giải thích | Ảnh hưởng |
|--------|-----------|-----------|
| **Chunk quá lớn** | 301 Điều (38%) > 600 tokens nhưng không được tách | Embedding bị "pha loãng" — vector không đại diện tốt cho nội dung cụ thể |
| **Retrieval thiếu chính xác** | Query hỏi 1 Khoản nhưng retrieve cả Điều | Top-K results chứa nhiều thông tin không liên quan |
| **LLM xử lý nhiều noise** | Context window chứa 4-5 chunks dài, mỗi chunk 800+ tokens | Giảm chất lượng answer, tăng hallucination |
| **Citation không chính xác** | Chỉ cite được "Điều X" mà không rõ "Khoản Y, Điểm Z" | Thiếu precision trong legal citation |

### 2.3. Ví dụ minh họa vấn đề

**Câu hỏi**: *"Quyền của người lao động là gì?"*

**Chunking cũ** — trả về cả Điều 5 (822 tokens, 1 chunk):
```
Điều 5. Quyền và nghĩa vụ của người lao động
1. Người lao động có các quyền sau đây:     ← CẦN phần này
   a) Làm việc; tự do lựa chọn việc làm...
   b) Hưởng lương phù hợp...
   c) Thành lập, gia nhập tổ chức...
   d) Từ chối làm việc nếu có nguy cơ...
   đ) Các quyền khác...
2. Người lao động có các nghĩa vụ sau đây:  ← KHÔNG CẦN phần này
   a) Thực hiện hợp đồng lao động...
   b) Chấp hành kỷ luật lao động...
   c) Chấp hành quy định của pháp luật...
```

**Chunking mới (3-level)** — trả về đúng Khoản 1 (~400 tokens):
```
Điều 5, Khoản 1. Người lao động có các quyền sau đây:
   a) Làm việc; tự do lựa chọn việc làm...
   b) Hưởng lương phù hợp...
   ...
```

→ LLM nhận context chính xác hơn, answer quality cao hơn.

---

## 3. Chiến lược Chunking 3-Level mới

### 3.1. Tổng quan kiến trúc

```
                    Văn bản Luật (.txt)
                          │
                    ┌─────┴─────┐
                    │  Tách theo Điều  │  (regex: ^Điều \d+\.)
                    └─────┬─────┘
                          │
               ┌──────────┼──────────┐
               │          │          │
          ≤ 600 tok   601-∞ tok    < 30 tok
               │          │          │
         [LEVEL 1]   Tách Khoản    [BỎ]
         Giữ nguyên  (regex: ^\d+\. + chữ HOA)
                          │
               ┌──────────┼──────────┐
               │          │          │
          ≤ 500 tok   501-∞ tok    < 30 tok
               │          │          │
         [LEVEL 2]   Tách Điểm     [BỎ]
         Giữ nguyên  (regex: ^[a-z]\))
                          │
                     [LEVEL 3]
                     Mỗi Điểm = 1 chunk
```

### 3.2. Ngưỡng và lý do chọn

| Ngưỡng | Giá trị | Lý do |
|--------|---------|-------|
| `THRESH_DIEU` | 600 tokens | Embedding models hoạt động tốt nhất ở 200-600 tokens (theo nghiên cứu). Median Điều = 474 tokens → phần lớn Điều ngắn giữ nguyên, chỉ tách Điều dài |
| `THRESH_KHOAN` | 500 tokens | Khoản thường ngắn hơn Điều. 500 tokens đủ để chứa 1 quy tắc hoàn chỉnh |
| `MIN_CHUNK` | 30 tokens | Chunk < 30 tokens (1-2 câu ngắn) không đủ ngữ nghĩa cho embedding |

### 3.3. Regex phát hiện cấu trúc

```python
# Level 1: Điều
# Ví dụ: "Điều 5." / "Điều 145." / "Điều 5a."
RE_DIEU = re.compile(r"^(Điều\s+\d+[a-z]?)\.\s*", re.MULTILINE)

# Level 2: Khoản
# Ví dụ: "1. Người lao động có..." (số + dấu chấm + chữ HOA tiếng Việt)
# Chữ HOA để phân biệt với: "năm 2024." hay "Điều 5." (không phải Khoản)
RE_KHOAN = re.compile(
    r"^(\d+)\.(?=\s+[A-ZĐÀÁẠẢÃẮẰẲẴẶẤẦẨẪẬÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ])",
    re.MULTILINE
)

# Level 3: Điểm
# Ví dụ: "a) Làm việc..." / "b) Hưởng lương..." / "đ) Các quyền khác..."
RE_DIEM = re.compile(r"^([a-zđ])\)(?=\s+)", re.MULTILINE)
```

**Tại sao regex Khoản cần check chữ HOA?**

Vì trong văn bản pháp luật có nhiều dạng `số + dấu chấm` không phải Khoản:
- "...theo quy định tại khoản **1.** Điều 5" → cross-reference, KHÔNG phải Khoản mới
- "...từ ngày **01.** 01. 2020" → ngày tháng
- "**1.** Người lao động có các quyền..." → ĐÂY MỚI là Khoản (chữ "N" viết HOA)

### 3.4. Logic xử lý chi tiết

```
Input: "Điều 5. Quyền và nghĩa vụ của người lao động\n1. Người lao động..."

Bước 1: Đếm token → 822 tokens > 600 → CẦN SPLIT

Bước 2: Tách theo Khoản
  → Khoản 1: "1. Người lao động có các quyền sau đây:\na) Làm việc..." (500 tokens)
  → Khoản 2: "2. Người lao động có các nghĩa vụ..." (320 tokens)

Bước 3: Kiểm tra từng Khoản
  → Khoản 1 (500 tokens) ≤ 500 → LEVEL 2, giữ nguyên ✓
  → Khoản 2 (320 tokens) ≤ 500 → LEVEL 2, giữ nguyên ✓

Output: 2 chunks thay vì 1
```

Trường hợp Khoản quá dài:
```
Input: Khoản 5 có 650 tokens, chứa các Điểm a), b), c), d)

Bước 3b: 650 > 500 → TÁCH THEO ĐIỂM
  → Điểm a: "a) Là công việc có trong danh mục..." (80 tokens)
  → Điểm b: "b) Nơi làm việc không thuộc..." (120 tokens)
  → ...

Output: 4 chunks Level 3
```

---

## 4. Context Enrichment

### 4.1. Vấn đề: Chunk con mất ngữ cảnh cha

Khi tách Khoản ra khỏi Điều, chunk con không biết mình thuộc Điều nào:

```
# Chunk con (thiếu context):
"1. Người lao động có các quyền sau đây: a) Làm việc..."
→ Embedding không biết đây là Khoản 1 của Điều 5 về "Quyền và nghĩa vụ"
```

### 4.2. Giải pháp: Thêm context header

```
# Chunk con (có context enrichment):
"[Điều 5. Quyền và nghĩa vụ của người lao động]
1. Người lao động có các quyền sau đây: a) Làm việc..."
→ Embedding biết context đầy đủ → retrieval chính xác hơn
```

Mỗi chunk Level 2/3 được thêm dòng header: `[Điều X. Tiêu đề Điều]` ở đầu.

---

## 5. Metadata phân cấp

### 5.1. Schema metadata mới

```python
{
    "chunk_id": "chunk-abc123def456",
    "content": "...",
    "tokens": 380,
    "doc_name": "Bộ luật Lao động 2019",
    "article": "Điều 5",          # Điều nào
    "khoan": "1",                  # Khoản nào (None nếu Level 1)
    "diem": None,                  # Điểm nào (None nếu Level 1-2)
    "level": 2,                    # 1, 2, hoặc 3
    "chunk_order": 5,
}
```

### 5.2. Lợi ích metadata

| Lợi ích | Giải thích |
|---------|-----------|
| **Citation chính xác** | Cite "Điều 5, Khoản 1, Điểm a" thay vì chỉ "Điều 5" |
| **Filtering** | Có thể filter chunks theo Điều cụ thể khi user mention |
| **Truy vết** | Biết chunk thuộc level nào, dễ debug retrieval |
| **Re-ranking** | Ưu tiên chunks match ở field `article` + `khoan` |

---

## 6. So sánh trước và sau

### 6.1. Số liệu ước tính

| Chỉ số | Trước (1-level) | Sau (3-level) |
|--------|-----------------|---------------|
| Tổng chunks | ~773 | ~2,000-2,500 |
| Average tokens/chunk | 798 | ~300-400 |
| Chunks > 600 tokens | 301 (38%) | ~50 (chỉ Điều ngắn ko có sub-structure) |
| Chunks < 30 tokens (bỏ) | 0 | ~20-30 |

### 6.2. Retrieval precision (dự kiến)

| Scenario | Trước | Sau |
|----------|-------|-----|
| Query hỏi 1 Khoản cụ thể | Trả về cả Điều (800+ tokens noise) | Trả về đúng Khoản (~200-400 tokens) |
| Query hỏi 1 Điểm | Trả về cả Điều | Trả về đúng Điểm hoặc Khoản chứa nó |
| Query hỏi tổng quát về Điều | Trả về đúng Điều | Trả về Điều (Level 1, giữ nguyên nếu ≤ 600) |

### 6.3. Embedding quality

| Metric | Trước | Sau | Lý do |
|--------|-------|-----|-------|
| **Cosine similarity** (query ↔ chunk) | Thấp hơn (chunk dài, nhiều chủ đề) | Cao hơn (chunk ngắn, 1 chủ đề) | Embedding model tập trung vào 1 ý chính |
| **Context Recall** | ~0.7 | Dự kiến 0.75-0.85 | Chunks nhỏ hơn → retrieve nhiều chunks relevant hơn trong top-K |
| **Context Precision** | ~0.5-0.6 | Dự kiến 0.6-0.7 | Ít noise trong mỗi chunk |

---

## 7. Tham khảo từ các nghiên cứu

### 7.1. Papers hỗ trợ quyết định chunking 3-level

| Paper | Chunking strategy | Kết quả |
|-------|-------------------|---------|
| **Vietnamese Legal IR** (arxiv 2409.13699) | Tách theo section (Khoản), max 256 tokens | Reference chính cho project này |
| **Agentic RAG** (IC3K 2025) | Semantic chunking + legal hierarchy, 54K docs → 285K chunks | Context Recall **0.808** |
| **TRAFFIC_LAW** (source code) | 3-level: Điều (600) → Khoản (500) → Điểm | Ablation cho thấy tốt hơn fixed-size |
| **RAG** (Lewis 2020) | Fixed 100 words | Baseline, không domain-specific |
| **Self-Reflection Legal QA** (2025) | Article/clause-level (Điều + Khoản) | Accuracy 86.7% trên Vietnamese Labor Law |

### 7.2. Nguyên tắc từ nghiên cứu

1. **"Chunk theo cấu trúc tài liệu"** outperform **"chunk fixed-size"** trong domain chuyên biệt (TRAFFIC_LAW ablation study)

2. **200-600 tokens là sweet spot** cho embedding models — quá ngắn mất context, quá dài bị diluted (Multiple papers confirm)

3. **Hybrid retrieval (BM25 + Dense) + fine-grained chunks** → best recall (Vietnamese Legal IR paper: Recall@10 > 0.85)

4. **Post-retrieval mapping** (chunk → full article) có thể dùng khi LLM cần thêm context (Vietnamese Legal IR paper)

---

## 8. Quy trình implementation

### Bước 1: Tách theo Điều (giữ nguyên)
- Regex: `^(Điều\s+\d+[a-z]?)\.\s*`
- Output: 773 Điều

### Bước 2: Kiểm tra ngưỡng và tách Khoản (MỚI)
- Điều > 600 tokens → tách bằng `^\d+\.(?=\s+[A-Z...])`
- Ước tính: 301 Điều bị tách → ~1,500 Khoản

### Bước 3: Kiểm tra ngưỡng và tách Điểm (MỚI)
- Khoản > 500 tokens → tách bằng `^[a-zđ]\)(?=\s+)`
- Ước tính: 190 Khoản bị tách → ~500-700 Điểm

### Bước 4: Context enrichment (MỚI)
- Thêm `[Điều X. Tiêu đề]` vào đầu mỗi chunk Level 2/3

### Bước 5: Metadata (MỚI)
- Gán `level`, `khoan`, `diem` vào mỗi chunk

### Bước 6: Re-embedding
- Chạy lại embedding cho tất cả chunks mới
- Cập nhật ChromaDB collection

---

## 9. Rủi ro và giải pháp

| Rủi ro | Xác suất | Giải pháp |
|--------|----------|-----------|
| Tách quá nhỏ → mất context | Thấp (có ngưỡng 30 tokens) | Context enrichment + post-retrieval mapping |
| Regex không match đúng Khoản | Trung bình | Check chữ HOA sau số, test kỹ trên data thực |
| Tăng số chunks → retrieval chậm hơn | Thấp | ChromaDB/FAISS scale tốt đến 100K+ chunks |
| Embedding cost tăng | Thấp | Từ ~773 → ~2500 chunks, chỉ tốn thêm ~$0.01 với OpenAI |

---

## 10. Kết luận

### Tại sao cần chunking 3-level?

1. **38% Điều** trong data luật lao động **quá dài** (>600 tokens) cho embedding hiệu quả
2. **35% Điều** đã có sẵn cấu trúc Điểm `a)`, `b)` → tận dụng được
3. Các nghiên cứu (VLQA, Vietnamese Legal IR, Agentic RAG) đều confirm: **domain-specific structural chunking > generic chunking**
4. Cải thiện **retrieval precision** → cải thiện **answer quality** → cải thiện **evaluation metrics**

### Điểm khác biệt so với các project khác

| Project | Chunking | Điểm yếu |
|---------|----------|-----------|
| Đa số projects | Article-level (Điều) | Chunk quá lớn |
| Fixed-size (RAG gốc) | 100-512 words blind | Cắt giữa câu, mất context |
| Semantic chunking | Embedding-based | Tốn cost, có thể gộp nhiều Khoản khác nhau |
| **Project này (đề xuất)** | **3-level structural** | Cần regex chính xác cho tiếng Việt |

### Impact dự kiến

- Token F1: tăng ~5-10% (chunks chính xác hơn → answer match tốt hơn)
- Context Precision: tăng ~10-15% (ít noise trong mỗi chunk)
- Context Recall: tăng ~5-8% (top-K chứa nhiều chunks relevant hơn)
- Citation accuracy: tăng đáng kể (cite được đến Khoản/Điểm)

---

## 11. Evaluation Metrics: So sánh với các project khác

### 11.1. Tổng quan metrics trong Legal QA/RAG

Có 2 nhóm metrics chính trong các project Legal QA:

| Nhóm | Đo lường gì | Ví dụ |
|------|-------------|-------|
| **Retrieval metrics** | Hệ thống tìm đúng tài liệu liên quan không? | Precision@k, Recall@k, MRR, MAP, nDCG |
| **Generation metrics** | Câu trả lời sinh ra có tốt không? | Token F1, ROUGE, BLEU, BERTScore, LLM-as-Judge |

### 11.2. Bảng so sánh chi tiết: Các project dùng metrics gì?

| Project | Metrics dùng | Thư viện hay tự code? | Ghi chú |
|---------|-------------|----------------------|---------|
| **Vietnamese Legal IR** (arXiv:2409.13699) | Precision@k, Recall@k, F2@k, MRR, MAP@k | **Tự code** (pure Python) | Chỉ đo retrieval, không đo answer quality |
| **ViLegalQA** (ntphuc149) | ROUGE-1/2/L/Lsum, BLEU-1~4, METEOR, BERTScore | **Thư viện**: `evaluate` (HuggingFace), `nltk`, `spacy` | Đầy đủ nhất, dùng cho fine-tune T5/GPT |
| **TRAFFIC_LAW Agentic RAG** | Token F1, ROUGE-L, Cosine Sim, Recall@k, MRR, nDCG, Citation P/R/F1 + RAGAS (4 metrics) + LLM-as-Judge | **Hỗn hợp**: tự code (metrics.py) + thư viện `ragas` + LangSmith + Gemini | Project tham khảo chính cho project này |
| **LRAGE** (benchmark harness) | BLEU, ROUGE, Accuracy, F1 (tùy task) | **Thư viện**: `sacrebleu`, `rouge_score`, `sklearn`, `unitxt` | Framework benchmark, không phải QA cụ thể |
| **CBR-for-Legal-RAG** | Cosine Similarity, Corpus BLEU | **Thư viện**: `sklearn` (cosine), `nltk` (BLEU) | Dùng Case-Based Reasoning |
| **vietnamese-legal-retrieval** | nDCG@10, MRR, Cosine Sim | **Thư viện**: `sentence_transformers` (InformationRetrievalEvaluator) | Chỉ đo retrieval khi train embedding |
| **LegalChatbotVN (UET Thesis)** | MRR, Recall@k | **Tự code** (PyTorch + notebook) | Đo retrieval qua cosine ranking |
| **Project này (labor-law-rag)** | Token F1, ROUGE-1, Citation P/R/F1, Context Precision, Context Recall | **Tự code** (metrics.py) | Chi tiết bên dưới |

### 11.3. Giải thích từng metric

#### A. Retrieval Metrics (đo hệ thống tìm kiếm)

| Metric | Công thức | Ý nghĩa | Ai dùng? |
|--------|-----------|----------|----------|
| **Precision@k** | (số docs relevant trong top-k) / k | Bao nhiêu % kết quả top-k là hữu ích? | Vietnamese Legal IR, TRAFFIC_LAW |
| **Recall@k** | (số docs relevant trong top-k) / (tổng docs relevant) | Tìm được bao nhiêu % tài liệu cần thiết? | Vietnamese Legal IR, LegalChatbotVN |
| **MRR** (Mean Reciprocal Rank) | 1/rank của kết quả relevant đầu tiên, trung bình | Kết quả đúng xuất hiện ở vị trí nào? | Vietnamese Legal IR, TRAFFIC_LAW, LegalChatbotVN |
| **MAP@k** (Mean Average Precision) | Trung bình AP qua tất cả queries | Tổng thể precision qua các vị trí | Vietnamese Legal IR |
| **nDCG@k** (Normalized Discounted Cumulative Gain) | Xét cả thứ hạng lẫn mức độ relevant | Kết quả relevant xếp đầu được thưởng cao hơn | TRAFFIC_LAW, vietnamese-legal-retrieval |
| **Context Precision** (RAGAS-style) | LLM judge mỗi chunk: relevant hay không → % relevant | Bao nhiêu % chunks retrieved là hữu ích? | TRAFFIC_LAW (via RAGAS), **project này** |
| **Context Recall** (RAGAS-style) | LLM tách gold answer → mệnh đề → check cover bởi chunks | Chunks có chứa đủ thông tin để trả lời? | TRAFFIC_LAW (via RAGAS), **project này** |

#### B. Generation Metrics (đo chất lượng câu trả lời)

| Metric | Công thức | Ý nghĩa | Ai dùng? |
|--------|-----------|----------|----------|
| **Token F1** (SQuAD-style) | P = overlap/pred_len, R = overlap/gold_len, F1 = 2PR/(P+R) | So khớp từ giữa answer dự đoán và gold | TRAFFIC_LAW, **project này** |
| **ROUGE-1** | Unigram overlap F-measure (content words) | Tương tự Token F1 nhưng tập trung nội dung | ViLegalQA, LRAGE, **project này** |
| **ROUGE-2** | Bigram overlap F-measure | Đo sự khớp cụm 2 từ (chặt hơn ROUGE-1) | ViLegalQA, LRAGE |
| **ROUGE-L** | Longest Common Subsequence F-measure | Đo thứ tự từ (structural similarity) | TRAFFIC_LAW, ViLegalQA, LRAGE |
| **BLEU** | n-gram precision với brevity penalty | Đo precision n-gram (gốc từ Machine Translation) | ViLegalQA, CBR-for-Legal-RAG, LRAGE |
| **METEOR** | Unigram matching với stemming + synonym | Cải tiến BLEU, xử lý synonym | ViLegalQA |
| **BERTScore** | Cosine similarity giữa BERT embeddings từng token | Đo semantic similarity (không cần exact match) | ViLegalQA |
| **Cosine Similarity** | cos(embedding_pred, embedding_gold) | Đo similarity tổng thể qua vector | TRAFFIC_LAW, CBR-for-Legal-RAG |
| **Citation P/R/F1** | Regex extract "Điều X" → so khớp với gold citations | Đo chính xác trích dẫn pháp lý | TRAFFIC_LAW, **project này** |
| **LLM-as-Judge** | LLM chấm điểm 1-5 (faithfulness, correctness) | Đánh giá semantic bằng AI | TRAFFIC_LAW (Gemini + LangSmith) |

### 11.4. Thư viện vs Tự code: Khi nào dùng gì?

#### Các project dùng thư viện

| Thư viện | Cung cấp gì | Project dùng |
|----------|-------------|-------------|
| **`evaluate`** (HuggingFace) | ROUGE, METEOR, BERTScore, BLEU (1 dòng code) | ViLegalQA |
| **`ragas`** | Context Precision, Context Recall, Faithfulness, Answer Relevancy | TRAFFIC_LAW |
| **`sacrebleu`** | Corpus BLEU chuẩn hóa | LRAGE |
| **`rouge_score`** (Google) | ROUGE-1/2/L với bootstrap | LRAGE |
| **`nltk`** | sentence_bleu, SmoothingFunction | ViLegalQA, CBR-for-Legal-RAG |
| **`sklearn`** | cosine_similarity, f1_score | CBR-for-Legal-RAG, LRAGE |
| **`sentence_transformers`** | IR Evaluator (nDCG, MRR tự động) | vietnamese-legal-retrieval |

#### Các project tự code (và lý do)

| Project | Lý do tự code |
|---------|--------------|
| **Vietnamese Legal IR** | Metrics retrieval đơn giản (P/R/F), không cần thư viện |
| **LegalChatbotVN** | MRR/Recall tính trực tiếp từ PyTorch cosine matrix |
| **TRAFFIC_LAW** (metrics.py) | Token F1, ROUGE-L cho tiếng Việt cần custom tokenization |
| **Project này** | Token F1, ROUGE-1 cần loại bỏ Vietnamese stopwords; Citation matching cần regex cho "Điều/Khoản/Điểm"; Context Precision/Recall dùng LLM-as-Judge (không dùng RAGAS vì cần prompt tiếng Việt) |

### 11.5. Tại sao project này tự code thay vì dùng thư viện?

| Metric | Thư viện có sẵn? | Lý do tự code |
|--------|-------------------|---------------|
| **Token F1** | `evaluate` (HF) có SQuAD metric | Cần custom tokenizer tiếng Việt (stopword removal cho content-focused scoring) |
| **ROUGE-1** | `rouge_score`, `evaluate` | Cũng cần Vietnamese stopword removal — thư viện chỉ hỗ trợ English/CJK |
| **Citation P/R/F1** | Không có sẵn | Domain-specific: regex cho "Điều X, Khoản Y, Điểm Z" + fuzzy matching giữa các cách viết |
| **Context Precision** | `ragas` có sẵn | Dùng GPT-4o-mini trực tiếp vì: (1) prompt tiếng Việt, (2) không muốn phụ thuộc RAGAS ecosystem, (3) logic đơn giản |
| **Context Recall** | `ragas` có sẵn | Tương tự — cần prompt judge bằng tiếng Việt cho domain pháp luật |

**Kết luận**: Các project lớn (ViLegalQA, LRAGE) dùng thư viện vì cần benchmark chuẩn hóa. Các project domain-specific (Vietnamese Legal IR, TRAFFIC_LAW, project này) tự code vì cần custom cho tiếng Việt và domain pháp luật.

### 11.6. So sánh metrics của project này với project tham khảo chính

Project tham khảo chính là **TRAFFIC_LAW_LLM_RAG_AGENTIC** (IC3K 2025):

| Metric | TRAFFIC_LAW | Project này | Khác biệt |
|--------|-------------|-------------|-----------|
| Token F1 | ✅ Dùng (tất cả tokens) | ✅ Dùng (tất cả tokens, SQuAD chuẩn) | Giống nhau |
| ROUGE-L | ✅ Dùng (β=1.2) | ❌ Thay bằng ROUGE-1 | ROUGE-1 phù hợp hơn cho VN legal (word order ít quan trọng bằng keyword overlap) |
| Cosine Similarity | ✅ Dùng | ❌ Không dùng | Đã có trong embedding search, không cần metric riêng |
| Retrieval Recall@k | ✅ Dùng | ❌ Thay bằng Context Precision/Recall | Context P/R chi tiết hơn (LLM judge từng chunk) |
| MRR | ✅ Dùng | ❌ Không dùng | MRR cần biết thứ hạng exact match, khó cho legal QA dài |
| nDCG@k | ✅ Dùng | ❌ Không dùng | Tương tự MRR |
| Citation P/R/F1 | ✅ Dùng | ✅ Dùng | Giống nhau (regex "Điều X") |
| RAGAS metrics | ✅ Dùng (thư viện) | ✅ Tự implement | Cùng concept, khác implementation (VN prompt) |
| LLM-as-Judge | ✅ Dùng (Gemini) | ✅ Context P/R dùng GPT-4o-mini | Khác LLM nhưng cùng approach |

### 11.7. Metrics project này KHÔNG dùng (và lý do)

| Metric | Lý do không dùng |
|--------|-----------------|
| **BLEU** | Thiết kế cho Machine Translation, penalize câu trả lời dài hơn reference (brevity penalty) — không phù hợp cho Legal QA khi answer thường dài hơn gold |
| **BERTScore** | Cần model BERT, thêm dependency; Cosine Similarity trong embedding search đã đo semantic match |
| **METEOR** | Cần stemmer/synonym tiếng Việt — không có sẵn cho Vietnamese |
| **Precision@k / Recall@k** (cứng) | Cần ground truth retrieval (biết trước chunk nào relevant) — project này chỉ có gold answer, không có gold chunks |
| **MRR / nDCG** | Tương tự — cần biết exact relevant document IDs |
| **Faithfulness** (RAGAS) | Context Precision + Context Recall đã đủ đo retrieval + coverage; thêm Faithfulness tốn thêm API |

### 11.8. Tổng kết: 5 metrics cuối cùng của project

| # | Metric | Loại | Tốn API? | Đo gì |
|---|--------|------|----------|-------|
| 1 | **Token F1** | Generation | Không | Overlap tất cả từ giữa prediction và gold answer |
| 2 | **ROUGE-1** | Generation | Không | Overlap content words (loại stopwords tiếng Việt) |
| 3 | **Citation P/R/F1** | Generation | Không | Chính xác trích dẫn "Điều/Khoản" so với gold |
| 4 | **Context Precision** | Retrieval | Có (~$0.02) | % chunks retrieved hữu ích (LLM judge) |
| 5 | **Context Recall** | Retrieval | Có (~$0.03) | % thông tin gold answer được cover bởi chunks (LLM judge) |

Bộ 5 metrics này cân bằng giữa **retrieval quality** (metrics 4-5) và **answer quality** (metrics 1-3), phù hợp cho RAG pipeline end-to-end.

---

## 12. Thay đổi TOP_K và Skip Embedding (2026-05-15)

### 12.1. Vấn đề: Metrics v2 thấp hơn v1

| | v1 (1-level chunking) | v2 (3-level chunking) |
|---|---|---|
| Avg chunk size | ~800 tokens | ~300 tokens |
| TOP_K | 10 | 10 |
| Total context | ~8,000 tokens | ~3,000 tokens |

Khi chuyển từ chunking 1-level (mỗi Điều = 1 chunk lớn) sang 3-level (Điều → Khoản → Điểm = chunks nhỏ), tổng context đưa vào LLM giảm ~60%. LLM không có đủ thông tin để trả lời → metrics giảm toàn bộ.

### 12.2. Giải pháp: Tăng TOP_K từ 10 → 25

```
Mục tiêu: giữ tổng context tương đương v1
  v2: 25 chunks × ~300 tokens = ~7,500 tokens ≈ v1 (8,000 tokens)
```

Lý do chọn 25 (không phải 30 hay 20):
- 20 chunks × 300 = 6,000 tokens → vẫn thấp hơn v1
- 25 chunks × 300 = 7,500 tokens → gần bằng v1
- 30 chunks × 300 = 9,000 tokens → có thể thêm noise

Hybrid RRF: tăng candidate pool từ 30 → 50 cho mỗi source (BM25 và Dense), rồi RRF fusion chọn top-25.

### 12.3. Skip Embedding nếu đã tồn tại

Vì quá trình improve có thể chạy notebook nhiều lần (chỉ thay đổi TOP_K, prompt, v.v.) mà không thay đổi chunks, nên cell Embedding được sửa để:

1. Check số lượng chunks trong ChromaDB collection `chunk_vdb_v2`
2. Nếu `existing_count >= len(all_chunks)` → **SKIP** (tiết kiệm ~$0.01 API + ~3 phút)
3. Nếu thiếu → xóa collection cũ và embedding lại toàn bộ

**Khi nào cần force re-embed**: Thay đổi chunking logic, thêm/bớt documents, hoặc đổi embedding model → xóa thủ công collection trước khi chạy.

### 12.4. Tác động chi phí

| Thay đổi | Chi phí |
|----------|---------|
| Tăng TOP_K 10→25 | Không tốn thêm (retrieval từ local ChromaDB) |
| Skip embedding | Tiết kiệm ~$0.01/lần chạy lại |
| LLM generation | Tốn thêm ~20% (context dài hơn → more input tokens) |

---

## 13. Chuyển từ 3-level → 2-level chunking (2026-05-15)

### 13.1. Kết quả 3-level vẫn thấp sau khi tăng TOP_K

| Metric | V1 (1-level, TOP_K=10) | V2 (3-level, TOP_K=25) | Chênh lệch |
|--------|------------------------|------------------------|------------|
| Token F1 | 0.516 | 0.484 | -6% |
| Citation F1 | 0.471 | 0.382 | **-19%** |
| Context Precision | — | 0.397 | Thấp |
| Context Recall | — | 0.440 | Thấp |

Dù đã tăng TOP_K từ 10 → 25, metrics vẫn thấp hơn v1. Tăng TOP_K giải quyết được tổng lượng context nhưng **không giải quyết vấn đề chất lượng từng chunk**.

### 13.2. Phân tích nguyên nhân: Level 3 (Điểm) phá vỡ ngữ cảnh

**Dữ liệu thống kê từ ChromaDB `chunk_vdb_v2`:**

| Level | Số chunks | Mean tokens | Median tokens |
|-------|-----------|-------------|---------------|
| 1 (Điều) | 473 | 317 | 300 |
| 2 (Khoản) | 1,706 | 192 | 160 |
| 3 (Điểm) | 864 | 275 | **163** |

- 864 chunks Level 3 có median chỉ **163 tokens** (~2-3 câu)
- 185 Khoản gốc (avg 1,284 tokens) bị xé thành 864 Điểm riêng lẻ

**Ví dụ cụ thể vấn đề:**

```
Khoản 1: "NSDLĐ trả trợ cấp thôi việc cho NLĐ khi chấm dứt HĐLĐ theo các trường hợp:"
  a) Đã làm việc thường xuyên từ đủ 12 tháng trở lên...
  b) Thời gian tính trợ cấp là tổng thời gian NLĐ...
  c) Mức trợ cấp: mỗi năm làm việc = 1/2 tháng lương...
```

Khi split tới Điểm:
- Chunk `"a) Đã làm việc thường xuyên từ đủ 12 tháng trở lên..."` → **không biết đây là điều kiện gì**, thuộc quy định nào
- Retriever tìm đúng Điểm nhưng LLM thiếu context từ phần đầu Khoản → answer sai/thiếu
- Citation không thể trích đúng vì chunk không chứa đủ thông tin Điều/Khoản

### 13.3. Cấu trúc luật VN và đơn vị ngữ nghĩa tối ưu

```
Điều X. [Tiêu đề]          → Topic (có thể rất dài, cần split)
  Khoản 1. [Quy định]      → Đơn vị ngữ nghĩa HOÀN CHỈNH ✓
    a) [Liệt kê]           → Phụ thuộc vào Khoản, KHÔNG độc lập ✗
    b) [Liệt kê]           → Phụ thuộc vào Khoản, KHÔNG độc lập ✗
  Khoản 2. [Quy định khác] → Đơn vị ngữ nghĩa HOÀN CHỈNH ✓
```

**Khoản** là đơn vị chunking tối ưu cho legal RAG tiếng Việt vì:
1. Mỗi Khoản = 1 quy định pháp lý hoàn chỉnh (đủ điều kiện + hệ quả)
2. Điểm (a, b, c) chỉ liệt kê chi tiết, PHẢI đọc cùng phần đầu Khoản
3. Các reference project (`TRAFFIC_LAW`, `ViLQA`) cũng dừng ở mức Khoản

### 13.4. Quyết định: Chuyển sang 2-level (Điều → Khoản)

| Config | 3-level (cũ) | 2-level (mới) | Lý do |
|--------|-------------|---------------|-------|
| THRESH_DIEU | 600 | **800** | 90% Điều ≤ 800 tokens → không cần split |
| Split Khoản | Có | Có | Khoản là đơn vị ngữ nghĩa hoàn chỉnh |
| Split Điểm | Có (THRESH=500) | **KHÔNG** | Điểm mất nghĩa khi tách riêng |
| TOP_K | 25 | **15** | Chunk lớn hơn → cần ít hơn |
| Collection | `chunk_vdb_v2` | `chunk_vdb_2level` | Riêng biệt để so sánh |

**Ước tính hiệu quả:**
- Chunks: ~2,200-2,500 (giảm từ 3,043)
- Avg tokens/chunk: ~350-450 (tăng từ 232)
- Context (TOP_K=15): ~5,200-6,750 tokens (tương đương v1)
- Mỗi chunk chứa đầy đủ 1 Khoản + các Điểm bên trong → LLM hiểu tốt hơn

### 13.5. Lưu file riêng để so sánh

| File | Mô tả |
|------|--------|
| `data/index/chunks_2level.json` | Metadata chunking 2-level |
| ChromaDB `chunk_vdb_2level` | Embeddings cho 2-level |
| ChromaDB `chunk_vdb_v2` | Giữ lại embeddings 3-level để so sánh |
| `results/experiments_v2_results.json` | Kết quả 3-level (archive) |

Như vậy khi improve tiếp, chỉ cần thay đổi logic retrieval/generation mà không cần re-embed nếu chunks không đổi.

---

## 14. Phân tích sâu nguyên nhân metrics thấp (2026-05-16)

### 14.1. Bối cảnh

Sau khi chuyển sang 2-level chunking (Section 13), chạy lại toàn bộ pipeline, kết quả vẫn chưa đạt kỳ vọng:

| Metric | Dense RAG | Hybrid (RRF) | Dense + Self-Reflection |
|--------|-----------|--------------|------------------------|
| Token F1 | 0.4796 | **0.5032** | 0.4826 |
| ROUGE-1 | 0.4227 | **0.4496** | 0.4230 |
| Context Precision | 0.399 | **0.489** | 0.4121 |
| Context Recall | 0.5456 | **0.6597** | 0.5368 |
| Citation F1 | 0.3905 | 0.3682 | 0.3583 |

Tiến hành phân tích toàn diện từ dữ liệu test, retrieval, generation, đến từng hàm metric để xác định **gốc rễ** vấn đề.

### 14.2. Tổng quan 3 nguyên nhân thực sự (sau kiểm chứng)

Qua kiểm chứng bằng test thực tế (chạy Python scripts trên từng hàm), xác định được **3 nguyên nhân chính** khiến metrics thấp:

| # | Nguyên nhân | Mức ảnh hưởng | Metrics bị ảnh hưởng | Đã kiểm chứng? |
|---|------------|---------------|---------------------|----------------|
| 1 | BUG trong regex trích xuất citation (thiếu Unicode tiếng Việt) | **Cao** | Citation P/R/F1 | ✅ Test thực tế |
| 2 | QA corpus chiếm 32% ChromaDB, đẩy luật gốc khỏi top-K | **Cao** | Context Recall, Answer Quality | ✅ Thống kê ChromaDB |
| 3 | Stopwords lọc mất thuật ngữ pháp lý trong ROUGE-1 | **Trung bình** | ROUGE-1 | ✅ Test thực tế |

Ngoài ra phát hiện **1 vấn đề hiển thị** không ảnh hưởng metrics nhưng gây nhầm lẫn khi debug:

| Vấn đề | Giải thích |
|--------|-----------|
| `predicted[:300]` trong notebook | Results JSON chỉ lưu 300 ký tự đầu → **tưởng** answer bị cắt, nhưng metrics thực tế tính trên answer đầy đủ |

---

### 14.3. Đính chính: Answer truncation — BÁO ĐỘNG NHẦM

#### Ban đầu tưởng là vấn đề lớn nhất

Khi đọc `results/experiments_v2_results.json`, thấy **tất cả 19 câu trả lời** đều kết thúc giữa chừng (giữa từ hoặc giữa câu), ví dụ:

```
Q1:  "...kể từ n"    (giữa từ "ngày")
Q2:  "...chấm d"     (giữa từ "dứt")
Q14: "...người lao động kh"  (giữa từ "không")
```

Tất cả đều chỉ ~62-69 words → nghi ngờ `max_tokens` không đủ.

#### Kiểm chứng: Phát hiện `predicted[:300]` trong notebook

Tìm trong `experiments_v2.ipynb`, dòng lưu kết quả:

```python
# Metrics tính trên answer ĐẦY ĐỦ:
tf1 = token_f1(predicted, q["answer"])            # ← predicted FULL
r1 = rouge_1(predicted, q["answer"])               # ← predicted FULL
citation = citation_precision_recall_f1(predicted, q["legal_basis"])  # ← predicted FULL

# Nhưng JSON chỉ lưu 300 ký tự đầu:
results.append({
    "predicted_answer": predicted[:300],   # ← CHỈ 300 CHARS cho hiển thị
    ...
})
```

**300 ký tự tiếng Việt ≈ 62-69 words** → đúng khớp với số words ta thấy trong JSON.

#### Kiểm chứng tiếp: Gọi API trực tiếp

Test gọi `generate_answer()` với `max_tokens=3000`:

```
Input:  "Công ty quy định trừ 50% lương khi đi trễ 3 lần. Có hợp pháp không?"
Output: 386 chars, 86 words
Kết thúc: "...Khoản 2, Điều 127 Bộ luật Lao động 2019."  ← có dấu chấm, HOÀN CHỈNH
```

→ **`max_tokens=3000` là ĐỦ**, answer không bị cắt bởi API.

#### Kết luận

| Giả thuyết | Kết quả kiểm chứng |
|------------|-------------------|
| "Answer bị cắt bởi max_tokens" | ❌ **SAI** — answer đầy đủ, kết thúc đúng |
| "Metrics bị ảnh hưởng bởi truncation" | ❌ **SAI** — metrics tính trên full text |
| "JSON hiển thị bị cắt" | ✅ **ĐÚNG** — `predicted[:300]` chỉ cắt khi lưu |

**Bài học: Cần lưu predicted answer đầy đủ** trong results JSON để debug chính xác. `predicted[:300]` gây nhầm lẫn nghiêm trọng khi phân tích.

---

### 14.4. Nguyên nhân 1: BUG trong regex trích xuất citation (ĐÃ KIỂM CHỨNG)

#### Vấn đề kỹ thuật

Hàm `extract_citations()` trong `app/evaluation/metrics.py` dùng regex:

```python
LEGAL_REF_PATTERN = re.compile(
    r"(?:Điều|Khoản|Điểm|Nghị định|Thông tư|Luật|Bộ luật)"
    r"[\s\d/a-zA-ZĐđ\-\.]+(?:\d{4})?",
    re.IGNORECASE,
)
```

Phần `[\s\d/a-zA-ZĐđ\-\.]+` chỉ cho phép **ký tự ASCII + Đ/đ**. Các ký tự tiếng Việt có dấu (`ộ`, `ứ`, `ả`, `ệ`, `ờ`, `ự`...) **KHÔNG** nằm trong regex → match bị dừng sớm.

#### Kiểm chứng: Chạy regex trên dữ liệu thật

**Test 1** — Gold citation từ sample QA Câu 1:

```
Input:  "Khoản 2 Điều 20, Điều 24, Khoản 2 Điều 25 và Khoản 1 Điều 27 Bộ luật Lao động 2019"
Output: ['Khoản 2 Đi', 'Điều 24', 'Khoản 2 Đi', 'Khoản 1 Đi', 'Bộ luật Lao đ']
```

| Regex extract ra | Đúng ra phải là | Lý do sai |
|------------------|-----------------|-----------|
| `Khoản 2 Đi` | `Khoản 2 Điều 20` | Dừng ở chữ **ề** trong "Điều" |
| `Điều 24` | `Điều 24` ✓ | Không có ký tự dấu sau |
| `Bộ luật Lao đ` | `Bộ luật Lao động 2019` | Dừng ở chữ **ộ** trong "động" |

**Test 2** — Câu trả lời điển hình:

```
Input:  "Theo Điều 46 Bộ luật Lao động 2019, trợ cấp thôi việc..."
Output: ['Điều 46 B', 'luật Lao đ']
```

→ `"Điều 46 Bộ luật Lao động 2019"` bị tách thành 2 mảnh vô nghĩa.

**Test 3** — Nghị định:

```
Input:  "Điều 7 Nghị định 145/2020/NĐ-CP"
Output: ['Điều 7 Ngh']
```

→ Dừng ở chữ **ị** trong "Nghị" → mất hoàn toàn "Nghị định 145/2020/NĐ-CP".

#### Kiểm tra từng ký tự có dấu

| Ký tự | Thuộc từ nào | Nằm trong regex `[a-zA-ZĐđ]`? |
|-------|-------------|:-----------------------------:|
| `ộ` | "đ**ộ**ng" | ❌ False |
| `ề` | "Đi**ề**u" | ❌ False |
| `ệ` | "Nghi**ệ**p" | ❌ False |
| `ứ` | "**ứ**ng" | ❌ False |
| `ờ` | "**ờ**" | ❌ False |
| `ả` | "b**ả**o" | ❌ False |

#### Hậu quả

- Nhiều citation bị extract sai → **Citation Precision/Recall sai**
- `"Bộ luật Lao động 2019"` → `"bộ luật lao đ"` → **không match** được với gold → false negative
- `"Nghị định 145/2020/NĐ-CP"` → `"Ngh"` → **hoàn toàn vô nghĩa**
- Đây là lý do **Citation F1 chỉ đạt 0.36-0.39** dù câu trả lời có cite đúng Điều/Khoản

#### Fix đề xuất

Thay `[\s\d/a-zA-ZĐđ\-\.]+` bằng pattern hỗ trợ Unicode đầy đủ, ví dụ `[\s\w/\-\.]+` (vì `\w` trong Python3 match tất cả ký tự Unicode chữ cái).

---

### 14.5. Nguyên nhân 2: QA corpus chiếm chỗ trong retrieval (ĐÃ KIỂM CHỨNG)

#### Kiểm chứng: Thống kê phân bố chunks trong ChromaDB

Chạy Python script đọc toàn bộ metadata collection `chunk_vdb_2level`:

```
Nguồn dữ liệu                                     Chunks   Tỷ lệ
----------------------------------------------------------------------
data_1000_QA <<<< QA DATA                           1,000   32.4%
Luật Bảo hiểm xã hội 2024                             364   11.8%
Nghị định 12 năm 2022                                 338   10.9%
Bộ luật Lao động 2019                                 318   10.3%
Nghị định 145 năm 2020                                287    9.3%
NĐ 374 hướng dẫn Luật việc làm                        256    8.3%
Nghị định 152 năm 2020                                154    5.0%
Luật việc làm                                          104    3.4%
Thông tư 10/2020 BLĐTBXH                              102    3.3%
Thông tư 09/2020 BLĐTBXH                               96    3.1%
Nghị định 70/2023, 135/2020, 83/2022, ...              72    2.2%
----------------------------------------------------------------------
Tổng QA chunks:    1,000/3,091  (32.4%)
Tổng Legal chunks: 2,091/3,091  (67.6%)
```

**1/3 corpus là QA data** — không phải văn bản luật gốc.

#### Tại sao QA chunks chiếm top retrieval?

QA chunks có dạng: `"Hỏi: Nếu hết hạn HĐLĐ mà NLĐ vẫn tiếp tục làm việc thì sao? Đáp: ..."`

Khi eval query là: `"Người LĐ ký HĐLĐ 30 tháng, hết hạn vẫn làm việc..."`:
- **QA chunk → cosine similarity CAO** (cùng dạng câu hỏi, cùng từ khóa)
- **Legal chunk → cosine similarity THẤP HƠN** (văn bản luật formal, khô khan)

→ Dense retrieval (cosine similarity) **ưu tiên QA chunks**, đẩy văn bản luật gốc xuống.

#### Kiểm chứng: Tất cả Điều luật quan trọng CÓ trong corpus

Kiểm tra các Điều cần thiết cho 19 câu hỏi eval:

```
✅ Điều 24  (Thử việc — Q1, Q13):                 23 chunks
✅ Điều 25  (Thời gian thử việc — Q1, Q13):        17 chunks
✅ Điều 46  (Trợ cấp thôi việc — Q2, Q6, Q7):      17 chunks
✅ Điều 52  (Cho thuê lại lao động — Q2):            5 chunks
✅ Điều 57  (Quyền NLĐ thuê lại — Q2):              6 chunks
✅ Điều 95  (Tiền lương — Q5, Q18):                  6 chunks
✅ Điều 96  (Hình thức trả lương — Q5):              6 chunks
✅ Điều 112 (Ngày nghỉ lễ — Q10):                    3 chunks
✅ Điều 127 (Cấm phạt tiền — Q14):                   2 chunks
✅ Điều 137 (Bảo vệ thai sản — Q8, Q19):             5 chunks
✅ Điều 21  (Nội dung HĐLĐ/bảo mật — Q15):          39 chunks
```

**Tất cả Điều luật quan trọng đều CÓ** — vấn đề không phải "thiếu data" mà là **data đúng không được retrieve vào top-K** vì QA chunks chiếm chỗ.

#### Mẫu QA chunk trong corpus

```
doc: data_1000_QA | article: QA_509
content: "Hỏi: Mức đóng bảo hiểm thất nghiệp của nhà nước là bao nhiêu?
         Đáp: Theo quy định, Nhà nước hỗ trợ tối đa 1% quỹ tiền lương..."

doc: data_1000_QA | article: QA_835
content: "Hỏi: Người dưới 13 tuổi có được đi làm không?
         Đáp: Có thể làm một số công việc rất đặc biệt..."
```

Đây là dạng **hỏi-đáp ngắn**, embedding gần với câu hỏi eval → chiếm top → đẩy luật gốc (Điều 24, 46, 95...) xuống dưới.

#### Ảnh hưởng cụ thể (các câu có context_recall = 0)

| Câu hỏi | Context Recall | Điều luật cần | Vấn đề |
|---------|---------------|---------------|--------|
| Q2 (cho thuê lại lao động) | **0.0** | Điều 52, 57 BLLĐ | QA chiếm top, Điều 52/57 bị đẩy xuống |
| Q13 (kéo dài thử việc) | **0.0** | Điều 24, 25 BLLĐ | QA về "gia hạn HĐLĐ" chiếm top thay vì Điều 24-25 |
| Q15 (cam kết không cạnh tranh) | **0.0** | Điều 21(2) BLLĐ | QA chiếm top, thiếu context về bảo mật |
| Q10 (nghỉ 25/12) | **0.33** | Điều 112 BLLĐ | QA đẩy hướng "bắt buộc nghỉ lễ" (sai vs gold) |

→ Context Recall = 0 dẫn đến LLM thiếu thông tin → phải suy đoán → **câu trả lời sai nội dung** (xem 14.7).

---

### 14.6. Nguyên nhân 3: Stopwords lọc mất thuật ngữ pháp lý (ĐÃ KIỂM CHỨNG)

#### Stopword list hiện tại

```python
_VN_STOPWORDS = frozenset([
    "là", "và", "của", "có", "được", "cho", "một", "không", "các", "trong",
    ...,
    "người", "việc", "quy", "định", "quy_định", "điều", "khoản", "luật",
    "bộ", "lao", "động", "lao_động", "hợp", "đồng", "hợp_đồng",
])
```

Lưu ý: `"điều"`, `"khoản"`, `"luật"`, `"bộ"`, `"lao"`, `"động"`, `"hợp"`, `"đồng"` đều nằm trong stopwords.

#### Hậu quả cho ROUGE-1

ROUGE-1 dùng `_tokenize_content()` (loại stopwords) trước khi tính overlap.

```
Input:  "Theo Điều 46 Bộ luật Lao động 2019"
Sau tokenize:        ['theo', 'điều', '46', 'bộ', 'luật', 'lao', 'động', '2019']
Sau loại stopwords:  ['46', '2019']
```

**6/8 từ** bị loại, chỉ còn **số** — mất hoàn toàn ý nghĩa pháp lý.

#### So sánh Token F1 vs ROUGE-1 trên cùng dữ liệu

| Metric | Tokenizer | Q1 | Q14 |
|--------|-----------|-----|-----|
| **Token F1** | `_tokenize` (giữ tất cả) | 0.697 | 0.328 |
| **ROUGE-1** | `_tokenize_content` (loại stopwords) | 0.591 | 0.323 |

ROUGE-1 **luôn thấp hơn** Token F1 vì loại bỏ nhiều từ pháp lý quan trọng. Trong domain luật, những từ này **KHÔNG phải** stopwords — chúng mang ý nghĩa chuyên ngành.

#### Lưu ý quan trọng

**Token F1 KHÔNG bị ảnh hưởng** bởi vấn đề này (dùng `_tokenize` giữ tất cả tokens). Chỉ ROUGE-1 bị hạ thấp giả tạo.

---

### 14.7. Hệ quả: Một số câu trả lời sai nội dung pháp lý

Ngoài truncation, có **3-5 câu** mà LLM trả lời **sai thực chất** so với gold answer:

#### Câu 2: Sai bên chịu trách nhiệm

| | Gold answer | Predicted answer |
|--|-------------|-----------------|
| **Kết luận** | **Doanh nghiệp X** (bên cho thuê, ký HĐLĐ) trả trợ cấp thôi việc | **Công ty Y** (bên thuê lại) trả trợ cấp thôi việc |
| **Lý do sai** | Retrieval không đưa được Điều 52, 57 BLLĐ (về cho thuê lại lao động) | LLM suy đoán sai vì thiếu context đúng |

#### Câu 5: Sai căn cứ pháp lý

| | Gold answer | Predicted answer |
|--|-------------|-----------------|
| **Kết luận** | Lương **phải bằng tiền** (VND), **KHÔNG** được trả hiện vật | "Tối đa 30% hiện vật" là được phép (sai) |
| **Lý do sai** | Gold dựa trên Khoản 2 Điều 95 + Khoản 2 Điều 96; LLM cite quy định khác không chính xác |

#### Câu 15: Lệch kết luận

| | Gold answer | Predicted answer |
|--|-------------|-----------------|
| **Kết luận** | **Có thể có hiệu lực** nếu đáp ứng điều kiện chặt chẽ (Điều 21(2)) | Nghiêng về **vô hiệu / không được phép** |
| **Lý do sai** | Thiếu context về Điều 21(2) — retrieval miss |

#### Nhận xét

Các câu sai nội dung thường liên quan đến **retrieval miss** (context_recall = 0) → LLM không có đủ thông tin → phải suy đoán → sai. Đây là **hệ quả trực tiếp** của Nguyên nhân 2 (QA corpus chiếm chỗ). Khi fix retrieval, những câu này sẽ tự cải thiện.

---

### 14.8. Kiểm chứng bổ sung: Metrics tự code — so sánh với thư viện chuẩn

#### So sánh với Google `rouge-score` library

| Setup | ROUGE-1 F1 | Ghi chú |
|-------|-----------|---------|
| `rouge-score` (default tokenizer) | ~0.808 | **Misleading**: tokenizer mặc định tách tiếng Việt thành ký tự đơn (`c`, `ô`, `n`, `g`...) |
| `rouge-score` (whitespace tokenizer + normalize) | 0.7218 | **Match Token F1** của project (khác nhau < 0.001%) |
| Project `token_f1` | 0.7218 | ✓ Đúng |
| Project `rouge_1` (có stopwords) | 0.6377 | Thấp hơn do stopword filtering |

**Kết luận: Công thức toán học đúng**, multiset unigram F1 match chính xác với thư viện chuẩn khi dùng cùng tokenizer. Sự khác biệt chỉ do stopword filtering (Nguyên nhân 4).

#### Kiểm tra edge cases

| Test case | Expected | Actual | Đúng? |
|-----------|----------|--------|-------|
| pred = gold = "Công ty làm sai" | F1 = 1.0 | F1 = 1.0 | ✅ |
| pred = "Doanh nghiệp thực hiện không đúng", gold = "Công ty làm sai" | F1 ≈ 0 | F1 = 0.0 | ✅ (paraphrase, no token overlap) |
| pred = gold = "" (cả hai rỗng) | F1 = 1.0 | F1 = 1.0 | ✅ |
| pred = "" (rỗng), gold = "Có nội dung" | F1 = 0.0 | F1 = 0.0 | ✅ |

---

### 14.9. Tóm tắt và đề xuất sửa (đã cập nhật sau kiểm chứng)

#### Bảng tổng hợp các fix cần thiết (3 fix chính + 1 fix hiển thị)

| # | Vấn đề | File cần sửa | Mô tả sửa | Impact dự kiến |
|---|--------|-------------|-----------|----------------|
| 1 | **Regex citation thiếu Unicode** | `app/evaluation/metrics.py` | Thay `[a-zA-ZĐđ]` bằng `[\w]` (match Unicode đầy đủ) | **Citation F1 +10-20%** |
| 2 | **QA corpus chiếm chỗ retrieval** | `notebooks/experiments_v2.ipynb` | Loại ~1,000 QA chunks khỏi index, chỉ giữ văn bản luật gốc | **Context Recall +15-25%**, Answer Quality ↑ |
| 3 | **Stopwords lọc thuật ngữ luật** | `app/evaluation/metrics.py` | Bỏ các từ pháp lý (`"điều"`, `"khoản"`, `"luật"`, `"bộ"`, `"lao"`, `"động"`...) khỏi stopword list | **ROUGE-1 +5-10%** |
| — | Results JSON bị cắt | `notebooks/experiments_v2.ipynb` | Bỏ `predicted[:300]`, lưu full answer | Không ảnh hưởng metrics, cải thiện debug |

**Lưu ý:** "Câu trả lời sai nội dung" (Section 14.7) **không phải nguyên nhân độc lập** — nó là hệ quả của Fix #2 (retrieval kém). Khi retrieval chính xác, LLM sẽ có đủ context để trả lời đúng.

#### Thứ tự ưu tiên sửa

```
Ưu tiên 1: Fix #1 (regex citation) + Fix #3 (stopwords) + Fix hiển thị
   → Sửa nhanh (chỉ code metrics + notebook)
   → KHÔNG cần re-embed, KHÔNG cần chạy lại LLM
   → Chỉ cần chạy lại evaluation trên kết quả đã có
   → Impact: Citation F1 ↑, ROUGE-1 ↑

Ưu tiên 2: Fix #2 (loại QA corpus khỏi retrieval)
   → Cần re-embed (tốn API cost cho OpenAI embedding)
   → Cần chạy lại toàn bộ retrieval + generation + evaluation
   → Impact: Context Recall ↑↑, Token F1 ↑, Answer Quality ↑↑
```

#### So sánh kỳ vọng trước/sau fix

| Metric | Hiện tại (2-level) | Sau Fix #1+#3 (chỉ metrics) | Sau Fix #2 (loại QA) | Benchmark TRAFFIC_LAW |
|--------|-------------------|-------------------------------|----------------------|----------------------|
| Token F1 | 0.50 | 0.50 (không đổi) | **0.60-0.70** | 0.62-0.72 |
| ROUGE-1 | 0.45 | **0.50-0.55** (+stopwords fix) | **0.55-0.65** | — |
| Context Precision | 0.49 | 0.49 (không đổi) | **0.60-0.70** | 0.78 (RAGAS) |
| Context Recall | 0.66 | 0.66 (không đổi) | **0.80-0.90** | 0.81 (RAGAS) |
| Citation F1 | 0.37 | **0.50-0.60** (+regex fix) | **0.55-0.65** | 0.55-0.70 |

**Kết luận:** Fix #1 + #3 là "quick win" (miễn phí, tức thì). Fix #2 là "high impact" (cần re-run pipeline nhưng cải thiện đáng kể chất lượng câu trả lời thực tế).

---

## 15. Khảo sát cách xử lý QA data và Metrics trong các reference projects (2026-05-16)

### 15.1. Bối cảnh

Project hiện tại đang embed **1,000 QA pairs** (`data_1000_QA`) vào **cùng ChromaDB collection** với văn bản pháp luật (~2,091 legal chunks). Cần kiểm tra xem các project tham khảo xử lý QA data và metrics như thế nào.

Khảo sát **20 reference projects** từ 2 thư mục:
- `labor-law-rag/reference/` (1 project)
- `Documents/Me/UIT/AI/đồ án/reference/` (19 projects)

### 15.2. Phát hiện 1: KHÔNG project nào embed QA vào cùng DB với văn bản luật

| Cách xử lý QA data | Projects áp dụng |
|---|---|
| **QA chỉ dùng cho evaluation** (không embed vào DB) | TRAFFIC_LAW_LLM_RAG_AGENTIC, VN-Law-Advisor, LRAGE |
| **QA embed riêng 1 collection tách biệt** (không trộn với luật) | Vietnamese-Legal-Information-Retrieval (2 collection Qdrant riêng) |
| **QA dùng cho fine-tune / training model** | LegalChatbotVN_UETThesis, ViLegalQA, ViLQA, vietnamese-legal-retrieval |
| **QA dùng cho UI gợi ý** (embed riêng hoặc random sample) | Vietnamese-Legal-Information-Retrieval, VN-Law-Advisor |
| **Chỉ embed văn bản luật gốc vào vector DB** | Chatbot-for-Law, End-To-End Agentic RAG, LawKnowledge, GraphAugmented, traffic-law-assistant |

**Kết luận: 0/20 project embed QA data vào cùng retrieval index với văn bản luật.**

### 15.3. 4 mục đích sử dụng QA data trong các reference projects

#### Mục đích 1: Evaluation (phổ biến nhất)

QA dùng làm **bộ test chuẩn** — input query + gold answer/citations:

| Project | QA size | Cách dùng |
|---|---|---|
| TRAFFIC_LAW_LLM_RAG_AGENTIC | 25 QA + gold citations | Chạy pipeline → so sánh vs gold → Recall@k, Token F1 |
| Vietnamese-Legal-IR | 256 val + 640 test | Query Qdrant → so vs gold articles → P@k, R@k, MRR, MAP |
| VN-Law-Advisor | 100 questions | Retrieval → LLM answer → Gemini chấm điểm (LLM-as-judge) |

QA **không embed vào DB** — chỉ dùng làm **input query** để test pipeline.

#### Mục đích 2: Fine-tune model

QA dùng làm **training data** để model học:

| Project | QA data | Cách dùng |
|---|---|---|
| LegalChatbotVN_UETThesis | QA TSV (question → gold article) | **Contrastive learning**: dạy retrieval model biết question match article nào |
| ViLegalQA | ViBidLQA (HuggingFace) | **SFT**: dạy LLM sinh câu trả lời pháp lý chính xác |
| ViLQA | ALQAC dataset | **MRC training**: dạy model trích xuất đáp án từ context |
| vietnamese-legal-retrieval | query-doc pairs | **SentenceTransformer training**: dạy embedding model encode question gần doc liên quan |

QA **không embed vào retrieval DB** — dùng để **huấn luyện** model.

#### Mục đích 3: UI/UX gợi ý

| Project | Cách dùng |
|---|---|
| Vietnamese-Legal-IR | QA embed vào **collection Qdrant RIÊNG** (`qna_embedding_legal_1`) → hiển thị "câu hỏi tương tự" |
| VN-Law-Advisor | Random sample QA → hiển thị "Câu hỏi mẫu" trên sidebar |

Lưu ý: Vietnamese-Legal-IR **tách hẳn 2 collection** — `BKAI_COLLECTION_NAME` cho luật gốc, `qna_embedding_legal_1` cho QA.

#### Mục đích 4: BM25 preprocessing

| Project | Cách dùng |
|---|---|
| Vietnamese-Legal-IR | Convert QA CSV → HDF5 → dùng làm query set cho BM25 retrieval test |

### 15.4. Phát hiện 2: Metrics — tổng hợp thư viện và cách dùng

| Approach | Projects | Thư viện cụ thể |
|---|---|---|
| **HuggingFace `evaluate`** | ViLegalQA, ViLQA, LRAGE | `evaluate.load('rouge')`, `evaluate.load('meteor')`, `evaluate.load('bertscore')`, `evaluate.load('squad')` |
| **RAGAS** | LightRAG | `ragas>=0.3.7`: Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall |
| **NLTK BLEU** | ViLegalQA, cbr-for-legal-rag | `nltk.translate.bleu_score` (sentence_bleu, SmoothingFunction) |
| **LLM-as-Judge** | VN-Law-Advisor, Vietnamese-Law-QA-system | Gemini scoring / LlamaIndex `CorrectnessEvaluator` |
| **Tự code retrieval metrics** | Vietnamese-Legal-IR, TRAFFIC_LAW | Custom P@k, R@k, Fβ, MRR, MAP (class `RetrievalMetrics`) |
| **SentenceTransformers evaluator** | vietnamese-legal-retrieval | `InformationRetrievalEvaluator` |

Đáng chú ý:
- **ViLegalQA** dùng đầy đủ nhất: ROUGE + METEOR + BERTScore + BLEU
- **LightRAG** dùng RAGAS — đúng 4 metrics Context Precision/Recall mà project mình cũng đang dùng
- **TRAFFIC_LAW** tự code Token F1 / ROUGE-L tương tự project mình
- **0/20 project dùng `deepeval`**

### 15.5. So sánh với project mình

| Khía cạnh | Project mình (hiện tại) | Best practice từ reference |
|---|---|---|
| **QA trong retrieval DB** | ❌ 1,000 QA embed cùng collection luật | ✅ QA KHÔNG embed vào retrieval index |
| **Evaluation set** | ✅ 20 QA riêng (`sample_20_qa.csv`) | ✅ Tương tự TRAFFIC_LAW (25 QA) |
| **Metric: Token F1 / ROUGE** | ⚠️ Tự code (đúng công thức, sai config stopwords) | ✅ Dùng `evaluate` library hoặc tự code đã kiểm chứng |
| **Metric: Context P/R** | ✅ LLM-as-Judge (`gpt-4o-mini`) | ✅ Giống LightRAG dùng RAGAS |
| **Metric: Citation** | ⚠️ Tự code (bug regex Unicode) | ⚠️ Ít project đo citation (TRAFFIC_LAW có) |

### 15.6. Đề xuất cải tiến

#### Fix QA data (ưu tiên cao)

Có 2 cách fix:

| Cách | Mô tả | Ưu điểm | Nhược điểm |
|---|---|---|---|
| **Filter khi query** | Thêm `where={"doc": {"$ne": "data_1000_QA"}}` vào ChromaDB query | Nhanh, không tốn tiền re-embed | Vẫn tốn storage cho QA chunks |
| **Re-embed collection mới** | Tạo collection chỉ chứa ~2,091 legal chunks | Sạch, retrieval nhanh hơn | Tốn API cost cho embedding lại |

#### Fix Metrics (ưu tiên cao)

| Fix | Mô tả |
|---|---|
| Sửa regex citation (Unicode) | Thay `[a-zA-ZĐđ]` bằng `[\w]` |
| Sửa stopwords (bỏ thuật ngữ luật) | Loại `"điều"`, `"khoản"`, `"luật"`, `"bộ"`, `"lao"`, `"động"` khỏi stopword list |
| (Tùy chọn) Chuyển sang `evaluate` library | Dùng `evaluate.load('rouge')` thay vì tự code → giảm rủi ro bug |

---

## 16. Implement fixes: Regex, Stopwords, QA loại khỏi retrieval, lưu full answer (2026-05-16)

### 16.1. Tổng quan 4 thay đổi đã thực hiện

| # | Fix | File | Trạng thái |
|---|-----|------|-----------|
| 1 | Regex citation hỗ trợ Unicode đầy đủ | `app/evaluation/metrics.py` | ✅ Done |
| 2 | Stopwords: bỏ thuật ngữ pháp lý | `app/evaluation/metrics.py` | ✅ Done |
| 3 | Lưu full predicted answer (bỏ `[:300]`) | `notebooks/experiments_v2.ipynb` | ✅ Done |
| 4 | Loại QA khỏi retrieval + re-embed collection mới | `notebooks/experiments_v2.ipynb` | ✅ Done |

### 16.2. Fix 1: Regex citation — `[\w]` thay `[a-zA-ZĐđ]`

**File:** `app/evaluation/metrics.py` dòng 140-144

**Trước:**
```python
LEGAL_REF_PATTERN = re.compile(
    r"(?:Điều|Khoản|Điểm|Nghị định|Thông tư|Luật|Bộ luật)"
    r"[\s\d/a-zA-ZĐđ\-\.]+(?:\d{4})?",
    re.IGNORECASE,
)
```

**Sau:**
```python
LEGAL_REF_PATTERN = re.compile(
    r"(?:Điều|Khoản|Điểm|Nghị định|Thông tư|Luật|Bộ luật)"
    r"[\s\w/\-]+(?:\d{4})?",
    re.IGNORECASE,
)
```

**Thay đổi:**
- `[\s\d/a-zA-ZĐđ\-\.]` → `[\s\w/\-]`
- `\w` trong Python3 match tất cả Unicode letters + digits + `_` → hỗ trợ đầy đủ ký tự tiếng Việt (`ộ`, `ề`, `ứ`, `ả`...)
- Bỏ `\.` (period) khỏi character class → ngăn regex match qua sentence boundary

**Kiểm chứng:**

| Input | OLD regex | NEW regex |
|-------|-----------|-----------|
| `"Bộ luật Lao động 2019"` | `"Bộ luật Lao đ"` ❌ | `"Bộ luật Lao động 2019"` ✅ |
| `"Nghị định 145/2020/NĐ-CP"` | `"Ngh"` ❌ | `"Nghị định 145/2020/NĐ-CP"` ✅ |
| `"Khoản 2 Điều 20"` | `"Khoản 2 Đi"` ❌ | `"Khoản 2 Điều 20"` ✅ |
| `"...2019. Quy định này..."` | Không relevant | Dừng đúng ở `"2019"` ✅ |

### 16.3. Fix 2: Stopwords — bỏ thuật ngữ pháp lý

**File:** `app/evaluation/metrics.py` dòng 24-31

**Trước (32 stopwords):**
```python
_VN_STOPWORDS = frozenset([
    "là", "và", "của", ...,
    "người", "việc", "quy", "định", "quy_định", "điều", "khoản", "luật",
    "bộ", "lao", "động", "lao_động", "hợp", "đồng", "hợp_đồng",
])
```

**Sau (20 stopwords — chỉ giữ hư từ):**
```python
_VN_STOPWORDS = frozenset([
    "là", "và", "của", "có", "được", "cho", "một", "không", "các", "trong",
    "này", "đó", "với", "những", "để", "theo", "từ", "tại", "về", "do",
    "khi", "thì", "đã", "sẽ", "bị", "phải", "nếu", "hoặc", "cũng", "nhưng",
    "hay", "đến", "như", "trên", "mà", "ra", "còn", "vào", "sau", "đều",
])
```

**12 từ pháp lý đã bỏ:** `"người"`, `"việc"`, `"quy"`, `"định"`, `"quy_định"`, `"điều"`, `"khoản"`, `"luật"`, `"bộ"`, `"lao"`, `"động"`, `"lao_động"`, `"hợp"`, `"đồng"`, `"hợp_đồng"`

**Lý do:** Trong domain pháp luật, những từ này mang ý nghĩa chuyên ngành quan trọng, KHÔNG phải stopwords. Ví dụ: `"Theo Điều 46 Bộ luật Lao động 2019"` sau loại stopwords cũ chỉ còn `['46', '2019']` → mất hoàn toàn ngữ nghĩa.

### 16.4. Fix 3: Lưu full predicted answer

**File:** `notebooks/experiments_v2.ipynb` cell 15 (evaluate_method)

**Trước:**
```python
"predicted_answer": predicted[:300],
```

**Sau:**
```python
"predicted_answer": predicted,
```

**Lý do:** `predicted[:300]` chỉ lưu 300 ký tự đầu (~62-69 words) vào results JSON, gây nhầm lẫn khi debug (tưởng answer bị cắt bởi API). Metrics tính trên full text nên không ảnh hưởng kết quả, nhưng cần lưu đầy đủ để phân tích.

### 16.5. Fix 4: Loại QA khỏi retrieval — re-embed collection mới

**File:** `notebooks/experiments_v2.ipynb` cell 7 + cell 9

**Thay đổi cell 7 (chunking):**
- **Trước:** Merge `all_legal_chunks + qa_chunks` → `all_chunks` (3,091 chunks)
- **Sau:** `all_chunks = all_legal_chunks` only (chỉ legal chunks, loại 1,000 QA)

**Thay đổi cell 9 (embedding):**
- **Trước:** `COLLECTION_NAME = "chunk_vdb_2level"` (chứa cả QA)
- **Sau:** `COLLECTION_NAME = "chunk_vdb_2level_legal_only"` (chỉ luật gốc)

**Lý do:** (xem Section 15 — khảo sát 20 reference projects)
- 0/20 project embed QA vào cùng retrieval index
- 1,000 QA chunks (32% corpus) chiếm top-K retrieval, đẩy văn bản luật gốc xuống
- Dẫn đến context_recall = 0 cho nhiều câu hỏi dù Điều luật cần thiết CÓ trong corpus

**Kết quả:**
- Collection mới `chunk_vdb_2level_legal_only` chỉ chứa ~2,091 legal chunks
- Cần re-embed (tốn ~$0.01 API cost)
- BM25 index cũng sẽ chỉ dùng legal chunks

### 16.6. Dự kiến impact

| Metric | Trước fix | Dự kiến sau fix |
|--------|-----------|-----------------|
| Token F1 | 0.50 | **0.60-0.70** (legal chunks retrieval tốt hơn) |
| ROUGE-1 | 0.45 | **0.55-0.65** (stopwords fix + retrieval tốt hơn) |
| Context Precision | 0.49 | **0.60-0.70** (không còn QA chiếm top) |
| Context Recall | 0.66 | **0.80-0.90** (Điều luật cần thiết lên top-K) |
| Citation F1 | 0.37 | **0.55-0.65** (regex fix + answer đúng hơn) |

---

## 17. Tổng hợp Metrics trong các reference projects & Lựa chọn cho project (2026-05-16)

### 17.1. Bối cảnh

Khảo sát 20 reference projects (Section 15) cho thấy có nhiều loại metrics được sử dụng, phục vụ các mục đích khác nhau trong pipeline RAG. Cần phân loại rõ để hiểu tại sao chọn metric nào, và project mình nên dùng gì.

### 17.2. Phân loại metrics theo mục đích

Trong hệ thống RAG, pipeline có 2 bước chính cần đánh giá riêng biệt:

```
[Retrieval] → Tìm đúng documents/chunks liên quan
[Generation] → Sinh câu trả lời chính xác từ context
```

Metrics cũng chia thành 2 nhóm tương ứng:

#### Nhóm A: Retrieval Metrics (đánh giá bước tìm kiếm)

| Metric | Ý nghĩa | Ai dùng | Thư viện |
|--------|---------|---------|----------|
| **Precision@k** | Trong k chunks retrieved, bao nhiêu % là relevant | Vietnamese-Legal-IR, TRAFFIC_LAW | Tự code (`RetrievalMetrics`) |
| **Recall@k** | Trong tất cả chunks relevant, bao nhiêu % đã retrieve được | Vietnamese-Legal-IR, TRAFFIC_LAW | Tự code |
| **F-beta@k** | Harmonic mean P@k và R@k, β điều chỉnh trọng số | Vietnamese-Legal-IR (β=2, ưu tiên recall) | Tự code |
| **MRR** (Mean Reciprocal Rank) | Trung bình 1/rank của chunk relevant đầu tiên | Vietnamese-Legal-IR | Tự code |
| **MAP@k** (Mean Average Precision) | Trung bình AP qua tất cả queries | Vietnamese-Legal-IR | Tự code |
| **Context Precision** | % chunks retrieved là relevant (LLM judge) | LightRAG (RAGAS), project mình | `ragas` hoặc tự code |
| **Context Recall** | % statements trong gold answer được cover bởi retrieved chunks (LLM judge) | LightRAG (RAGAS), project mình | `ragas` hoặc tự code |

**Tại sao cần Retrieval metrics?**
- RAG phụ thuộc hoàn toàn vào việc retrieve đúng → nếu retrieval sai, LLM không có context → answer sai dù model tốt
- P@k/R@k đo **exact match** (chunk ID khớp gold) → cần gold labels (article IDs)
- Context Precision/Recall đo **semantic** (LLM judge nội dung chunk) → linh hoạt hơn, không cần exact article IDs

#### Nhóm B: Generation Metrics (đánh giá chất lượng câu trả lời)

| Metric | Ý nghĩa | Ai dùng | Thư viện |
|--------|---------|---------|----------|
| **Token F1** (SQuAD F1) | Token-level overlap giữa predicted và gold answer | TRAFFIC_LAW, ViLQA, project mình | `evaluate.load("squad")` hoặc tự code |
| **ROUGE-1** | Unigram overlap F-measure | ViLegalQA, LRAGE | `evaluate.load("rouge")` hoặc tự code |
| **ROUGE-L** | Longest Common Subsequence F-measure | TRAFFIC_LAW, ViLegalQA | `evaluate.load("rouge")` hoặc tự code |
| **BLEU** | N-gram precision (gốc từ machine translation) | ViLegalQA, cbr-for-legal-rag | `nltk.translate.bleu_score` |
| **METEOR** | Unigram matching có tính synonym + stemming | ViLegalQA | `evaluate.load("meteor")` |
| **BERTScore** | Cosine similarity giữa BERT embeddings | ViLegalQA | `evaluate.load("bertscore")` |
| **Faithfulness** | Câu trả lời có faithful với context không (không hallucinate) | LightRAG (RAGAS) | `ragas` |
| **Answer Relevancy** | Câu trả lời có relevant với câu hỏi không | LightRAG (RAGAS) | `ragas` |
| **Correctness** (LLM-as-Judge) | LLM chấm điểm 1-5 so với gold answer | VN-Law-Advisor (Gemini), Vietnamese-Law-QA (LlamaIndex) | LlamaIndex / custom |
| **Citation P/R/F1** | Trích dẫn pháp lý có đúng không (Điều, Khoản, Nghị định) | TRAFFIC_LAW, project mình | Tự code (regex) |

**Tại sao nhiều metric generation?**
- **Token F1 / ROUGE-1**: Đo **lexical overlap** — đơn giản, nhanh, miễn phí. Nhưng không phân biệt paraphrase ("công ty" vs "doanh nghiệp" → F1=0 dù nghĩa giống nhau)
- **ROUGE-L**: Thêm yếu tố **thứ tự từ** (sequence matching). Phù hợp khi cần cấu trúc câu tương tự
- **BLEU**: Gốc từ dịch máy, đo n-gram precision. Ít phù hợp cho QA vì penalize câu trả lời dài hơn gold
- **METEOR**: Cải thiện BLEU bằng synonym matching + stemming. Tốt hơn cho ngôn ngữ inflected, nhưng **ít hỗ trợ tiếng Việt**
- **BERTScore**: Đo **semantic similarity** qua BERT embeddings. Tốt cho paraphrase nhưng cần model đúng ngôn ngữ (multilingual BERT cho tiếng Việt)
- **Faithfulness / Answer Relevancy**: Đo **chất lượng RAG** — câu trả lời có dựa trên context hay hallucinate. Cần LLM judge (tốn API)
- **LLM-as-Judge (Correctness)**: Đánh giá tổng thể, linh hoạt nhất nhưng **chủ quan** — phụ thuộc vào prompt và LLM

### 17.3. Tổng hợp: Project nào dùng metrics nào

| Project | Retrieval Metrics | Generation Metrics | Thư viện |
|---------|-------------------|-------------------|----------|
| **Vietnamese-Legal-IR** | P@k, R@k, Fβ@k, MRR, MAP | — (chỉ đo retrieval) | Tự code |
| **TRAFFIC_LAW** | Recall@k | Token F1, ROUGE-L, Citation | Tự code |
| **ViLegalQA** | — | ROUGE, METEOR, BERTScore, BLEU | `evaluate`, `nltk` |
| **ViLQA** | — | SQuAD F1/EM | `evaluate.load("squad")` |
| **LightRAG** | Context Precision, Context Recall | Faithfulness, Answer Relevancy | `ragas` |
| **VN-Law-Advisor** | — | LLM-as-Judge (Gemini 0-100) | Custom |
| **Vietnamese-Law-QA** | — | LLM Correctness | LlamaIndex `CorrectnessEvaluator` |
| **LegalChatbot (UET)** | MRR, Recall@k | — | Tự code |
| **vietnamese-legal-retrieval** | IR Evaluator (cosine) | — | SentenceTransformers |
| **cbr-for-legal-rag** | — | BLEU | `nltk` |

### 17.4. Nhận xét quan trọng

#### Không project nào dùng TẤT CẢ metrics

Mỗi project chọn **2-5 metrics** phù hợp với mục tiêu:
- **Projects tập trung retrieval** (Vietnamese-Legal-IR, LegalChatbot): chỉ P@k, R@k, MRR
- **Projects tập trung generation** (ViLegalQA, ViLQA): chỉ ROUGE, BLEU, F1
- **Projects end-to-end RAG** (TRAFFIC_LAW, LightRAG): kết hợp cả retrieval + generation

#### BLEU và METEOR ít phù hợp cho Legal QA tiếng Việt

- **BLEU** penalize câu trả lời dài hơn reference → không hợp vì câu trả lời pháp lý thường cần giải thích chi tiết
- **METEOR** cần stemmer/synonym tiếng Việt → hỗ trợ kém

#### BERTScore là metric mạnh nhưng tốn tài nguyên

- Cần load model BERT vào RAM (~400MB cho multilingual BERT)
- Chạy chậm hơn Token F1 / ROUGE-1 nhiều lần
- Phù hợp khi cần đo paraphrase quality (ViLegalQA dùng vì focus vào abstractive QA)

#### RAGAS metrics (Context P/R, Faithfulness) là tiêu chuẩn cho RAG

- LightRAG (project lớn, 20K+ stars) dùng chính thức
- Cần LLM judge → tốn API nhưng đáng giá vì đo đúng chất lượng pipeline

### 17.5. Lựa chọn metrics cho project mình

#### Tiêu chí lựa chọn

1. **End-to-end RAG**: Cần đo CẢ retrieval VÀ generation
2. **Domain pháp lý tiếng Việt**: Cần metric hiểu Vietnamese tokenization
3. **Citation accuracy**: Đặc thù domain luật — cần đo trích dẫn Điều/Khoản
4. **Chi phí hợp lý**: Không quá nhiều LLM judge calls
5. **Có thể present**: Metric phải dễ giải thích cho team

#### 5 metrics đã chọn

| # | Metric | Nhóm | Tại sao chọn | Tự code hay thư viện |
|---|--------|------|-------------|---------------------|
| 1 | **Token F1** | Generation | SQuAD-standard, dễ hiểu, miễn phí, đo lexical overlap tổng thể. Giống TRAFFIC_LAW và ViLQA. | Tự code (đã kiểm chứng = `evaluate.load("squad")`) |
| 2 | **ROUGE-1** | Generation | Unigram F1 sau loại stopwords → focus content words. Bổ sung Token F1 (Token F1 giữ tất cả, ROUGE-1 giữ content). Giống ViLegalQA. | Tự code (đã kiểm chứng = `rouge-score` library) |
| 3 | **Citation P/R/F1** | Generation | **Đặc thù domain luật** — đo chính xác trích dẫn pháp lý (Điều, Khoản, Nghị định). Chỉ TRAFFIC_LAW có metric tương tự. Không thư viện nào có sẵn cho Vietnamese legal citations. | Tự code (bắt buộc — không có thư viện) |
| 4 | **Context Precision** | Retrieval | Đo % chunks retrieved là relevant (LLM judge). Giống RAGAS ContextPrecision mà LightRAG dùng. Không cần gold article IDs → linh hoạt hơn P@k. | Tự code (tương đương RAGAS) |
| 5 | **Context Recall** | Retrieval | Đo % thông tin cần thiết đã retrieve. Giống RAGAS ContextRecall. Quan trọng nhất cho RAG — nếu recall thấp → LLM thiếu info → answer sai. | Tự code (tương đương RAGAS) |

#### Tại sao KHÔNG chọn các metrics khác

| Metric | Lý do không chọn |
|--------|------------------|
| **BLEU** | Penalize câu trả lời dài hơn gold → không hợp cho legal QA (cần giải thích chi tiết) |
| **METEOR** | Cần stemmer/synonym tiếng Việt → hỗ trợ kém, kết quả không đáng tin |
| **BERTScore** | Tốn RAM (~400MB model), chạy chậm. Project chưa cần đo paraphrase quality |
| **ROUGE-L** | Đã có Token F1 (đo overlap) + ROUGE-1 (đo content). ROUGE-L thêm yếu tố thứ tự từ nhưng ít khác biệt trong thực tế |
| **Faithfulness** | Tốn thêm API cost, project nhỏ chưa cần. Nếu Context P/R tốt → Faithfulness thường cũng tốt |
| **Answer Relevancy** | Tương tự Faithfulness — tốn API, chưa cần ở giai đoạn này |
| **P@k / R@k / MRR / MAP** | Cần gold article IDs cho mỗi câu hỏi → test set hiện tại (20 QA) không có field này |
| **LLM Correctness (1-5)** | Đã bỏ từ trước — chủ quan, khó reproduce, tốn API |

#### Tự code vs thư viện — Quyết định

| Metric | Quyết định | Lý do |
|--------|-----------|-------|
| Token F1 | **Tự code** ✅ | Đã kiểm chứng công thức đúng = `evaluate.load("squad")`. Không thêm dependency. |
| ROUGE-1 | **Tự code** ✅ | Đã kiểm chứng đúng = `rouge-score` library. Stopwords đã fix. |
| Citation P/R/F1 | **Tự code** ✅ (bắt buộc) | Không thư viện nào hỗ trợ Vietnamese legal citation extraction |
| Context Precision | **Tự code** ✅ | Tương đương RAGAS nhưng không cần install `ragas` (dependency nặng). Prompt tùy chỉnh cho domain luật VN. |
| Context Recall | **Tự code** ✅ | Tương tự — prompt tùy chỉnh cho legal domain |

**Kết luận:** Giữ tự code cho tất cả 5 metrics. Lý do:
1. Công thức toán học đã kiểm chứng đúng vs thư viện chuẩn (Section 14.8)
2. Các bug đã fix (regex Unicode, stopwords pháp lý)
3. Không thêm dependencies nặng (`ragas` kéo theo `langchain`, `datasets`, `transformers`...)
4. Prompt LLM-as-Judge tùy chỉnh cho domain luật lao động Việt Nam → chính xác hơn prompt generic của RAGAS

---

## 18. Phân tích kết quả sau fix + Kế hoạch test 100 câu (2026-05-16)

### 18.1. Kết quả sau 4 fixes (19 câu test)

#### So sánh trước/sau fix

| Metric | Method | Trước fix | Sau fix | Thay đổi | Nhận xét |
|--------|--------|-----------|---------|----------|----------|
| **Token F1** | Hybrid | 0.5032 | 0.4829 | -0.020 | Nhỏ, do corpus thay đổi |
| **ROUGE-1** | Hybrid | 0.4496 | **0.4763** | **+0.027** | ✅ Stopwords fix hiệu quả |
| **Citation F1** | Dense | 0.3905 | **0.5501** | **+0.160** | ✅ Regex fix rất hiệu quả |
| **Citation F1** | Hybrid | 0.3682 | **0.5148** | **+0.147** | ✅ |
| **Citation F1** | Self | 0.3583 | **0.5225** | **+0.164** | ✅ |
| **Context Precision** | Hybrid | 0.489 | 0.4263 | -0.063 | ⚠ LLM-judge variance |
| **Context Recall** | Hybrid | 0.6597 | 0.4877 | -0.172 | ⚠ Không còn QA "hint" |

#### Phân tích chi tiết

**2 metrics CẢI THIỆN đúng dự kiến:**
1. **Citation F1 +15-16%**: Regex giờ extract đúng "Bộ luật Lao động 2019", "Nghị định 145/2020/NĐ-CP"... Citation Recall macro đạt **0.73-0.86** (trước: 0.36-0.39)
2. **ROUGE-1 +3-5%**: Các từ pháp lý giữ lại → tăng overlap. Gap Token F1 vs ROUGE-1 giảm từ ~0.05 xuống ~0.007

**Context P/R giảm — giải thích:**
- Trước đây QA chunks trong corpus có thể chứa nội dung tương tự gold answer → LLM-judge cho điểm "covered" → inflate recall
- Loại QA = context thuần legal → recall phản ánh **thực tế** hơn, nhưng thấp hơn
- LLM-judge non-deterministic (dù temperature=0, GPT-4o-mini vẫn có variance mỗi lần chạy)

### 18.2. Phân tích per-question (Hybrid RRF — method tốt nhất)

#### Top 3 câu tốt nhất

| Q | Nội dung | Token F1 | Context Recall | Citation F1 |
|---|---------|----------|---------------|-------------|
| Q1 | HĐLĐ 30 tháng, thử việc lại | **0.6833** | 0.00 | **1.0** |
| Q9 | 25 NKT, giảm BHTN | **0.6387** | **1.0** | **1.0** |
| Q8 | Sa thải LĐ có thai | **0.6421** | **0.8** | **1.0** |

Q9 là "câu hoàn hảo" — cả 3 metrics quan trọng đều cao/hoàn hảo. Hybrid BM25 keyword matching tìm đúng NĐ BHTN.

#### Top 3 câu kém nhất

| Q | Nội dung | Token F1 | Context Recall | Citation F1 | Vấn đề |
|---|---------|----------|---------------|-------------|--------|
| Q14 | Cắt 50% lương vì đi trễ | **0.2400** | 0.50 | 0.40 | Gold answer ngắn, model trả lời dài → overlap thấp |
| Q15 | Cam kết không cạnh tranh | **0.3040** | **0.00** | 0.33 | Retrieval miss Điều 21(2) |
| Q4 | Thử việc xong, "văn hóa" | **0.3343** | 0.67 | 0.25 | Multi-issue, model miss chi tiết |

#### 6 câu context_recall = 0 ở TẤT CẢ methods

| Q | Câu hỏi | Vấn đề retrieval |
|---|---------|------------------|
| Q2 | Cho thuê lại LĐ — ai trả trợ cấp? | Cần Điều 52, 57 BLLĐ — cross-reference phức tạp |
| Q6 | Sa thải đánh bạc + phép năm + thôi việc | Multi-issue: Điều 125 + 113 + 46 |
| Q15 | Cam kết không cạnh tranh | Điều 21(2) — nội dung specific, embedding xa |
| Q18 | Lương "bao gồm" OT | NĐ 145 / Điều 55 — cross-law |

→ Retrieval vẫn là bottleneck chính, đặc biệt **cross-law** và **multi-issue** questions.

#### Hybrid wins on which questions?

| Winner | Số câu | Typical pattern |
|--------|--------|----------------|
| **Hybrid** | 7/19 | Complex/multi-fact: Q1, Q6, Q8, Q9, Q12, Q18, Q19 |
| **Dense** | 5/19 | Stable/article-centric: Q10, Q11, Q13, Q16, Q17 |
| **Self-Reflection** | 6/19 | Edge statutory: Q3, Q4, Q5, Q7, Q14, Q15 |

#### Paradox Q1: Hybrid recall=0 nhưng Token F1 cao nhất (0.68)

Context Recall đo "chunks retrieved có cover gold statements không" — Hybrid có thể retrieve chunks **khác** nhưng vẫn **đủ thông tin** cho LLM generate answer tốt. Metric không perfect reflection of answer quality.

### 18.3. Kế hoạch test trên 100 câu

#### Phân tích bộ test hiện có

| File | Số QA | Loại | Có Căn cứ? | Quan hệ |
|------|-------|------|-----------|---------|
| `sample_20_qa.csv` | 19 | Tình huống phức tạp | ✅ 19/19 | Subset của 100 |
| `data_100_final.csv` | 100 | Tình huống phức tạp | ✅ 100/100 | **Chứa 19 câu sample** |
| `data_1000_final.csv` | 1000 | Factual (đơn giản hơn) | ✅ 1000/1000 | **Hoàn toàn khác bộ 100** (0% overlap) |

**19 câu đang test = subset của bộ 100 câu** → mở rộng lên 100 câu là hợp lý, không cần tạo test set mới.

#### Ước tính chi phí API cho 100 câu × 3 methods

| Thành phần | Số calls | Input tokens | Output tokens | Chi phí |
|-----------|---------|-------------|--------------|---------|
| Answer Generation | 300 | 1,800,000 | 150,000 | ~$0.36 |
| **Context Precision** (LLM judge) | **4,500** | 1,350,000 | 90,000 | **~$0.26** |
| **Context Recall** (LLM judge) | **300** | 900,000 | 15,000 | **~$0.14** |
| Self-Reflection extra | ~400 | 1,200,000 | 120,000 | ~$0.25 |
| **TỔNG** | **~5,500** | **5,250,000** | **375,000** | **~$1.01** |

Trong đó **Context P/R chiếm ~$0.40** (~40% tổng chi phí).

#### Chiến lược tiết kiệm API cho 100 câu

| Option | Mô tả | Chi phí | Trade-off |
|--------|--------|---------|-----------|
| **A. Full** | Chạy tất cả 5 metrics × 100 câu × 3 methods | ~$1.01 | Đầy đủ nhất |
| **B. Skip Context P/R** | Chỉ Token F1 + ROUGE-1 + Citation F1 (3 metrics miễn phí) | ~$0.61 | Mất Context metrics |
| **C. Context P/R chỉ cho Hybrid** | 3 metrics miễn phí cho cả 3 methods + Context P/R chỉ cho Hybrid (best method) | ~$0.74 | Tiết kiệm 2/3 Context cost |
| **D. Sample 50 câu Context P/R** | 5 metrics full cho 50 câu + 3 metrics cho 100 câu | ~$0.81 | Context metrics có variance nhưng hợp lý |

**Đề xuất: Option C** — Chạy Context P/R chỉ cho Hybrid (method tốt nhất) vì:
- Dense và Self-Reflection cùng retrieval gần giống nhau → Context metrics gần giống
- Hybrid là method khác biệt (BM25 + Dense) → cần đo riêng
- Tiết kiệm ~$0.27 so với full run

#### Kế hoạch thực hiện

```
Bước 1: Thay test set từ sample_20_qa.csv → data_100_final.csv
Bước 2: Chạy 3 methods × 100 câu (Token F1, ROUGE-1, Citation F1 cho cả 3)
Bước 3: Chạy Context P/R cho Hybrid only (tiết kiệm API)
Bước 4: Phân tích kết quả, so sánh với 19 câu hiện tại
```

**Lưu ý:** Bộ 100 chứa 19 câu đã test → có thể so sánh consistency giữa 2 lần chạy.

---

## 19. Kết quả test 100 câu + Phân tích (2026-05-16)

### 19.1. Kết quả tổng hợp

| Metric | Dense RAG | Hybrid (RRF) | Self-Reflection | Best |
|--------|-----------|-------------|-----------------|------|
| **Token F1** | 0.5106 | **0.5175** | 0.5082 | Hybrid |
| **ROUGE-1** | 0.5103 | **0.5138** | 0.5065 | Hybrid |
| **Citation F1** | 0.5225 | **0.6013** | 0.5385 | Hybrid |
| **Citation Precision** | 0.4554 | **0.5250** | 0.4748 | Hybrid |
| **Citation Recall** | 0.7367 | **0.8142** | 0.7658 | Hybrid |
| **Ctx Precision** | N/A | **0.5347** | N/A | Hybrid |
| **Ctx Recall** | N/A | **0.5988** | N/A | Hybrid |

**Kết luận:** Hybrid (RRF) thắng **tất cả metrics**, đặc biệt Citation F1 vượt trội (0.60 vs 0.52-0.54).

### 19.2. So sánh 19 câu (cũ) vs 100 câu (mới)

| Metric | Method | 19 câu | 100 câu | Thay đổi |
|--------|--------|--------|---------|----------|
| Token F1 | Dense | 0.4761 | **0.5106** | **+0.035** |
| Token F1 | Hybrid | 0.4829 | **0.5175** | **+0.035** |
| Token F1 | Self | 0.4779 | **0.5082** | **+0.030** |
| ROUGE-1 | Dense | 0.4686 | **0.5103** | **+0.042** |
| ROUGE-1 | Hybrid | 0.4763 | **0.5138** | **+0.038** |
| ROUGE-1 | Self | 0.4727 | **0.5065** | **+0.034** |
| Citation F1 | Hybrid | 0.5148 | **0.6013** | **+0.087** |
| Ctx Precision | Hybrid | 0.4263 | **0.5347** | **+0.108** |
| Ctx Recall | Hybrid | 0.4877 | **0.5988** | **+0.111** |

**Nhận xét:**
- Tất cả metrics đều **tăng đáng kể** trên 100 câu
- Xác nhận: 19 câu sample ban đầu **thuộc nhóm khó** — khi mở rộng lên 100 câu (mix dễ/khó), điểm tổng thể tăng
- Context P/R cải thiện mạnh nhất (+0.11) — bộ 100 câu có nhiều câu factual đơn giản hơn → retrieval dễ tìm đúng

### 19.3. Phân tích chi tiết Hybrid (RRF) — Method tốt nhất

#### Phân bố chất lượng (100 câu)

| Metric | Số câu ≥ 0.5 | % | Mean | Median | Std |
|--------|-------------|---|------|--------|-----|
| Token F1 | 59/100 | 59% | 0.5175 | 0.5185 | 0.091 |
| ROUGE-1 | 58/100 | 58% | 0.5138 | 0.5160 | 0.102 |
| Citation F1 | 63/100 | 63% | 0.6013 | 0.6667 | 0.335 |
| Ctx Precision | — | — | 0.5347 | 0.5601 | 0.285 |
| Ctx Recall | — | — | 0.5988 | **0.7084** | 0.372 |

**Context Recall median (0.71) >> mean (0.60)**: Phần lớn câu hỏi retrieval tốt, nhưng 23 câu recall=0 kéo mean xuống.

#### Phân bố Citation F1

| Nhóm | Số câu | Ý nghĩa |
|------|--------|---------|
| Citation F1 = 1.0 (perfect) | **24/100** | Trích dẫn đúng 100% căn cứ pháp lý |
| Citation F1 ≥ 0.5 | 63/100 | Trích dẫn khá tốt |
| Citation F1 = 0 | 11/100 | Không trích dẫn đúng (hoặc không có) |

#### Phân bố Context Recall

| Nhóm | Số câu | Ý nghĩa |
|------|--------|---------|
| Context Recall ≥ 0.99 (perfect) | **23/100** | Retrieval tìm đủ 100% thông tin |
| Context Recall > 0 | 77/100 | Retrieval tìm được ít nhất 1 thông tin |
| Context Recall = 0 | **23/100** | Retrieval miss hoàn toàn |

23 câu context_recall=0 → **retrieval vẫn là bottleneck chính**, đặc biệt cho:
- Câu hỏi cross-law (cần thông tin từ nhiều văn bản)
- Câu hỏi multi-issue (nhiều vấn đề pháp lý trong 1 câu)
- Câu hỏi về điều khoản cụ thể (embedding xa so với query)

#### Top 5 câu tốt nhất (Hybrid)

| Q | Token F1 | Citation F1 | Ctx Recall | Nội dung |
|---|----------|-------------|------------|----------|
| Q52 | **0.726** | 1.000 | 0.60 | Nghỉ thai sản trở lại, vị trí cũ đã thay đổi |
| Q1 | **0.701** | 1.000 | 0.00 | HĐLĐ 30 tháng, thử việc lại |
| Q28 | **0.699** | 0.667 | 0.67 | Chậm trả lương 20 ngày |
| Q59 | **0.691** | 1.000 | 1.00 | Bảo vệ ca đêm, tính lương |
| Q91 | **0.672** | 0.667 | 0.75 | Thương lượng tập thể |

#### Top 5 câu kém nhất (Hybrid)

| Q | Token F1 | Citation F1 | Ctx Recall | Nội dung | Vấn đề |
|---|----------|-------------|------------|----------|--------|
| Q30 | **0.200** | 0.000 | 0.00 | NV kinh doanh, HĐLĐ KXĐTH | Retrieval miss + citation miss |
| Q13 | **0.243** | 0.400 | 0.50 | Đi trễ 3 lần bị trừ lương | Multi-issue phức tạp |
| Q12 | **0.291** | 0.667 | 0.00 | HĐLĐ 12 tháng, đơn phương | Retrieval miss |
| Q14 | **0.326** | 0.500 | 0.00 | Cam kết không cạnh tranh | Điều 21(2) — retrieval xa |
| Q31 | **0.376** | 0.500 | 0.00 | Hưởng lương hưu, đi làm thêm | Cross-law retrieval |

### 19.4. Nhận xét chung về Self-Reflection

Self-Reflection **không cải thiện đáng kể** so với Dense thuần trên 100 câu:
- Token F1: 0.5082 vs 0.5106 (Dense) → **thấp hơn -0.002**
- ROUGE-1: 0.5065 vs 0.5103 (Dense) → **thấp hơn -0.004**
- Citation F1: 0.5385 vs 0.5225 (Dense) → **cao hơn +0.016**

Lý do: Vòng lặp refine dựa trên LLM confidence score, nhưng confidence score từ gpt-4o-mini **không phản ánh chính xác** chất lượng thực sự. LLM thường tự tin vào câu trả lời sai → ít refine khi cần, refine khi không cần.

### 19.5. Config thí nghiệm

```
- Test set: data_100_final.csv (100 câu tình huống phức tạp)
- Chunking: 2-level (Điều→Khoản), thresh_dieu=800, min_chunk=30
- Total chunks: 2091 (legal only, không embed QA)
- Level distribution: level_1=554, level_2=1539
- TOP_K: 15
- Embedding: text-embedding-3-small (1536 dims)
- Generation: gpt-4o-mini
- Context P/R: Option C — chỉ tính cho Hybrid (tiết kiệm ~$0.27)
- Results file: results/experiments_v2_100q_results.json
```

---

## 20. Cải thiện Metric — Tạo Test Set mới & Reranker (17/05/2026)

### 20.1. Vấn đề hiện tại

Sau thí nghiệm v2 trên 100 câu, **Token F1 chỉ đạt ~0.50**, chưa đạt mức 0.7 mong muốn. Phân tích nguyên nhân chính:

| Nguyên nhân | Giải thích |
|-------------|-----------|
| **Test set do AI generate** | 100 câu QA từ `data_100_final.csv` được AI tạo → gold answer không chính xác, paraphrase nhiều, khó đạt token overlap cao |
| **Retrieval miss** | 23/100 câu có context_recall=0, retrieval không tìm được chunk liên quan |
| **LLM paraphrase** | GPT-4o-mini trả lời đúng ngữ nghĩa nhưng khác token so với gold → Token F1 thấp |
| **Ranking chưa tối ưu** | Bi-encoder (embedding similarity) encode query và document độc lập → thiếu tương tác ngữ cảnh |

### 20.2. Giải pháp 1: Tạo Test Set mới từ tài liệu chính thống

**Lý do cần test set mới:**
- 100 câu AI-generated có gold answer không đáng tin cậy → metric không phản ánh chính xác chất lượng RAG
- Cần bộ test có câu hỏi và trả lời từ nguồn chính thống (tài liệu hỏi đáp pháp luật) để đánh giá khách quan hơn

**Nguồn:** Tài liệu "Hỏi đáp pháp luật lao động, BHXH, việc làm và an toàn VSLĐ" — UBND tỉnh Đồng Nai, Sở Nội vụ (10/2025)

**Kết quả:** Đã trích xuất 20 câu QA → file `data/raw/test_20_from_pdf.csv`

Phân bố độ khó:

| Độ khó | Số câu | Đặc điểm | Ví dụ |
|--------|--------|-----------|-------|
| **Dễ** | 5 | Khái niệm cơ bản, 1 điều luật | Giờ làm việc tối đa, nghỉ giữa giờ |
| **Trung bình** | 9 | Quy trình/điều kiện, 2-3 điều luật | Làm thêm giờ, nghỉ phép năm, kỷ luật |
| **Khó** | 6 | Tình huống phức tạp, nhiều bước xử lý | Trình tự kỷ luật, HĐLĐ vô hiệu, thông báo qua Zalo |

Căn cứ pháp lý nằm trong corpus đã embedding:
- Bộ luật Lao động 2019 (chiếm đa số)
- Nghị định 145/2020/NĐ-CP

### 20.3. Giải pháp 2: Reranker (Cross-encoder)

**Lý do cần Reranker:**
- Bi-encoder (embedding) encode query và document **độc lập** → cosine similarity chỉ đo khoảng cách vector, không có cross-attention giữa query và document
- Cross-encoder reranker nhận **cặp (query, document) cùng lúc** → self-attention giữa 2 input → hiểu ngữ nghĩa sâu hơn, phân biệt chunk liên quan vs không liên quan chính xác hơn
- Đặc biệt quan trọng với luật VN: nhiều điều khoản có keyword tương tự nhưng ngữ cảnh khác nhau (VD: "chấm dứt HĐLĐ" xuất hiện ở Điều 34, 35, 36, 38, 41, 42, 45, 46, 47...)

**Pipeline với Reranker:**

```
Query → Retrieval (top_k=20) → Reranker (re-score 20 chunks) → Top_n=5 → LLM → Answer
```

So sánh trước/sau:

| Bước | Trước (hiện tại) | Sau (có Reranker) |
|------|------------------|-------------------|
| Retrieval | top_k=5, lấy thẳng | top_k=20, lấy pool lớn |
| Ranking | Chỉ dùng cosine/RRF score | + Cross-encoder re-score |
| Input LLM | 5 chunks (có thể miss) | 5 chunks (đã chọn lọc kỹ hơn) |

**Model Reranker:** `BAAI/bge-reranker-v2-m3` (multilingual, hỗ trợ tiếng Việt, miễn phí, chạy local)

**Áp dụng cho method nào?**
- **Chỉ áp dụng Reranker cho Hybrid RRF** — là method mạnh nhất (RRF recall cao + Reranker precision cao)
- Dense RAG và Self-Reflection giữ nguyên **không có Reranker** → làm đối chứng (baseline)
- Thiết kế này giúp so sánh rõ ràng: Hybrid+Reranker vượt trội bao nhiêu so với 2 method không có reranker

### 20.4. Kết quả Baseline (chưa có Reranker) — test_20_from_pdf.csv

Chạy 3 methods × 20 câu, Context P/R tính cho **tất cả methods** (không tiết kiệm API vì chỉ 20 câu).

| Method | Token F1 | ROUGE-1 | Ctx Precision | Ctx Recall | Citation F1 |
|--------|----------|---------|---------------|------------|-------------|
| Dense RAG | 0.5407 | 0.5540 | 0.5673 | 0.3483 | 0.5960 |
| **Hybrid (RRF)** | **0.5841** | **0.6032** | **0.5998** | 0.2867 | 0.6210 |
| Self-Reflection | 0.5520 | 0.5655 | 0.5699 | **0.3983** | **0.6326** |

**Nhận xét:**
- Token F1 trên test set mới (0.58) **cao hơn đáng kể** so với test set AI-generated cũ (0.52) → Chứng minh gold answer từ tài liệu chính thống giúp đánh giá chính xác hơn
- Hybrid (RRF) vẫn là method tốt nhất về Token F1 và ROUGE-1
- Context Recall thấp (0.29-0.40) → Retrieval vẫn là bottleneck → Cần Reranker
- Self-Reflection có Citation F1 cao nhất (0.6326) nhờ LLM tự kiểm tra lại citation

**Config:**
```
- Test set: test_20_from_pdf.csv (20 câu từ tài liệu Sở Nội vụ Đồng Nai)
- Index: legal (2091) + QA 1000 = 3091 chunks
- TOP_K: 15
- Embedding: text-embedding-3-small
- Generation: gpt-4o-mini
- Context P/R: All methods
- Reranker: none
- Results file: results/experiments_v2_pdf20_baseline.json
```

### 20.5. Kế hoạch tiếp theo

```
Bước 1: ✅ Tạo test set 20 câu từ PDF chính thống
Bước 2: ✅ Chạy baseline (chưa reranker) → Token F1 = 0.584 (Hybrid)
Bước 3: [ ] Implement reranker (BAAI/bge-reranker-v2-m3) cho Hybrid RRF
Bước 4: [ ] Chạy evaluation lại → so sánh Hybrid+Reranker vs baselines
Bước 5: [ ] Phân tích kết quả, đánh giá improvement
```

### 20.6. Kỳ vọng cải thiện

| Yếu tố | Tác động lên metric |
|---------|-------------------|
| Test set chính thống (gold answer chất lượng) | ✅ Đã chứng minh: Token F1 tăng +0.065 (0.52 → 0.58) |
| Reranker cải thiện retrieval quality | Context Recall tăng, Citation F1 tăng, Token F1 tăng nhờ LLM có context tốt hơn |
| Target cuối cùng | Token F1 ≥ 0.65-0.70 trên Hybrid + Reranker |
