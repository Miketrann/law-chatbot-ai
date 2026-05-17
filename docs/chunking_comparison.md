# So sánh chiến lược Chunking trong các project RAG Luật Việt Nam

## 1. Cấu trúc phân cấp văn bản pháp luật Việt Nam

Văn bản pháp luật Việt Nam có cấu trúc phân cấp rõ ràng:

```
Chương I — QUY ĐỊNH CHUNG
  Điều 3. Điều kiện sử dụng người chưa đủ 15 tuổi làm việc     ← ĐIỀU (Level 1)
    1. Giao kết hợp đồng lao động bằng văn bản...               ← KHOẢN (Level 2)
    2. Bố trí thời giờ làm việc...                               ← KHOẢN
    5. Chỉ được tuyển dụng... khi đáp ứng:                       ← KHOẢN
      a) Là công việc có trong danh mục...                        ← ĐIỂM (Level 3)
      b) Nơi làm việc không thuộc...                              ← ĐIỂM
```

**Tại sao chunking theo cấu trúc quan trọng?**

- Mỗi **Điều** quy định về một vấn đề cụ thể
- Mỗi **Khoản** trong Điều là một trường hợp hoặc điều kiện riêng biệt
- Mỗi **Điểm** trong Khoản là một chi tiết cụ thể hơn

Khi retrieval, nếu chunk quá lớn (cả Điều gộp lại), LLM phải xử lý nhiều thông tin không liên quan → giảm độ chính xác. Ngược lại, chunk quá nhỏ sẽ mất ngữ cảnh.

---

## 2. Project hiện tại: `labor-law-rag`

**File**: `app/data_pipeline/chunker.py`

### Logic xử lý

```python
# Regex tách theo Điều
ARTICLE_PATTERN = re.compile(r"^(Điều\s+\d+[a-z]?)\.\s*", re.MULTILINE)

# Chỉ sub-split khi Điều quá dài (> 2 × chunk_token_size = 2400 tokens)
khoan_pattern = re.compile(r"(?=\n\d+\.\s)")
```

### Quy trình

1. **Tách phần mở đầu** (preamble): text trước Điều đầu tiên → giữ nếu > 50 tokens
2. **Tách theo Điều**: mỗi `Điều X.` là 1 chunk
3. **Sub-split** (chỉ khi Điều > 2400 tokens): dùng heuristic `\n\d+\.\s` để tách Khoản

### Đánh giá

| Tiêu chí | Kết quả |
|-----------|---------|
| Điều | ✅ Xử lý tốt |
| Khoản | ⚠️ Chỉ khi Điều quá dài (>2400 tokens) — hiếm khi xảy ra |
| Điểm | ❌ Không xử lý |
| Metadata | Cơ bản: `doc_name`, `article`, `chunk_order` |

**Vấn đề**: Ngưỡng 2400 tokens quá cao. Đa số Điều trong luật lao động < 1000 tokens nhưng chứa 5-10 Khoản khác nhau. Kết quả: retrieval trả về cả Điều trong khi câu hỏi chỉ cần 1 Khoản.

---

## 3. TRAFFIC_LAW_LLM_RAG_AGENTIC — Hierarchical Legal Splitter

**File**: `source/ingestion/semantic_chunker.py`  
**Đây là project có chiến lược chunking tốt nhất** trong các reference.

### Regex phát hiện cấu trúc

```python
# Điều: "Điều 5." hoặc "Điều 5:" hoặc "## Điều 5."
RE_DIEU = re.compile(r"(?:##\s*)?Điều\s+(\d+)[.:]\s*(.*)", re.IGNORECASE)

# Khoản: dòng bắt đầu bằng số + dấu chấm + chữ HOA (tiếng Việt)
# Ví dụ: "1. Người điều khiển..." — chữ "N" viết hoa = đầu Khoản mới
RE_KHOAN = re.compile(
    r"^(\d+)\.(?=\s+[A-ZĐÀÁẠẢÃẮẰẲẴẶẤẦẨẪẬÉÈẺẼẸẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌỐỒỔỖỘỚỜỞỠỢÚÙỦŨỤỨỪỬỮỰÝỲỶỸỴ])",
    re.MULTILINE
)

# Điểm: chữ thường + ngoặc đơn đóng
# Ví dụ: "a) Là công việc...", "b) Nơi làm việc..."
RE_DIEM = re.compile(r"^([a-z])\)(?=\s+)", re.MULTILINE)
```

### Ngưỡng split

```python
THRESH_DIEU  = 600   # tokens — Điều > 600 → tách xuống Khoản
THRESH_KHOAN = 500   # tokens — Khoản > 500 → tách xuống Điểm
MIN_CHUNK    = 30    # tokens — chunk < 30 → bỏ (quá nhỏ, vô nghĩa)
```

### Logic phân tầng (Hierarchical)

```
Input: Toàn bộ văn bản luật
│
├── Tách theo Điều (RE_DIEU)
│   │
│   ├── Điều ≤ 600 tokens → Level 1: cả Điều = 1 chunk ✓
│   │
│   └── Điều > 600 tokens → Tách theo Khoản (RE_KHOAN)
│       │
│       ├── Khoản ≤ 500 tokens → Level 2: 1 Khoản = 1 chunk ✓
│       │
│       └── Khoản > 500 tokens → Tách theo Điểm (RE_DIEM)
│           │
│           └── Mỗi Điểm = Level 3: 1 chunk ✓
│
Output: List of chunks với metadata phân cấp
```

### Tính năng nâng cao

1. **Context Enrichment**: Mỗi chunk được thêm dòng ngữ cảnh ở đầu:
   ```
   Văn bản: Luật Đường bộ 2024 | Điều 15: Quyền và nghĩa vụ của người tham gia giao thông
   [nội dung chunk]
   ```
   → Giúp LLM biết chunk thuộc văn bản nào, Điều nào.

2. **Metadata phong phú**:
   ```python
   metadata = {
       "chunk_id": "35_2024_QH15_dieu15_khoan3_diema",
       "doc_id": "35/2024/QH15",
       "ten_van_ban": "Luật Đường bộ 2024",
       "dieu": 15,
       "dieu_title": "Quyền và nghĩa vụ...",
       "khoan": "3",
       "diem": "a",
       "level": 3,
       "effective_date": "2025-01-01",
       "status": "active",
   }
   ```

3. **PDF Refinement**: Sửa lỗi ngắt dòng do trích xuất PDF (từ bị ngắt trang, dòng trống vô nghĩa).

4. **Deduplication**: Loại chunk trùng lặp dựa trên MD5 hash.

5. **Lọc biểu mẫu nhiễu**: Loại các chunk là form nội bộ (sổ theo dõi, biên bản...) không hữu ích cho RAG.

### Tại sao ngưỡng 600/500 hợp lý?

- 600 tokens ≈ 1 đoạn văn bản dài vừa phải (khoảng 300-400 từ tiếng Việt)
- Đa số Điều ngắn (< 600 tokens) sẽ giữ nguyên → đủ ngữ cảnh
- Điều dài (chứa nhiều Khoản chi tiết) sẽ được tách → retrieval chính xác hơn
- Embedding model thường hoạt động tốt nhất với text 200-600 tokens

---

## 4. TRAFFIC_LAW — Fixed Size Chunker (Baseline so sánh)

**File**: `research/rq2_chunking/fixed_size_chunker.py`

### Logic

```python
WORDS_PER_CHUNK = 394   # ≈ 512 tokens
WORDS_OVERLAP   = 38    # ≈ 50 tokens overlap

# Sliding window: cắt cứ mỗi 394 từ, overlap 38 từ
# KHÔNG quan tâm cấu trúc Điều/Khoản/Điểm
```

### Mục đích

Đây là **ablation baseline** — dùng để so sánh với hierarchical chunking. Kết quả nghiên cứu cho thấy hierarchical chunking tốt hơn fixed-size.

### Nhận xét

- Đơn giản nhất: chỉ cắt theo số từ
- Có thể cắt giữa câu, giữa Khoản → mất ngữ cảnh
- Có ghi nhận "header gần nhất" (Điều/Khoản nào đang ở) vào metadata → best-effort cho citation

---

## 5. VN-Law-Advisor

**File**: `law-crawler/document-crawler/split_document.py`

### Logic

```python
# Parse HTML từ database
# Tách theo: Chương → Điều (dựa vào text bắt đầu bằng "Chương" hoặc "Đi")
for text in texts:
    if texts[i].startswith('Chương') or texts[i].startswith('CHƯƠNG'):
        # Đánh dấu bắt đầu Chương mới
    elif texts[i].startswith('Đi'):
        # Đánh dấu bắt đầu Điều mới
```

### Đánh giá

| Tiêu chí | Kết quả |
|-----------|---------|
| Chương | ✅ Phát hiện được |
| Điều | ✅ Nhưng regex thô (chỉ check `startswith('Đi')`) |
| Khoản | ❌ Không tách |
| Điểm | ❌ Không tách |

**Nhận xét**: Cách tiếp cận đơn giản, lấy dữ liệu từ database (HTML parsed). Toàn bộ nội dung Điều gộp thành 1 block, lưu vào MySQL với quan hệ cha-con (Chương → Điều).

---

## 6. GraphAugmented-Legal-RAG — Semantic Chunking

**File**: `semantic_chunking_pack/base.py`

### Logic

```python
# 1. Tách text thành câu (split theo ".?!")
sentences = re.split(r"(?<=[.?!])\s+", text)

# 2. Combine mỗi câu với buffer (câu trước + câu sau)
combined = combine_sentences(sentences, buffer_size=1)

# 3. Embed tất cả combined sentences
embeddings = embed_model.get_text_embedding_batch(combined)

# 4. Tính cosine distance giữa các câu liền kề
distances = calculate_cosine_distances(combined)

# 5. Tách tại điểm breakpoint (percentile 95 của distances)
breakpoints = get_indices_above_threshold(distances, threshold=95.0)

# 6. Gom các câu giữa breakpoints thành chunk
chunks = make_chunks(sentences, breakpoints)
```

### Ý tưởng

Không dựa vào cấu trúc pháp luật mà dựa vào **ngữ nghĩa**: khi hai câu liền kề có cosine distance cao (nghĩa là nội dung khác nhau nhiều), đó là điểm cắt.

### Đánh giá

| Tiêu chí | Kết quả |
|-----------|---------|
| Cấu trúc pháp luật | ❌ Không quan tâm |
| Chất lượng chunk | ⚠️ Phụ thuộc vào embedding model |
| Chi phí | ⚠️ Tốn thêm API embedding cho bước chunking |
| Ưu điểm | Chunks coherent về mặt ngữ nghĩa |
| Nhược điểm | Có thể gộp nhiều Khoản khác nhau nếu chúng có ngữ nghĩa gần |

---

## 7. Vietnamese-Legal-Information-Retrieval (Reference chính)

**Nguồn**: `labor-law-rag/reference/Vietnamese-Legal-Information-Retrieval`

### Logic

**Không có code chunking.** Dữ liệu đã được tách sẵn (pre-segmented) từ dataset Zalo:
- Mỗi row trong CSV = 1 article (1 `law_article_id`)
- BM25 load từ `bm25_full_corpus.h5`
- Bi-encoder load từ `legal_corpus.json`

### Đánh giá

Đây là cách tiếp cận "dữ liệu sạch có sẵn" — không cần xử lý cấu trúc vì đầu vào đã được chuẩn bị. Tuy nhiên, mỗi article vẫn là **toàn bộ Điều** (không tách Khoản/Điểm).

---

## 8. deploy-highly-scalable-RAG-for-vietnamese-law-QA-system

### Logic

Dùng **LlamaIndex framework** với `NodeParser` mặc định:
- Tách theo câu (sentence-based)
- Không có logic pháp luật đặc thù
- `BatchedChromaVectorStore` chỉ xử lý batch upsert, không liên quan chunking

---

## Bảng tổng kết

| Project | Điều | Khoản | Điểm | Phương pháp | Ngưỡng |
|---------|:----:|:-----:|:----:|-------------|--------|
| **labor-law-rag (hiện tại)** | ✅ | ⚠️ | ❌ | Regex + token threshold | 2400 tok |
| **TRAFFIC_LAW (hierarchical)** | ✅ | ✅ | ✅ | Regex 3 tầng + threshold | 600/500 tok |
| **TRAFFIC_LAW (fixed-size)** | — | — | — | Sliding window | 512 tok |
| **VN-Law-Advisor** | ✅ | ❌ | ❌ | String startswith | — |
| **GraphAugmented** | ❌ | ❌ | ❌ | Semantic (embedding) | percentile 95 |
| **Vietnamese-Legal-Retrieval** | ✅* | ❌ | ❌ | Pre-segmented data | — |
| **deploy-scalable-RAG** | ❌ | ❌ | ❌ | LlamaIndex NodeParser | — |

*\* Dữ liệu đã sẵn theo Điều, không phải code tự tách*

---

## 9. Khuyến nghị cải thiện cho `labor-law-rag`

Dựa trên phân tích, project TRAFFIC_LAW có chiến lược chunking phù hợp nhất cho domain pháp luật Việt Nam. Cải thiện đề xuất:

1. **Hạ ngưỡng split Khoản**: từ 2400 → 600 tokens
2. **Thêm Level 3 (Điểm)**: regex `^([a-z])\)(?=\s+)` với ngưỡng 500 tokens
3. **Cải thiện regex Khoản**: thêm check chữ HOA sau số (phân biệt với "năm 2024." hay "Điều 5.")
4. **Context enrichment**: thêm tiêu đề Điều vào mỗi chunk con (Khoản/Điểm)
5. **Metadata phân cấp**: lưu `dieu`, `khoan`, `diem`, `level` → hỗ trợ citation scoring

### Ví dụ kết quả mong đợi

```
Input: "Điều 3. Điều kiện sử dụng... (800 tokens, chứa 6 Khoản)"

Hiện tại:  1 chunk (cả Điều)
Sau cải thiện:
  - Chunk 1: "Điều 3, Khoản 1" (Level 2, ~120 tokens)
  - Chunk 2: "Điều 3, Khoản 2" (Level 2, ~80 tokens)
  - ...
  - Chunk 5: "Điều 3, Khoản 5" (Level 2, ~200 tokens)
    → Nếu Khoản 5 > 500 tokens:
      - Chunk 5a: "Điều 3, Khoản 5, Điểm a" (Level 3)
      - Chunk 5b: "Điều 3, Khoản 5, Điểm b" (Level 3)
```

---

---

## 10. Chunking & Embedding trong các bài nghiên cứu

### 10.1. RAG (Lewis et al., 2020) — Bài gốc về RAG

**Paper**: https://arxiv.org/pdf/2005.11401

| Thành phần | Chi tiết |
|------------|----------|
| **Chunking** | Wikipedia được chia thành **disjoint 100-word chunks** (không overlap) → tổng 21M documents |
| **Embedding** | Dense Passage Retriever (DPR) — 2 BERT-base encoders riêng biệt cho query và document |
| **Index** | FAISS với HNSW (Hierarchical Navigable Small World) cho approximate nearest neighbor |
| **Retrieval** | Maximum Inner Product Search (MIPS), top-K (K=5 hoặc 10) |

**Nhận xét**: Chunking rất đơn giản (fixed 100 words), không có cấu trúc. Phù hợp cho Wikipedia (nội dung general), nhưng **không phù hợp cho luật** vì cắt giữa Khoản/Điểm sẽ mất ngữ cảnh pháp lý.

---

### 10.2. PhoBERT (Nguyen & Nguyen, 2020) — Embedding cho tiếng Việt

**Paper**: https://arxiv.org/pdf/2003.00744

| Thành phần | Chi tiết |
|------------|----------|
| **Pre-training data** | 20GB Vietnamese text (1GB Wikipedia + 19GB Vietnamese news) |
| **Tokenization** | Word segmentation bằng **RDRSegmenter** (VnCoreNLP) → sau đó **fastBPE** (64K subword vocab) |
| **Max sequence** | **256 subword tokens** |
| **Architecture** | RoBERTa-based, 135M (base) / 370M (large) params |

**Ý nghĩa cho chunking**: PhoBERT chỉ xử lý được **max 256 tokens** → các chunk phải ≤ 256 tokens nếu dùng PhoBERT làm encoder. Đây cũng là lý do nhiều project Việt Nam phải chunk nhỏ hơn (~200-300 từ).

**Quan trọng**: PhoBERT yêu cầu **word segmentation** trước khi tokenize (ví dụ "nghiên_cứu_viên" thay vì "nghiên cứu viên"), nên pipeline cần có bước `RDRSegmenter` trước embedding.

---

### 10.3. VLQA (2025) — Dataset lớn nhất cho Legal QA tiếng Việt

**Paper**: https://arxiv.org/html/2507.19995v1

| Thành phần | Chi tiết |
|------------|----------|
| **Corpus** | 59,636 legal articles từ 2,162 văn bản pháp luật, 27 lĩnh vực |
| **Chunking** | **Article-level** (mỗi Điều = 1 document). Giữ nguyên cấu trúc phân cấp (document → part → section → chapter → article) |
| **Embedding / Retrieval** | BM25, fastText, BERT, RoBERTa (thử nhiều phương pháp) |
| **Preprocessing** | Regex sửa lỗi typo, loại bỏ ký tự sai, loại articles đã bị bãi bỏ |

**Chunking strategy**: Mỗi **article (Điều)** là đơn vị retrieval cơ bản. Không tách Khoản/Điểm. Lý do: dataset đã được tổ chức theo Điều và các câu hỏi thường hỏi ở mức Điều.

**Kết quả**: Với 59,636 articles, average article length = 303 words. Điều này cho thấy đa số Điều đủ ngắn để dùng trực tiếp với embedding models.

---

### 10.4. Vietnamese Legal Information Retrieval (2024) — Hybrid BM25 + Dense + RRF

**Paper**: https://arxiv.org/pdf/2409.13699  
**Source code**: https://github.com/thiemcun203/Vietnamese-Legal-Information-Retrieval

| Thành phần | Chi tiết |
|------------|----------|
| **Corpus** | 1,293,347 law articles |
| **Chunking** | Tách articles thành chunks < **256 tokens** (giới hạn của BKAI Bi-Encoder). Ưu tiên **split by section** (Khoản), nếu không feasible thì dùng **overlap chunking** |
| **Embedding** | BKAI Vietnamese Bi-Encoder (max 256 tokens) |
| **Word segmentation** | RDR Segmenter (trước khi embedding) |
| **BM25 preprocessing** | Loại stopwords, giữ nguyên sau segmentation |
| **Retrieval** | BM25 + Vector Search → **normalized score fusion** (weight 0.5/0.5) |
| **Post-retrieval** | Từ chunks → track back về **full articles** để giữ context cho LLM |

**Chunking strategy chi tiết**:
1. Nếu article có nhiều sections (Khoản), tách theo section boundaries
2. Nếu section vẫn > 256 tokens, dùng overlap chunking (tokens cuối partition trước = tokens đầu partition sau)
3. Questions > 256 tokens: lấy 256 tokens cuối (thông tin chính thường ở cuối)
4. Sau retrieval: chunks → map ngược về article gốc (để LLM có đủ context)

**Tại sao quan trọng**: Đây là reference chính cho project `labor-law-rag`. Cho thấy việc chunk theo Khoản và giới hạn 256 tokens là best practice cho Vietnamese legal RAG.

---

### 10.5. CBR-RAG (2024) — Case-Based Reasoning for Legal QA

**Paper**: https://arxiv.org/pdf/2404.04302  
**Source code**: https://github.com/rgu-iit-bt/cbr-for-legal-rag

| Thành phần | Chi tiết |
|------------|----------|
| **Dataset** | Australian Open Legal QA (ALQA) — 2,124 QA pairs |
| **Chunking** | Mỗi case (question + answer + support snippet) là 1 unit. Không chunking văn bản luật riêng |
| **Embedding** | General: `all-MiniLM-L6-v2`; Domain-specific: `legal-bert-base-uncased` |
| **Similarity** | Inter-similarity (question ↔ question), Intra-similarity (question ↔ answer), Hybrid |
| **Retrieval** | CBR cycle: retrieve similar past cases → reuse as context for LLM |

**Nhận xét**: Tiếp cận khác biệt — không chunk corpus luật mà dùng **past QA cases** làm context. Phù hợp khi có sẵn bộ QA pairs lớn, nhưng không thay thế được corpus-based retrieval.

---

### 10.6. Improving Vietnamese Legal QA (Vuong et al., 2023)

**Paper**: https://arxiv.org/pdf/2306.04841

| Thành phần | Chi tiết |
|------------|----------|
| **Corpus** | 8,587 legal documents, 117,557 articles |
| **Chunking** | **Article-level** — mỗi article có title + content. Average content = 281 words |
| **Embedding** | mBERT (multilingual, 512 token limit) — chọn vì PhoBERT chỉ 256 tokens |
| **Retrieval** | BM25 (top candidates) → mBERT re-rank |
| **Data enrichment** | Weak labeling để tạo thêm training data |

**Nhận xét về chunking**: Dùng article-level vì average length (281 words) vừa vặn với mBERT (512 tokens). Nhưng longest articles (689 articles/document) có thể rất dài → cần sub-split.

**Trick hay**: Concatenate article index vào đầu content trước BM25. Ví dụ: `"Điều 1 Luật Thanh niên" + content` → giúp BM25 match tốt hơn khi query mention Điều cụ thể.

---

### 10.7. NeCo@ALQAC 2023 — Legal Retrieval cho tiếng Việt

**Paper**: https://arxiv.org/pdf/2309.05500

| Thành phần | Chi tiết |
|------------|----------|
| **Corpus** | Zalo legal corpus (Vietnamese civil law) |
| **Chunking** | Article-level (Điều). Không sub-split |
| **Embedding** | Multilingual BERT fine-tuned on legal data |
| **Retrieval** | BM25 + BERT → ensemble (weighted: `α * BM25 + (1-α) * BERT`) |
| **Data enrichment** | Crawl 400K QA pairs từ thuvienphapluat.vn, vbpl.vn, lawnet.vn |

**Chunking**: Giống các project khác — mỗi Điều là 1 đơn vị retrieval. Challenges: articles > 300 tokens vượt giới hạn PhoBERT (256) nên phải dùng mBERT (512).

---

### 10.8. Agentic RAG for Vietnamese Legal System (2025) — IC3K

**Paper**: https://www.scitepress.org/Papers/2025/137354/137354.pdf

| Thành phần | Chi tiết |
|------------|----------|
| **Corpus** | 54,000 legal documents → **285,000 semantic chunks** |
| **Chunking** | **Multi-level semantic chunking**: dùng Vietnamese sentence transformers, similarity threshold = 0.8, preserving legal structure hierarchy |
| **Embedding** | PhoBERT fine-tuned on Vietnamese legal text |
| **Retrieval** | Multi-modal: Vector search + Graph database + Web search + External APIs |
| **Architecture** | Router Agent → Specialized Agents (Statutory, Jurisprudence, Compliance, Procedural) |
| **Results** | 82.3% accuracy, Context Precision 0.643, Context Recall 0.808, ROUGE-1 0.728 |

**Chunking strategy chi tiết**:
- **Semantic chunking** với sentence transformers (threshold 0.8)
- Kết hợp **preserving legal structure** (Điều/Khoản/Điểm hierarchy)
- 54K documents → 285K chunks (average ~5.3 chunks/document)
- Categorized into 27 legal topics
- Loại documents > 2048 tokens (efficiency constraint)

**Kết quả đáng chú ý**: Context Recall 0.808 (rất cao) — cho thấy semantic chunking + legal structure giúp retrieve đúng thông tin.

---

### 10.9. Self-Reflection for Vietnamese Legal QA (2025)

**Paper**: https://journal.futuristech.co.id/index.php/sjcs/article/view/380

| Thành phần | Chi tiết |
|------------|----------|
| **Domain** | Vietnamese Labor Law (Bộ luật Lao động) |
| **Chunking** | Article/clause-level evidence (Điều + Khoản) |
| **Pipeline** | Graph-RAG + Self-Reflection loop (generate → evaluate → refine) |
| **Embedding** | PhoBERT + Knowledge Graph |
| **Evaluation** | Hybrid score = contextual alignment + model confidence |
| **Results** | Accuracy 81.5% → 86.7%, Hallucination 18.7% → 9.3% |

**Nhận xét**: Paper này áp dụng cho **Vietnamese Labor Law** (cùng domain với project của bạn). Sử dụng Knowledge Graph + article/clause-level chunking. Self-reflection giảm hallucination đáng kể.

---

### 10.10. ViLQA (2024) — Vietnamese Legal QA with MRC

**Source**: https://github.com/ntphuc149/ViLQA (KSE 2024)

| Thành phần | Chi tiết |
|------------|----------|
| **Approach** | Machine Reading Comprehension (MRC) + Answer Generation |
| **Chunking** | Article-level (each article = 1 passage for MRC) |
| **Task** | Extract answer span from relevant article |

**Nhận xét**: Tiếp cận MRC — không cần chunk nhỏ hơn Điều vì model sẽ extract span trực tiếp từ article.

---

## 11. Tổng kết: Chunking & Embedding best practices từ các nghiên cứu

### Chunking

| Chiến lược | Papers/Projects sử dụng | Khi nào dùng |
|------------|------------------------|--------------|
| **Article-level (Điều)** | VLQA, NeCo@ALQAC, ViLQA, Vietnamese Legal QA (Vuong 2023) | Khi articles ngắn (< 500 tokens), embedding model đủ capacity |
| **Section-level (Khoản)** | Vietnamese Legal IR (2409.13699), TRAFFIC_LAW | Khi articles dài, cần precision cao |
| **Fixed-size (100-512 words)** | RAG (Lewis 2020), TRAFFIC_LAW baseline | General purpose, không domain-specific |
| **Semantic chunking** | Agentic RAG (IC3K 2025), GraphAugmented-Legal-RAG | Khi có embedding model tốt, cần coherent chunks |
| **Hierarchical (Điều→Khoản→Điểm)** | TRAFFIC_LAW semantic_chunker | Legal domain, cần metadata phân cấp |

### Embedding

| Model | Max tokens | Ngôn ngữ | Papers sử dụng |
|-------|-----------|-----------|----------------|
| **BKAI Bi-Encoder** | 256 | Vietnamese | Vietnamese Legal IR (2409.13699) |
| **PhoBERT** | 256 | Vietnamese | Agentic RAG (IC3K), Self-Reflection |
| **mBERT** | 512 | Multilingual | NeCo@ALQAC, Vietnamese Legal QA (Vuong) |
| **DPR (BERT-based)** | 512 | English | RAG (Lewis 2020) |
| **OpenAI text-embedding-3-small** | 8191 | Multilingual | labor-law-rag (project hiện tại) |
| **Legal-BERT** | 512 | English | CBR-RAG |

### Key findings

1. **Article-level chunking là baseline phổ biến nhất** cho Vietnamese Legal RAG — đơn giản và hiệu quả khi average article < 300 words.

2. **Sub-article chunking (Khoản) cần thiết khi**:
   - Embedding model có giới hạn tokens thấp (256 cho PhoBERT/BKAI)
   - Articles dài (> 500 tokens)
   - Cần precision cao (câu hỏi hỏi cụ thể 1 Khoản)

3. **Word segmentation là bắt buộc** cho Vietnamese embedding (RDRSegmenter trước BM25/PhoBERT).

4. **Hybrid retrieval (BM25 + Dense)** là standard — tất cả top-performing papers đều dùng.

5. **Post-retrieval: chunk → full article** (paper #4) — sau khi retrieve chunks, map ngược về article gốc để LLM có đủ context.

6. **Semantic chunking + legal structure** (paper #8) cho kết quả tốt nhất (Context Recall 0.808).

---

## 12. Tài liệu tham khảo

| # | Paper/Project | Link | Năm |
|---|---------------|------|-----|
| 1 | RAG for Knowledge-Intensive NLP Tasks | https://arxiv.org/pdf/2005.11401 | 2020 |
| 2 | PhoBERT: Pre-trained Language Models for Vietnamese | https://arxiv.org/pdf/2003.00744 | 2020 |
| 3 | VLQA: Vietnamese Dataset for Legal QA | https://arxiv.org/html/2507.19995v1 | 2025 |
| 4 | Vietnamese Legal Information Retrieval (Hybrid RRF) | https://arxiv.org/pdf/2409.13699 | 2024 |
| 5 | CBR-RAG: Case-Based Reasoning for Legal QA | https://arxiv.org/pdf/2404.04302 | 2024 |
| 6 | Improving Vietnamese Legal QA (Data Enrichment) | https://arxiv.org/pdf/2306.04841 | 2023 |
| 7 | NeCo@ALQAC 2023: Legal Domain Knowledge | https://arxiv.org/pdf/2309.05500 | 2023 |
| 8 | Agentic RAG for Vietnamese Legal System | https://www.scitepress.org/Papers/2025/137354/137354.pdf | 2025 |
| 9 | Self-Reflection for Vietnamese Legal QA | https://journal.futuristech.co.id/index.php/sjcs/article/view/380 | 2025 |
| 10 | ViLQA: Vietnamese Legal QA with MRC | https://github.com/ntphuc149/ViLQA | 2024 |
| 11 | TRAFFIC_LAW_LLM_RAG_AGENTIC (Hierarchical chunking) | Source code reference | 2025 |
| 12 | Greg Kamradt — 5 Levels of Text Splitting | https://github.com/FullStackRetrieval-com/RetrievalTutorials | — |
| 13 | LlamaIndex Semantic Chunking | https://docs.llamaindex.ai/en/stable/examples/node_parsers/semantic_chunking/ | — |
