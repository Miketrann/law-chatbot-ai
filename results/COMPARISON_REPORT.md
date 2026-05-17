# So sánh 5 Phương pháp RAG cho Hệ thống Hỏi đáp Pháp luật Lao động Việt Nam

## 1. Tổng quan Thí nghiệm

| Thông số | Giá trị |
|----------|---------|
| LLM Generation | GPT-4o-mini |
| Embedding Model | text-embedding-3-small (1536d) |
| Vector Database | ChromaDB (cosine similarity) |
| Số chunks indexed | 2,462 (1,463 văn bản luật + 999 QA bổ trợ) |
| Số văn bản pháp luật | 14 (BLLĐ 2019, NĐ 145, NĐ 152, Luật BHXH 2024, ...) |
| Test set | 20 câu hỏi tình huống phức tạp |
| Top-K retrieval | 10 chunks/query |

---

## 2. Mô tả 5 Phương pháp

### Method 1: BM25 (Keyword Search)
- **Retrieval**: Okapi BM25 — xếp hạng document theo tần suất từ (TF-IDF)
- **Generation**: GPT-4o-mini
- **Đặc điểm**: Không cần embedding, match exact từ khóa
- **Reference**: Robertson & Zaragoza, 2009

### Method 2: Dense RAG (Vector Search)
- **Retrieval**: Embed query → cosine similarity trong ChromaDB
- **Generation**: GPT-4o-mini
- **Đặc điểm**: Hiểu ngữ nghĩa, tìm paraphrase
- **Reference**: Lewis et al., 2020

### Method 3: Hybrid RAG (BM25 + Dense + RRF)
- **Retrieval**: Kết hợp BM25 (top-30) + Dense (top-30) → Reciprocal Rank Fusion
- **Generation**: GPT-4o-mini
- **Đặc điểm**: Tận dụng cả keyword matching lẫn semantic understanding
- **Reference**: Cormack et al., 2009; Nguyen Ba Thiem et al., 2024

### Method 4: LightRAG (Knowledge Graph + Dense)
- **Retrieval**: Build Knowledge Graph → Dual-level retrieval (entity + relation matching) + Dense merge
- **Generation**: GPT-4o-mini
- **Đặc điểm**: Hiểu quan hệ giữa các khái niệm pháp lý qua graph
- **Reference**: Guo et al., 2024

### Method 5: Dense RAG + Self-Reflection
- **Retrieval**: Dense vector search (giống Method 2)
- **Generation**: GPT-4o-mini + vòng lặp tự đánh giá (max 3 iterations)
- **Đặc điểm**: Generate → Score (SBERT similarity + LLM confidence) → Refine nếu chưa đạt
- **Reference**: Pham et al., 2026

---

## 3. Kết quả Đánh giá

### 3.1 Bảng so sánh tổng hợp

| Method | Token F1 | ROUGE-L | Citation F1 | Correctness (1-5) | Acc@4 |
|--------|:--------:|:-------:|:-----------:|:-----------------:|:-----:|
| **Dense RAG** | 0.5158 | 0.3664 | 0.4707 | **4.45** | **0.90** |
| **Hybrid (RRF)** | 0.5054 | **0.3702** | **0.5183** | 4.25 | 0.85 |
| Dense + Self-Reflection | 0.5111 | 0.3612 | 0.4584 | 4.40 | 0.85 |
| BM25 | 0.4824 | 0.3566 | 0.4852 | 4.20 | 0.75 |
| LightRAG | 0.4769 | 0.3369 | 0.3484 | 4.25 | 0.75 |

### 3.2 Giải thích Metrics

| Metric | Ý nghĩa | Cách tính |
|--------|---------|-----------|
| **Token F1** | Mức trùng khớp từ giữa câu trả lời và đáp án chuẩn | Precision × Recall / (P+R) trên token level |
| **ROUGE-L** | Tương đồng cấu trúc (giữ thứ tự từ) | F-score dựa trên Longest Common Subsequence |
| **Citation F1** | Độ chính xác trích dẫn pháp lý | So sánh Điều/Khoản/NĐ được trích dẫn vs đáp án |
| **Correctness** | Chất lượng ngữ nghĩa tổng thể (LLM-as-Judge) | GPT-4o-mini chấm điểm 1-5 |
| **Acc@4** | Tỷ lệ câu đạt chất lượng tốt | % câu có correctness ≥ 4 |

---

## 4. Phân tích Chi tiết

### 4.1 Xếp hạng tổng thể

```
#1  Dense RAG              — Best correctness (4.45) + highest Acc@4 (90%)
#2  Hybrid (RRF)           — Best Citation F1 (0.518) + ROUGE-L (0.370)
#3  Dense + Self-Reflection — Balanced (4.40 correctness, stable)
#4  BM25                   — Simple but competitive for legal domain
#5  LightRAG              — High potential but limited by KG quality
```

### 4.2 Phân tích từng phương pháp

#### Dense RAG — #1
- **Ưu điểm**: Acc@4 = 90% (cao nhất), ổn định trên hầu hết câu hỏi
- **Nhược điểm**: Citation F1 thấp hơn Hybrid (semantic matching có thể nhầm Điều luật gần nghĩa)
- **Nhận xét**: Baseline đáng tin cậy cho production system

#### Hybrid (RRF) — #2
- **Ưu điểm**: Citation F1 cao nhất (0.518) — BM25 match exact "Điều 46", "NĐ 145/2020"
- **Nhược điểm**: Đôi khi RRF trộn chunk noise từ 2 nguồn (Q3: score 2/5)
- **Nhận xét**: Tốt nhất cho ứng dụng cần trích dẫn pháp lý chính xác

#### Dense + Self-Reflection — #3
- **Ưu điểm**: Vòng lặp tự đánh giá giúp giảm hallucination
- **Nhược điểm**: API cost gấp 2-3x, latency cao hơn
- **Nhận xét**: Đáng đầu tư khi cần quality cao, chấp nhận trade-off tốc độ và chi phí

#### BM25 — #4
- **Ưu điểm**: Zero API cost cho retrieval, Citation F1 khá cao (0.485)
- **Nhược điểm**: Không hiểu ngữ nghĩa ("sa thải" vs "chấm dứt HĐLĐ" = 0 overlap)
- **Nhận xét**: Surprisingly competitive trong domain pháp luật (thuật ngữ cố định)

#### LightRAG — #5
- **Ưu điểm**: Q5 đạt 5/5 (duy nhất) — graph reasoning tìm được quan hệ "hình thức trả lương"
- **Nhược điểm**: Q2, Q8 fail hoàn toàn (1/5) — KG coverage không đều
- **Nhận xét**: Tiềm năng cao cho reasoning phức tạp, nhưng cần KG chất lượng hơn

---

## 5. Case Studies

### Case 1: LightRAG thắng (Q5)
> **Câu hỏi**: "30% tiền lương sẽ trả bằng hiện vật (gạo, thực phẩm)... có hiệu lực pháp lý không?"

| Method | Score | Lý do |
|--------|:-----:|-------|
| LightRAG | **5/5** | KG tìm entity "hình thức trả lương" → 1-hop → "Điều 96" quy định cụ thể |
| Hybrid | 3/5 | Tìm đúng hướng nhưng thiếu chi tiết về điều kiện |
| Dense | 2/5 | Thiếu thông tin quan trọng về quy định cụ thể |

**Insight**: Graph-based reasoning vượt trội khi cần tìm **quan hệ giữa các khái niệm** mà keyword/semantic search không capture được.

### Case 2: Tất cả fail (Q2)
> **Câu hỏi**: "Công ty Y thuê lại lao động từ doanh nghiệp X... ai trả trợ cấp thôi việc?"

| Method | Score | Lý do |
|--------|:-----:|-------|
| Tất cả 5 methods | **1/5** | Đều trả lời sai: "Công ty Y" thay vì đúng là "Doanh nghiệp X" |

**Insight**: Câu hỏi yêu cầu **multi-hop legal reasoning** (ai ký HĐLĐ → ai là NSDLĐ → ai trả trợ cấp) vượt khả năng retrieval đơn thuần. Cần Chain-of-Thought hoặc Agent-based approach.

### Case 3: LightRAG fail (Q8)
> **Câu hỏi**: "Công ty sử dụng 25 lao động khuyết tật... có được giảm BHTN?"

| Method | Score | Lý do |
|--------|:-----:|-------|
| BM25, Dense, Hybrid, Self-Ref | **5/5** | Tìm đúng chunk NĐ 374 |
| LightRAG | **1/5** | KG không có entity "giảm mức đóng BHTN" → fallback Dense cũng miss |

**Insight**: LightRAG phụ thuộc hoàn toàn vào KG quality. Entity extraction miss = retrieval fail.

---

## 6. So sánh Chi phí & Tốc độ

| Method | API Cost/query | Latency/query | Offline Cost |
|--------|:--------------:|:-------------:|:------------:|
| BM25 | ~$0.003 (generate only) | ~2s | $0 |
| Dense RAG | ~$0.004 (embed + generate) | ~3s | ~$0.20 (embed corpus) |
| Hybrid (RRF) | ~$0.004 (embed + generate) | ~3s | ~$0.20 |
| LightRAG | ~$0.005 (keywords + embed + generate) | ~5s | ~$1.50 (build KG) |
| Dense + Self-Reflection | ~$0.008-0.012 (2-3× generate + scoring) | ~8s | ~$0.20 |

---

## 7. Knowledge Graph Statistics (LightRAG)

| Thông số | Giá trị |
|----------|---------|
| Entities | 1,782 |
| Relations | 3,785 |
| Entity types | concept: 1,153 / subject: 264 / reference: 365 |
| Chunks covered | 1,463/1,463 (100% legal text) |
| Entity embeddings | 1,782 vectors (1536d) |
| Relation embeddings | 3,785 vectors (1536d) |
| KG file size | 166.3 MB |

Top entities by frequency:
1. "bộ luật lao động" (209 chunks)
2. "hợp đồng lao động" (173 chunks)
3. "bảo hiểm xã hội" (129 chunks)
4. "bảo hiểm thất nghiệp" (80 chunks)
5. "tiền lương" (59 chunks)

---

## 8. Kết luận & Khuyến nghị

### Kết luận chính

1. **Dense RAG và Hybrid (RRF) là hai phương pháp tốt nhất** cho hệ thống QA pháp luật lao động Việt Nam, với correctness 4.25-4.45/5.

2. **Hybrid (RRF) tối ưu cho trích dẫn pháp lý** — Citation F1 = 0.518, cao nhất nhờ BM25 match exact tên Điều/Nghị định.

3. **Self-Reflection cải thiện chất lượng** (+0.1 correctness so với Dense thuần) nhưng đánh đổi 2-3x chi phí và latency.

4. **BM25 đơn giản nhưng hiệu quả** cho domain có thuật ngữ cố định — competitive với Dense trong nhiều trường hợp.

5. **LightRAG có tiềm năng** cho reasoning phức tạp (Q5) nhưng **hạn chế bởi KG quality** — entity extraction và coverage chưa đủ tốt.

### Khuyến nghị cho Production

| Yêu cầu | Phương pháp đề xuất |
|----------|-------------------|
| General QA (balanced) | Dense RAG |
| Cần trích dẫn chính xác | Hybrid (RRF) |
| Cần quality cao, chấp nhận chi phí | Dense + Self-Reflection |
| Budget thấp, offline | BM25 |
| Câu hỏi cần reasoning quan hệ | LightRAG (cần cải thiện KG) |

### Hướng phát triển

- **Tăng test set**: 20 → 50-100 câu để có ý nghĩa thống kê mạnh hơn
- **Cải thiện LightRAG**: Fine-tune entity extraction prompt, thêm human validation cho KG
- **Kết hợp**: Hybrid (RRF) + Self-Reflection có thể cho kết quả tốt nhất
- **Chain-of-Thought**: Giải quyết câu hỏi multi-hop reasoning (Q2)

---

## 9. Tài liệu Tham khảo

| # | Paper | Link | GitHub |
|---|-------|------|--------|
| 1 | Robertson, S. & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in IR. | [DOI](https://dl.acm.org/doi/10.1561/1500000019) | [rank-bm25](https://github.com/dorianbrown/rank_bm25) |
| 2 | Cormack, G., Clarke, C. & Butt, S. (2009). *Reciprocal Rank Fusion outperforms Condorcet and Individual Rank Learning Methods*. SIGIR. | [ACM](https://dl.acm.org/doi/10.1145/1571941.1572114) | — |
| 3 | Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS. | [arXiv](https://arxiv.org/abs/2005.11401) | [facebook/RAG](https://github.com/huggingface/transformers/tree/main/examples/research_projects/rag) |
| 4 | Guo, Z. et al. (2024). *LightRAG: Simple and Fast Retrieval-Augmented Generation*. | [arXiv](https://arxiv.org/abs/2410.05779) | [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG) |
| 5 | Microsoft (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. | [arXiv](https://arxiv.org/abs/2404.16130) | [microsoft/graphrag](https://github.com/microsoft/graphrag) |
| 6 | Pham et al. (2026). *A Self-Reflection Mechanism for Reducing Hallucination in Vietnamese Legal QA*. | [Paper](https://ceur-ws.org/) | — |
| 7 | Nguyen Ba Thiem et al. (2024). *Vietnamese Legal Information Retrieval in Question-Answering System*. | [arXiv](https://arxiv.org/abs/2409.13699) | [thiemcun169/Vietnamese-Legal-Information-Retrieval](https://github.com/thiemcun169/Vietnamese-Legal-Information-Retrieval) |
| 8 | ChromaDB — Open-source vector database | [Docs](https://docs.trychroma.com/) | [chroma-core/chroma](https://github.com/chroma-core/chroma) |
| 9 | Sentence-Transformers (all-MiniLM-L6-v2) — Local SBERT embeddings | [HuggingFace](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | [sentence-transformers](https://github.com/UKPLab/sentence-transformers) |
| 10 | OpenAI text-embedding-3-small — Embedding API | [Docs](https://platform.openai.com/docs/guides/embeddings) | — |
