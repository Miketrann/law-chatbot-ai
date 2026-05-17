# Vietnamese Labor Law — RAG Chatbot

Hệ thống hỏi đáp tự động về pháp luật lao động Việt Nam sử dụng **Retrieval-Augmented Generation (RAG)**.

So sánh 3 phương pháp retrieval: **Dense**, **Hybrid (RRF)**, **Dense + Self-Reflection**.

## Kiến trúc

| Bước | Mô tả |
|------|-------|
| **1. Data Pipeline** | 14 văn bản pháp luật (`.doc`) → `.txt` → Chunking 2 cấp (Điều / Khoản) + 1000 cặp Q&A từ CSV |
| **2. Indexing** | 3091 chunks → Embedding (`text-embedding-3-small`) → ChromaDB + BM25 index |
| **3. Retrieval** | Dense (cosine similarity), Hybrid (BM25 + Dense + RRF), hoặc Self-Reflection |
| **4. Generation** | Context + Prompt → `GPT-4o-mini` → Câu trả lời có trích dẫn điều khoản |

## Kết quả Evaluation

Đánh giá trên 20 câu hỏi từ tài liệu pháp lý:

| Method | Token F1 | ROUGE-1 | Context Precision | Citation F1 |
|--------|:--------:|:-------:|:-----------------:|:-----------:|
| Dense RAG | 0.553 | 0.565 | 0.567 | 0.618 |
| **Hybrid (RRF)** | **0.594** | **0.608** | **0.596** | **0.638** |
| Dense + Self-Reflection | 0.546 | 0.560 | 0.570 | 0.598 |

→ **Hybrid (RRF)** cho kết quả tốt nhất nhờ kết hợp keyword matching (BM25) và semantic search (Dense).

## Công nghệ

| Thành phần | Công nghệ |
|-----------|-----------|
| LLM | GPT-4o-mini (OpenAI) |
| Embedding | text-embedding-3-small (OpenAI, 1536 dims) |
| Vector DB | ChromaDB |
| BM25 | rank_bm25 + Vietnamese tokenization |
| Frontend | Streamlit |

## Cài đặt

### Yêu cầu

- Python 3.10+
- OpenAI API Key
- Git LFS (để clone vector database)

### 1. Clone

```bash
brew install git-lfs   # macOS
git lfs install
git clone https://github.com/Miketrann/law-chatbot-ai.git
cd law-chatbot-ai
```

### 2. Cài dependencies

```bash
pip install -r requirements.txt
```

### 3. Cấu hình API Key

Tạo file `.env` ở thư mục gốc:

```
OPENAI_API_KEY=sk-...
```

### 4. Chạy Demo

```bash
streamlit run app/demo.py
```

> Demo cho phép chọn method, điều chỉnh top_k, và so sánh kết quả giữa 3 phương pháp.

## Cấu trúc dự án

```
├── app/
│   ├── config.py              # Cấu hình chung
│   ├── demo.py                # Streamlit demo (3 methods)
│   ├── ui.py                  # Chat UI đơn giản
│   ├── data_pipeline/         # Chunking, convert doc, parse CSV
│   ├── indexing/               # Embedding, ChromaDB
│   ├── retrieval/              # BM25, Hybrid RRF, context builder
│   ├── generation/             # Answer generation, self-reflection
│   └── evaluation/             # Metrics (Token F1, ROUGE, Citation)
├── data/
│   ├── raw/                   # Dữ liệu gốc (CSV test sets)
│   ├── processed/txt/         # 14 văn bản luật đã chuyển .txt
│   └── index/                 # ChromaDB + chunks_2level.json
├── notebooks/
│   └── experiments_v2.ipynb   # Notebook thí nghiệm
├── results/                   # Kết quả evaluation (JSON)
├── requirements.txt
└── .env                       # API key (tự tạo)
```

## Dữ liệu

| File | Mô tả |
|------|-------|
| `data/processed/txt/` | 14 văn bản: Bộ luật Lao động 2019, Luật BHXH 2024, các Nghị định, Thông tư |
| `data/raw/data_1000_final.csv` | 1000 cặp Q&A — embed vào vector DB làm knowledge base |
| `data/raw/test_20_from_pdf.csv` | 20 câu hỏi test từ tài liệu pháp lý |
| `data/raw/data_100_final.csv` | 100 câu hỏi test |
| `data/index/chromadb/` | Vector database (pre-built, qua Git LFS) |
| `data/index/chunks_2level.json` | 3091 chunks cho BM25 index |

> **Lưu ý:** Repo đã bao gồm sẵn vector database và chunks. Clone về là chạy được ngay, không cần embedding lại.

## Tác giả

Đồ án môn học Trí tuệ Nhân tạo — Trường Đại học Công nghệ Thông tin (UIT)
