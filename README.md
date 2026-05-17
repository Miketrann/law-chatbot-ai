# Hệ thống Tra cứu Pháp luật Lao động Việt Nam

**RAG + Knowledge Graph** — Hệ thống hỏi đáp tự động về pháp luật lao động Việt Nam, sử dụng kiến trúc Retrieval-Augmented Generation kết hợp Knowledge Graph theo pattern [LightRAG](https://github.com/HKUDS/LightRAG).

## Tổng quan kiến trúc

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA PIPELINE                            │
│  .doc files ──► textutil ──► .txt ──► Legal Chunking (Điều X.)  │
│  CSV (1000 Q&A) ──► parse ──► Q&A chunks                       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                      INDEXING PIPELINE                           │
│                                                                 │
│  Chunks ──► text-embedding-004 ──► ChromaDB (chunk_vdb)          │
│                                                                 │
│  Chunks ──► Gemini 2.0 Flash ──► Entity/Relation Extraction     │
│                  │                                               │
│                  ├──► NetworkX Graph (.graphml)                  │
│                  ├──► ChromaDB (entity_vdb)                      │
│                  └──► ChromaDB (relation_vdb)                    │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RETRIEVAL + GENERATION                        │
│                                                                 │
│  Query ──► Keyword Extraction (Gemini 2.0 Flash)                │
│                │                                                │
│                ├──► Local Search (entity VDB + graph neighbors)  │
│                ├──► Global Search (relation VDB + endpoints)     │
│                │                                                │
│                └──► Hybrid Merge ──► Context Builder             │
│                                          │                      │
│                                          ▼                      │
│                                  Gemini 2.0 Flash ──► Answer     │
└─────────────────────────────────────────────────────────────────┘
```

## Nguồn dữ liệu

| Nguồn | Mô tả |
|-------|-------|
| 16 file `.doc` | Bộ luật Lao động 2019, Luật BHXH 2024, các Nghị định (145/2020, 135/2020, 12/2022, ...), Thông tư hướng dẫn |
| `data_1000_final.csv` | 1000 cặp hỏi-đáp về luật lao động & BHXH (dùng làm knowledge base) |
| `data_100_final.csv` | 100 câu hỏi kiểm tra (dùng để evaluation) |

## Cấu trúc thư mục

```
labor-law-rag/
├── app/
│   ├── config.py                    # Cấu hình (API keys, model, paths)
│   ├── main.py                      # FastAPI backend
│   ├── data_pipeline/
│   │   ├── convert_doc.py           # Chuyển .doc → .txt (textutil/antiword)
│   │   ├── chunker.py               # Chunking theo Điều khoản + token-size
│   │   └── csv_parser.py            # Parse CSV 1000 Q&A
│   ├── indexing/
│   │   ├── embedder.py              # OpenAI Embedding API wrapper
│   │   ├── entity_extractor.py      # Trích xuất entity/relation bằng LLM
│   │   ├── kg_builder.py            # Xây dựng Knowledge Graph (NetworkX)
│   │   └── vdb_manager.py           # Quản lý ChromaDB collections
│   ├── retrieval/
│   │   ├── keyword_extractor.py     # Trích từ khóa từ câu hỏi (LLM)
│   │   ├── local_search.py          # Tìm kiếm cục bộ (entity → neighbors)
│   │   ├── global_search.py         # Tìm kiếm toàn cục (relation → endpoints)
│   │   ├── hybrid_merge.py          # Kết hợp kết quả local + global
│   │   └── context_builder.py       # Xây dựng context cho LLM
│   ├── generation/
│   │   └── answer_generator.py      # Sinh câu trả lời bằng LLM
│   └── evaluation/
│       ├── metrics.py               # Citation P/R/F1, LLM-as-judge
│       └── evaluate.py              # Chạy đánh giá trên 100 câu hỏi
├── scripts/
│   ├── run_indexing.py              # Pipeline indexing hoàn chỉnh
│   ├── run_eval.py                  # So sánh Naive vs Hybrid
│   ├── extract_keyphrases.py        # Trích xuất keyphrases
│   └── extract_specs.py             # Trích xuất khái niệm & dạng luật
├── ui/
│   └── streamlit_app.py             # Giao diện chat Streamlit
├── data/
│   ├── raw/                         # Dữ liệu gốc (.doc, .csv)
│   ├── processed/txt/               # File .txt đã chuyển đổi
│   ├── index/                       # ChromaDB, graph.graphml, chunks.json
│   └── outputs/                     # Keyphrases, legal specs
├── results/                         # Kết quả evaluation
├── .env                             # API keys
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Cài đặt & Chạy

### Yêu cầu

- Python 3.10+
- Google AI Studio API Key (miễn phí tại https://aistudio.google.com/apikey)

### 1. Cài đặt dependencies

```bash
cd labor-law-rag
pip install -r requirements.txt
```

### 2. Cấu hình

Tạo file `.env`:

```env
GEMINI_API_KEY=AIza...
EMBEDDING_MODEL=text-embedding-004
LLM_MODEL=gemini-2.0-flash
EMBEDDING_DIM=768
CHUNK_TOKEN_SIZE=1200
CHUNK_OVERLAP=100
```

### 3. Chuẩn bị dữ liệu

Đặt dữ liệu vào thư mục `data/raw/`:

```
data/raw/
├── NG-FW-BLLD/          # 16 file .doc luật lao động
├── data_1000_final.csv  # 1000 Q&A (knowledge base)
└── data_100_final.csv   # 100 câu hỏi test
```

### 4. Chạy Indexing Pipeline

```bash
python -m scripts.run_indexing
```

Pipeline sẽ thực hiện:
1. Chuyển đổi `.doc` → `.txt`
2. Chunking theo Điều khoản pháp luật
3. Parse 1000 Q&A từ CSV
4. Embedding tất cả chunks (Gemini text-embedding-004)
5. Trích xuất entities/relations bằng LLM (Gemini 2.0 Flash)
6. Xây dựng Knowledge Graph (NetworkX)
7. Lưu vào ChromaDB (chunk, entity, relation VDBs)

### 5. Chạy Demo UI

**Cách 1 — Chạy trực tiếp:**

```bash
# Terminal 1: Backend
uvicorn app.main:app --port 8000

# Terminal 2: Frontend
streamlit run ui/streamlit_app.py --server.port 8501
```

**Cách 2 — Docker Compose:**

```bash
docker compose up --build
```

- Backend API: http://localhost:8000
- UI: http://localhost:8501

### 6. Chạy Evaluation

```bash
python -m scripts.run_eval
```

So sánh 2 chế độ retrieval trên 100 câu hỏi test:
- **Naive**: Vector search trên chunk VDB
- **Hybrid**: Vector search + Knowledge Graph traversal

### 7. Trích xuất Keyphrases & Đặc tả (tùy chọn)

```bash
python -m scripts.extract_keyphrases
python -m scripts.extract_specs
```

## Retrieval Modes

| Mode | Phương pháp | Mô tả |
|------|------------|-------|
| **Naive** | Vector Search | Embed câu hỏi → tìm top-k chunks tương tự trong ChromaDB |
| **Hybrid** | Vector + KG | Trích từ khóa → Local Search (entity neighbors) + Global Search (relation endpoints) → Merge → Context |

## Evaluation Metrics

| Metric | Mô tả |
|--------|-------|
| **Citation Precision** | Tỷ lệ trích dẫn pháp lý đúng trong câu trả lời |
| **Citation Recall** | Tỷ lệ trích dẫn pháp lý trong đáp án chuẩn được tìm thấy |
| **Citation F1** | Harmonic mean của Precision và Recall |
| **Correctness (1-5)** | LLM-as-judge đánh giá chất lượng câu trả lời |
| **Accuracy@4** | Tỷ lệ câu trả lời đạt ≥ 4/5 điểm |

## Công nghệ sử dụng

| Thành phần | Công nghệ |
|-----------|-----------|
| LLM | Gemini 2.0 Flash (Google AI Studio, miễn phí) |
| Embedding | text-embedding-004 (Google AI Studio, 768 dims) |
| Vector DB | ChromaDB |
| Knowledge Graph | NetworkX (lưu file GraphML) |
| Backend API | FastAPI |
| Frontend | Streamlit |
| Containerization | Docker & Docker Compose |

## API Endpoints

| Method | Endpoint | Mô tả |
|--------|----------|-------|
| `POST` | `/api/chat` | Hỏi đáp (body: `{"message": "...", "mode": "hybrid"}`) |
| `GET` | `/api/health` | Kiểm tra trạng thái hệ thống |

## Chi phí

**Miễn phí hoàn toàn** khi sử dụng Google AI Studio free tier:
- Gemini 2.0 Flash: 15 RPM, 1500 RPD
- text-embedding-004: miễn phí

> Lưu ý: Do giới hạn rate limit, quá trình indexing (~1400 chunks) sẽ mất khoảng 2-3 giờ.

## Tác giả

Đồ án môn học Trí tuệ Nhân tạo — Trường Đại học Công nghệ Thông tin (UIT)
