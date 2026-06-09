# 🔍 Retrieval Backend with RAG

Hệ thống **Retrieval-Augmented Generation (RAG)** hoàn chỉnh cho tiếng Việt, hỗ trợ nhiều vector database, nhiều LLM backend, và tích hợp đầy đủ pipeline từ chunking đến response.

---

## ✨ Tính năng

| Thành phần | Chi tiết |
|---|---|
| 🔪 **Smart Chunking** | 3 chiến lược: Fixed-size, Recursive (document-aware), Semantic (embedding cosine similarity) |
| 🧠 **Embeddings** | `Alibaba-NLP/gte-multilingual-base` — hỗ trợ tiếng Việt tốt; cũng hỗ trợ OpenAI, Google, Mistral, FastEmbed |
| 🔎 **Hybrid Search** | Vector Search + BM25 Keyword Search kết hợp bằng **Reciprocal Rank Fusion (RRF)** |
| 📊 **Reranking** | CrossEncoder `Alibaba-NLP/gte-multilingual-reranker-base` để reorder kết quả theo relevance |
| ✂️ **Context Optimization** | TF-IDF cosine similarity (70%) + keyword overlap (30%) để chọn câu liên quan nhất |
| 🤖 **LLM Response** | Prompt có cấu trúc + anti-hallucination guard (confidence threshold + context validation) |

---

## 🗂️ Cấu trúc thư mục

```
retrieval-backend-with-rag-main/
│
├── chunking/                   # Smart Chunking module
│   ├── __init__.py
│   └── core.py                 # SmartChunker: fixed / recursive / semantic
│
├── hybrid_search/              # Hybrid Search module
│   ├── __init__.py
│   ├── bm25_index.py           # BM25 keyword index (rank_bm25)
│   ├── rrf.py                  # Reciprocal Rank Fusion
│   └── core.py                 # HybridSearch: vector + BM25 → RRF
│
├── embeddings/                 # Embedding backends
│   ├── sentenceTransformer.py
│   ├── openai.py
│   ├── google.py
│   ├── mistral.py
│   └── fastEmbed.py
│
├── rag/
│   └── core.py                 # RAG class: vector_search, hybrid_search, generate_content
│
├── re_rank/
│   └── core.py                 # Reranker (CrossEncoder)
│
├── llms/
│   ├── llms.py                 # LLM dispatcher
│   ├── localLlms.py            # Ollama / vLLM / HuggingFace
│   ├── onlinesLlms.py          # Gemini / OpenAI / Together
│   └── onnx.py                 # ONNX runtime
│
├── insert_data/
│   └── build_chromadb.py       # Load CSV → Smart Chunk → Embed → ChromaDB
│
├── semantic_router/            # Route query: products vs chitchat
├── reflection/                 # Reformulate standalone question từ chat history
│
├── data/                       # Thư mục chứa CSV data
│   └── processed/
│       └── viquad_for_repo.csv
│
├── chroma_db/                  # ChromaDB persistent storage (auto-generated)
│   └── bm25_index.pkl          # BM25 index (auto-generated)
│
├── serve.py                    # Flask API server (entry point)
├── requirements.txt
└── .env                        # API keys & config
```

---

## ⚙️ Cài đặt

### 1. Clone & tạo virtual environment

```bash
git clone <repo_url>
cd retrieval-backend-with-rag-main

python3.12 -m venv .venv
source .venv/bin/activate   # Mac/Linux
# hoặc: .venv\Scripts\activate  # Windows
```

### 2. Cài dependencies

```bash
pip install -r requirements.txt
```

### 3. Cấu hình `.env`

```env
# Online LLMs (chọn 1)
GEMINI_API_KEY=your_gemini_key
OPENAI_API_KEY=your_openai_key
TOGETHER_API_KEY=your_together_key
TOGETHER_BASE_URL=https://api.together.xyz/v1

# Offline LLMs
OLLAMA_BASE_URL=http://localhost:11434
VLLM_BASE_URL=http://localhost:8000/v1

# Vector DB (nếu dùng Qdrant hoặc MongoDB)
QDRANT_API=your_qdrant_api_key
QDRANT_URL=https://your-cluster.qdrant.io
MONGODB_URI=mongodb+srv://...
MONGODB_NAME=your_db
MONGODB_COLLECTION=your_collection
```

---

## 🚀 Chạy server

### Với Ollama (offline)

```bash
# Cài model (ví dụ qwen2.5:3b)
ollama pull qwen2.5:3b

# Chạy server
.venv/bin/python3.12 serve.py \
  --mode offline \
  --model_engine ollama \
  --model_version qwen2.5:3b
```

### Với Gemini (online)

```bash
.venv/bin/python3.12 serve.py \
  --mode online \
  --model_name gemini \
  --model_version gemini-2.0-flash
```

### Với OpenAI (online)

```bash
.venv/bin/python3.12 serve.py \
  --mode online \
  --model_name openai \
  --model_version gpt-4o-mini
```

### Tùy chọn thêm

| Flag | Mặc định | Mô tả |
|------|----------|-------|
| `--db` | `chromadb` | Vector DB: `chromadb` / `qdrant` / `mongodb` |
| `--embedding_model` | `Alibaba-NLP/gte-multilingual-base` | Model embedding |
| `--reranker` | `Alibaba-NLP/gte-multilingual-reranker-base` | Model reranker |
| `--search_mode` | `hybrid` | `hybrid` (BM25 + vector) hoặc `vector` (vector only) |

---

## 📥 Insert data vào ChromaDB

Nếu bạn muốn build lại ChromaDB với data mới:

```bash
.venv/bin/python3.12 insert_data/build_chromadb.py \
  --csv_path data/processed/viquad_for_repo.csv \
  --chunking_strategy semantic \
  --semantic_threshold 0.75
```

| Flag | Mặc định | Mô tả |
|------|----------|-------|
| `--chunking_strategy` | `semantic` | `fixed` / `recursive` / `semantic` |
| `--chunk_size` | `512` | Số ký tự tối đa mỗi chunk (fixed/recursive) |
| `--chunk_overlap` | `64` | Overlap giữa các chunk |
| `--semantic_threshold` | `0.75` | Ngưỡng cosine similarity để tách chunk mới |

> ⚠️ Nếu đã có `chroma_db/` cũ, xóa đi trước khi build lại: `rm -rf chroma_db/`

---

## 🧪 Test API

Server chạy tại `http://localhost:5002`. Endpoint duy nhất:

**`POST /api/search`**

```bash
curl -X POST http://localhost:5002/api/search \
  -H "Content-Type: application/json" \
  -d '[{"role": "user", "content": "Phạm Văn Đồng được giao nhiệm vụ gì năm 1954?"}]'
```

**Response:**
```json
{
  "content": "Trưởng phái đoàn Chính phủ dự Hội nghị Genève về Đông Dương",
  "role": "assistant"
}
```

> Câu hỏi không có trong data sẽ trả về: `"Không đủ thông tin trong ngữ cảnh."`

---

## 🛡️ Anti-Hallucination Guards

Pipeline có 3 lớp bảo vệ chống hallucination:

1. **Confidence Threshold** — Reranker score < 0.4 → từ chối không gọi LLM
2. **Yes/No Guard** — Câu hỏi dạng "có...không?", "đã...chưa?" → từ chối (ViQuAD không có dạng này)
3. **Context Validation** — Response của LLM phải chứa ≥ 40% từ xuất hiện trong context

---

## 🤖 Gợi ý model Ollama

| Model | RAM | Chất lượng tiếng Việt |
|-------|-----|----------------------|
| `qwen2.5:3b` | ~3 GB | ⭐⭐⭐ (khuyên dùng) |
| `qwen2.5:7b` | ~6 GB | ⭐⭐⭐⭐ |
| `llama3.2:3b` | ~3 GB | ⭐⭐⭐ |
| `gemma2:2b` | ~2.5 GB | ⭐⭐ |

---

## 🔄 Query Transformation

Hệ thống hỗ trợ 3 chế độ biến đổi truy vấn, chọn qua field `query_transform_mode`:

| Mode | Mô tả |
|------|--------|
| `none` | Không biến đổi câu hỏi (mặc định) |
| `multi_query` | Sinh 3-5 câu hỏi tiếng Việt khác góc độ để tối ưu Retrieval |
| `hyde` | Sinh đoạn giả định → dùng để search semantic → lấy chunk thật |

### - Multi-query:
  - Khi cần mở rộng ngữ nghĩa cho câu hỏi khó.
  - Mỗi biến thể được retrieval riêng → kết quả gộp bằng RRF.
  - Luôn bao gồm câu hỏi gốc để không bỏ sót.

### HyDE (Hypothetical Document Embeddings)
- Sinh đoạn văn giả định để embed → tìm kiếm chunk tương tự.
- Đoạn giả định **KHÔNG** được dùng làm context cho câu trả lời.
- Sau search → vẫn dùng chunk thật đi qua reranker + anti-hallucination.

### Gọi API `/api/chat`

```bash
curl -X POST http://localhost:5002/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Thủ đô của Việt Nam là gì?",
    "query_transform_mode": "none",
    "top_k": 3
  }'
```

**Response:**
```json
{
  "answer": "Hà Nội là thủ đô của Việt Nam.",
  "metadata": {
    "original_query": "Thủ đô của Việt Nam là gì?",
    "query_transform_mode": "none",
    "latency_ms": 1200
  }
}
```

---

## 📊 RAG Evaluation (5 Metrics)

### Giải thích 5 metric

| # | Metric | Loại | Mô tả |
|---|--------|------|--------|
| 1 | **Recall@5** | Retrieval | Tỷ lệ gold chunks xuất hiện trong top-5 retrieved |
| 2 | **nDCG@5** | Retrieval | Chất lượng xếp hạng: gold chunk càng cao điểm càng cao |
| 3 | **Context Recall** | Retrieval | Context có bao phủ đủ thông tin cần thiết để trả lời không |
| 4 | **Faithfulness** | Generation | Câu trả lời có bám sát retrieved context không (chống hallucination) |
| 5 | **Answer Relevancy** | Generation | Câu trả lời có đúng trọng tâm câu hỏi không |

### Gọi endpoint `/api/evaluate`

```bash
curl -X POST http://localhost:5002/api/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Hệ thống sử dụng phương pháp tìm kiếm nào?",
    "answer": "Hệ thống sử dụng hybrid search kết hợp BM25, vector search và RRF.",
    "retrieved_contexts": [
      {"chunk_id": "chunk_01", "text": "Hệ thống sử dụng BM25 Search, Vector Search và Reciprocal Rank Fusion."}
    ],
    "gold_chunk_ids": ["chunk_01"],
    "reference_answer": "Hệ thống sử dụng hybrid search gồm BM25, vector search và RRF."
  }'
```

**Response:**
```json
{
  "metrics": {
    "recall_at_5": 1.0,
    "ndcg_at_5": 1.0,
    "context_recall": 0.85,
    "faithfulness": 0.9,
    "answer_relevancy": 0.88
  }
}
```

### Chạy demo evaluation (offline)

```bash
python scripts/demo_evaluate.py
```

### Chạy unit tests

```bash
python -m pytest tests/test_retrieval_metrics.py -v
python -m pytest tests/test_generation_metrics.py -v
```

---

## 🖥️ Giao diện UI (Streamlit)

### Cài đặt

```bash
pip install streamlit
```

### Chạy UI

```bash
# Bước 1: Chạy backend trước
python serve.py --mode online --model_name gemini --model_version gemini-2.0-flash

# Bước 2: Mở terminal mới, chạy UI
streamlit run ui/app.py
```

UI có 2 tab:
1. **Chat RAG**: Nhập câu hỏi, chọn query transform mode, xem câu trả lời + metadata.
2. **Evaluation**: Nhập dữ liệu đánh giá, xem 5 metric scores.
