from flask import Flask, request, jsonify
from dotenv import load_dotenv
import os
import google.generativeai as genai
from flask_cors import CORS
from rag.core import RAG
from embeddings import SentenceTransformerEmbedding, EmbeddingConfig
from semantic_router import SemanticRouter, Route
from semantic_router.samples import productsSample, chitchatSample
import google.generativeai as genai
import openai
from reflection import Reflection
from re_rank import Reranker
from llms.llms import LLMs
import argparse
import warnings
from insert_data import load_csv_to_chromadb

import re
import time
import logging
from typing import Optional, List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity

# --- New modules ---
from query_transform import QueryTransformer
from evaluation import RAGEvaluator
from hybrid_search.rrf import reciprocal_rank_fusion

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s')


def split_sentences(text: str):
    parts = re.split(r'(?<=[.!?…])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]


def normalize_text(text: str):
    return re.sub(r"\s+", " ", text.lower()).strip()


def clean_passage(combined_info: str) -> str:
    """
    Trích nội dung thuần từ combined_information — bỏ _id, title, source, doc_hash.
    Format gốc: "_id: xxx, title: xxx, content: nội dung thật sự, source: xxx, doc_hash: xxx"
    """
    # Thử extract field 'content'
    match = re.search(r'(?:^|,\s*)content:\s*(.+?)(?:,\s*source:|,\s*doc_hash:|$)', combined_info, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback: trả về nguyên nếu không parse được
    return combined_info


def select_relevant_sentences(query: str, passages: list[str], top_k_sentences: int = 2):
    """
    Chọn top_k_sentences câu liên quan nhất với query dùng TF-IDF cosine similarity.
    Kết hợp với keyword overlap để tăng độ chính xác.
    """
    all_sentences = []
    for passage in passages:
        all_sentences.extend(split_sentences(passage))

    if not all_sentences:
        return passages[:1]

    # --- TF-IDF Cosine Similarity ---
    try:
        corpus = [normalize_text(query)] + [normalize_text(s) for s in all_sentences]
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        tfidf_matrix = vectorizer.fit_transform(corpus)
        query_vec = tfidf_matrix[0]
        sent_vecs = tfidf_matrix[1:]
        tfidf_scores = sklearn_cosine_similarity(query_vec, sent_vecs).flatten()
    except Exception:
        tfidf_scores = [0.0] * len(all_sentences)

    # --- Keyword Overlap Score ---
    query_terms = set(re.findall(r"\w+", normalize_text(query)))
    keyword_scores = []
    for sent in all_sentences:
        sent_terms = set(re.findall(r"\w+", normalize_text(sent)))
        overlap = len(query_terms & sent_terms) / max(len(query_terms), 1)
        keyword_scores.append(overlap)

    # --- Kết hợp 2 score (TF-IDF 70% + keyword 30%) ---
    combined_scores = [
        0.7 * tfidf_scores[i] + 0.3 * keyword_scores[i]
        for i in range(len(all_sentences))
    ]

    scored = sorted(
        zip(combined_scores, all_sentences),
        key=lambda x: x[0],
        reverse=True
    )

    selected = []
    seen = set()
    for score, sent in scored:
        if score <= 0:
            continue
        if sent in seen:
            continue
        selected.append(sent)
        seen.add(sent)
        if len(selected) >= top_k_sentences:
            break

    if not selected:
        return passages[:1]

    return selected

def postprocess_answer(answer: str) -> str:
    """Làm sạch output của LLM: xóa prefix rác, giữ lại nội dung chính."""
    answer = answer.strip().strip('"').strip("'")
    # Chỉ lấy dòng đầu tiên
    answer = answer.split("\n")[0].strip()

    # Xóa các prefix rác thường gặp với LLM nhỏ
    garbage_prefixes = [
        # Tiếng Việt
        "đáp án là ", "câu trả lời là ", "tên gọi là ",
        "ông được gọi là ", "đáp án ngắn: ", "đáp án: ",
        "không. ", "có. ", "rồi. ", "chưa. ", "có rồi. ", "chưa có. ",
        "có, ", "không, ",
        # Tiếng Anh (model nhỏ hay mix)
        "no. ", "yes. ", "answer: ", "the answer is ",
        # Numbered list
        "1. ", "2. ", "- ",
    ]

    lower = answer.lower()
    for p in garbage_prefixes:
        if lower.startswith(p):
            answer = answer[len(p):].strip()
            lower = answer.lower()   # re-check sau khi strip

    return answer.strip(" .")


NOT_FOUND = "Tôi không tìm thấy thông tin này trong tài liệu được cung cấp."


def is_yes_no_question(query: str) -> bool:
    """Phát hiện câu hỏi yes/no tiếng Việt."""
    patterns = [
        r'có.{0,20}không[\?\s]*$',
        r'có.{0,20}chưa[\?\s]*$',
        r'đã.{0,20}chưa[\?\s]*$',
        r'có phải',
        r'có đúng',
        r'phải không',
        r'isnt|isn\'t|are you|do you',
    ]
    q = query.lower().strip()
    return any(re.search(p, q) for p in patterns)



def derive_yes_no_from_context(query: str, context: str) -> Optional[str]:
    """
    Với câu hỏi yes/no, tự trích câu trả lời từ context mà KHÔNG qua LLM.
    Đáng tin cậy hơn vì không phụ thuộc vào khả năng suy luận của LLM nhỏ.

    Thuật toán:
      1. Lấy các từ khóa quan trọng từ query (bỏ stop words)
      2. Tìm câu trong context chứa nhiều từ khóa nhất
      3. Nếu tìm được → trả về câu đó, nếu không → trả về None
    """
    stop_words = {
        'có', 'không', 'chưa', 'đã', 'rồi', 'là', 'được', 'phải',
        'làm', 'gì', 'ai', 'khi', 'nào', 'nơi', 'đâu', 'như', 'thế',
        'và', 'của', 'cho', 'với', 'từ', 'hay', 'hoặc', 'về', 'một',
    }

    query_terms = set(re.findall(r'\w+', normalize_text(query))) - stop_words
    if not query_terms:
        return None

    sentences = split_sentences(context)
    best_score = 0
    best_sent = None

    for sent in sentences:
        sent_lower = normalize_text(sent)
        matches = sum(1 for term in query_terms if term in sent_lower)
        score = matches / len(query_terms)
        if score > best_score:
            best_score = score
            best_sent = sent

    # Ngưỡng: ít nhất 50% từ khóa query phải có trong câu
    if best_score >= 0.5 and best_sent:
        print(f"   Yes/No derived from context (score={best_score:.2f}): {best_sent[:80]}")
        return best_sent

    return None


# Load environment variables from .env file
load_dotenv()
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Add custom exception
class URLNotFoundError(Exception):
    def __init__(self, name):
        self.name = name 
        super().__init__(f"Please make sure you have {name} in .env")

class APINotFoundError(Exception):
    def __init__(self, name):
        self.name = name 
        super().__init__(f"Please make sure you have {name} in .env")

class ValueNotFoundError(Exception):
    def __init__(self, name):
        self.name = name 
        super().__init__(f"Please make sure you have {name} in .env")

class DataNotFoundError(Exception):
    def __init__(self):
        super().__init__(f"Please make sure you have valid CSV file in folder data")

def main(args):

    # --- Semantic Router Setup --- #

    # define products route name
    PRODUCT_ROUTE_NAME = 'products' 
    CHITCHAT_ROUTE_NAME = 'chitchat'

    sentenceTransformerEmbedding = SentenceTransformerEmbedding(config=EmbeddingConfig(name=args.embedding_model))
    productRoute = Route(name=PRODUCT_ROUTE_NAME, samples=productsSample)
    chitchatRoute = Route(name=CHITCHAT_ROUTE_NAME, samples=chitchatSample)
    semanticRouter = SemanticRouter(sentenceTransformerEmbedding, routes=[productRoute, chitchatRoute])
    
    # --- End Semantic Router Setup --- #

    # --- Set up LLMs --- #

    if args.mode == "online" and args.model_name == "gemini":
        MODEL_API_KEY = os.getenv('GEMINI_API_KEY', None)  
        MODEL_BASE_URL = None

        if not MODEL_API_KEY:
            raise APINotFoundError('GEMINI_API_KEY')

    elif args.mode == "online" and args.model_name == "openai":
        MODEL_API_KEY = os.getenv('OPENAI_API_KEY')
        MODEL_BASE_URL = None

        if not MODEL_API_KEY:
            raise APINotFoundError('OPENAI_API_KEY')

    elif args.mode == "online" and args.model_name == "together":
        MODEL_API_KEY = os.getenv('TOGETHER_API_KEY', None)
        MODEL_BASE_URL = os.getenv("TOGETHER_BASE_URL", None)

        if not MODEL_API_KEY:
            raise APINotFoundError('TOGETHER_API_KEY')
        if not MODEL_BASE_URL:
            raise URLNotFoundError('TOGETHER_BASE_URL')

    elif args.mode == "offline" and args.model_engine == "ollama":
        MODEL_API_KEY = None
        MODEL_BASE_URL = os.getenv("OLLAMA_BASE_URL", None)

        if not MODEL_BASE_URL:
            raise URLNotFoundError("OLLAMA_BASE_URL")
    
    elif args.mode == "offline" and args.model_engine == "vllm":
        MODEL_API_KEY = None
        MODEL_BASE_URL = os.getenv("VLLM_BASE_URL", None)

        if not MODEL_BASE_URL:
            raise URLNotFoundError("VLLM_BASE_URL")
        
    elif args.mode == "offline" and args.model_engine == "onnx":
        MODEL_BASE_URL = None
        MODEL_API_KEY = None

    elif args.mode == "offline" and args.model_engine == "huggingface":
        MODEL_API_KEY = None
        MODEL_BASE_URL = None
        # if not MODEL_BASE_URL:
        #     raise URLNotFoundError("VLLM_BASE_URL or OLLAMA_BASE_URL")
    else:
        raise ValueError(f"Unsupported model engine: {args.model_engine}")

    llm = LLMs(type=args.mode, model_version=args.model_version, model_name=args.model_name, engine=args.model_engine, base_url=MODEL_BASE_URL, api_key=MODEL_API_KEY)

    # --- End Set up LLMs --- #

    # --- Relection Setup --- #

    # gpt = openai.OpenAI(api_key=os.getenv('OPEN_AI_KEY'))
    reflection = Reflection(llm=llm)

    # --- End Reflection Setup --- #

    app = Flask(__name__)
    app.json.ensure_ascii = False
    CORS(app)

    # Initialize RAG
    if args.db == 'qdrant':
        QDRANT_API = os.getenv('QDRANT_API', None)
        QDRANT_URL = os.getenv('QDRANT_URL', None)
        if not QDRANT_API:
            raise APINotFoundError("QDRANT_API")
        if not QDRANT_URL:
            raise URLNotFoundError("QDRANT_URL")
        
        rag = RAG(
            type='qdrant',
            qdrant_api=QDRANT_API,
            qdrant_url=QDRANT_URL,
            embeddingName=args.embedding_model,
            llm=llm,
        )

    elif args.db == 'mongodb':
        MONGODB_URI = os.getenv('MONGODB_URI')
        MONGODB_NAME = os.getenv('MONGODB_NAME')
        MONGODB_COLLECTION = os.getenv('MONGODB_COLLECTION')
        if not MONGODB_URI:
            raise URLNotFoundError("MONGODB_URI")
        if (not MONGODB_NAME) or (not MONGODB_COLLECTION):
            raise ValueNotFoundError(f"MONGODB_NAME and MONGODB_COLLECTION")
        
        rag = RAG(
            type='mongodb',
            mongodbUri=MONGODB_URI,
            dbName=MONGODB_NAME,
            dbCollection=MONGODB_COLLECTION,
            embeddingName=args.embedding_model,
            llm=llm,
        )
    else:

        def chromadb_collection_exists(collection_name: str, persist_dir: str = "./chroma_db") -> bool:
            try:
                import chromadb
                client = chromadb.PersistentClient(path=persist_dir)
                collections = client.list_collections()
                return any(col.name == collection_name for col in collections)
            except Exception as e:
                print(f"Error checking ChromaDB collection: {e}")
                return False
        def csv_exists(folder_path: str) -> list:
            """
            Check if any CSV file exists in the given folder and return their file path.

            Args:
                folder_path (str): Path to the folder (e.g., "./data")

            Returns:
                list: list of csv files.    
            """
            if not os.path.isdir(folder_path):
                return []

            csv_paths = [
                os.path.abspath(os.path.join(folder_path, file))
                for file in os.listdir(folder_path)
                if file.lower().endswith(".csv") and os.path.isfile(os.path.join(folder_path, file))
            ]
            return csv_paths
        
        if not chromadb_collection_exists(collection_name=args.embedding_model.split('/')[-1]):
            csv_files = csv_exists(folder_path="data")
            if len(csv_files) == 0:
                raise DataNotFoundError
            else:
                print(f"The collection {args.embedding_model.split('/')[-1]} does not exist.\n")
                print("Starting to create new collection. Please make sure you have a valid CSV file in data folder.\n")
                print(f"Detected {len(csv_files)} csv files.\n")
                for i in  range(len(csv_files)):              
                    load_csv_to_chromadb(csv_path=csv_files[i], persist_dir="./chroma_db", model_name=args.embedding_model)
                    print(f"Processed {i+1} files.\n")  
                print("The data insert process is complete.")

        rag = RAG(
            type='chromadb',
            embeddingName=args.embedding_model,
            llm=llm
        )

        # Tự động build BM25 index nếu dùng hybrid search và index chưa tồn tại
        if args.search_mode == 'hybrid' and not rag._hybrid_search.is_ready():
            print("\n🔨 BM25 index chưa tồn tại. Đang build từ ChromaDB...")
            rag.build_bm25_from_chromadb()

    # Initialize ReRanker
    reranker = Reranker(model_name=args.reranker)

    def process_query(query):
        return query.lower()

    @app.route('/api/search', methods=['POST'])
    def handle_query():

        print("\n🚀 Starting RAG Server with the following setup:")
        print("===============================================")
        print(f"🔧 Mode: {args.mode}")
        print(f"🤖 Model Name: {args.model_name}")
        print(f"🛠️ Model Engine: {args.model_engine}")
        print(f"📦 Model Version: {args.model_version}")
        print(f"🧠 Embedding Model: {args.embedding_model}")
        print(f"📊 Reranker Model: {args.reranker}")
        print(f"🗃️ Vector DB: {args.db}")
        print(f"🔍 Search Mode: {args.search_mode}")

        
        data = list(request.get_json())

        query = data[-1]["content"]

        print(f"QUERY: {query}")

        # --- SEMANTIC ROUTER ---
        guide = semanticRouter.guide(query)[1]
        print(f"Router quyết định luồng: {guide}")

        if guide == CHITCHAT_ROUTE_NAME:
            # Nếu là chitchat, gọi thẳng LLM mà không cần RAG
            prompt = f"Bạn là trợ lý ảo thân thiện. BẮT BUỘC trả lời bằng TIẾNG VIỆT ngắn gọn, tự nhiên.\n\nNgười dùng: {query}\n\nTrợ lý:"
            response = rag.generate_content([{"role": "user", "content": prompt}])
            response = postprocess_answer(response)
            print(f"CHITCHAT RESPONSE: {response}")
            return jsonify({'content': response, 'role': 'assistant'})

        # --- NẾU LÀ PRODUCT ROUTE (RAG) ---
        print("Bắt đầu quy trình RAG...")

        # Lấy số lượng lớn candidate (15) từ Vector/BM25 để tránh lọt mất chunk tốt
        if args.search_mode == 'hybrid':
            raw_results = rag.hybrid_search(query, limit=15)
        else:
            raw_results = rag.vector_search(query, limit=15)

        # Trích nội dung thuần (bỏ metadata _id, title, source, doc_hash)
        passages = [clean_passage(r['combined_information']) for r in raw_results]

        # Re-rank toàn bộ 15 passages bằng Cross-Encoder mạnh mẽ
        scores, ranked_passages = reranker(query, passages)

        print(f"Top reranker score: {scores[0]:.4f}" if scores else "No scores")

        # --- Confidence Threshold ---
        RERANKER_THRESHOLD = 0.3
        if not scores or scores[0] < RERANKER_THRESHOLD:
            print(f"⚠️  Score {scores[0]:.4f} < threshold {RERANKER_THRESHOLD} → Từ chối trả lời.")
            return jsonify({
                'content': NOT_FOUND,
                'role': 'assistant'
            })

        # Lấy top-3 passage (đã được chunking theo Semantic) để làm ngữ cảnh
        ranked_passages = ranked_passages[:3]
        source_information = "\n".join(f"- {p}" for p in ranked_passages)

        print("SOURCE_INFORMATION:")
        print(source_information)
        print("=" * 80)

        # --- Yes/No Question: bypass LLM, trích câu trả lời từ context ---
        if is_yes_no_question(query):
            derived = derive_yes_no_from_context(query, source_information)
            answer = derived if derived else NOT_FOUND
            print(f"RESPONSE (yes/no bypass): {answer}")
            return jsonify({'content': answer, 'role': 'assistant'})

        # --- SIMPLIFIED PROMPT FOR 3B MODEL ---
        combined_information = f"""Bạn là trợ lý hỏi đáp dựa trên tài liệu.

Quy tắc bắt buộc:
1. Chỉ trả lời dựa trên NGỮ CẢNH được cung cấp.
2. Không dùng kiến thức bên ngoài.
3. Không suy đoán.
4. Nếu ngữ cảnh không chứa thông tin để trả lời, hãy trả lời chính xác:
"Tôi không tìm thấy thông tin này trong tài liệu được cung cấp."
5. Nếu câu hỏi hỏi thông tin ngắn như "ai", "là ai", "tên gì", "ở đâu", "khi nào", "năm nào", "bao nhiêu", hãy ưu tiên trích nguyên văn cụm thông tin từ ngữ cảnh.
6. Không tự sửa tên riêng.
7. Không viết tắt tên riêng.
8. Không thêm cụm giao tiếp lạ hoặc nội dung không có trong ngữ cảnh.
9. Trả lời ngắn gọn, trực tiếp, bằng tiếng Việt.

NGỮ CẢNH:
{source_information}

CÂU HỎI:
{query}

TRẢ LỜI:"""

        data = [{
            "role": "user",
            "content": combined_information
        }]

        response = rag.generate_content(data)

        response = postprocess_answer(response)

        print(f"RESPONSE: {response}")

        return jsonify({
            'content': response,
            'role': 'assistant'
            })

    # ==================================================================
    # NEW ENDPOINT: /api/chat — Hỏi đáp RAG với Query Transformation
    # Reuses existing search, reranker, anti-hallucination logic.
    # ==================================================================

    query_transformer = QueryTransformer()
    rag_evaluator = RAGEvaluator(
        embedding_model=sentenceTransformerEmbedding,
        llm=llm,
    )

    @app.route('/api/chat', methods=['POST'])
    def handle_chat():
        start_time = time.time()

        body = request.get_json()
        query = body.get("question", "").strip()
        transform_mode = body.get("query_transform_mode", "none").strip()
        top_k = body.get("top_k", 5)

        if not query:
            return jsonify({"error": "Missing 'question' field."}), 400

        logger = logging.getLogger("api.chat")
        logger.info(f"=== /api/chat === query='{query}' mode='{transform_mode}' top_k={top_k}")

        # --- Step 1: Query Transformation (none / multi_query / hyde) ---
        transform_result = query_transformer.transform(
            query=query,
            mode=transform_mode,
            llm=llm,
        )
        logger.info(f"Transform mode={transform_result.mode} | queries={transform_result.transformed_queries}")

        # --- Step 2: Retrieval ---
        logger.info("Starting retrieval...")
        search_limit = max(top_k * 3, 15)

        if transform_mode == "multi_query" and len(transform_result.transformed_queries) > 1:
            # Multi-query: search mỗi biến thể, gộp bằng RRF
            all_result_lists = []
            for tq in transform_result.transformed_queries:
                if args.search_mode == 'hybrid':
                    results = rag.hybrid_search(tq, limit=search_limit)
                else:
                    results = rag.vector_search(tq, limit=search_limit)
                if results:
                    all_result_lists.append(results)

            if len(all_result_lists) > 1:
                raw_results = reciprocal_rank_fusion(all_result_lists, k=60)
            elif len(all_result_lists) == 1:
                raw_results = all_result_lists[0]
            else:
                raw_results = []
        else:
            # none / hyde: search bằng query đầu tiên trong transformed_queries
            search_query = transform_result.transformed_queries[0]
            if args.search_mode == 'hybrid':
                raw_results = rag.hybrid_search(search_query, limit=search_limit)
            else:
                raw_results = rag.vector_search(search_query, limit=search_limit)

        if not raw_results:
            latency_ms = int((time.time() - start_time) * 1000)
            return jsonify({
                "answer": NOT_FOUND,
                "retrieved_contexts": [],
                "metadata": {
                    "query_transform_mode": transform_result.mode,
                    "retrieval_queries": transform_result.transformed_queries,
                    "top_k": top_k,
                    "latency_ms": latency_ms,
                }
            })

        # --- Step 3: Reranker ---
        passage_to_meta = {}
        passages = []
        for r in raw_results:
            text = clean_passage(r['combined_information'])
            passages.append(text)
            title_match = re.search(r'(?:^|,\s*)title:\s*(.+?)(?:,\s*content:|,\s*source:|$)', r.get('combined_information', ''))
            title = title_match.group(1).strip() if title_match else "Unknown"
            passage_to_meta[text] = {
                "chunk_id": r.get('_id', r.get('id', 'unknown')),
                "title": title,
            }

        scores, ranked_passages = reranker(query, passages)
        logger.info(f"Top reranker score: {scores[0]:.4f}" if scores else "No scores")

        # --- Step 4: Reranker threshold (giữ ngưỡng cơ bản để lọc kết quả không liên quan) ---
        RERANKER_THRESHOLD = 0.3
        if not scores or scores[0] < RERANKER_THRESHOLD:
            logger.info(f"Score {scores[0]:.4f} < {RERANKER_THRESHOLD} → NOT_FOUND")
            latency_ms = int((time.time() - start_time) * 1000)
            return jsonify({
                "answer": NOT_FOUND,
                "retrieved_contexts": [],
                "metadata": {
                    "query_transform_mode": transform_result.mode,
                    "retrieval_queries": transform_result.transformed_queries,
                    "top_k": top_k,
                    "latency_ms": latency_ms,
                }
            })

        # Lấy top passages theo đúng top_k
        top_passages = ranked_passages[:top_k]
        source_information = "\n".join(f"- {p}" for p in top_passages)

        # Build retrieved_contexts
        retrieved_contexts = []
        for i, p in enumerate(top_passages):
            meta = passage_to_meta.get(p, {})
            try:
                rank_idx = ranked_passages.index(p)
                score_val = float(scores[rank_idx]) if scores and rank_idx < len(scores) else 0.0
            except (ValueError, IndexError):
                score_val = 0.0
            retrieved_contexts.append({
                "chunk_id": meta.get("chunk_id", "unknown"),
                "title": meta.get("title", "Unknown"),
                "score": score_val,
                "text": p,
            })

        # --- In terminal log ---
        print(f"\n{'='*60}")
        print(f"🔍 RAG PIPELINE LOG")
        print(f"➤ Original Query : {query}")
        print(f"➤ Mode           : {transform_result.mode}")
        print(f"➤ Retrieval Queries: {transform_result.transformed_queries}")
        print(f"\n➤ Top Chunks:")
        for i, ctx in enumerate(retrieved_contexts, 1):
            print(f"  [{i}] Score={ctx['score']:.4f} | Title={ctx['title']} | ID={ctx['chunk_id']}")
        print(f"\n➤ Final Context:")
        print(source_information)
        print(f"{'='*60}\n")

        logger.info(f"Context built with {len(top_passages)} passages")

        # --- Step 5: LLM Generation với prompt đơn giản, context-grounded ---
        prompt = f"""Bạn là trợ lý hỏi đáp dựa trên tài liệu.
Chỉ sử dụng NGỮ CẢNH được cung cấp để trả lời.
Nếu ngữ cảnh không có thông tin, hãy trả lời: "Tôi không tìm thấy thông tin này trong tài liệu được cung cấp."
Trả lời ngắn gọn, trực tiếp, bằng tiếng Việt.

NGỮ CẢNH:
{source_information}

CÂU HỎI:
{query}

TRẢ LỜI:"""

        response = rag.generate_content([{"role": "user", "content": prompt}])
        response = postprocess_answer(response)

        latency_ms = int((time.time() - start_time) * 1000)
        logger.info(f"RESPONSE: {response} | Latency: {latency_ms}ms")

        return jsonify({
            "answer": response,
            "retrieved_contexts": retrieved_contexts,
            "metadata": {
                "query_transform_mode": transform_result.mode,
                "retrieval_queries": transform_result.transformed_queries,
                "top_k": top_k,
                "latency_ms": latency_ms,
            }
        })

    # ==================================================================
    # NEW ENDPOINT: /api/evaluate — Đánh giá RAG bằng 5 metric
    # ==================================================================

    @app.route('/api/evaluate', methods=['POST'])
    def handle_evaluate():
        body = request.get_json()
        if not body:
            return jsonify({"error": "Missing JSON body."}), 400

        question = body.get("question", "")
        answer = body.get("answer", "")
        retrieved_contexts = body.get("retrieved_contexts", [])
        gold_chunk_ids = body.get("gold_chunk_ids", [])
        reference_answer = body.get("reference_answer", "")

        if not question or not answer:
            return jsonify({"error": "'question' and 'answer' are required."}), 400

        metrics = rag_evaluator.evaluate(
            question=question,
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            gold_chunk_ids=gold_chunk_ids,
            reference_answer=reference_answer,
        )

        return jsonify({"metrics": metrics})

    app.run(host='0.0.0.0', port=5002, debug=False)

if __name__ == "__main__": 
    parser = argparse.ArgumentParser(description="Arguments for serve.py")

    model_group = parser.add_argument_group("Model Option")
    model_group.add_argument('-m','--mode', type=str, choices=['online', 'offline'], default='offline', help='Choose either online or offline mode system')
    model_group.add_argument('-n','--model_name', type=str, default='gemini', help='Define name of LLM model to use')
    model_group.add_argument('-e','--model_engine', type=str, default='huggingface', help='Define model engine of LLM model (Optional)')
    model_group.add_argument('-v','--model_version', type=str, required=True, help='Define model version of LLM model (Optional)')

    feature_group = parser.add_argument_group("Feature Option")
    feature_group.add_argument('--db', type=str, choices=['qdrant', 'mongodb', 'chromadb'], default='chromadb', help='Choose type of vector store database')
    feature_group.add_argument('--embedding_model', type=str, default='Alibaba-NLP/gte-multilingual-base', help='Declare what embedding model to use for RAG')
    feature_group.add_argument('--reranker', type=str, default='Alibaba-NLP/gte-multilingual-reranker-base', help='Declare name of CrossEncoder ReRanker')
    feature_group.add_argument('--search_mode', type=str, choices=['vector', 'hybrid'], default='hybrid', help='Search mode: vector (vector only) | hybrid (vector + BM25, default)')

    args = parser.parse_args()
    main(args)