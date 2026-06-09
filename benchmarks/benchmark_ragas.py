"""
benchmark_ragas.py
Đánh giá RAG pipeline bằng RAGAS framework.

Metrics được đo:
  - faithfulness:       LLM trả lời có trung thực với context không?
  - answer_relevancy:  Câu trả lời có liên quan câu hỏi không?
  - context_precision: Context được lấy về có chứa thông tin cần thiết không?
  - context_recall:    Pipeline có tìm đủ thông tin cần thiết không?

Sử dụng:
  # Chạy với Ollama (offline):
  .venv/bin/python3.12 benchmark_ragas.py \\
      --mode offline --model_engine ollama --model_version qwen2.5:3b \\
      --n_samples 50 --output results_before_chunking.csv

  # Sau khi rebuild ChromaDB, chạy lại để so sánh:
  .venv/bin/python3.12 benchmark_ragas.py \\
      --mode offline --model_engine ollama --model_version qwen2.5:3b \\
      --n_samples 50 --output results_after_chunking.csv
"""

import argparse
import json
import os
import sys
import random
import re
import warnings

import pandas as pd

warnings.filterwarnings("ignore")
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
load_dotenv()


# ─── Helpers (giống serve.py) ────────────────────────────────────────────────

def clean_passage(combined_info: str) -> str:
    m = re.search(
        r'(?:^|,\s*)content:\s*(.+?)(?:,\s*source:|,\s*doc_hash:|$)',
        combined_info, re.DOTALL
    )
    return m.group(1).strip() if m else combined_info


def split_sentences(text: str):
    parts = re.split(r'(?<=[.!?\u2026])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def select_relevant_sentences(query, passages, top_k=3):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    all_sentences = []
    for p in passages:
        all_sentences.extend(split_sentences(p))
    if not all_sentences:
        return passages[:1]
    try:
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
        mat = vectorizer.fit_transform(
            [normalize_text(query)] + [normalize_text(s) for s in all_sentences]
        )
        tfidf_scores = list(cosine_similarity(mat[0:1], mat[1:]).flatten())
    except Exception:
        tfidf_scores = [0.0] * len(all_sentences)

    query_terms = set(re.findall(r"\w+", normalize_text(query)))
    keyword_scores = [
        len(query_terms & set(re.findall(r"\w+", normalize_text(s)))) / max(len(query_terms), 1)
        for s in all_sentences
    ]
    combined = [0.7 * t + 0.3 * k for t, k in zip(tfidf_scores, keyword_scores)]
    scored = sorted(zip(combined, all_sentences), reverse=True)
    selected, seen = [], set()
    for sc, s in scored:
        if sc <= 0 or s in seen:
            continue
        selected.append(s)
        seen.add(s)
        if len(selected) >= top_k:
            break
    return selected or passages[:1]


# ─── RAG Query ───────────────────────────────────────────────────────────────

def run_rag_query(query: str, rag, reranker, llm) -> dict:
    """Chạy toàn bộ pipeline RAG cho 1 query, trả về dict kết quả."""
    NOT_FOUND = "Không đủ thông tin trong ngữ cảnh."
    RERANKER_THRESHOLD = 0.3

    # Hybrid search
    raw_results = rag.hybrid_search(query)
    passages = [clean_passage(r.get("combined_information", "")) for r in raw_results]

    if not passages:
        return {"answer": NOT_FOUND, "contexts": [], "score": 0.0}

    # Rerank
    scores, ranked_passages = reranker(query, passages)

    if not scores or scores[0] < RERANKER_THRESHOLD:
        return {"answer": NOT_FOUND, "contexts": ranked_passages[:3], "score": scores[0] if scores else 0.0}

    # Context selection
    selected = select_relevant_sentences(query, ranked_passages[:4], top_k=3)
    source_information = "\n".join(selected)

    # LLM generate
    prompt = (
        "Bạn là hệ thống trả lời câu hỏi dựa trên ngữ cảnh cho trước.\n\n"
        "Quy tắc:\n"
        "1. Ưu tiên trích nguyên văn từ ngữ cảnh. Nếu đáp án không xuất hiện trực tiếp nhưng "
        "có thể SUY RA bằng 1 bước logic đơn giản thì được phép suy ra.\n"
        "2. Câu hỏi factual: trả lời ngắn nhất có thể.\n"
        "3. Câu hỏi có/không: Có/Không + bằng chứng ngắn; nếu không đề cập → Không đủ thông tin.\n"
        "4. Nếu không liên quan → Không đủ thông tin trong ngữ cảnh.\n"
        "5. Không giải thích dài dòng.\n\n"
        f"Câu hỏi: {query}\n\nNgữ cảnh:\n{source_information}\n\nĐáp án:"
    )
    answer = rag.generate_content([{"role": "user", "content": prompt}])

    return {
        "answer": answer.strip(),
        "contexts": selected,
        "reranker_score": scores[0],
    }


# ─── Simple Metrics (không cần Gemini API) ───────────────────────────────────

def token_f1(prediction: str, ground_truth: str) -> float:
    """F1 score dựa trên token overlap (SQuAD-style)."""
    pred_tokens = set(re.findall(r"\w+", normalize_text(prediction)))
    gt_tokens   = set(re.findall(r"\w+", normalize_text(ground_truth)))
    if not gt_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    common = pred_tokens & gt_tokens
    precision = len(common) / len(pred_tokens)
    recall    = len(common) / len(gt_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> int:
    return int(normalize_text(prediction) == normalize_text(ground_truth))


def context_recall_score(ground_truth: str, contexts: list) -> float:
    """% token của ground truth xuất hiện trong contexts."""
    gt_tokens = set(re.findall(r"\w+", normalize_text(ground_truth)))
    if not gt_tokens:
        return 1.0
    ctx_text = " ".join(contexts)
    ctx_tokens = set(re.findall(r"\w+", normalize_text(ctx_text)))
    return len(gt_tokens & ctx_tokens) / len(gt_tokens)


def faithfulness_score(answer: str, contexts: list) -> float:
    """% token của answer xuất hiện trong contexts (proxy cho faithfulness)."""
    ans_tokens = set(re.findall(r"[\w\u00C0-\u024F\u1E00-\u1EFF]{3,}", answer.lower()))
    if not ans_tokens:
        return 1.0
    ctx_text = " ".join(contexts)
    ctx_tokens = set(re.findall(r"[\w\u00C0-\u024F\u1E00-\u1EFF]{3,}", ctx_text.lower()))
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


# ─── Main ────────────────────────────────────────────────────────────────────

def main(args):
    print("=" * 65)
    print("RAG BENCHMARK — Evaluation Script")
    print("=" * 65)

    # Load QA samples từ ViQuAD
    print(f"\n[1/4] Loading ViQuAD samples từ {args.dataset}...")
    with open(args.dataset, encoding="utf-8") as f:
        data = json.load(f)

    # Lọc chỉ lấy câu hỏi CÓ đáp án (is_impossible=False)
    all_qa = [
        {"question": item["question"], "answer": item["answers"]["text"][0]}
        for item in data
        if not item.get("is_impossible", False) and item.get("answers", {}).get("text")
    ]
    random.seed(42)
    samples = random.sample(all_qa, min(args.n_samples, len(all_qa)))
    print(f"   ✅ {len(samples)} samples selected (from {len(all_qa)} available)")

    # Init pipeline
    print(f"\n[2/4] Khởi tạo RAG pipeline ({args.mode} / {args.model_engine} / {args.model_version})...")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    from llms.llms import LLMs
    llm = LLMs(
        type=args.mode,
        model_version=args.model_version,
        model_name=args.model_name,
        engine=args.model_engine,
        base_url=base_url,
        api_key=None,
    )
    from rag.core import RAG
    rag = RAG(type="chromadb", embeddingName=args.embedding_model, llm=llm)

    from re_rank import Reranker
    reranker = Reranker(model_name=args.reranker)
    print("   ✅ Pipeline ready")

    # Run evaluation
    print(f"\n[3/4] Running {len(samples)} queries...")
    results = []

    for i, sample in enumerate(samples):
        question    = sample["question"]
        ground_truth = sample["answer"]

        print(f"  [{i+1:3d}/{len(samples)}] {question[:60]}...")

        try:
            rag_output = run_rag_query(question, rag, reranker, llm)
            answer   = rag_output["answer"]
            contexts = rag_output.get("contexts", [])

            f1       = token_f1(answer, ground_truth)
            em       = exact_match(answer, ground_truth)
            cr       = context_recall_score(ground_truth, contexts)
            faith    = faithfulness_score(answer, contexts)
            r_score  = rag_output.get("reranker_score", 0.0)

        except Exception as e:
            print(f"    ⚠️  Error: {e}")
            answer, contexts, f1, em, cr, faith, r_score = "ERROR", [], 0.0, 0, 0.0, 0.0, 0.0

        results.append({
            "question":       question,
            "ground_truth":   ground_truth,
            "answer":         answer,
            "contexts":       " | ".join(contexts),
            "token_f1":       round(f1, 4),
            "exact_match":    em,
            "context_recall": round(cr, 4),
            "faithfulness":   round(faith, 4),
            "reranker_score": round(r_score, 4),
        })

    # Summary
    df = pd.DataFrame(results)
    avg_f1      = df["token_f1"].mean()
    avg_em      = df["exact_match"].mean()
    avg_cr      = df["context_recall"].mean()
    avg_faith   = df["faithfulness"].mean()
    not_found   = (df["answer"] == "Không đủ thông tin trong ngữ cảnh.").sum()

    print(f"\n[4/4] Kết quả ({len(samples)} queries):")
    print("=" * 65)
    print(f"  Token F1 (Answer quality):   {avg_f1:.4f}  ({avg_f1*100:.1f}%)")
    print(f"  Exact Match:                 {avg_em:.4f}  ({avg_em*100:.1f}%)")
    print(f"  Context Recall:              {avg_cr:.4f}  ({avg_cr*100:.1f}%)")
    print(f"  Faithfulness (proxy):        {avg_faith:.4f}  ({avg_faith*100:.1f}%)")
    print(f"  NOT_FOUND responses:         {not_found}/{len(samples)} ({not_found/len(samples)*100:.1f}%)")
    print("=" * 65)

    # Save
    df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"\n✅ Chi tiết đã lưu vào: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline with RAGAS-style metrics")

    parser.add_argument("--dataset", type=str,
                        default="data/raw/uit_viquad2_train.json",
                        help="Path to ViQuAD JSON dataset")
    parser.add_argument("--n_samples", type=int, default=50,
                        help="Số lượng câu hỏi để đánh giá (default: 50)")
    parser.add_argument("--output", type=str,
                        default="benchmark_results.csv",
                        help="Tên file CSV kết quả")

    parser.add_argument("--mode", type=str, default="offline",
                        choices=["online", "offline"])
    parser.add_argument("--model_name", type=str, default="gemini")
    parser.add_argument("--model_engine", type=str, default="ollama")
    parser.add_argument("--model_version", type=str, required=True)
    parser.add_argument("--embedding_model", type=str,
                        default="Alibaba-NLP/gte-multilingual-base")
    parser.add_argument("--reranker", type=str,
                        default="Alibaba-NLP/gte-multilingual-reranker-base")

    args = parser.parse_args()
    main(args)
