"""
debug_pipeline.py
Trace toàn bộ quy trình RAG từng bước cho một query.
Usage:
    .venv/bin/python3.12 debug_pipeline.py "Phạm Văn Đồng là gì của Phạm Thị Cúc?"
"""
import sys
import os
import re

sys.path.insert(0, os.path.dirname(__file__))
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
load_dotenv()

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ─── Helpers ────────────────────────────────────────────────────────────────

def clean_passage(combined_info: str) -> str:
    m = re.search(r'(?:^|,\s*)content:\s*(.+?)(?:,\s*source:|,\s*doc_hash:|$)',
                  combined_info, re.DOTALL)
    return m.group(1).strip() if m else combined_info


def split_sentences(text: str):
    parts = re.split(r'(?<=[.!?\u2026])\s+', text.strip())
    return [p.strip() for p in parts if p.strip()]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def select_relevant_sentences(query, passages, top_k=3):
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


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    QUERY = sys.argv[1] if len(sys.argv) > 1 else "Phạm Văn Đồng là gì của Phạm Thị Cúc?"
    SEP = "=" * 70

    print(SEP)
    print(f"QUERY: {QUERY}")
    print(SEP)

    # ── Bước 1: Init models ──────────────────────────────────────────────────
    print("\n[BƯỚC 1] Khởi tạo LLM + RAG...")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    from llms.llms import LLMs
    llm = LLMs(
        type="offline",
        model_version="qwen2.5:3b",
        model_name=None,
        engine="ollama",
        base_url=base_url,
        api_key=None,
    )
    from rag.core import RAG
    rag = RAG(type="chromadb", embeddingName="Alibaba-NLP/gte-multilingual-base", llm=llm)
    print("  ✅ OK")

    # ── Bước 2: Hybrid Search ────────────────────────────────────────────────
    print(f"\n[BƯỚC 2] Hybrid Search (Vector + BM25)...")
    raw_results = rag.hybrid_search(QUERY)
    passages = [clean_passage(r.get("combined_information", "")) for r in raw_results]
    print(f"  → {len(raw_results)} documents retrieved")
    for i, p in enumerate(passages[:5]):
        print(f"  [{i+1}] {p[:100]}...")

    # ── Bước 3: Reranking ────────────────────────────────────────────────────
    print(f"\n[BƯỚC 3] Reranking với CrossEncoder...")
    from re_rank import Reranker
    reranker = Reranker()
    scores, ranked_passages = reranker(QUERY, passages)
    print(f"  {'Rank':<5} {'Score':<8} Passage (100 ký tự đầu)")
    print(f"  {'-'*60}")
    for i, (sc, p) in enumerate(zip(scores, ranked_passages)):
        print(f"  [{i+1}]   {sc:.4f}  {p[:90]}...")

    # ── Bước 4: Confidence threshold ────────────────────────────────────────
    THRESHOLD = 0.3
    print(f"\n[BƯỚC 4] Confidence Threshold (>= {THRESHOLD})")
    top_score = scores[0] if scores else 0
    verdict = "PASS ✅" if top_score >= THRESHOLD else "REJECT ❌ → trả về NOT_FOUND"
    print(f"  Top score: {top_score:.4f} → {verdict}")
    if top_score < THRESHOLD:
        print("\n  FINAL ANSWER: Không đủ thông tin trong ngữ cảnh.")
        return

    # ── Bước 5: Context selection ────────────────────────────────────────────
    print(f"\n[BƯỚC 5] Context selection (top-4 passages, top-3 sentences)...")
    top_passages = ranked_passages[:4]
    selected = select_relevant_sentences(QUERY, top_passages, top_k=3)
    source_info = "\n".join(selected)
    print("  Sentences gửi cho LLM:")
    for i, s in enumerate(selected):
        print(f"  [{i+1}] {s}")

    # ── Bước 6: LLM generate ─────────────────────────────────────────────────
    print(f"\n[BƯỚC 6] LLM generate (qwen2.5:3b)...")
    prompt = (
        "Bạn là hệ thống trả lời câu hỏi dựa trên ngữ cảnh cho trước.\n\n"
        "Quy tắc:\n"
        "1. Ưu tiên trích nguyên văn từ ngữ cảnh. Nếu đáp án không xuất hiện trực tiếp nhưng có thể SUY RA bằng 1 bước logic đơn giản thì được phép suy ra "
        "(ví dụ: 'A có vợ là B' → A là chồng của B; 'X sinh năm 1900, mất năm 1970' → X sống 70 năm).\n"
        "2. Câu hỏi factual (ai, khi nào, ở đâu): trả lời ngắn nhất có thể.\n"
        "3. Câu hỏi có/không: nếu ngữ cảnh đề cập → trả lời Có/Không kèm bằng chứng ngắn; nếu không đề cập → Không đủ thông tin trong ngữ cảnh.\n"
        "4. Nếu ngữ cảnh hoàn toàn không liên quan đến câu hỏi → trả lời: Không đủ thông tin trong ngữ cảnh.\n"
        "5. Không giải thích dài dòng, không thêm thông tin ngoài ngữ cảnh.\n\n"
        f"Câu hỏi: {QUERY}\n\n"
        f"Ngữ cảnh:\n{source_info}\n\n"
        "Đáp án:"
    )
    response = rag.generate_content([{"role": "user", "content": prompt}])
    print(f"  RAW response: {repr(response)}")

    # ── Validate ─────────────────────────────────────────────────────────────
    print(f"\n[BƯỚC 7] Validate response vs context...")
    NOT_FOUND = "Không đủ thông tin trong ngữ cảnh."
    if len(response.strip()) < 20:
        print(f"  Response ngắn (<20 ký tự) → skip validation → OK ✅")
    elif response.strip() == NOT_FOUND:
        print(f"  Model tự từ chối → OK ✅")
    else:
        resp_tokens = set(re.findall(r'[\w\u00C0-\u024F\u1E00-\u1EFF]{3,}', response.lower()))
        ctx_tokens  = set(re.findall(r'[\w\u00C0-\u024F\u1E00-\u1EFF]{3,}', source_info.lower()))
        overlap = len(resp_tokens & ctx_tokens) / len(resp_tokens) if resp_tokens else 0
        print(f"  Token overlap: {overlap:.2f} ({len(resp_tokens & ctx_tokens)}/{len(resp_tokens)})")
        if overlap >= 0.3:
            print("  → PASS ✅")
        else:
            print("  → FAIL ❌ → reject, trả về NOT_FOUND")
            response = NOT_FOUND

    print(f"\n{SEP}")
    print(f"FINAL ANSWER: {response}")
    print(SEP)


if __name__ == "__main__":
