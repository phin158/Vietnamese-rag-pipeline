"""
Retrieval Metrics
Đánh giá chất lượng retrieval (tìm kiếm) của hệ thống RAG.

Cung cấp 3 metric:
  1. Recall@K   — Tỷ lệ gold chunks xuất hiện trong top-K retrieved chunks.
  2. nDCG@K     — Normalized Discounted Cumulative Gain, đánh giá chất lượng xếp hạng.
  3. Context Recall — Đánh giá retrieved context có bao phủ đủ thông tin để trả lời không.
"""

from __future__ import annotations

import math
from typing import List, Optional

from evaluation.utils import keyword_overlap_score, semantic_similarity_score


def recall_at_k(
    retrieved_ids: List[str],
    gold_ids: List[str],
    k: int = 5,
) -> float:
    """
    Recall@K: Trong top-K retrieved chunks có bao nhiêu gold chunks.

    Công thức: Recall@K = |gold ∩ top_k| / |gold|

    Args:
        retrieved_ids: Danh sách IDs retrieved (theo thứ tự rank).
        gold_ids:      Danh sách IDs ground truth.
        k:             Số lượng top kết quả xét (mặc định 5).

    Returns:
        Score từ 0.0 đến 1.0.
    """
    if not gold_ids:
        return 1.0  # Không có gold → coi như đúng hết

    top_k = set(retrieved_ids[:k])
    gold_set = set(gold_ids)
    hits = len(top_k & gold_set)
    return hits / len(gold_set)


def ndcg_at_k(
    retrieved_ids: List[str],
    gold_ids: List[str],
    k: int = 5,
) -> float:
    """
    nDCG@K: Normalized Discounted Cumulative Gain.
    Đánh giá chất lượng xếp hạng — gold chunk nằm càng cao thì điểm càng cao.

    Dùng binary relevance: đúng = 1, sai = 0.

    Công thức:
        DCG@K  = Σ (rel_i / log2(i + 1))  cho i = 1..K
        IDCG@K = DCG@K của ranking hoàn hảo
        nDCG@K = DCG@K / IDCG@K

    Args:
        retrieved_ids: Danh sách IDs retrieved (theo thứ tự rank).
        gold_ids:      Danh sách IDs ground truth.
        k:             Số lượng top kết quả xét.

    Returns:
        Score từ 0.0 đến 1.0.
    """
    if not gold_ids:
        return 1.0

    gold_set = set(gold_ids)
    top_k = retrieved_ids[:k]

    # Tính DCG
    dcg = 0.0
    for i, doc_id in enumerate(top_k):
        rel = 1.0 if doc_id in gold_set else 0.0
        dcg += rel / math.log2(i + 2)  # i+2 vì rank bắt đầu từ 1, log2(1)=0

    # Tính IDCG (perfect ranking: tất cả gold chunks đứng đầu)
    n_relevant = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(n_relevant))

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def context_recall(
    retrieved_texts: List[str],
    reference_answer: str,
    embedding_model=None,
) -> float:
    """
    Context Recall: Đánh giá retrieved context có bao phủ đủ thông tin cần thiết
    để trả lời câu hỏi không.

    Chiến lược:
      - Nếu có embedding_model: dùng semantic similarity giữa context và reference answer.
      - Fallback: keyword overlap có tính đồng nghĩa (synonyms).
    """
    if not reference_answer or not reference_answer.strip():
        return 0.0

    if not retrieved_texts:
        return 0.0

    combined_context = " ".join(retrieved_texts)

    sem_score = semantic_similarity_score(reference_answer, combined_context, embedding_model)
    kw_score = keyword_overlap_score(reference_answer, combined_context)
    
    score = 0.5 * sem_score + 0.5 * kw_score
    return max(0.0, min(1.0, score))
