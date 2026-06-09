"""
Generation Metrics
Đánh giá chất lượng câu trả lời sinh ra (generation) của hệ thống RAG.

Cung cấp 2 metric:
  1. Faithfulness      — Câu trả lời có bám vào retrieved context không?
  2. Answer Relevancy  — Câu trả lời có đúng trọng tâm câu hỏi không?

Mỗi metric đều có 2 chiến lược:
  - LLM judge (chính xác hơn, cần LLM).
  - Keyword/embedding fallback (approximate, luôn hoạt động).
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

from evaluation.utils import keyword_overlap_score, semantic_similarity_score

logger = logging.getLogger(__name__)


# ─── Faithfulness ─────────────────────────────────────────────────────

FAITHFULNESS_JUDGE_PROMPT = """Bạn là người đánh giá chất lượng câu trả lời RAG.

Nhiệm vụ: Đánh giá xem câu trả lời sau có bám sát vào ngữ cảnh đã cho hay không.
Cho điểm từ 0.0 đến 1.0:
- 1.0 = Hoàn toàn bám sát ngữ cảnh, không bịa thêm.
- 0.5 = Một phần bám sát, một phần thêm thông tin ngoài.
- 0.0 = Hoàn toàn bịa, không liên quan đến ngữ cảnh.

Ngữ cảnh:
{context}

Câu trả lời:
{answer}

Chỉ trả về MỘT SỐ thập phân (ví dụ: 0.85). Không giải thích."""


def faithfulness(
    answer: str,
    contexts: List[str],
    embedding_model=None,
    llm=None,
) -> float:
    """
    Đánh giá câu trả lời có bám vào retrieved context không.

    Chiến lược:
      1. Nếu có LLM → dùng LLM judge (chính xác hơn).
      2. Fallback → Hybrid scoring (0.5 keyword overlap + 0.5 semantic similarity).
    
    Args:
        answer:   Câu trả lời của hệ thống.
        contexts: Danh sách text của retrieved chunks.
        embedding_model: Optional embedding model để tính semantic similarity.
        llm:      Optional LLMs instance cho LLM judge.

    Returns:
        Score từ 0.0 đến 1.0.
    """
    if not answer or not answer.strip():
        return 0.0
    if not contexts:
        return 0.0

    combined_context = " ".join(contexts)

    # --- Cách 1: LLM Judge ---
    llm_score = None
    if llm is not None:
        try:
            prompt = FAITHFULNESS_JUDGE_PROMPT.format(
                context=combined_context[:3000],  # Giới hạn context length
                answer=answer,
            )
            messages = [{"role": "user", "content": prompt}]
            raw_score = llm.generate_content(messages)
            score = _parse_score(raw_score)
            if score is not None:
                llm_score = score
        except Exception as e:
            logger.warning(f"Faithfulness LLM judge failed ({e}).")

    # --- Cách 2: Hybrid scoring (fallback) ---
    kw_score = keyword_overlap_score(answer, combined_context)
    sem_score = semantic_similarity_score(answer, combined_context, embedding_model)
    fallback_score = 0.5 * kw_score + 0.5 * sem_score
    
    if llm_score is not None:
        final_score = max(llm_score, fallback_score)
        logger.info(f"Faithfulness (max LLM {llm_score:.2f}, fallback {fallback_score:.2f}): {final_score:.2f}")
        return final_score

    logger.info(f"Faithfulness (hybrid fallback): {fallback_score:.2f} (kw: {kw_score:.2f}, sem: {sem_score:.2f})")
    return fallback_score


# ─── Answer Relevancy ─────────────────────────────────────────────────

RELEVANCY_JUDGE_PROMPT = """Bạn là người đánh giá chất lượng câu trả lời.

Nhiệm vụ: Đánh giá xem câu trả lời có đúng trọng tâm câu hỏi không.
Cho điểm từ 0.0 đến 1.0:
- 1.0 = Trả lời đúng và đầy đủ trọng tâm câu hỏi.
- 0.5 = Trả lời có liên quan nhưng chưa đầy đủ hoặc lạc đề một phần.
- 0.0 = Hoàn toàn không liên quan đến câu hỏi.

Câu hỏi: {question}
Câu trả lời: {answer}

Chỉ trả về MỘT SỐ thập phân (ví dụ: 0.85). Không giải thích."""


def answer_relevancy(
    question: str,
    answer: str,
    embedding_model=None,
    llm=None,
) -> float:
    """
    Đánh giá câu trả lời có đúng trọng tâm câu hỏi không.

    Chiến lược ưu tiên:
      1. LLM judge (nếu có LLM).
      2. Fallback: Kết hợp max() của semantic similarity và keyword overlap.

    Args:
        question:        Câu hỏi gốc.
        answer:          Câu trả lời của hệ thống.
        embedding_model: Optional embedding model có method .encode(text).
        llm:             Optional LLMs instance cho LLM judge.

    Returns:
        Score từ 0.0 đến 1.0.
    """
    if not question or not answer:
        return 0.0

    # --- Cách 1: LLM Judge ---
    llm_score = None
    if llm is not None:
        try:
            prompt = RELEVANCY_JUDGE_PROMPT.format(question=question, answer=answer)
            messages = [{"role": "user", "content": prompt}]
            raw_score = llm.generate_content(messages)
            score = _parse_score(raw_score)
            if score is not None:
                llm_score = score
        except Exception as e:
            logger.warning(f"Answer relevancy LLM judge failed ({e}).")

    # --- Cách 2: Fallback (semantic + keyword) ---
    sim_qa = semantic_similarity_score(question, answer, embedding_model)
    kw_qa = keyword_overlap_score(question, answer)
    
    fallback_score = max(sim_qa, kw_qa)
    
    if llm_score is not None:
        final_score = max(llm_score, fallback_score)
        logger.info(f"Answer relevancy (max LLM {llm_score:.2f}, fallback {fallback_score:.2f}): {final_score:.2f}")
        return final_score

    logger.info(f"Answer relevancy (fallback max): {fallback_score:.2f}")
    return fallback_score


# ─── Helpers ──────────────────────────────────────────────────────────

def _parse_score(raw: str) -> Optional[float]:
    """Parse score dạng '0.85' từ LLM output. Trả về None nếu không parse được."""
    raw = raw.strip()
    # Tìm số thập phân đầu tiên trong output
    match = re.search(r'(\d+\.?\d*)', raw)
    if match:
        score = float(match.group(1))
        return max(0.0, min(1.0, score))
    return None

