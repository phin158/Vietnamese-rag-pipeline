"""
RAG Evaluator — Tổng hợp chạy 5 metric một lúc.

Metrics:
  1. Recall@5       (retrieval)
  2. nDCG@5         (retrieval)
  3. Context Recall (retrieval)
  4. Faithfulness   (generation)
  5. Answer Relevancy (generation)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

from evaluation.retrieval_metrics import recall_at_k, ndcg_at_k, context_recall
from evaluation.generation_metrics import faithfulness, answer_relevancy

logger = logging.getLogger(__name__)


class RAGEvaluator:
    """
    Evaluator tổng hợp cho hệ thống RAG.

    Usage:
        evaluator = RAGEvaluator(embedding_model=my_embed, llm=my_llm)
        results = evaluator.evaluate(
            question="Hệ thống dùng phương pháp gì?",
            answer="Hybrid search gồm BM25 và vector search.",
            retrieved_contexts=[{"chunk_id": "c1", "text": "..."}],
            gold_chunk_ids=["c1"],
            reference_answer="Hệ thống dùng hybrid search.",
        )
        # results = {"recall_at_5": 1.0, "ndcg_at_5": 1.0, ...}
    """

    def __init__(self, embedding_model=None, llm=None):
        """
        Args:
            embedding_model: Optional embedding model có .encode(text).
                             Dùng cho Context Recall và Answer Relevancy.
            llm:             Optional LLMs instance.
                             Dùng cho Faithfulness và Answer Relevancy (LLM judge).
        """
        self.embedding_model = embedding_model
        self.llm = llm

    def evaluate(
        self,
        question: str,
        answer: str,
        retrieved_contexts: List[Dict],
        gold_chunk_ids: Optional[List[str]] = None,
        reference_answer: Optional[str] = None,
        k: int = 5,
    ) -> Dict[str, float]:
        """
        Chạy 5 metric đánh giá RAG.

        Args:
            question:           Câu hỏi gốc.
            answer:             Câu trả lời của hệ thống.
            retrieved_contexts: List[{"chunk_id": str, "text": str}].
            gold_chunk_ids:     Danh sách chunk IDs đúng (ground truth).
            reference_answer:   Câu trả lời tham chiếu (ground truth).
            k:                  Top-K cho Recall và nDCG.

        Returns:
            Dict chứa 5 metric scores.
        """
        # Trích xuất IDs và texts từ retrieved_contexts
        retrieved_ids = [ctx.get("chunk_id", "") for ctx in retrieved_contexts]
        retrieved_texts = [ctx.get("text", "") for ctx in retrieved_contexts]

        gold_ids = gold_chunk_ids or []
        ref_answer = reference_answer or ""

        results = {}

        # --- 1. Recall@K ---
        try:
            results["recall_at_5"] = round(
                recall_at_k(retrieved_ids, gold_ids, k=k), 4
            )
        except Exception as e:
            logger.error(f"Recall@{k} failed: {e}")
            results["recall_at_5"] = 0.0

        # --- 2. nDCG@K ---
        try:
            results["ndcg_at_5"] = round(
                ndcg_at_k(retrieved_ids, gold_ids, k=k), 4
            )
        except Exception as e:
            logger.error(f"nDCG@{k} failed: {e}")
            results["ndcg_at_5"] = 0.0

        # --- 3. Context Recall ---
        try:
            results["context_recall"] = round(
                context_recall(
                    retrieved_texts,
                    ref_answer,
                    embedding_model=self.embedding_model,
                ),
                4,
            )
        except Exception as e:
            logger.error(f"Context Recall failed: {e}")
            results["context_recall"] = 0.0

        # --- 4. Faithfulness ---
        try:
            results["faithfulness"] = round(
                faithfulness(
                    answer, 
                    retrieved_texts, 
                    embedding_model=self.embedding_model, 
                    llm=self.llm
                ), 
                4
            )
        except Exception as e:
            logger.error(f"Faithfulness failed: {e}")
            results["faithfulness"] = 0.0

        # --- 5. Answer Relevancy ---
        try:
            results["answer_relevancy"] = round(
                answer_relevancy(
                    question,
                    answer,
                    embedding_model=self.embedding_model,
                    llm=self.llm
                ),
                4,
            )
        except Exception as e:
            logger.error(f"Answer Relevancy failed: {e}")
            results["answer_relevancy"] = 0.0

        logger.info(f"Evaluation results: {results}")
        return results
