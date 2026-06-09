#!/usr/bin/env python3
"""
Demo script cho /api/evaluate endpoint.
Gọi trực tiếp evaluation module (không cần chạy server).

Chạy: python scripts/demo_evaluate.py
"""

import sys
import os

# Đảm bảo project root trong Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.evaluator import RAGEvaluator


def main():
    print("=" * 60)
    print("📊 RAG Evaluation Demo (offline — no server required)")
    print("=" * 60)

    # Khởi tạo evaluator KHÔNG có embedding model và LLM
    # → Tất cả metric sẽ dùng keyword fallback
    evaluator = RAGEvaluator(embedding_model=None, llm=None)

    # --- Test Case 1: Perfect match ---
    print("\n--- Test Case 1: High quality RAG ---")
    result1 = evaluator.evaluate(
        question="Hệ thống sử dụng phương pháp tìm kiếm nào?",
        answer="Hệ thống sử dụng hybrid search kết hợp BM25, vector search và RRF.",
        retrieved_contexts=[
            {
                "chunk_id": "chunk_01",
                "text": "Hệ thống sử dụng BM25 Search, Vector Search và Reciprocal Rank Fusion.",
            },
            {
                "chunk_id": "chunk_02",
                "text": "Hybrid Search kết hợp tìm kiếm từ khóa và tìm kiếm ngữ nghĩa.",
            },
        ],
        gold_chunk_ids=["chunk_01"],
        reference_answer="Hệ thống sử dụng hybrid search gồm BM25, vector search và RRF.",
    )
    _print_metrics(result1)

    # --- Test Case 2: Partial match ---
    print("\n--- Test Case 2: Partial match ---")
    result2 = evaluator.evaluate(
        question="Ai là thủ tướng đầu tiên của Việt Nam?",
        answer="Phạm Văn Đồng là thủ tướng đầu tiên.",
        retrieved_contexts=[
            {
                "chunk_id": "chunk_10",
                "text": "Phạm Văn Đồng sinh năm 1906, ông giữ chức vụ Thủ tướng.",
            },
            {
                "chunk_id": "chunk_11",
                "text": "Hồ Chí Minh là người sáng lập nước Việt Nam Dân chủ Cộng hòa.",
            },
        ],
        gold_chunk_ids=["chunk_10", "chunk_99"],
        reference_answer="Phạm Văn Đồng là Thủ tướng đầu tiên của Việt Nam.",
    )
    _print_metrics(result2)

    # --- Test Case 3: No match ---
    print("\n--- Test Case 3: Bad retrieval ---")
    result3 = evaluator.evaluate(
        question="Thời tiết hôm nay thế nào?",
        answer="Hôm nay trời nắng đẹp.",
        retrieved_contexts=[
            {
                "chunk_id": "chunk_50",
                "text": "Hệ thống RAG sử dụng vector database ChromaDB.",
            },
        ],
        gold_chunk_ids=["chunk_weather_01"],
        reference_answer="Hôm nay thời tiết nắng ấm, nhiệt độ khoảng 30 độ C.",
    )
    _print_metrics(result3)

    print("\n" + "=" * 60)
    print("✅ Demo completed successfully!")
    print("=" * 60)


def _print_metrics(metrics: dict):
    for key, value in metrics.items():
        bar = "█" * int(value * 20) + "░" * (20 - int(value * 20))
        print(f"  {key:20s} {bar} {value:.4f}")


if __name__ == "__main__":
    main()
