"""
Unit tests cho retrieval metrics: Recall@K, nDCG@K, Context Recall.
Chạy: python -m pytest tests/test_retrieval_metrics.py -v
"""

import sys
import os

# Đảm bảo project root trong Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.retrieval_metrics import recall_at_k, ndcg_at_k, context_recall


# ══════════════════════════════════════════════════════════════════════
# Recall@K
# ══════════════════════════════════════════════════════════════════════

class TestRecallAtK:
    def test_perfect_match(self):
        """Tất cả gold chunks đều nằm trong top-K."""
        retrieved = ["c1", "c2", "c3", "c4", "c5"]
        gold = ["c1", "c3"]
        assert recall_at_k(retrieved, gold, k=5) == 1.0

    def test_partial_match(self):
        """Chỉ 1/2 gold chunks nằm trong top-K."""
        retrieved = ["c1", "c2", "c3", "c4", "c5"]
        gold = ["c1", "c99"]
        assert recall_at_k(retrieved, gold, k=5) == 0.5

    def test_no_match(self):
        """Không có gold chunk nào trong top-K."""
        retrieved = ["c1", "c2", "c3", "c4", "c5"]
        gold = ["c10", "c20"]
        assert recall_at_k(retrieved, gold, k=5) == 0.0

    def test_empty_gold(self):
        """Không có gold chunks → coi như đúng hết."""
        retrieved = ["c1", "c2"]
        gold = []
        assert recall_at_k(retrieved, gold, k=5) == 1.0

    def test_empty_retrieved(self):
        """Không retrieve được gì."""
        retrieved = []
        gold = ["c1"]
        assert recall_at_k(retrieved, gold, k=5) == 0.0

    def test_k_smaller_than_retrieved(self):
        """K < len(retrieved) → chỉ xét top-K."""
        retrieved = ["c1", "c2", "c3", "c4", "c5"]
        gold = ["c5"]  # c5 ở vị trí 5, nhưng k=3
        assert recall_at_k(retrieved, gold, k=3) == 0.0

    def test_gold_at_position_1(self):
        """Gold ở vị trí đầu tiên."""
        retrieved = ["gold_1", "c2", "c3"]
        gold = ["gold_1"]
        assert recall_at_k(retrieved, gold, k=5) == 1.0


# ══════════════════════════════════════════════════════════════════════
# nDCG@K
# ══════════════════════════════════════════════════════════════════════

class TestNdcgAtK:
    def test_perfect_ranking(self):
        """Gold chunk ở vị trí 1 → nDCG = 1.0."""
        retrieved = ["gold_1", "c2", "c3", "c4", "c5"]
        gold = ["gold_1"]
        assert ndcg_at_k(retrieved, gold, k=5) == 1.0

    def test_worst_ranking(self):
        """Gold chunk ở vị trí cuối cùng → nDCG < 1.0 nhưng > 0."""
        retrieved = ["c1", "c2", "c3", "c4", "gold_1"]
        gold = ["gold_1"]
        score = ndcg_at_k(retrieved, gold, k=5)
        assert 0.0 < score < 1.0

    def test_no_relevant(self):
        """Không có gold chunk nào → nDCG = 0.0."""
        retrieved = ["c1", "c2", "c3"]
        gold = ["gold_1"]
        assert ndcg_at_k(retrieved, gold, k=3) == 0.0

    def test_empty_gold(self):
        """Không có gold → coi nDCG = 1.0."""
        retrieved = ["c1", "c2"]
        gold = []
        assert ndcg_at_k(retrieved, gold, k=5) == 1.0

    def test_multiple_gold(self):
        """Nhiều gold chunks, tất cả ở top."""
        retrieved = ["g1", "g2", "c3", "c4", "c5"]
        gold = ["g1", "g2"]
        assert ndcg_at_k(retrieved, gold, k=5) == 1.0

    def test_ranking_matters(self):
        """Gold ở rank 1 > gold ở rank 5."""
        gold = ["g1"]
        score_top = ndcg_at_k(["g1", "c2", "c3", "c4", "c5"], gold, k=5)
        score_bottom = ndcg_at_k(["c1", "c2", "c3", "c4", "g1"], gold, k=5)
        assert score_top > score_bottom


# ══════════════════════════════════════════════════════════════════════
# Context Recall (keyword fallback only — no embedding model in tests)
# ══════════════════════════════════════════════════════════════════════

class TestContextRecall:
    def test_high_overlap(self):
        """Context chứa gần như toàn bộ reference answer."""
        contexts = ["Hệ thống sử dụng BM25 Search và Vector Search kết hợp RRF."]
        reference = "Hệ thống sử dụng hybrid search gồm BM25, vector search và RRF."
        score = context_recall(contexts, reference)
        assert score > 0.5

    def test_context_recall_no_answer(self):
        """Test case 1: Context Recall không dùng answer."""
        contexts = ["BM25 và vector search."]
        reference_answer = "Hệ thống kết hợp BM25 và vector search."
        score = context_recall(contexts, reference_answer)
        # Điểm cao vì contexts và reference_answer khớp nhau về mặt keyword/synonym
        assert score > 0.5

    def test_no_overlap(self):
        """Context hoàn toàn không liên quan."""
        contexts = ["Thời tiết hôm nay đẹp."]
        reference = "Hệ thống dùng BM25 và vector search."
        score = context_recall(contexts, reference)
        assert score < 0.3

    def test_empty_reference(self):
        """Không có reference → 0.0."""
        contexts = ["Một đoạn text nào đó."]
        score = context_recall(contexts, "")
        assert score == 0.0

    def test_empty_contexts(self):
        """Không có context → 0.0."""
        score = context_recall([], "Câu trả lời tham chiếu.")
        assert score == 0.0
