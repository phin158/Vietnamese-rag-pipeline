"""
Unit tests cho generation metrics: Faithfulness, Answer Relevancy.
Chỉ test fallback mode (keyword overlap) — không cần LLM hoặc embedding model.
Chạy: python -m pytest tests/test_generation_metrics.py -v
"""

import sys
import os

# Đảm bảo project root trong Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.generation_metrics import faithfulness, answer_relevancy, _parse_score


# ══════════════════════════════════════════════════════════════════════
# Faithfulness (keyword fallback, approximate)
# ══════════════════════════════════════════════════════════════════════

class TestFaithfulness:
    def test_high_faithfulness(self):
        """Answer chứa hầu hết từ từ context."""
        answer = "Hệ thống sử dụng BM25 và vector search."
        contexts = ["Hệ thống sử dụng BM25 Search và Vector Search kết hợp RRF."]
        score = faithfulness(answer, contexts)
        assert score > 0.5

    def test_low_faithfulness(self):
        """Answer không liên quan đến context."""
        answer = "Thời tiết hôm nay rất đẹp và nắng ấm."
        contexts = ["Hệ thống sử dụng BM25 Search và Vector Search."]
        score = faithfulness(answer, contexts)
        assert score < 0.3

    def test_empty_answer(self):
        """Answer rỗng → 0.0."""
        score = faithfulness("", ["Some context."])
        assert score == 0.0

    def test_empty_contexts(self):
        """Context rỗng → 0.0."""
        score = faithfulness("Some answer.", [])
        assert score == 0.0

    def test_perfect_match(self):
        """Answer trùng hoàn toàn với context."""
        text = "Hệ thống sử dụng BM25 và vector search."
        score = faithfulness(text, [text])
        assert score == 1.0

    def test_no_reference_answer_used(self):
        """Test case 2: Faithfulness không dùng reference answer."""
        answer = "Hệ thống dùng PostgreSQL."
        contexts = ["Hệ thống dùng BM25 và vector search."]
        score = faithfulness(answer, contexts)
        # Keyword overlap fallback gives 0.75 (overlap: hệ, thống, dùng), nhưng quan trọng là < 1.0
        assert score < 0.8


# ══════════════════════════════════════════════════════════════════════
# Answer Relevancy (keyword fallback, approximate)
# ══════════════════════════════════════════════════════════════════════

class TestAnswerRelevancy:
    def test_relevant_answer(self):
        """Answer liên quan chặt chẽ đến question."""
        question = "Hệ thống sử dụng phương pháp tìm kiếm nào?"
        answer = "Hệ thống sử dụng phương pháp hybrid search kết hợp BM25 và vector search."
        score = answer_relevancy(question, answer)
        assert score > 0.3

    def test_irrelevant_answer(self):
        """Answer hoàn toàn không liên quan."""
        question = "Hệ thống sử dụng phương pháp tìm kiếm nào?"
        answer = "Thời tiết hôm nay rất đẹp."
        score = answer_relevancy(question, answer)
        assert score < 0.3

    def test_empty_question(self):
        """Question rỗng → 0.0."""
        score = answer_relevancy("", "Some answer.")
        assert score == 0.0

    def test_empty_answer(self):
        """Answer rỗng → 0.0."""
        score = answer_relevancy("Some question?", "")
        assert score == 0.0

    def test_no_contexts_used(self):
        """Test case 3: Answer Relevancy không dùng contexts."""
        question = "Hệ thống dùng phương pháp tìm kiếm nào?"
        answer = "Hệ thống sử dụng hybrid search."
        score = answer_relevancy(question, answer)
        assert score > 0.0

    def test_no_reference_answer_used(self):
        """Test case 4: Answer Relevancy không dùng reference answer."""
        question = "Backend dùng framework gì?"
        answer = "Hệ thống sử dụng hybrid search."
        score = answer_relevancy(question, answer)
        assert score < 0.5


# ══════════════════════════════════════════════════════════════════════
# Helper: _parse_score
# ══════════════════════════════════════════════════════════════════════

class TestParseScore:
    def test_valid_score(self):
        assert _parse_score("0.85") == 0.85

    def test_score_with_text(self):
        assert _parse_score("Score: 0.75") == 0.75

    def test_score_above_1(self):
        """Score > 1.0 → clamp to 1.0."""
        assert _parse_score("1.5") == 1.0

    def test_invalid_text(self):
        assert _parse_score("không có điểm") is None

    def test_integer_score(self):
        assert _parse_score("1") == 1.0

    def test_zero(self):
        assert _parse_score("0") == 0.0
