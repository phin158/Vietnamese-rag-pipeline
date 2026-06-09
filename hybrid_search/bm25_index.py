"""
BM25 Index
Xây dựng và truy vấn BM25 keyword index trên tập corpus.
Dùng thư viện rank_bm25 (BM25Okapi).
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> List[str]:
    """
    Tokenizer đơn giản hỗ trợ tiếng Việt:
    - lowercase
    - tách theo khoảng trắng và dấu câu
    Nếu muốn chính xác hơn, có thể thay bằng underthesea.word_tokenize
    """
    text = text.lower()
    tokens = re.findall(r"\w+", text)
    return tokens


class BM25Index:
    """
    BM25 keyword index wrapper.

    Attributes:
        corpus_ids:   List ID tương ứng với mỗi document trong corpus.
        corpus_texts: List text của mỗi document.
        bm25:         BM25Okapi object.
    """

    def __init__(self):
        self.corpus_ids: List[str] = []
        self.corpus_texts: List[str] = []
        self.bm25: Optional[BM25Okapi] = None

    def build(self, documents: List[Dict]) -> "BM25Index":
        """
        Xây dựng BM25 index từ danh sách documents.

        Args:
            documents: List[{"_id": str, "combined_information": str, ...}]

        Returns:
            self (để dùng method chaining)
        """
        self.corpus_ids = [str(doc["_id"]) for doc in documents]
        self.corpus_texts = [doc.get("combined_information", "") for doc in documents]

        tokenized_corpus = [_tokenize(text) for text in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        return self

    def search(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Tìm kiếm BM25 và trả về top-k kết quả.

        Args:
            query: câu truy vấn
            limit: số kết quả tối đa

        Returns:
            List[{"_id": str, "combined_information": str, "score": float}]
        """
        if self.bm25 is None:
            raise RuntimeError("BM25 index chưa được build. Gọi build() trước.")

        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Lấy top-k indices
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:limit]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # chỉ trả về kết quả có score > 0
                results.append({
                    "_id": self.corpus_ids[idx],
                    "combined_information": self.corpus_texts[idx],
                    "score": float(scores[idx]),
                })

        return results

    def save(self, path: str) -> None:
        """Lưu BM25 index xuống file để tái sử dụng."""
        data = {
            "corpus_ids": self.corpus_ids,
            "corpus_texts": self.corpus_texts,
            "bm25": self.bm25,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"✅ BM25 index saved to {path}")

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        """Load BM25 index từ file đã lưu."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        instance = cls()
        instance.corpus_ids = data["corpus_ids"]
        instance.corpus_texts = data["corpus_texts"]
        instance.bm25 = data["bm25"]
        print(f"✅ BM25 index loaded from {path} ({len(instance.corpus_ids)} documents)")
        return instance

    def __len__(self) -> int:
        return len(self.corpus_ids)
