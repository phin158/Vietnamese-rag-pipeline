"""
Hybrid Search Core
Kết hợp Vector Search và BM25 Keyword Search bằng Reciprocal Rank Fusion.

Pipeline:
  Query
    ├─► Vector Search  (semantic similarity)  ──┐
    └─► BM25 Search    (keyword matching)     ──┴─► RRF Merge ──► Top-K Results
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Callable, Dict, List, Optional

from hybrid_search.bm25_index import BM25Index
from hybrid_search.rrf import reciprocal_rank_fusion


class HybridSearch:
    """
    Hybrid Search: kết hợp vector search + BM25 dùng RRF.

    Args:
        vector_search_fn: Hàm vector search, signature: (query: str, limit: int) -> List[Dict]
        bm25_index_path:  Đường dẫn để lưu/load BM25 index (pickle).
        rrf_k:            Hằng số RRF (mặc định 60).
        vector_weight:    Số kết quả lấy từ vector search (mặc định bằng limit).
        bm25_weight:      Số kết quả lấy từ BM25 (mặc định bằng limit).
    """

    def __init__(
        self,
        vector_search_fn: Callable[[str, int], List[Dict]],
        bm25_index_path: str = "./chroma_db/bm25_index.pkl",
        rrf_k: int = 60,
    ):
        self.vector_search_fn = vector_search_fn
        self.bm25_index_path = bm25_index_path
        self.rrf_k = rrf_k
        self.bm25: Optional[BM25Index] = None

        # Tự động load BM25 index nếu đã tồn tại
        self._try_load_bm25()

    def _try_load_bm25(self) -> None:
        """Load BM25 index từ file nếu tồn tại."""
        if os.path.isfile(self.bm25_index_path):
            try:
                self.bm25 = BM25Index.load(self.bm25_index_path)
            except Exception as e:
                print(f"⚠️  Không thể load BM25 index: {e}")
                self.bm25 = None

    def build_bm25(self, documents: List[Dict]) -> None:
        """
        Xây dựng BM25 index từ corpus và lưu xuống file.

        Args:
            documents: List[{"_id": str, "combined_information": str, ...}]
        """
        print(f"🔨 Building BM25 index với {len(documents)} documents...")
        self.bm25 = BM25Index()
        self.bm25.build(documents)
        self.bm25.save(self.bm25_index_path)
        print("✅ BM25 index built and saved.")

    def search(self, query: str, limit: int = 8) -> List[Dict]:
        """
        Thực hiện Hybrid Search: vector + BM25 → RRF merge.

        Args:
            query: Câu truy vấn của người dùng.
            limit: Số kết quả trả về sau khi merge.

        Returns:
            List[Dict]: Top-k documents đã được RRF merge và sắp xếp.
        """
        # Lấy nhiều hơn limit để RRF có nhiều candidate hơn
        fetch_limit = max(limit * 2, 10)

        # --- Vector Search ---
        try:
            vector_results = self.vector_search_fn(query, fetch_limit)
        except Exception as e:
            print(f"⚠️  Vector search lỗi: {e}")
            vector_results = []

        # --- BM25 Search ---
        bm25_results = []
        if self.bm25 is not None:
            try:
                bm25_results = self.bm25.search(query, limit=fetch_limit)
            except Exception as e:
                print(f"⚠️  BM25 search lỗi: {e}")
                bm25_results = []
        else:
            print("⚠️  BM25 index chưa được build. Chỉ dùng vector search.")

        # --- RRF Merge ---
        results_to_merge = [r for r in [vector_results, bm25_results] if r]

        if len(results_to_merge) == 0:
            return []
        elif len(results_to_merge) == 1:
            # Chỉ có 1 source → trả về trực tiếp
            return results_to_merge[0][:limit]

        merged = reciprocal_rank_fusion(
            results_list=results_to_merge,
            k=self.rrf_k,
        )

        return merged[:limit]

    def is_ready(self) -> bool:
        """Kiểm tra xem BM25 index đã được build chưa."""
        return self.bm25 is not None and len(self.bm25) > 0
