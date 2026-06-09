"""
Reciprocal Rank Fusion (RRF)
Merge nhiều ranked list thành 1 ranking thống nhất.

Công thức: RRF_score(d) = Σ 1 / (k + rank(d))
  - k = 60 (hằng số để giảm ảnh hưởng của rank cao nhất)
  - rank(d): vị trí của document d trong danh sách (bắt đầu từ 1)

Tham khảo: Cormack et al. (2009) "Reciprocal rank fusion outperforms condorcet and individual rank learning methods"
"""

from __future__ import annotations

from typing import Dict, List


def reciprocal_rank_fusion(
    results_list: List[List[Dict]],
    k: int = 60,
    id_field: str = "_id",
) -> List[Dict]:
    """
    Merge nhiều ranked list dùng Reciprocal Rank Fusion.

    Args:
        results_list: Danh sách các ranked list, mỗi list chứa các dict có '_id' và 'combined_information'.
                      Ví dụ: [vector_results, bm25_results]
        k:            Hằng số RRF (mặc định 60 theo paper gốc).
        id_field:     Tên field dùng làm key để identify document.

    Returns:
        List[Dict]: Danh sách document đã merge, sắp xếp theo RRF score giảm dần.
                    Mỗi dict có thêm field "rrf_score".
    """
    # Tính RRF score cho mỗi document
    rrf_scores: Dict[str, float] = {}
    doc_store: Dict[str, Dict] = {}     # lưu nội dung document theo id

    for ranked_list in results_list:
        for rank, doc in enumerate(ranked_list, start=1):
            doc_id = str(doc[id_field])
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            # Lưu document (lần đầu gặp)
            if doc_id not in doc_store:
                doc_store[doc_id] = doc

    # Sắp xếp theo RRF score giảm dần
    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    merged = []
    for doc_id in sorted_ids:
        doc = dict(doc_store[doc_id])       # copy để không mutate original
        doc["rrf_score"] = rrf_scores[doc_id]
        doc["score"] = rrf_scores[doc_id]   # override score = rrf_score để tương thích pipeline
        merged.append(doc)

    return merged
