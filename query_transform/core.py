"""
Query Transform Core — Dispatcher trung tâm
Hỗ trợ 3 mode: none, multi_query, hyde.
Mode "rewrite" đã bị loại bỏ.
Nếu mode=none thì query đi thẳng vào retrieval, không qua bất kỳ LLM nào.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, TYPE_CHECKING

from query_transform.multi_query import generate_multi_queries
from query_transform.hyde import generate_hypothetical_document

if TYPE_CHECKING:
    from llms.llms import LLMs

logger = logging.getLogger(__name__)

# Mode hợp lệ: rewrite đã bị loại bỏ
VALID_MODES = ("none", "multi_query", "hyde")


@dataclass
class QueryTransformResult:
    """Kết quả của quá trình query transformation."""
    original_query: str
    transformed_queries: List[str]
    mode: str
    hypothetical_document: Optional[str] = None  # Chỉ dùng cho mode=hyde


class QueryTransformer:
    """
    Dispatcher đơn giản cho query transformation.

    Mode:
        none        → query gốc đi thẳng vào retrieval (DEFAULT, không gọi LLM)
        multi_query → sinh 3 câu hỏi biến thể (tùy chọn)
        hyde        → sinh hypothetical document (tùy chọn)
    """

    def transform(
        self,
        query: str,
        mode: str = "none",
        llm: Optional["LLMs"] = None,
        n_queries: int = 3,
    ) -> QueryTransformResult:
        """
        Transform query theo mode.

        Nếu mode=none: KHÔNG gọi LLM, trả về query gốc ngay lập tức.
        Nếu LLM không có: fallback về none dù mode là gì.
        """
        mode = mode.lower().strip()
        if mode not in VALID_MODES:
            logger.warning(f"Invalid mode '{mode}', falling back to 'none'.")
            mode = "none"

        logger.info(f"Query transform | mode={mode} | query='{query}'")

        # mode=none: tuyệt đối không gọi bất kỳ LLM hay rewriter nào
        if mode == "none":
            return QueryTransformResult(
                original_query=query,
                transformed_queries=[query],
                mode="none",
            )

        # Kiểm tra LLM
        if llm is None:
            logger.warning("LLM not available, falling back to mode=none.")
            return QueryTransformResult(
                original_query=query,
                transformed_queries=[query],
                mode="none",
            )

        try:
            if mode == "multi_query":
                queries = generate_multi_queries(query, llm, n_queries=n_queries)
                logger.info(f"Multi-query generated: {queries}")
                return QueryTransformResult(
                    original_query=query,
                    transformed_queries=queries,
                    mode="multi_query",
                )

            elif mode == "hyde":
                hyde_doc = generate_hypothetical_document(query, llm)
                logger.info(f"HyDE doc generated (length={len(hyde_doc)})")
                return QueryTransformResult(
                    original_query=query,
                    transformed_queries=[hyde_doc],
                    mode="hyde",
                    hypothetical_document=hyde_doc,
                )

        except Exception as e:
            logger.error(f"Query transformation failed ({e}), fallback to none.")
            return QueryTransformResult(
                original_query=query,
                transformed_queries=[query],
                mode="none",
            )
