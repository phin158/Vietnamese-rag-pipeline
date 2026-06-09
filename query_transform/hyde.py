"""
HyDE – Hypothetical Document Embeddings
Từ câu hỏi gốc, sinh một đoạn hypothetical answer/document ngắn.
Dùng đoạn giả định đó để search semantic (embed → vector search).
Sau đó lấy chunk thật từ hệ thống, KHÔNG dùng đoạn giả định làm context trả lời.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llms.llms import LLMs

logger = logging.getLogger(__name__)

HYDE_PROMPT_TEMPLATE = """Bạn là trợ lý AI chuyên tạo đoạn văn giả định.

Nhiệm vụ: Viết một đoạn văn ngắn (khoảng 80-120 từ) bằng tiếng Việt, giả định trả lời cho câu hỏi bên dưới.
Đoạn văn không cần chính xác, chỉ cần chứa các từ khóa và khái niệm liên quan đến câu hỏi.
Chỉ trả về đoạn văn, không thêm tiêu đề hay giải thích.

Câu hỏi: {query}

Đoạn văn giả định:"""


def generate_hypothetical_document(query: str, llm: "LLMs") -> str:
    """
    Sinh đoạn hypothetical document từ câu hỏi gốc.

    Đoạn này CHỈ dùng để embed và search, KHÔNG được dùng làm context
    cho câu trả lời cuối cùng.

    Args:
        query: Câu hỏi gốc.
        llm:   Instance LLMs đã khởi tạo.

    Returns:
        str: Đoạn hypothetical document. Nếu LLM lỗi → trả về query gốc.
    """
    try:
        prompt = HYDE_PROMPT_TEMPLATE.format(query=query)
        messages = [{"role": "user", "content": prompt}]
        hypothetical_doc = llm.generate_content(messages)

        # Làm sạch output
        hypothetical_doc = hypothetical_doc.strip().strip('"').strip("'")

        if not hypothetical_doc or len(hypothetical_doc) < 20:
            logger.warning("HyDE returned too short result, falling back to original query.")
            return query

        logger.info(f"HyDE generated hypothetical document ({len(hypothetical_doc)} chars) for: '{query[:50]}...'")
        return hypothetical_doc

    except Exception as e:
        logger.warning(f"HyDE generation failed ({e}), falling back to original query.")
        return query
