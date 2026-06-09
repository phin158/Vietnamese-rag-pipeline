"""
Multi-Query Generator
Từ một câu hỏi gốc, sinh 3–5 biến thể truy vấn khác nhau.
Mỗi biến thể sẽ được dùng để retrieval riêng, sau đó gộp bằng RRF.
"""

from __future__ import annotations

import logging
import re
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from llms.llms import LLMs

logger = logging.getLogger(__name__)

MULTI_QUERY_PROMPT_TEMPLATE = """Bạn là trợ lý AI chuyên tạo biến thể câu hỏi để tìm kiếm thông tin.

Nhiệm vụ: Từ câu hỏi gốc, tạo ra {n_queries} câu hỏi khác nhau nhưng cùng ý nghĩa.
Yêu cầu BẮT BUỘC:
1. CHỈ sử dụng TIẾNG VIỆT. KHÔNG sử dụng tiếng Trung, tiếng Anh hay ngôn ngữ khác.
2. CHỈ ĐƯỢC diễn đạt lại (paraphrase) câu hỏi gốc.
3. KHÔNG ĐƯỢC tự ý thay đổi ý nghĩa, KHÔNG thay đổi đối tượng (entity) hoặc quan hệ (relation) được hỏi. (Ví dụ: nếu hỏi "con" thì không được tự ý đổi thành "con trai" hay "con gái").
4. Mỗi câu hỏi trên một dòng riêng. Không đánh số. Không thêm giải thích.

Câu hỏi gốc: {query}

Các biến thể (Chỉ Tiếng Việt, giữ nguyên ý nghĩa và quan hệ):"""


def generate_multi_queries(query: str, llm: "LLMs", n_queries: int = 3) -> List[str]:
    """
    Sinh nhiều biến thể truy vấn từ câu hỏi gốc.

    Args:
        query:     Câu hỏi gốc.
        llm:       Instance LLMs đã khởi tạo.
        n_queries: Số biến thể cần sinh (mặc định 3).

    Returns:
        List[str]: Danh sách biến thể (luôn bao gồm query gốc ở đầu).
                   Nếu LLM lỗi → trả về [query].
    """
    try:
        prompt = MULTI_QUERY_PROMPT_TEMPLATE.format(query=query, n_queries=n_queries)
        messages = [{"role": "user", "content": prompt}]
        raw_output = llm.generate_content(messages)

        # Parse: mỗi dòng là 1 biến thể
        lines = raw_output.strip().split("\n")
        queries = []
        cjk_pattern = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf]')
        
        for line in lines:
            line = line.strip()
            # Bỏ các prefix đánh số: "1. ", "- ", "1) ", v.v.
            line = re.sub(r"^[\d]+[.)]\s*", "", line)
            line = re.sub(r"^[-•]\s*", "", line)
            line = line.strip().strip('"').strip("'")
            
            # Lọc bỏ dòng quá ngắn hoặc chứa ký tự tiếng Trung
            if line and len(line) > 5 and not cjk_pattern.search(line):
                queries.append(line)

        if not queries:
            logger.warning("Multi-query generator returned no valid queries, falling back to original.")
            return [query]

        # Luôn bao gồm query gốc ở đầu để đảm bảo không bỏ sót
        if query not in queries:
            queries.insert(0, query)

        # Giới hạn số biến thể
        queries = queries[:n_queries + 1]

        logger.info(f"Multi-query generated {len(queries)} queries from: '{query}'")
        return queries

    except Exception as e:
        logger.warning(f"Multi-query generation failed ({e}), falling back to original query.")
        return [query]
