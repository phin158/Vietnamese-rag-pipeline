"""
Helper functions cho evaluation metrics: Text normalization, tokenization, synonyms, keyword & semantic overlap.
"""

import re
import numpy as np
from typing import Set

# Danh sách từ đồng nghĩa / mapping giản lược cho RAG
SYNONYM_GROUPS = [
    {"hybrid", "hybrid search", "kết hợp", "kết hợp tìm kiếm", "bm25 vector", "bm25 và vector search"},
    {"bm25", "keyword search", "tìm kiếm từ khóa"},
    {"vector", "vector search", "semantic search", "tìm kiếm ngữ nghĩa"},
]


def normalize_text(text: str) -> str:
    """Lowercase và loại bỏ dấu câu (punctuation)."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s\u00C0-\u024F\u1E00-\u1EFF]', ' ', text)
    return text.strip()


def tokenize(text: str) -> Set[str]:
    """Tách từ đơn giản và loại bỏ token quá ngắn (< 2 ký tự)."""
    text = normalize_text(text)
    tokens = {t for t in text.split() if len(t) >= 2}
    return tokens


def expand_with_synonyms(tokens: Set[str], text: str) -> Set[str]:
    """
    Nếu trong text xuất hiện phrase thuộc synonym group, 
    thêm tất cả token của cả group đó vào tập token.
    """
    expanded = set(tokens)
    text_norm = normalize_text(text)
    
    for group in SYNONYM_GROUPS:
        for phrase in group:
            if phrase in text_norm:
                # Nếu match, add token của cả group
                for p in group:
                    expanded.update(tokenize(p))
                break
    return expanded


def keyword_overlap_score(text_a: str, text_b: str) -> float:
    """Tính tỷ lệ keyword của text_a xuất hiện trong text_b (kèm theo synonym expansion)."""
    if not text_a or not text_b:
        return 0.0

    tokens_a = tokenize(text_a)
    tokens_b = tokenize(text_b)
    
    tokens_a = expand_with_synonyms(tokens_a, text_a)
    tokens_b = expand_with_synonyms(tokens_b, text_b)
    
    if not tokens_a:
        return 0.0
        
    overlap = len(tokens_a & tokens_b)
    score = overlap / len(tokens_a)
    return max(0.0, min(1.0, score))


def cosine_similarity(text_a: str, text_b: str, embedding_model) -> float:
    """Tính cosine similarity giữa hai text bằng embedding_model."""
    if not text_a or not text_b or embedding_model is None:
        return 0.0
    try:
        embed_a = np.array(embedding_model.encode(text_a))
        embed_b = np.array(embedding_model.encode(text_b))
        
        norm_a = np.linalg.norm(embed_a)
        norm_b = np.linalg.norm(embed_b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
            
        sim = float(np.dot(embed_a, embed_b) / (norm_a * norm_b))
        return max(0.0, min(1.0, sim))
    except Exception:
        return 0.0


def semantic_similarity_score(text_a: str, text_b: str, embedding_model) -> float:
    """
    Tính độ tương đồng ngữ nghĩa. 
    Nếu có model thì tính theo embedding cosine similarity, 
    nếu không thì fallback lại keyword overlap.
    """
    if embedding_model is not None:
        return cosine_similarity(text_a, text_b, embedding_model)
    return keyword_overlap_score(text_a, text_b)
