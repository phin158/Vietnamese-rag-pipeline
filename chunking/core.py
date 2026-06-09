"""
Smart Chunking Module
Cung cấp 3 chiến lược chunking cho RAG pipeline:
  1. Fixed-size chunking  – chia theo số ký tự + overlap
  2. Recursive chunking   – chia theo paragraph → sentence → word (document-aware)
  3. Semantic chunking    – nhóm câu theo embedding cosine similarity (recommended)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class ChunkingConfig:
    strategy: str = "recursive"          # "fixed" | "recursive" | "semantic"
    chunk_size: int = 512                # số ký tự tối đa mỗi chunk (fixed/recursive)
    chunk_overlap: int = 64              # số ký tự overlap giữa các chunk (fixed/recursive)
    semantic_threshold: float = 0.75    # ngưỡng cosine similarity để tách chunk mới (semantic)
    min_chunk_chars: int = 50           # chunk ngắn hơn thế này sẽ bị merge vào chunk trước


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Tính cosine similarity giữa hai vector."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def _split_into_sentences(text: str) -> List[str]:
    """Tách văn bản thành danh sách câu (hỗ trợ tiếng Việt)."""
    # Tách theo dấu câu kết thúc, giữ lại dấu câu
    sentences = re.split(r'(?<=[.!?…])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


# ---------------------------------------------------------------------------
# SmartChunker
# ---------------------------------------------------------------------------

class SmartChunker:
    """
    Module chunking thông minh hỗ trợ 3 chiến lược.

    Cách dùng:
        config = ChunkingConfig(strategy="semantic", semantic_threshold=0.75)
        chunker = SmartChunker(config)
        chunks = chunker.chunk(text, embedding_model=my_model)
    """

    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or ChunkingConfig()

    # ------------------------------------------------------------------
    # Public entry-point
    # ------------------------------------------------------------------

    def chunk(self, text: str, embedding_model=None) -> List[str]:
        """
        Chia text thành danh sách chunk dựa trên chiến lược được cấu hình.

        Args:
            text:            Văn bản cần chia.
            embedding_model: Model embedding (chỉ cần với strategy="semantic").

        Returns:
            List[str]: danh sách các chunk.
        """
        if not text or not text.strip():
            return []

        strategy = self.config.strategy.lower()

        if strategy == "fixed":
            return self._chunk_fixed(text)
        elif strategy == "recursive":
            return self._chunk_recursive(text)
        elif strategy == "semantic":
            if embedding_model is None:
                # fallback sang recursive nếu không có model
                return self._chunk_recursive(text)
            return self._chunk_semantic(text, embedding_model)
        else:
            raise ValueError(f"Unknown chunking strategy: '{strategy}'. "
                             f"Choose from: 'fixed', 'recursive', 'semantic'.")

    # ------------------------------------------------------------------
    # Strategy 1: Fixed-size chunking
    # ------------------------------------------------------------------

    def _chunk_fixed(self, text: str) -> List[str]:
        """
        Chia text thành các chunk cố định theo số ký tự với overlap.
        Đơn giản, nhanh, nhưng có thể cắt đứt giữa câu.
        """

        size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        chunks = []
        start = 0

        while start < len(text):
            end = min(start + size, len(text))
            chunk = text[start:end].strip()
            if len(chunk) >= self.config.min_chunk_chars:
                chunks.append(chunk)
            start += size - overlap

        return chunks

    # ------------------------------------------------------------------
    # Strategy 2: Recursive chunking (document-aware)
    # ------------------------------------------------------------------

    def _chunk_recursive(self, text: str) -> List[str]:
        """
        Chia theo hierarchy: paragraph → sentence → word.
        Tôn trọng ranh giới tự nhiên của văn bản.
        """
        separators = ["\n\n", "\n", ". ", "! ", "? ", " "]
        return self._split_recursive(text, separators)

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Đệ quy chia text bằng separator ưu tiên."""
        size = self.config.chunk_size
        overlap = self.config.chunk_overlap

        if len(text) <= size:
            stripped = text.strip()
            if len(stripped) >= self.config.min_chunk_chars:
                return [stripped]
            return []

        # Chọn separator đầu tiên tồn tại trong text
        separator = " "
        for sep in separators:
            if sep in text:
                separator = sep
                break

        parts = text.split(separator)
        chunks: List[str] = []
        current = ""

        for part in parts:
            candidate = (current + separator + part).strip() if current else part.strip()
            if len(candidate) <= size:
                current = candidate
            else:
                # Flush current
                if current.strip() and len(current.strip()) >= self.config.min_chunk_chars:
                    chunks.append(current.strip())

                # Nếu part quá dài → đệ quy với separator nhỏ hơn
                if len(part) > size:
                    next_seps = separators[separators.index(separator) + 1:] if separator in separators else []
                    if next_seps:
                        sub_chunks = self._split_recursive(part, next_seps)
                        chunks.extend(sub_chunks)
                        current = ""
                    else:
                        # Không còn separator → dùng fixed-size
                        fixed = self._chunk_fixed(part)
                        chunks.extend(fixed)
                        current = ""
                else:
                    # overlap: giữ lại phần cuối của chunk trước
                    if overlap > 0 and current:
                        current = current[-overlap:].strip() + " " + part.strip()
                    else:
                        current = part.strip()

        # Flush phần còn lại
        if current.strip() and len(current.strip()) >= self.config.min_chunk_chars:
            chunks.append(current.strip())

        return chunks

    # ------------------------------------------------------------------
    # Strategy 3: Semantic chunking
    # ------------------------------------------------------------------

    def _chunk_semantic(self, text: str, embedding_model) -> List[str]:
        """
        Nhóm các câu liên tiếp có cosine similarity cao vào cùng một chunk.
        Khi similarity giảm xuống dưới threshold → tạo chunk mới.

        Đây là chiến lược được khuyến nghị cho RAG vì tạo ra các chunk
        có nghĩa ngữ nghĩa hoàn chỉnh.
        """
        sentences = _split_into_sentences(text)
        if not sentences:
            return []

        # Encode tất cả câu một lần (batch) để tối ưu tốc độ
        try:
            embeddings = embedding_model.encode(sentences)
        except Exception:
            # fallback: encode từng câu
            embeddings = [embedding_model.encode(s) for s in sentences]

        chunks: List[str] = []
        current_sentences: List[str] = [sentences[0]]
        current_embed = np.array(embeddings[0])

        for i in range(1, len(sentences)):
            sent = sentences[i]
            sent_embed = np.array(embeddings[i])

            sim = _cosine_similarity(current_embed, sent_embed)

            # Kiểm tra thêm: nếu chunk hiện tại quá dài thì cũng tách
            current_text = " ".join(current_sentences)
            too_long = len(current_text) > self.config.chunk_size

            if sim >= self.config.semantic_threshold and not too_long:
                # Câu này ngữ nghĩa gần → thêm vào chunk hiện tại
                current_sentences.append(sent)
                # Cập nhật embedding bằng mean của tất cả câu trong chunk
                current_embed = np.mean(
                    [np.array(embeddings[j]) for j in range(i - len(current_sentences) + 1, i + 1)],
                    axis=0
                )
            else:
                # Similarity thấp hoặc quá dài → flush và bắt đầu chunk mới
                chunk_text = " ".join(current_sentences).strip()
                if len(chunk_text) >= self.config.min_chunk_chars:
                    chunks.append(chunk_text)

                current_sentences = [sent]
                current_embed = sent_embed

        # Flush chunk cuối
        if current_sentences:
            chunk_text = " ".join(current_sentences).strip()
            if len(chunk_text) >= self.config.min_chunk_chars:
                chunks.append(chunk_text)

        return chunks
