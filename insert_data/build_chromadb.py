"""
build_chromadb.py – Nâng cấp với Smart Chunking
Thay vì embed nguyên 1 row CSV thành 1 document,
dùng SmartChunker để chia text thành nhiều chunk nhỏ có nghĩa.
Mỗi chunk = 1 document trong ChromaDB, metadata lưu source_id để trace back.
"""

import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
import argparse
import os
import sys
import uuid

# Đảm bảo project root trong Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunking import SmartChunker, ChunkingConfig


class DataNotFoundError(Exception):
    def __init__(self):
        super().__init__("Please make sure you have valid CSV file")


def csv_exists(file_name: str) -> bool:
    if not file_name.endswith(".csv"):
        raise ValueError("Filename must end with .csv")
    return os.path.isfile(file_name)


def load_csv_to_chromadb(
    csv_path: str,
    persist_dir: str = "./chroma_db",
    model_name: str = "Alibaba-NLP/gte-multilingual-base",
    chunking_strategy: str = "semantic",
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    semantic_threshold: float = 0.75,
):
    """
    Load CSV, chunk từng document bằng SmartChunker, embed và lưu vào ChromaDB.

    Args:
        csv_path:            Đường dẫn file CSV.
        persist_dir:         Thư mục lưu ChromaDB.
        model_name:          Tên model SentenceTransformer để embed.
        chunking_strategy:   Chiến lược chunking: "fixed" | "recursive" | "semantic".
        chunk_size:          Số ký tự tối đa mỗi chunk (fixed/recursive).
        chunk_overlap:       Số ký tự overlap (fixed/recursive).
        semantic_threshold:  Ngưỡng cosine similarity để tách chunk (semantic).
    """
    # Load CSV
    if csv_exists(file_name=csv_path):
        df = pd.read_csv(csv_path)
    else:
        raise DataNotFoundError

    # Nếu file cũ đã có cột này thì bỏ đi để tạo lại
    if "combined_information" in df.columns:
        df = df.drop(columns=["combined_information"])

    # Ghép toàn bộ cột thành text để chunk + embed
    df["combined_information"] = df.apply(
        lambda row: ", ".join(f"{col}: {row[col]}" for col in df.columns),
        axis=1
    )

    # Load embedding model
    print(f"🔄 Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name, trust_remote_code=True)

    # Setup SmartChunker
    config = ChunkingConfig(
        strategy=chunking_strategy,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        semantic_threshold=semantic_threshold,
        min_chunk_chars=50,
    )
    chunker = SmartChunker(config)
    print(f"🔪 Chunking strategy: {chunking_strategy}")

    # Connect to ChromaDB
    client = chromadb.PersistentClient(path=persist_dir)
    collection_name = model_name.split("/")[-1] if "/" in model_name else model_name
    collection = client.get_or_create_collection(name=collection_name)

    total_chunks = 0
    total_rows = len(df)

    for idx, row in df.iterrows():
        source_id = str(row.get("_id", idx))
        full_text = row["combined_information"]

        # Chunk document
        if chunking_strategy == "semantic":
            chunks = chunker.chunk(full_text, embedding_model=model)
        else:
            chunks = chunker.chunk(full_text)

        # Nếu không có chunk nào (text quá ngắn), dùng nguyên text
        if not chunks:
            chunks = [full_text]

        # Tạo metadata từ toàn bộ cột (trừ combined_information)
        base_metadata = {
            col: str(row[col])
            for col in df.columns
            if col != "combined_information"
        }
        base_metadata["source_id"] = source_id
        base_metadata["total_chunks"] = len(chunks)

        # Embed và add từng chunk vào ChromaDB
        for chunk_idx, chunk_text in enumerate(chunks):
            chunk_id = f"{source_id}_chunk_{chunk_idx}"
            embedding = model.encode(chunk_text).tolist()

            chunk_metadata = dict(base_metadata)
            chunk_metadata["chunk_index"] = chunk_idx
            chunk_metadata["chunk_strategy"] = chunking_strategy

            collection.add(
                ids=[chunk_id],
                documents=[chunk_text],
                embeddings=[embedding],
                metadatas=[chunk_metadata],
            )
            total_chunks += 1

        if (idx + 1) % 50 == 0 or (idx + 1) == total_rows:
            print(f"  Processed {idx + 1}/{total_rows} rows → {total_chunks} chunks so far...")

    print(f"\n✅ Done! {total_rows} rows → {total_chunks} chunks added to collection '{collection_name}'.")
    print(f"   Average chunks per document: {total_chunks / total_rows:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Arguments to embedding csv data to chromadb vector store with Smart Chunking"
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="Declare CSV data file to embedding."
    )
    parser.add_argument(
        "--persist_dir",
        type=str,
        default="./chroma_db",
        help="Default directory to store chromadb vector store."
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Alibaba-NLP/gte-multilingual-base",
        help="Choose model to embedding."
    )
    parser.add_argument(
        "--chunking_strategy",
        type=str,
        default="semantic",
        choices=["fixed", "recursive", "semantic"],
        help="Chunking strategy: fixed | recursive | semantic (default: semantic)"
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Max characters per chunk for fixed/recursive strategy."
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=64,
        help="Overlap characters between chunks for fixed/recursive strategy."
    )
    parser.add_argument(
        "--semantic_threshold",
        type=float,
        default=0.75,
        help="Cosine similarity threshold for semantic chunking (default: 0.75)."
    )

    args = parser.parse_args()
    load_csv_to_chromadb(
        csv_path=args.csv_path,
        persist_dir=args.persist_dir,
        model_name=args.model_name,
        chunking_strategy=args.chunking_strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        semantic_threshold=args.semantic_threshold,
    )