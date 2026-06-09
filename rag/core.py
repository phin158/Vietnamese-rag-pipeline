import pymongo
import google.generativeai as genai
from IPython.display import Markdown
import textwrap
from embeddings import SentenceTransformerEmbedding, EmbeddingConfig
from typing import Optional, Literal, List, Dict
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Distance, VectorParams
from qdrant_client import models, QdrantClient
import chromadb
from hybrid_search import HybridSearch


class RAG():
    def __init__(self, 
            llm,
            type: Literal['chromadb','mongodb', 'qdrant'],
            mongodbUri: Optional[str] = None,
            qdrant_api: Optional[str] = None,
            qdrant_url: Optional[str] = None,
            dbName: Optional[str] = None,
            dbCollection: Optional[str] = None,
            embeddingName: str ='Alibaba-NLP/gte-multilingual-base',
        ):
        self.type = type
        if self.type == 'mongodb':
            self.client = pymongo.MongoClient(mongodbUri)
            self.db = self.client[dbName] 
            self.collection = self.db[dbCollection]
        elif self.type == 'qdrant':
            self.qdrant_api = qdrant_api
            self.qdrant_url = qdrant_url
            self.qdrant_collection = embeddingName.split('/')[-1]
            self.client = QdrantClient(
                            url=self.qdrant_url,
                            api_key=self.qdrant_api
                            )
        else:
            self.type = 'chromadb'
            self.client = chromadb.PersistentClient(path="./chroma_db")
            self.chromadb_collection_name = embeddingName.split('/')[-1] 
            if self._collection_exists:
                self.chromadb_collection = self.client.get_collection(name=self.chromadb_collection_name)


        self.embedding_model = SentenceTransformerEmbedding(
            EmbeddingConfig(name=embeddingName)
        )
        self.llm = llm

        # --- Hybrid Search Setup ---
        # Khởi tạo HybridSearch với vector_search_fn trỏ tới vector_search của chính RAG
        self._hybrid_search = HybridSearch(
            vector_search_fn=self.vector_search,
            bm25_index_path="./chroma_db/bm25_index.pkl",
        )

    def get_embedding(self, text):
        if not text.strip():
            return []

        embedding = self.embedding_model.encode(text)
        return embedding.tolist()

    def _collection_exists(self):           
        """
        Check if collection is exists (For qdrant or chromadb)
        """
        if self.type == "qdrant":
            try:
                collections = self.client.get_collections().collections
                collection_names = [col.name for col in collections]
                return self.qdrant_collection in collection_names
            except Exception as e:
                return False
        else:
            try:
                self.client.get_collection(name=self.chromadb_collection_name)
                return True
            except ValueError:
                return False

    def vector_search(
            self, 
            user_query: str, 
            limit: int = 4) -> List[Dict]:
        """
        Perform a vector search in the MongoDB collection or Qdrant collection based on the user query.

        Args:
        user_query (str): The user's query string.
        limit (int): Max number of results to return.

        Returns:
        list: A list of matching documents.
        """

        # Generate embedding for the user query
        query_embedding = self.get_embedding(user_query)

        if query_embedding is None:
            return "Invalid query or embedding generation failed."

        # Define the vector search pipeline
        if self.type == 'qdrant':
            if self._collection_exists:
                hits = self.client.search(
                    collection_name=self.qdrant_collection,
                    query_vector=self.embedding_model.encode(user_query).tolist(),
                    limit=limit
                )               
                results = []
                for hit in hits:
                    results.append({'_id': hit.payload['_id'], 'combined_information': hit.payload['combined_information'], 'score': hit.score})
                return results
            else: 
                print(f"Collection {self.qdrant_collection} does not exist")
                return []
        elif self.type == 'mongodb':
            vector_search_stage = {
                "$vectorSearch": {
                    "index": "vector_index",
                    "queryVector": query_embedding,
                    "path": "embedding",
                    "numCandidates": 400,
                    "limit": limit,
                }
            }

            unset_stage = {
                "$unset": "embedding" 
            }

            project_stage = {
                "$project": {
                    "_id": 1,  
                    "title": 1, 
                    # "product_specs": 1,
                    "color_options": 1,
                    "current_price": 1,
                    "product_promotion": 1,
                    "score": {
                        "$meta": "vectorSearchScore"
                    }
                }
            }

            pipeline = [vector_search_stage, unset_stage, project_stage]

            # Execute the search
            results = self.collection.aggregate(pipeline)
    
            return list(results)

        else:
            query_vector = self.embedding_model.encode(user_query).tolist()
    
            hits = self.chromadb_collection.query(
                query_embeddings=[query_vector],
                n_results=limit
            )
                
            results = []
            for i in range(len(hits['ids'][0])):
                distance = hits['distances'][0][i]
                simlarity = 1 - distance 

                result = {
                    "_id": hits['ids'][0][i],
                    "combined_information": hits['documents'][0][i],
                    "score": simlarity
                }
                results.append(result)
            return results

    def hybrid_search(self, user_query: str, limit: int = 4) -> List[Dict]:
        """
        Hybrid Search: kết hợp Vector Search + BM25 Keyword Search bằng Reciprocal Rank Fusion.

        Nếu BM25 index chưa được build, tự động fallback về vector search thuần.

        Args:
            user_query (str): Câu truy vấn của người dùng.
            limit (int): Số kết quả trả về.

        Returns:
            List[Dict]: Danh sách documents đã được RRF merge.
        """
        return self._hybrid_search.search(query=user_query, limit=limit)

    def build_bm25_from_chromadb(self) -> None:
        """
        Build BM25 index từ tất cả documents đang có trong ChromaDB collection.
        Thường gọi 1 lần sau khi insert data.
        """
        if self.type != 'chromadb':
            print("⚠️  build_bm25_from_chromadb() chỉ hỗ trợ ChromaDB.")
            return

        print("📦 Đang lấy toàn bộ documents từ ChromaDB để build BM25 index...")
        all_data = self.chromadb_collection.get(include=["documents"])
        ids = all_data["ids"]
        documents_text = all_data["documents"]

        documents = [
            {"_id": doc_id, "combined_information": text}
            for doc_id, text in zip(ids, documents_text)
        ]

        self._hybrid_search.build_bm25(documents)

    def generate_content(self, prompt):
        return self.llm.generate_content(prompt)

    def _to_markdown(text):
        text = text.replace('•', '  *')
        return Markdown(textwrap.indent(text, '> ', predicate=lambda _: True))
