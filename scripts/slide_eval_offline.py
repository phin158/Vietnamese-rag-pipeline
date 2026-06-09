#!/usr/bin/env python3
import json
import random
import os
import sys

# Ensure project root in python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llms.llms import LLMs
from embeddings import SentenceTransformerEmbedding, EmbeddingConfig
from rag.core import RAG
from re_rank import Reranker
from evaluation.evaluator import RAGEvaluator

def clean_passage(combined_info: str) -> str:
    import re
    match = re.search(r'(?:^|,\s*)content:\s*(.+?)(?:,\s*source:|,\s*doc_hash:|$)', combined_info, re.DOTALL)
    if match:
        return match.group(1).strip()
    return combined_info

def main():
    print("=" * 60)
    print("🚀 Đang khởi tạo mô hình AI (offline)...")
    print("=" * 60)
    
    # Init modules
    llm = LLMs(type="offline", model_version="qwen2.5:3b", model_name="qwen2.5", engine="ollama", base_url="http://localhost:11434")
    emb = SentenceTransformerEmbedding(config=EmbeddingConfig(name="Alibaba-NLP/gte-multilingual-base"))
    rag = RAG(type="chromadb", embeddingName="Alibaba-NLP/gte-multilingual-base", llm=llm)
    reranker = Reranker(model_name="Alibaba-NLP/gte-multilingual-reranker-base")
    evaluator = RAGEvaluator(embedding_model=emb, llm=llm)
    
    # Read dataset
    viquad_path = os.path.join(os.path.dirname(__file__), "../data/processed/viquad_eval_qa.json")
    with open(viquad_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    random.seed(42)
    samples = random.sample(data, 10)
    
    print("\n" + "=" * 60)
    print("🚀 Bắt đầu đánh giá thực nghiệm (Bypass Router)")
    print("=" * 60)
    
    all_metrics = {
        "recall_at_5": [],
        "ndcg_at_5": [],
        "context_recall": [],
        "faithfulness": [],
        "answer_relevancy": []
    }
    
    for i, sample in enumerate(samples, 1):
        question = sample["question"]
        reference = sample["answer"]
        gold_hash = sample["doc_hash"]
        
        print(f"[{i}/10] Câu hỏi: {question[:50]}...")
        
        # 1. Retrieval
        raw_results = rag.hybrid_search(question, limit=15)
        if not raw_results:
            raw_results = []
            
        passage_to_id = {}
        passages = []
        for r in raw_results:
            text = clean_passage(r['combined_information'])
            passages.append(text)
            passage_to_id[text] = r.get('_id', r.get('id', 'unknown_id'))
            
        # 2. Rerank
        scores, ranked_passages = reranker(question, passages)
        top_passages = ranked_passages[:3] if ranked_passages else []
        
        source_information = "\n".join(f"- {p}" for p in top_passages)
        
        retrieved_contexts = []
        gold_chunk_ids = []
        for p in top_passages:
            c_id = passage_to_id.get(p, "unknown_id")
            retrieved_contexts.append({
                "chunk_id": c_id,
                "text": p
            })
            if gold_hash in c_id:
                gold_chunk_ids.append(c_id)
                
        if not gold_chunk_ids:
            gold_chunk_ids = [f"doc_{gold_hash}_chunk_0"]
            
        # 3. LLM Generation
        if not top_passages or (scores and scores[0] < 0.3):
            answer = "Không đủ thông tin trong ngữ cảnh."
        else:
            combined_information = f"""Bạn là trợ lý AI trả lời câu hỏi dựa trên ngữ cảnh. BẮT BUỘC trả lời bằng TIẾNG VIỆT.
Ngữ cảnh:
{source_information}
Câu hỏi: {question}
Yêu cầu:
- CHỈ sử dụng thông tin có trong ngữ cảnh. Không tự bịa thêm thông tin.
- Trả lời ngắn gọn, trực tiếp.
- Nếu ngữ cảnh không có thông tin để trả lời câu hỏi, hãy trả lời đúng câu: "Không đủ thông tin trong ngữ cảnh."
Đáp án:"""
            res = rag.generate_content([{"role": "user", "content": combined_information}])
            # postprocess
            res = res.strip().strip('"').strip("'").split("\n")[0].strip()
            answer = res
            
        # 4. Evaluate
        metrics = evaluator.evaluate(
            question=question,
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            gold_chunk_ids=gold_chunk_ids,
            reference_answer=reference
        )
        
        print(f"  ✅ R@5: {metrics.get('recall_at_5', 0):.2f} | C-Recall: {metrics.get('context_recall', 0):.2f} | Faith: {metrics.get('faithfulness', 0):.2f} | Relevancy: {metrics.get('answer_relevancy', 0):.2f}")
        
        for k in all_metrics:
            if k in metrics:
                all_metrics[k].append(metrics[k])
                
    print("\n" + "=" * 60)
    print("📊 KẾT QUẢ ĐÁNH GIÁ TỔNG HỢP (TRUNG BÌNH)")
    print("=" * 60)
    for k, v in all_metrics.items():
        if v:
            avg = sum(v) / len(v)
            print(f"  - {k:20s}: {avg:.4f} ({avg*100:.1f}%)")
    print("=" * 60)

if __name__ == "__main__":
    main()
