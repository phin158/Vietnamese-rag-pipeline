#!/usr/bin/env python3
import json
import random
import requests
import time
import os

API_URL = "http://localhost:5002"

def main():
    print("=" * 60)
    print("🚀 Đánh giá thực nghiệm tập ViQuAD cho Slide Báo cáo")
    print("=" * 60)
    
    # Đọc dataset
    viquad_path = os.path.join(os.path.dirname(__file__), "../data/processed/viquad_eval_qa.json")
    if not os.path.exists(viquad_path):
        print(f"❌ Không tìm thấy file {viquad_path}")
        return
        
    with open(viquad_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    # Lấy ngẫu nhiên 10 mẫu để test nghiệm
    random.seed(42) # Cố định seed để ra số giống nhau
    samples = random.sample(data, 10)
    
    print(f"Đã load {len(data)} câu hỏi. Tiến hành đánh giá 10 câu ngẫu nhiên...\n")
    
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
        
        # 1. Gọi /api/chat để lấy answer và contexts
        try:
            chat_res = requests.post(
                f"{API_URL}/api/chat",
                json={"query": question},
                timeout=30
            )
            chat_data = chat_res.json()
        except Exception as e:
            print(f"  ❌ Lỗi gọi /api/chat: {e}")
            continue
            
        answer = chat_data.get("answer", "")
        retrieved = chat_data.get("retrieved_contexts", [])
        
        # 2. Chuẩn bị gold_chunk_ids (ChromaDB id thường có dạng doc_hash_chunk_x)
        # Để evaluate chính xác, ta tạo list gold chunk giả lập bằng cách khớp prefix
        gold_chunk_ids = []
        for ctx in retrieved:
            if gold_hash in ctx.get("chunk_id", ""):
                gold_chunk_ids.append(ctx["chunk_id"])
        
        # Nếu không có trong retrieved, giả định 1 id không tồn tại để bị chấm 0 recall
        if not gold_chunk_ids:
            gold_chunk_ids = [f"doc_{gold_hash}_chunk_0"]
            
        # 3. Gọi /api/evaluate
        payload = {
            "question": question,
            "answer": answer,
            "retrieved_contexts": retrieved,
            "gold_chunk_ids": gold_chunk_ids,
            "reference_answer": reference
        }
        
        try:
            eval_res = requests.post(
                f"{API_URL}/api/evaluate",
                json=payload,
                timeout=30
            )
            eval_data = eval_res.json()
            metrics = eval_data.get("metrics", {})
        except Exception as e:
            print(f"  ❌ Lỗi gọi /api/evaluate: {e}")
            continue
            
        print(f"  ✅ R@5: {metrics.get('recall_at_5', 0):.2f} | C-Recall: {metrics.get('context_recall', 0):.2f} | Faith: {metrics.get('faithfulness', 0):.2f} | Relevancy: {metrics.get('answer_relevancy', 0):.2f}")
        
        for k in all_metrics:
            if k in metrics:
                all_metrics[k].append(metrics[k])
                
        time.sleep(1) # Tránh quá tải
        
    # Tính trung bình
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
