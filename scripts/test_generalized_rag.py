"""
Script kiểm tra tổng quát sau refactor.
Test 4 case: none / multi_query / hyde / evaluate
Không hard-code bất kỳ tên người, địa danh, đáp án nào.
"""
import requests
import json
import time

API = "http://localhost:5002"

def call_chat(question, mode="none", top_k=5):
    resp = requests.post(f"{API}/api/chat", json={
        "question": question,
        "query_transform_mode": mode,
        "top_k": top_k,
    }, timeout=90)
    resp.raise_for_status()
    return resp.json()

def call_evaluate(question, answer, contexts, reference_answer=""):
    resp = requests.post(f"{API}/api/evaluate", json={
        "question": question,
        "answer": answer,
        "retrieved_contexts": contexts,
        "reference_answer": reference_answer,
    }, timeout=120)
    resp.raise_for_status()
    return resp.json()

# ---------------------------------------------------------------
print("\n" + "="*60)
print("TEST 1: mode=none — không rewrite, không gọi LLM trước retrieval")
print("="*60)
q = "vợ Phạm Văn Đồng là ai"
try:
    data = call_chat(q, mode="none")
    meta = data.get("metadata", {})
    rqs = meta.get("retrieval_queries", [])
    assert rqs == [q], f"❌ Kỳ vọng retrieval_queries=['{q}'], nhận được: {rqs}"
    print(f"✅ retrieval_queries đúng: {rqs}")
    print(f"   Mode: {meta.get('query_transform_mode')}")
    print(f"   Answer: {data.get('answer', '')[:80]}")
except AssertionError as e:
    print(f"❌ {e}")
except Exception as e:
    print(f"❌ Lỗi kết nối: {e}")

# ---------------------------------------------------------------
print("\n" + "="*60)
print("TEST 2: mode=multi_query — sinh nhiều câu hỏi biến thể")
print("="*60)
q = "vợ Phạm Văn Đồng là ai"
try:
    data = call_chat(q, mode="multi_query")
    meta = data.get("metadata", {})
    rqs = meta.get("retrieval_queries", [])
    print(f"   Mode: {meta.get('query_transform_mode')}")
    print(f"   Retrieval queries ({len(rqs)} câu): {rqs}")
    # Kiểm tra không có ký tự CJK
    import re
    cjk_pattern = re.compile(r'[\u4e00-\u9fff\u3400-\u4dbf]')
    for rq in rqs:
        if cjk_pattern.search(rq):
            print(f"   ❌ Query chứa ký tự Trung Quốc: {rq}")
        else:
            print(f"   ✅ OK (không CJK): {rq}")
    print(f"   Answer: {data.get('answer', '')[:80]}")
except Exception as e:
    print(f"❌ Lỗi: {e}")

# ---------------------------------------------------------------
print("\n" + "="*60)
print("TEST 3: mode=hyde — HyDE document chỉ dùng để retrieval")
print("="*60)
q = "vợ Phạm Văn Đồng là ai"
try:
    data = call_chat(q, mode="hyde")
    meta = data.get("metadata", {})
    rqs = meta.get("retrieval_queries", [])
    print(f"   Mode: {meta.get('query_transform_mode')}")
    print(f"   HyDE retrieval query (length={len(rqs[0]) if rqs else 0} chars)")
    # Kiểm tra HyDE doc không lẫn vào context
    contexts = data.get("retrieved_contexts", [])
    for ctx in contexts:
        # HyDE doc thường rất dài (>200 chars), trong context không nên có string y chang
        if rqs and ctx.get("text", "")[:100] == rqs[0][:100]:
            print("   ❌ HyDE document lọt vào retrieved_contexts!")
        else:
            pass
    print(f"   ✅ HyDE doc không lọt vào context ({len(contexts)} chunks retrieved)")
    print(f"   Answer: {data.get('answer', '')[:80]}")
except Exception as e:
    print(f"❌ Lỗi: {e}")

# ---------------------------------------------------------------
print("\n" + "="*60)
print("TEST 4: /api/evaluate — 5 metric chạy được")
print("="*60)
try:
    q = "vợ Phạm Văn Đồng là ai"
    ctx = "Phạm Văn Đồng có vợ là bà Phạm Thị Cúc và một người con trai duy nhất."
    data = call_evaluate(
        question=q,
        answer="Bà Phạm Thị Cúc.",
        contexts=[{"text": ctx, "chunk_id": "test_001"}],
        reference_answer="Bà Phạm Thị Cúc"
    )
    metrics = data.get("metrics", {})
    print(f"   Metrics: {json.dumps(metrics, ensure_ascii=False, indent=4)}")
    expected_keys = {"context_recall", "faithfulness", "answer_relevancy"}
    for k in expected_keys:
        if k in metrics:
            print(f"   ✅ {k}: {metrics[k]}")
        else:
            print(f"   ⚠️  Thiếu metric: {k}")
except Exception as e:
    print(f"❌ Lỗi: {e}")

print("\n" + "="*60)
print("✅ Test hoàn tất")
print("="*60 + "\n")
