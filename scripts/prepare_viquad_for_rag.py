import json
import os
import hashlib

os.makedirs("data/processed", exist_ok=True)

INPUT_PATH = "data/raw/uit_viquad2_train.json"
OUTPUT_DOCS = "data/processed/viquad_rag_docs.json"
OUTPUT_QA = "data/processed/viquad_eval_qa.json"

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    rows = json.load(f)

docs = []
eval_qa = []

seen = set()

for row in rows:
    if row.get("is_impossible", False):
        continue

    title = (row.get("title") or "").strip()
    context = (row.get("context") or "").strip()
    question = (row.get("question") or "").strip()

    answers = row.get("answers", {})
    answer_texts = answers.get("text", []) if isinstance(answers, dict) else []

    if not context or not question:
        continue
    if not answer_texts:
        continue

    answer = answer_texts[0].strip()
    if not answer:
        continue

    # deduplicate theo title + context
    key = hashlib.md5(f"{title}|||{context}".encode("utf-8")).hexdigest()

    if key not in seen:
        seen.add(key)
        docs.append({
            "id": f"doc_{key}",
            "title": title if title else "Wikipedia Passage",
            "content": context,
            "metadata": {
                "source": "UIT-ViQuAD2.0",
                "title": title,
                "doc_hash": key
            }
        })

    eval_qa.append({
        "id": row.get("id"),
        "title": title,
        "question": question,
        "answer": answer,
        "doc_hash": key
    })

with open(OUTPUT_DOCS, "w", encoding="utf-8") as f:
    json.dump(docs, f, ensure_ascii=False, indent=2)

with open(OUTPUT_QA, "w", encoding="utf-8") as f:
    json.dump(eval_qa, f, ensure_ascii=False, indent=2)

print(f"Saved {len(docs)} unique docs to {OUTPUT_DOCS}")
print(f"Saved {len(eval_qa)} QA pairs to {OUTPUT_QA}")
print("Sample doc:", docs[0] if docs else "No docs")
print("Sample QA:", eval_qa[0] if eval_qa else "No QA")