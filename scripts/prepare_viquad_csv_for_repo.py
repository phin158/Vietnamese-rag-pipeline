import json
import os
import pandas as pd

INPUT_PATH = "data/processed/viquad_rag_docs.json"
OUTPUT_PATH = "data/processed/viquad_for_repo.csv"

os.makedirs("data/processed", exist_ok=True)

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    docs = json.load(f)

rows = []
for doc in docs:
    metadata = doc.get("metadata", {}) or {}

    rows.append({
        "_id": doc["id"],
        "title": doc.get("title", ""),
        "content": doc.get("content", ""),
        "source": metadata.get("source", ""),
        "doc_hash": metadata.get("doc_hash", "")
    })

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print(f"Saved {len(df)} rows to {OUTPUT_PATH}")
print("Columns:", df.columns.tolist())
print(df.head(3).to_dict(orient="records"))