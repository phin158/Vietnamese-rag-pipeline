import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from insert_data.build_chromadb import load_csv_to_chromadb

CSV_PATH = "data/processed/viquad_for_repo.csv"
PERSIST_DIR = "./chroma_db"
MODEL_NAME = "Alibaba-NLP/gte-multilingual-base"

load_csv_to_chromadb(
    csv_path=CSV_PATH,
    persist_dir=PERSIST_DIR,
    model_name=MODEL_NAME
)