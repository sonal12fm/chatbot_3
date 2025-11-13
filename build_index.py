# Orchestrator: load medquad, preprocess, build index
from medqa.ingest import load_medquad
from medqa.preprocess import preprocess_df
from medqa.embed_index import build_index
import os

def run_all():
    df = load_medquad('data/medquad/MedQuAD-master')  # path where download script extracts
    df = preprocess_df(df)
    os.makedirs('data', exist_ok=True)
    build_index(df, index_path='data/faiss_medqud.index', meta_path='data/medqa_meta.pkl')

if __name__ == '__main__':
    run_all()
