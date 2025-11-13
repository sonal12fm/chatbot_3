# Simple retriever: encode query, search FAISS, return top-k answers
import os, pickle, numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from pathlib import Path

MODEL_NAME = os.getenv('EMBED_MODEL','all-MiniLM-L6-v2')

class Retriever:
    def __init__(self, index_path='data/faiss_medqud.index', meta_path='data/medqa_meta.pkl'):
        self.model = SentenceTransformer(MODEL_NAME)
        self.index = faiss.read_index(index_path)
        with open(meta_path, 'rb') as fh:
            self.meta = pickle.load(fh)
    def query(self, text, k=5):
        q_emb = self.model.encode([text], convert_to_numpy=True)
        D, I = self.index.search(q_emb, k)
        results = []
        for dist, idx in zip(D[0], I[0]):
            if idx < 0: continue
            rec = self.meta[idx]
            rec = rec.copy()
            rec['score'] = float(dist)
            results.append(rec)
        return results
