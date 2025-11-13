# Build embeddings and FAISS index from the MedQuAD dataframe
import os, pickle, numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pandas as pd
from pathlib import Path

MODEL_NAME = os.getenv('EMBED_MODEL','all-MiniLM-L6-v2')

def build_index(df, index_path='data/faiss_medqud.index', meta_path='data/medqa_meta.pkl'):
    model = SentenceTransformer(MODEL_NAME)
    texts = (df['question'] + ' \n ' + df['answer']).tolist()
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    Path(os.path.dirname(index_path) or '.').mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, index_path)
    # save metadata (questions, answers, sources)
    meta = df.to_dict(orient='records')
    with open(meta_path, 'wb') as fh:
        pickle.dump(meta, fh)
    print('Index built with', len(meta), 'records')
    return index, meta
