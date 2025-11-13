# Medical Q&A Chatbot (MedQuAD)


This project builds a specialized Medical Q&A chatbot using the MedQuAD dataset.


Features:
- Download & preprocess MedQuAD dataset from GitHub
- Build embeddings (sentence-transformers) and FAISS vector store
- Retrieval-based QA (top-k passages)
- Basic medical entity recognition (dictionary + spaCy fallback)
- Streamlit UI for asking medical questions

## Files
- `data/` - expected location for downloaded dataset (script will fetch into this folder)
- `medqa/` - core modules: ingestion, preprocessing, embedding, vector store, retrieval, ner
- `app/streamlit_app.py` - Streamlit UI
- `requirements.txt` - Python dependencies
- `notebooks/medqa_demo.ipynb` - demo notebook

## Quick start
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python medqa/scripts/download_medquad.py
python medqa/build_index.py
streamlit run app/streamlit_app.py
```

Note: For production or large-scale usage, consider using managed vector DBs and more advanced NER (scispaCy).
