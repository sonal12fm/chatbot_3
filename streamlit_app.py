import streamlit as st
from medqa.retriever import Retriever
from medqa.ner import extract_entities
from medqa.retriever import Retriever
import os

st.set_page_config(page_title='MedQA Chatbot', layout='wide')
st.title('Medical Q&A Chatbot (MedQuAD)')

with st.sidebar:
    st.header('Settings')
    k = st.slider('Top-k results', 1, 10, 5)
    if 'loaded' not in st.session_state:
        st.session_state.loaded = False

if not st.session_state.loaded:
    if st.button('Load index'):
        try:
            st.session_state.retriever = Retriever(index_path='data/faiss_medqud.index', meta_path='data/medqa_meta.pkl')
            st.session_state.loaded = True
            st.success('Index loaded. Ready to answer.')
        except Exception as e:
            st.error('Failed to load index: ' + str(e))
            st.session_state.loaded = False

q = st.text_area('Ask a medical question', height=120)
if st.button('Ask') and q.strip():
    if not st.session_state.get('loaded', False):
        st.warning('Load the index first from the sidebar.')
    else:
        retriever = st.session_state.retriever
        ents = extract_entities(q)
        st.subheader('Detected Entities')
        st.write(ents or 'None detected (try broader keywords)')
        st.subheader('Top Answers')
        res = retriever.query(q, k=k)
        for r in res:
            st.markdown(f"**Q:** {r.get('question','')}")
            st.markdown(f"**A:** {r.get('answer','')}\n\n---\nScore: {r.get('score')}")
