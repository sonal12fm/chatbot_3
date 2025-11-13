# Basic medical NER: dictionary lookup + spaCy fallback
import spacy, os, re
from collections import Counter

# Load small spaCy model for fallback (user must run: python -m spacy download en_core_web_sm)
try:
    nlp = spacy.load('en_core_web_sm')
except Exception:
    nlp = None

# Small medical dictionary - expand as needed
MED_TERMS = set([
    'fever','cough','headache','nausea','diabetes','hypertension','asthma','cancer','pain','antibiotic','insulin'
])

def dict_ner(text):
    text_l = text.lower()
    found = [t for t in MED_TERMS if re.search(r'\b'+re.escape(t)+r'\b', text_l)]
    return list(set(found))

def spacy_ner(text):
    if nlp is None:
        return []
    doc = nlp(text)
    ents = [ent.text for ent in doc.ents if ent.label_ in ('DISEASE','SYMPTOM','ORG','PERSON','GPE','NORP','PRODUCT')]
    return ents

def extract_entities(text):
    d = dict_ner(text)
    s = spacy_ner(text)
    # combine and return counts
    c = Counter(d + s)
    return list(c.keys())
