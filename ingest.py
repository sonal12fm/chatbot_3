# Load MedQuAD JSON/TSV files and normalize into a DataFrame
import json, os, glob, pandas as pd
from pathlib import Path

def load_medquad(path='data/medquad'):
    # find json or tsv files in the extracted repo directory
    p = Path(path)
    files = list(p.rglob('*.json')) + list(p.rglob('*.tsv')) + list(p.rglob('*.csv'))
    records = []
    for f in files:
        try:
            if f.suffix == '.json':
                with open(f, 'r', encoding='utf-8') as fh:
                    data = json.load(fh)
                    # many MedQuAD files contain a list of QA items
                    if isinstance(data, list):
                        for item in data:
                            q = item.get('question') or item.get('Question') or item.get('prompt') or ''
                            a = item.get('answer') or item.get('Answer') or item.get('answer_text') or ''
                            source = str(f)
                            records.append({'question': q, 'answer': a, 'source': source})
            elif f.suffix in ['.tsv', '.csv']:
                df = pd.read_csv(f, sep='\t' if f.suffix=='.tsv' else ',', encoding='utf-8', on_bad_lines='skip')
                # try common columns
                for col in ['question','Question','query']:
                    if col in df.columns:
                        qcol = col; break
                else:
                    qcol = df.columns[0]
                if 'answer' in df.columns:
                    acol = 'answer'
                else:
                    acol = df.columns[1] if len(df.columns)>1 else df.columns[0]
                for _, row in df.iterrows():
                    records.append({'question': str(row.get(qcol,'')), 'answer': str(row.get(acol,'')), 'source': str(f)})
        except Exception as e:
            print('Failed to read', f, e)
    df = pd.DataFrame(records)
    print('Loaded', len(df), 'qa pairs')
    return df
