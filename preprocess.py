# Simple preprocessing: normalize whitespace, remove empty answers/questions
import re
def clean_text(s):
    if s is None:
        return ''
    s = str(s)
    s = s.replace('\n', ' ').replace('\r', ' ')
    s = re.sub('\s+', ' ', s).strip()
    return s

def preprocess_df(df):
    df['question'] = df['question'].apply(clean_text)
    df['answer'] = df['answer'].apply(clean_text)
    df = df[(df['question'].str.len()>3) & (df['answer'].str.len()>3)].reset_index(drop=True)
    return df
