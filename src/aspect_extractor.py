import spacy
import pandas as pd
from collections import Counter

nlp = spacy.load('en_core_web_sm')

def extract_aspects(text: str) -> list:
    doc = nlp(text)
    aspects = []
    for token in doc:
        # Extract noun + its adjective modifier
        if token.pos_ == 'NOUN' and token.dep_ in ('nsubj', 'dobj', 'pobj'):
            aspects.append(token.lemma_.lower())
        # Extract adjective + noun pairs
        for child in token.children:
            if child.pos_ == 'ADJ':
                aspects.append(f"{child.lemma_.lower()}_{token.lemma_.lower()}")
    return aspects

def get_top_aspects(df: pd.DataFrame, sentiment: str, top_n: int = 20) -> list:
    filtered = df[df['model_sentiment'] == sentiment]
    all_aspects = []
    for text in filtered['clean_text']:
        all_aspects.extend(extract_aspects(text))
    return Counter(all_aspects).most_common(top_n)

def run_aspect_extraction(df: pd.DataFrame) -> pd.DataFrame:
    print("Extracting aspects... this may take a minute.")
    df['aspects'] = df['clean_text'].apply(extract_aspects)
    return df