import pandas as pd
import re

def load_data(path: str, sample_size: int = 5000) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[['Id', 'ProductId', 'Score', 'Summary', 'Text', 'Time']].dropna()
    df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    df['Time'] = pd.to_datetime(df['Time'], unit='s')
    df['year_month'] = df['Time'].dt.to_period('M').astype(str)
    return df

def clean_text(text: str) -> str:
    text = re.sub(r'<.*?>', '', text)           # remove HTML tags
    text = re.sub(r'http\S+', '', text)         # remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)    # keep only letters
    text = text.lower().strip()
    return text

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df['clean_text'] = df['Text'].apply(clean_text)
    df['sentiment_label'] = df['Score'].apply(
        lambda x: 'positive' if x >= 4 else ('neutral' if x == 3 else 'negative')
    )
    return df