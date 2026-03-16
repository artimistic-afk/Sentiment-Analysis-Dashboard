from transformers import pipeline
import pandas as pd

def load_sentiment_pipeline():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        truncation=True,
        max_length=512
    )

def run_sentiment(df: pd.DataFrame, pipe) -> pd.DataFrame:
    print("Running sentiment model... this may take a few minutes.")
    texts = df['clean_text'].tolist()

    results = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        batch_results = pipe(batch)
        results.extend(batch_results)
        if i % 500 == 0:
            print(f"  Processed {i}/{len(texts)}...")

    df['model_sentiment'] = [r['label'].lower() for r in results]
    df['model_confidence'] = [round(r['score'], 4) for r in results]
    return df