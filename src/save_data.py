import sys
sys.path.append('.')
from src.preprocess import load_data, preprocess
from src.sentiment_model import load_sentiment_pipeline, run_sentiment
from src.aspect_extractor import run_aspect_extraction

print("Loading and processing data...")
df = load_data('data/Reviews.csv', sample_size=2000)
df = preprocess(df)

pipe = load_sentiment_pipeline()
df = run_sentiment(df, pipe)
df = run_aspect_extraction(df)

df['aspects'] = df['aspects'].apply(lambda x: ','.join(x))
df.to_csv('data/processed_reviews.csv', index=False)
print("Saved to data/processed_reviews.csv ✅")