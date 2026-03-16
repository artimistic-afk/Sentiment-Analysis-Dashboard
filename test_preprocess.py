import sys
sys.path.append('.')
from src.preprocess import load_data, preprocess
from src.sentiment_model import load_sentiment_pipeline, run_sentiment
from src.aspect_extractor import run_aspect_extraction, get_top_aspects
from src.topic_model import run_topic_model

df = load_data('data/Reviews.csv', sample_size=500)
df = preprocess(df)

pipe = load_sentiment_pipeline()
df = run_sentiment(df, pipe)
df = run_aspect_extraction(df)

print("Top aspects in POSITIVE reviews:")
print(get_top_aspects(df, 'positive', top_n=10))
print("\nTop aspects in NEGATIVE reviews:")
print(get_top_aspects(df, 'negative', top_n=10))

print("\n--- TOPIC MODELING ---")
_, positive_topics = run_topic_model(df, 'positive', nr_topics=5)
print("\nPositive Topics:")
print(positive_topics[['Topic', 'Count', 'Name']].to_string())

_, negative_topics = run_topic_model(df, 'negative', nr_topics=5)
print("\nNegative Topics:")
print(negative_topics[['Topic', 'Count', 'Name']].to_string())