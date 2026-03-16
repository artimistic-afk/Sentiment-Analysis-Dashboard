from bertopic import BERTopic
import pandas as pd

def run_topic_model(df: pd.DataFrame, sentiment: str, nr_topics: int = 5):
    filtered = df[df['model_sentiment'] == sentiment]['clean_text'].tolist()
    
    if len(filtered) < 10:
        print(f"Not enough {sentiment} reviews for topic modeling.")
        return None, None

    print(f"Running BERTopic on {len(filtered)} {sentiment} reviews...")
    
    topic_model = BERTopic(
        nr_topics=nr_topics,
        verbose=False,
        calculate_probabilities=False
    )
    
    topics, _ = topic_model.fit_transform(filtered)
    topic_info = topic_model.get_topic_info()
    
    return topic_model, topic_info