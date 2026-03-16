import sys
sys.path.append('.')
import streamlit as st
import plotly.express as px
import pandas as pd
import os
from src.preprocess import load_data, preprocess
from src.sentiment_model import load_sentiment_pipeline, run_sentiment
from src.aspect_extractor import run_aspect_extraction, get_top_aspects
from src.topic_model import run_topic_model

st.set_page_config(page_title="Sentiment Dashboard", layout="wide")
st.title("🛍️ Amazon Reviews — Sentiment Analysis Dashboard")

@st.cache_data
def load_all_data():
    if os.path.exists('data/processed_reviews.csv'):
        df = pd.read_csv('data/processed_reviews.csv')
        df['aspects'] = df['aspects'].apply(
            lambda x: x.split(',') if isinstance(x, str) else []
        )
        return df
    df = load_data('data/Reviews.csv', sample_size=2000)
    df = preprocess(df)
    pipe = load_sentiment_pipeline()
    df = run_sentiment(df, pipe)
    df = run_aspect_extraction(df)
    return df

df = load_all_data()

# --- TABS ---
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "💬 Sentiment", "🔍 Aspects", "🗂️ Topics"])

# --- TAB 1: OVERVIEW ---
with tab1:
    st.subheader("Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Reviews", len(df))
    col2.metric("Avg Star Rating", round(df['Score'].mean(), 2))
    col3.metric("Positive %", f"{round((df['model_sentiment']=='positive').mean()*100, 1)}%")

    st.subheader("Reviews Over Time")
    time_df = df.groupby('year_month').size().reset_index(name='count')
    fig = px.line(time_df, x='year_month', y='count', title='Number of Reviews per Month')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Star Rating Distribution")
    fig2 = px.histogram(df, x='Score', color='Score', title='Star Ratings')
    st.plotly_chart(fig2, use_container_width=True)

# --- TAB 2: SENTIMENT ---
with tab2:
    st.subheader("Model Sentiment Distribution")
    sent_counts = df['model_sentiment'].value_counts().reset_index()
    sent_counts.columns = ['sentiment', 'count']
    fig3 = px.pie(sent_counts, names='sentiment', values='count',
                  color='sentiment',
                  color_discrete_map={'positive':'#2ecc71','neutral':'#f39c12','negative':'#e74c3c'})
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Confidence Score Distribution")
    fig4 = px.histogram(df, x='model_confidence', color='model_sentiment',
                        title='Model Confidence by Sentiment',
                        color_discrete_map={'positive':'#2ecc71','neutral':'#f39c12','negative':'#e74c3c'})
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Star Rating vs Model Sentiment")
    fig5 = px.histogram(df, x='Score', color='model_sentiment', barmode='group',
                        color_discrete_map={'positive':'#2ecc71','neutral':'#f39c12','negative':'#e74c3c'})
    st.plotly_chart(fig5, use_container_width=True)

# --- TAB 3: ASPECTS ---
with tab3:
    st.subheader("Top Aspects by Sentiment")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 👍 Positive Reviews")
        pos_aspects = get_top_aspects(df, 'positive', top_n=15)
        pos_df = pd.DataFrame(pos_aspects, columns=['Aspect', 'Count'])
        fig6 = px.bar(pos_df, x='Count', y='Aspect', orientation='h',
                      color='Count', color_continuous_scale='Greens')
        st.plotly_chart(fig6, use_container_width=True)

    with col2:
        st.markdown("### 👎 Negative Reviews")
        neg_aspects = get_top_aspects(df, 'negative', top_n=15)
        neg_df = pd.DataFrame(neg_aspects, columns=['Aspect', 'Count'])
        fig7 = px.bar(neg_df, x='Count', y='Aspect', orientation='h',
                      color='Count', color_continuous_scale='Reds')
        st.plotly_chart(fig7, use_container_width=True)

# --- TAB 4: TOPICS ---
with tab4:
    st.subheader("Topic Modeling with BERTopic")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 👍 Topics in Positive Reviews")
        _, pos_topics = run_topic_model(df, 'positive', nr_topics=5)
        if pos_topics is not None:
            pos_topics = pos_topics[pos_topics['Topic'] != -1]
            fig8 = px.bar(pos_topics, x='Count', y='Name', orientation='h',
                          color='Count', color_continuous_scale='Greens')
            st.plotly_chart(fig8, use_container_width=True)

    with col2:
        st.markdown("### 👎 Topics in Negative Reviews")
        _, neg_topics = run_topic_model(df, 'negative', nr_topics=5)
        if neg_topics is not None:
            neg_topics = neg_topics[neg_topics['Topic'] != -1]
            fig9 = px.bar(neg_topics, x='Count', y='Name', orientation='h',
                          color='Count', color_continuous_scale='Reds')
            st.plotly_chart(fig9, use_container_width=True)