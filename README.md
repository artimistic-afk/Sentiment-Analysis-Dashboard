# 🛍️ Amazon Reviews — Sentiment Analysis Dashboard

An end-to-end NLP project that goes beyond basic sentiment classification — extracting aspects, discovering topics, and visualizing everything in an interactive dashboard.

Built with **HuggingFace Transformers**, **spaCy**, **BERTopic**, and **Streamlit**.

---

## 📌 What is this project?

Most sentiment projects just label reviews as positive or negative. This dashboard goes deeper:

- **Why** are customers happy or unhappy?
- **What specific aspects** (flavor, packaging, price) drive sentiment?
- **What hidden topics** appear across thousands of reviews?

Real-world use cases:
- Product teams monitoring customer feedback at scale
- Brand managers identifying what drives negative reviews
- Businesses prioritizing product improvements based on data

---

## 🏗️ Architecture
```
┌─────────────────────────────────────────────────────────┐
│                     RAW REVIEWS CSV                     │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  PREPROCESSING PIPELINE                 │
│   Clean Text → Label Encoding → Feature Engineering    │
└────────────────────────┬────────────────────────────────┘
                         │
          ┌──────────────┼──────────────┐
          ▼              ▼              ▼
┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│  HuggingFace │  │    spaCy     │  │   BERTopic   │
│  RoBERTa     │  │   Aspect     │  │    Topic     │
│  Sentiment   │  │  Extraction  │  │   Modeling   │
└──────┬───────┘  └──────┬───────┘  └──────┬───────┘
       │                 │                  │
       └─────────────────┴──────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│              STREAMLIT DASHBOARD (4 TABS)               │
│   Overview │ Sentiment │ Aspects │ Topics               │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

**1. Clone the repository**
```bash
git clone https://github.com/artimistic-afk/sentiment-analysis-dashboard.git
cd sentiment-analysis-dashboard
```

**2. Create and activate virtual environment**
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

**4. Download the dataset**

Download `Reviews.csv` from [Amazon Fine Food Reviews on Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and place it in the `data/` folder.

**5. Preprocess and save data**
```bash
python src/save_data.py
```

**6. Run the dashboard**
```bash
python -m streamlit run app/main.py
```

Open http://localhost:8501 in your browser 🎉

---

## 📊 Dashboard Tabs

| Tab | Content |
|-----|---------|
| 📊 Overview | Total reviews, avg rating, reviews over time, star distribution |
| 💬 Sentiment | Sentiment pie chart, confidence scores, rating vs sentiment |
| 🔍 Aspects | Top praised and criticized aspects side by side |
| 🗂️ Topics | BERTopic-discovered themes in positive and negative reviews |

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| Sentiment Model | HuggingFace RoBERTa | Transformer-based sentiment classification |
| Aspect Extraction | spaCy | Noun/adjective pair extraction from reviews |
| Topic Modeling | BERTopic | Unsupervised topic discovery |
| Dashboard | Streamlit | Interactive multi-tab web app |
| Charts | Plotly | Interactive visualizations |
| Data Processing | Pandas / NumPy | Cleaning, feature engineering |

---

## 📁 Project Structure
```
sentiment-analysis-dashboard/
├── app/
│   └── main.py                  # Streamlit dashboard (4 tabs)
├── src/
│   ├── preprocess.py            # Data loading & text cleaning
│   ├── sentiment_model.py       # HuggingFace inference pipeline
│   ├── aspect_extractor.py      # spaCy aspect extraction
│   ├── topic_model.py           # BERTopic pipeline
│   └── save_data.py             # Preprocess & cache to CSV
├── data/
│   └── processed_reviews.csv    # Cached processed data
├── requirements.txt
└── README.md
```

---

## 💡 Key Insights

- **72%+ of reviews are positive** — customers are generally satisfied
- **Coffee, tea, and dog food** are the most discussed product categories
- **Flavor and taste** are the top aspects in both positive and negative reviews
- **Negative reviews** frequently mention packaging (bag) and pet food quality
- **High confidence scores** (>0.97) on 5-star reviews confirm model reliability

---

## 🔮 Future Improvements

- [ ] Deploy to Streamlit Cloud for public access
- [ ] Add filter by product category
- [ ] Integrate real-time review scraping
- [ ] Add multilingual sentiment support
- [ ] Export insights as PDF report

---

## 👤 Author

**Abdurrahman Tahir** — ML Engineer & Data Scientist

[![LinkedIn](https://img.shields.io/badge/LinkedIn-abdurrahmantahir79-blue)](https://www.linkedin.com/in/abdurrahmantahir79/)
[![GitHub](https://img.shields.io/badge/GitHub-artimistic--afk-black)](https://github.com/artimistic-afk)

---

## 📄 License

MIT License — free to use, modify, and distribute.