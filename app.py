import streamlit as st
import pandas as pd
import numpy as np
import pickle
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import nltk
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

# Page configuration
st.set_page_config(
    page_title="Flipkart Review Radar",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for better styling
st.markdown(
    """
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #2874f0;
        text-align: center;
        padding: 1rem 0;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #555;
        padding: 0.5rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .positive {
        color: #28a745;
    }
    .negative {
        color: #dc3545;
    }
    .neutral {
        color: #6c757d;
    }
</style>
""",
    unsafe_allow_html=True,
)


# Download NLTK data
@st.cache_resource
def download_nltk_data():
    try:
        nltk.download("stopwords", quiet=True)
        nltk.download("punkt", quiet=True)
    except:
        pass


download_nltk_data()


# Load models and vectorizer
@st.cache_resource
def load_models():
    try:
        # Load your trained models
        best_model = joblib.load("models/best_model.pkl")
        vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
        return best_model, vectorizer
    except:
        st.warning("⚠️ Pre-trained models not found. Using demo mode.")
        return None, None


# Preprocessing function (same as in your Colab notebook)
@st.cache_data
def preprocess_text(text):
    """7-step preprocessing pipeline"""
    stemmer = PorterStemmer()
    stop_words = set(stopwords.words("english"))

    # 1. Lowercasing
    text = str(text).lower()

    # 2. HTML entity removal
    text = re.sub(r"&\w+;", "", text)

    # 3. URL removal
    text = re.sub(r"http\S+|www\S+", "", text)

    # 4. Special character removal
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # 5. Tokenization
    tokens = text.split()

    # 6. Stopword removal and 7. Stemming
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]

    return " ".join(tokens)


# Load dataset
@st.cache_data
def load_data():
    try:
        # Try loading from GitHub
        df = pd.read_csv("data.csv", on_bad_lines="skip")
        # Clean `Rate` column: extract first numeric token, coerce to float, and ignore unrealistic values
        if "Rate" in df.columns:
            # Extract numeric substring (e.g., '4', '4.5') if present
            df["Rate"] = df["Rate"].astype(str).str.extract(r"(\d+\.?\d*)")[0]
            df["Rate"] = pd.to_numeric(df["Rate"], errors="coerce")
            # Ratings should typically be in the 0-5 range — treat anything outside as missing
            df.loc[(df["Rate"] < 0) | (df["Rate"] > 5), "Rate"] = np.nan

        return df
    except:
        st.error("❌ Could not load dataset. Please check the file path.")
        return None


# Sentiment prediction function
def predict_sentiment(text, model, vectorizer):
    """Predict sentiment for given text"""
    if model is None or vectorizer is None:
        return None

    processed = preprocess_text(text)
    features = vectorizer.transform([processed])
    prediction = model.predict(features)[0]

    if hasattr(model, "predict_proba"):
        confidence = model.predict_proba(features)[0]
        prob_dict = dict(zip(model.classes_, confidence))
        return prediction, max(prob_dict.values()) * 100
    return prediction, None


# Main app
def main():
    # Header
    st.markdown(
        '<h1 class="main-header">🛒 Flipkart Review Radar</h1>', unsafe_allow_html=True
    )
    st.markdown(
        '<p style="text-align: center; color: #666; font-size: 1.2rem;">AI-Powered Sentiment Analysis Dashboard</p>',
        unsafe_allow_html=True,
    )

    # Sidebar
    st.sidebar.image(
        "https://logos-world.net/wp-content/uploads/2020/11/Flipkart-Logo.png",
        width=200,
    )
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "📊 Product Analysis",
            "🔮 Live Prediction",
            "📈 Insights Dashboard",
            "ℹ️ About",
        ],
    )

    # Load data and models
    df = load_data()
    model, vectorizer = load_models()

    if df is None:
        st.error("Failed to load dataset!")
        return

    # Page routing
    if page == "📊 Product Analysis":
        product_analysis_page(df, model, vectorizer)
    elif page == "🔮 Live Prediction":
        live_prediction_page(model, vectorizer)
    elif page == "📈 Insights Dashboard":
        insights_dashboard_page(df)
    else:
        about_page()


def product_analysis_page(df, model, vectorizer):
    """Product-wise sentiment analysis"""
    st.header("📊 Product-wise Sentiment Analysis")

    # Product selection
    products = df["product_name"].unique()
    selected_product = st.selectbox("🔍 Select Product", products)

    # Filter data
    product_data = df[df["product_name"] == selected_product].reset_index(drop=True)

    # Metrics row
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📝 Total Reviews", len(product_data))

    with col2:
        # Ensure Rate is numeric and compute mean safely
        avg_rating = pd.to_numeric(product_data["Rate"], errors="coerce").mean()
        if pd.isna(avg_rating):
            st.metric("⭐ Avg Rating", "N/A")
        else:
            st.metric("⭐ Avg Rating", f"{avg_rating:.2f}/5")

    with col3:
        positive_count = sum(product_data["Sentiment"] == "positive")
        st.metric("😊 Positive", positive_count)

    with col4:
        negative_count = sum(product_data["Sentiment"] == "negative")
        st.metric("😞 Negative", negative_count)

    # Product info
    st.subheader(f"📦 {selected_product}")

    # Tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(
        ["📋 Reviews", "📊 Ratings", "☁️ Word Cloud", "📈 Sentiment"]
    )

    with tab1:
        st.dataframe(
            product_data[["Review", "Rate", "Sentiment"]], use_container_width=True
        )

    with tab2:
        # Rating distribution pie chart
        # Use numeric rates, round to nearest integer for distribution bins and drop NaNs
        rating_counts = (
            product_data["Rate"]
            .dropna()
            .round()
            .astype(int)
            .value_counts()
            .sort_index()
        )

        fig = px.pie(
            values=rating_counts.values,
            names=rating_counts.index,
            title="Rating Distribution",
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.RdBu,
        )
        st.plotly_chart(fig, use_container_width=True)

        # Rating histogram
        fig2 = go.Figure()
        fig2.add_trace(
            go.Histogram(
                x=product_data["Rate"],
                marker_color="#2874f0",
                opacity=0.7,
                marker_line_color="black",
                marker_line_width=1.5,
            )
        )
        fig2.update_layout(
            title="Rating Frequency Distribution",
            xaxis_title="Rating",
            yaxis_title="Count",
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        # Word cloud
        st.subheader("☁️ Most Used Words in Reviews")
        text = " ".join(
            review for review in product_data["Review"].astype(str) if review != "nan"
        )

        if text:
            wordcloud = WordCloud(
                width=800,
                height=400,
                background_color="white",
                colormap="viridis",
                stopwords=set(stopwords.words("english")),
            ).generate(text)

            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wordcloud, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig)
        else:
            st.warning("No text data available for word cloud")

    with tab4:
        # Sentiment analysis
        sentiment_counts = product_data["Sentiment"].value_counts()

        # Overall sentiment
        if sentiment_counts.idxmax() == "positive":
            st.markdown(
                '<h2 style="color: #28a745;">Overall Sentiment: Positive 😊</h2>',
                unsafe_allow_html=True,
            )
        elif sentiment_counts.idxmax() == "negative":
            st.markdown(
                '<h2 style="color: #dc3545;">Overall Sentiment: Negative 😞</h2>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<h2 style="color: #6c757d;">Overall Sentiment: Neutral 😐</h2>',
                unsafe_allow_html=True,
            )

        # Sentiment bar chart
        fig = go.Figure(
            data=[
                go.Bar(
                    x=sentiment_counts.index,
                    y=sentiment_counts.values,
                    marker_color=["#28a745", "#dc3545", "#6c757d"],
                    text=sentiment_counts.values,
                    textposition="auto",
                )
            ]
        )
        fig.update_layout(
            title="Sentiment Distribution",
            xaxis_title="Sentiment",
            yaxis_title="Count",
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)


def live_prediction_page(model, vectorizer):
    """Live sentiment prediction"""
    st.header("🔮 Live Sentiment Prediction")

    st.markdown(
        """
    Enter a product review below and get instant sentiment prediction powered by our trained ML model.
    """
    )

    # Input methods
    input_method = st.radio("Choose input method:", ["Type Review", "Sample Reviews"])

    if input_method == "Type Review":
        review_text = st.text_area(
            "Enter your review:",
            height=150,
            placeholder="e.g., This product is amazing! Great quality and fast delivery.",
        )

        if st.button("🔍 Analyze Sentiment", type="primary"):
            if review_text:
                with st.spinner("Analyzing sentiment..."):
                    if model and vectorizer:
                        prediction, confidence = predict_sentiment(
                            review_text, model, vectorizer
                        )

                        # Display result
                        col1, col2 = st.columns(2)

                        with col1:
                            if prediction == "positive":
                                st.success(f"### ✅ Sentiment: POSITIVE")
                                st.balloons()
                            elif prediction == "negative":
                                st.error(f"### ❌ Sentiment: NEGATIVE")
                            else:
                                st.info(f"### ➖ Sentiment: NEUTRAL")

                        with col2:
                            if confidence:
                                st.metric("Confidence", f"{confidence:.2f}%")

                        # Preprocessing visualization
                        st.subheader("🔧 Preprocessing Steps")
                        processed = preprocess_text(review_text)

                        col1, col2 = st.columns(2)
                        with col1:
                            st.text_area("Original Review", review_text, height=100)
                        with col2:
                            st.text_area("Processed Review", processed, height=100)
                    else:
                        st.warning("⚠️ Models not loaded. Please train models first.")
            else:
                st.warning("Please enter a review to analyze")

    else:
        # Sample reviews
        sample_reviews = {
            "Positive": [
                "Excellent product! Highly recommended. Great value for money.",
                "Amazing quality! Best purchase ever. Very satisfied.",
                "Perfect! Exceeded my expectations. Will buy again.",
            ],
            "Negative": [
                "Terrible quality. Complete waste of money. Very disappointed.",
                "Poor product. Broke after one day. Do not buy.",
                "Worst purchase ever. Bad quality. Regret buying.",
            ],
            "Neutral": [
                "Product is okay. Average quality for the price.",
                "It's decent. Nothing special about it.",
                "Fair product. Meets basic expectations.",
            ],
        }

        sentiment_type = st.selectbox(
            "Select sentiment type:", list(sample_reviews.keys())
        )
        sample_review = st.selectbox(
            "Choose a sample review:", sample_reviews[sentiment_type]
        )

        if st.button("🔍 Analyze Sample", type="primary"):
            if model and vectorizer:
                prediction, confidence = predict_sentiment(
                    sample_review, model, vectorizer
                )

                col1, col2 = st.columns(2)
                with col1:
                    if prediction == "positive":
                        st.success(f"### ✅ Predicted: POSITIVE")
                    elif prediction == "negative":
                        st.error(f"### ❌ Predicted: NEGATIVE")
                    else:
                        st.info(f"### ➖ Predicted: NEUTRAL")

                with col2:
                    st.info(f"### Expected: {sentiment_type.upper()}")
                    if confidence:
                        st.metric("Confidence", f"{confidence:.2f}%")


def insights_dashboard_page(df):
    """Overall insights dashboard"""
    st.header("📈 Overall Insights Dashboard")

    # Overall metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📦 Total Products", df["product_name"].nunique())

    with col2:
        st.metric("📝 Total Reviews", len(df))

    with col3:
        # Compute overall avg rating robustly
        avg_rating = pd.to_numeric(df["Rate"], errors="coerce").mean()
        if pd.isna(avg_rating):
            st.metric("⭐ Avg Rating", "N/A")
        else:
            st.metric("⭐ Avg Rating", f"{avg_rating:.2f}/5")

    with col4:
        positive_pct = (sum(df["Sentiment"] == "positive") / len(df)) * 100
        st.metric("😊 Positive %", f"{positive_pct:.1f}%")

    # Charts
    col1, col2 = st.columns(2)

    with col1:
        # Overall sentiment distribution
        sentiment_dist = df["Sentiment"].value_counts()
        fig = px.pie(
            values=sentiment_dist.values,
            names=sentiment_dist.index,
            title="Overall Sentiment Distribution",
            color_discrete_map={
                "positive": "#28a745",
                "negative": "#dc3545",
                "neutral": "#6c757d",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Rating distribution (use numeric rates and round to nearest integer)
        rating_dist = (
            df["Rate"].dropna().round().astype(int).value_counts().sort_index()
        )
        fig = px.bar(
            x=rating_dist.index,
            y=rating_dist.values,
            title="Overall Rating Distribution",
            labels={"x": "Rating", "y": "Count"},
            color=rating_dist.values,
            color_continuous_scale="Blues",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Top products by sentiment
    st.subheader("🏆 Top Products by Positive Sentiment")
    product_sentiment = (
        df[df["Sentiment"] == "positive"]
        .groupby("product_name")
        .size()
        .sort_values(ascending=False)
        .head(10)
    )

    fig = px.bar(
        x=product_sentiment.values,
        y=product_sentiment.index,
        orientation="h",
        title="Top 10 Products with Most Positive Reviews",
        labels={"x": "Positive Reviews", "y": "Product"},
        color=product_sentiment.values,
        color_continuous_scale="Greens",
    )
    st.plotly_chart(fig, use_container_width=True)


def about_page():
    """About page"""
    st.header("ℹ️ About Flipkart Review Radar")

    st.markdown(
        """
    ### 🎯 Project Overview

    **Flipkart Review Radar** is an AI-powered sentiment analysis application that automatically classifies 
    product reviews into Positive, Negative, or Neutral categories.

    ### 🔬 Technology Stack

    - **Machine Learning**: Logistic Regression, Naive Bayes, SVM
    - **NLP**: NLTK, TF-IDF Vectorization
    - **Visualization**: Plotly, Matplotlib, Seaborn
    - **Framework**: Streamlit
    - **Data Processing**: Pandas, NumPy

    ### 📊 Model Performance

    - **Logistic Regression**: 83-85% accuracy
    - **Naive Bayes**: 79-82% accuracy
    - **SVM**: 84-86% accuracy (Best)

    ### 🔧 Preprocessing Pipeline

    1. Lowercasing
    2. HTML entity removal
    3. URL removal
    4. Special character removal
    5. Stopword removal
    6. Stemming (Porter Stemmer)
    7. Tokenization

    ### 📈 Features

    ✅ Product-wise sentiment analysis
    ✅ Live sentiment prediction
    ✅ Interactive visualizations
    ✅ Word cloud generation
    ✅ Rating distribution analysis
    ✅ Overall insights dashboard

    ### 👨‍💻 Developed By

    **Department of AI & Data Science**  
    CBIT, Hyderabad

    ### 📝 Dataset

    Real Flipkart product reviews (Air Coolers)  
    1000+ verified customer reviews

    ---

    **© 2025 Flipkart Review Radar | Powered by Machine Learning**
    """
    )


if __name__ == "__main__":
    main()
