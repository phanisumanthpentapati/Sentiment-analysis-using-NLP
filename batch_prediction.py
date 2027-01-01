
import streamlit as st
import pandas as pd
import joblib
import re
import nltk

from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

# ---------------------------------------
# 1. Page Configuration
# ---------------------------------------

st.set_page_config(
    page_title="Batch Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Batch Sentiment Analysis")
st.write("Upload a CSV file to analyze multiple movie reviews.")

# ---------------------------------------
# 2. Load Model and Vectorizer
# ---------------------------------------

@st.cache_resource
def load_model():

    model = joblib.load("models/sentiment_model.pkl")

    vectorizer = joblib.load(
        "models/tfidf_vectorizer.pkl"
    )

    return model, vectorizer


try:
    model, vectorizer = load_model()

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ---------------------------------------
# 3. Initialize NLP preprocessing
# ---------------------------------------

try:
    stop_words = set(stopwords.words("english"))

except LookupError:
    nltk.download("stopwords")
    stop_words = set(stopwords.words("english"))

# Preserve negative words because they are
# important for sentiment classification.
stop_words.difference_update({"not", "no", "nor"})

stemmer = PorterStemmer()


# ---------------------------------------
# 4. Text preprocessing
# ---------------------------------------

def preprocess_text(text):

    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Keep only English letters
    text = re.sub(r"[^a-zA-Z]", " ", text)

    # Tokenize
    words = text.split()

    # Remove stopwords and apply stemming
    processed_words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(processed_words)


# ---------------------------------------
# 5. CSV Upload
# ---------------------------------------

st.divider()

uploaded_file = st.file_uploader(
    "Upload Movie Reviews CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")

        st.dataframe(df.head(10), use_container_width=True)

    except Exception as e:
        st.error(f"CSV reading error: {e}")
        st.stop()

    # Validate review column
    if "review" not in df.columns:

        st.error("CSV must contain a 'review' column.")

    else:

        if st.button("Analyze All Reviews", type="primary"):

            df = df.dropna(subset=["review"]).copy()

            if df.empty:
                st.warning("No valid reviews found.")
                st.stop()

            # ---------------------------------------
            # 6. Preprocess Reviews
            # ---------------------------------------

            # Reuse preprocessed text if it is available.
            if "cleaned_review" in df.columns:
                df["processed_review"] = (
                    df["cleaned_review"].fillna("").astype(str)
                )
            else:
                df["processed_review"] = (
                    df["review"].apply(preprocess_text)
                )

            # ---------------------------------------
            # 7. TF-IDF Transformation
            # ---------------------------------------

            review_vectors = vectorizer.transform(
                df["processed_review"]
            )

            feature_counts = review_vectors.getnnz(axis=1)

            df["matched_features"] = feature_counts

            # ---------------------------------------
            # 8. Sentiment Prediction
            # ---------------------------------------

            predictions = model.predict(review_vectors)

            probabilities = model.predict_proba(review_vectors)

            classes = list(model.classes_)

            pos_index = classes.index("pos")
            neg_index = classes.index("neg")

            positive_probability = (
                probabilities[:, pos_index] * 100
            )

            negative_probability = (
                probabilities[:, neg_index] * 100
            )

            confidence = probabilities.max(axis=1) * 100

            # ---------------------------------------
            # 9. Store Results
            # ---------------------------------------

            df["predicted_sentiment"] = predictions

            df["confidence"] = confidence

            df["positive_probability"] = positive_probability

            df["negative_probability"] = negative_probability

            # ---------------------------------------
            # 10. Display Prediction Results
            # ---------------------------------------

            st.divider()

            st.subheader("Prediction Results")

            display_columns = [
                "review",
                "predicted_sentiment",
                "confidence",
                "positive_probability",
                "negative_probability",
                "matched_features"
            ]

            st.dataframe(
                df[display_columns].round(2),
                use_container_width=True
            )

            # ---------------------------------------
            # 11. Statistics
            # ---------------------------------------

            positive_count = sum(predictions == "pos")

            negative_count = sum(predictions == "neg")

            total_reviews = len(df)

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Reviews", total_reviews)

            col2.metric("Positive Reviews", positive_count)

            col3.metric("Negative Reviews", negative_count)

            # ---------------------------------------
            # 12. Sentiment Distribution
            # ---------------------------------------

            st.subheader("Sentiment Distribution")

            chart_data = pd.DataFrame({
                "Sentiment": ["Positive", "Negative"],
                "Count": [positive_count, negative_count]
            })

            st.bar_chart(
                chart_data.set_index("Sentiment")
            )

            # ---------------------------------------
            # 13. Preprocessing Diagnostics
            # ---------------------------------------

            zero_features = sum(feature_counts == 0)

            st.subheader("Preprocessing Diagnostics")

            st.write(
                f"Reviews with recognized features: "
                f"{total_reviews - zero_features}"
            )

            st.write(
                f"Reviews with zero features: {zero_features}"
            )

            with st.expander("View preprocessed reviews"):

                st.dataframe(
                    df[["review", "processed_review"]],
                    use_container_width=True
                )

            if zero_features > 0:

                st.warning(
                    "Some reviews have no recognized vocabulary. "
                    "Verify that preprocessing matches your training code."
                )

            else:

                st.success(
                    "All reviews have recognized TF-IDF features."
                )

            # ---------------------------------------
            # 14. Download Results
            # ---------------------------------------

            csv_data = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Prediction Results",
                data=csv_data,
                file_name="sentiment_predictions.csv",
                mime="text/csv"
            )

            st.success("Batch analysis completed!")


# ---------------------------------------
# 15. Footer
# ---------------------------------------

st.divider()

st.caption(
    "Sentiment Analysis NLP Project | "
    "TF-IDF + Porter Stemming + Logistic Regression"
)
