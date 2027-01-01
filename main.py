
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import nltk
import matplotlib.pyplot as plt

from nltk.stem import PorterStemmer
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="wide"
)

# ==========================================
# 2. LOAD MODEL AND VECTORIZER
# ==========================================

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
    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================
# 3. NLP PREPROCESSING
# ==========================================

try:
    stop_words = set(stopwords.words("english"))

except LookupError:
    nltk.download("stopwords", quiet=True)
    stop_words = set(stopwords.words("english"))

stop_words.difference_update({"not", "no", "nor"})

stemmer = PorterStemmer()


def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(r"<.*?>", " ", text)

    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()

    processed_words = [
        stemmer.stem(word)
        for word in words
        if word not in stop_words and len(word) > 1
    ]

    return " ".join(processed_words)


def get_processed_reviews(df):

    if "cleaned_review" in df.columns:

        return df["cleaned_review"].fillna("").astype(str)

    return df["review"].apply(preprocess_text)


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🎬 Sentiment Analyzer")

st.sidebar.write("Movie Review Analysis System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Single Prediction",
        "Batch Prediction",
        "Model Analytics"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Machine Learning Model\n\n"
    "TF-IDF + Logistic Regression"
)


# ==========================================
# 5. HOME PAGE
# ==========================================

if page == "Home":

    st.title("🎬 Movie Review Sentiment Analysis")

    st.write(
        "An NLP-based machine learning application "
        "that identifies whether movie reviews "
        "express positive or negative sentiment."
    )

    st.divider()

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Algorithm", "Logistic Regression")

    col2.metric("Feature Extraction", "TF-IDF")

    col3.metric("NLP Technique", "Stemming")

    st.divider()

    st.subheader("Application Features")

    st.markdown("""
    - **Single Prediction:** Analyze individual movie reviews.
    - **Batch Prediction:** Upload CSV files and analyze multiple reviews.
    - **Confidence Score:** View prediction probabilities.
    - **Model Analytics:** Evaluate model performance.
    - **Visualization:** Explore sentiment distribution and confusion matrix.
    """)

    st.subheader("How It Works")

    st.markdown("""
    1. User enters a movie review.
    2. Text preprocessing removes unwanted content and applies stemming.
    3. TF-IDF converts text into numerical features.
    4. Logistic Regression predicts the sentiment.
    5. The application displays the result and confidence.
    """)

    st.success("Welcome to the Sentiment Analysis Application!")


# ==========================================
# 6. SINGLE REVIEW PREDICTION
# ==========================================

elif page == "Single Prediction":

    st.title("🔍 Single Review Prediction")

    st.write("Enter a movie review to analyze its sentiment.")

    review = st.text_area(
        "Enter your movie review",
        placeholder="Example: This movie was fantastic and amazing!",
        height=150
    )

    if st.button("Predict Sentiment", type="primary"):

        if review.strip():

            processed_review = preprocess_text(review)

            review_vector = vectorizer.transform(
                [processed_review]
            )

            if review_vector.nnz == 0:

                st.warning(
                    "The vectorizer did not recognize any "
                    "words from this review. Try a longer review."
                )

            else:

                prediction = model.predict(review_vector)[0]

                probabilities = model.predict_proba(
                    review_vector
                )[0]

                classes = list(model.classes_)

                pos_index = classes.index("pos")
                neg_index = classes.index("neg")

                pos_probability = probabilities[pos_index] * 100
                neg_probability = probabilities[neg_index] * 100

                confidence = max(probabilities) * 100

                st.divider()

                st.subheader("Prediction Result")

                if prediction == "pos":

                    st.success("😊 Positive Sentiment")

                else:

                    st.error("😞 Negative Sentiment")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

                col2.metric(
                    "Predicted Class",
                    prediction.upper()
                )

                st.subheader("Sentiment Probabilities")

                st.write(
                    f"Positive: {pos_probability:.2f}%"
                )

                st.progress(int(pos_probability))

                st.write(
                    f"Negative: {neg_probability:.2f}%"
                )

                st.progress(int(neg_probability))

        else:

            st.warning("Please enter a movie review.")


# ==========================================
# 7. BATCH PREDICTION
# ==========================================

elif page == "Batch Prediction":

    st.title("📂 Batch Sentiment Prediction")

    st.write(
        "Upload a CSV file containing movie reviews "
        "to analyze multiple reviews."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if "review" not in df.columns:

                st.error(
                    "CSV must contain a column named 'review'."
                )

            else:

                st.subheader("Uploaded Dataset")

                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

                if st.button(
                    "Analyze All Reviews",
                    type="primary"
                ):

                    df = df.dropna(
                        subset=["review"]
                    ).copy()

                    if df.empty:

                        st.warning("No valid reviews found.")

                        st.stop()

                    processed_reviews = get_processed_reviews(df)

                    review_vectors = vectorizer.transform(
                        processed_reviews
                    )

                    predictions = model.predict(
                        review_vectors
                    )

                    probabilities = model.predict_proba(
                        review_vectors
                    )

                    classes = list(model.classes_)

                    pos_index = classes.index("pos")
                    neg_index = classes.index("neg")

                    df["predicted_sentiment"] = predictions

                    df["confidence"] = (
                        probabilities.max(axis=1) * 100
                    )

                    df["positive_probability"] = (
                        probabilities[:, pos_index] * 100
                    )

                    df["negative_probability"] = (
                        probabilities[:, neg_index] * 100
                    )

                    df["matched_features"] = (
                        review_vectors.getnnz(axis=1)
                    )

                    st.session_state["batch_results"] = df

        except Exception as e:

            st.error(f"Prediction error: {e}")

    # Display batch results
    if "batch_results" in st.session_state:

        result_df = st.session_state["batch_results"]

        st.divider()

        st.subheader("Prediction Results")

        st.dataframe(
            result_df,
            use_container_width=True
        )

        positive_count = (
            result_df["predicted_sentiment"] == "pos"
        ).sum()

        negative_count = (
            result_df["predicted_sentiment"] == "neg"
        ).sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Reviews",
            len(result_df)
        )

        col2.metric(
            "Positive Reviews",
            int(positive_count)
        )

        col3.metric(
            "Negative Reviews",
            int(negative_count)
        )

        st.subheader("Sentiment Distribution")

        chart_data = pd.DataFrame({
            "Sentiment": ["Positive", "Negative"],
            "Count": [
                positive_count,
                negative_count
            ]
        })

        st.bar_chart(
            chart_data.set_index("Sentiment")
        )

        csv_data = result_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction Results",
            data=csv_data,
            file_name="sentiment_results.csv",
            mime="text/csv"
        )


# ==========================================
# 8. MODEL ANALYTICS
# ==========================================

elif page == "Model Analytics":

    st.title("📊 Model Performance Analytics")

    st.write(
        "Evaluate the performance of the trained "
        "sentiment classification model."
    )

    try:

        df = pd.read_csv("data/processed_reviews.csv")

        required_columns = [
            "sentiment",
            "review"
        ]

        if not all(col in df.columns for col in required_columns):

            st.error("Dataset is missing required columns.")

            st.stop()

        X = get_processed_reviews(df)

        y = df["sentiment"].str.lower()

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        X_test_vector = vectorizer.transform(X_test)

        y_pred = model.predict(X_test_vector)

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            pos_label="pos",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            pos_label="pos",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            pos_label="pos",
            zero_division=0
        )

        st.subheader("Evaluation Metrics")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Accuracy", f"{accuracy * 100:.2f}%")

        col2.metric("Precision", f"{precision * 100:.2f}%")

        col3.metric("Recall", f"{recall * 100:.2f}%")

        col4.metric("F1 Score", f"{f1 * 100:.2f}%")

        st.divider()

        # Confusion matrix
        st.subheader("Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=["neg", "pos"]
        )

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.imshow(cm, cmap="Blues")

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(["Negative", "Positive"])
        ax.set_yticklabels(["Negative", "Positive"])

        ax.set_xlabel("Predicted Sentiment")
        ax.set_ylabel("Actual Sentiment")
        ax.set_title("Confusion Matrix")

        for i in range(2):

            for j in range(2):

                ax.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center",
                    color="black"
                )

        st.pyplot(fig)

        plt.close(fig)

        # Classification report
        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            y_pred,
            labels=["neg", "pos"],
            target_names=["Negative", "Positive"],
            output_dict=True,
            zero_division=0
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(
            report_df.round(3),
            use_container_width=True
        )

        st.caption(
            "Evaluation uses a newly recreated 80/20 split. "
            "Verify that it matches the original training split "
            "before treating these metrics as final."
        )

    except Exception as e:

        st.error(f"Analytics error: {e}")


# ==========================================
# 9. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "Sentiment Analysis NLP Project\n"
    "TF-IDF + Logistic Regression"
)
