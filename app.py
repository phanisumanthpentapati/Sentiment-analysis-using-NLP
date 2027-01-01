
import streamlit as st
import joblib

# --------------------------------
# 1. Load trained model and vectorizer
# --------------------------------

model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# --------------------------------
# 2. Application title
# --------------------------------

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊",
    layout="centered"
)

st.title("🎬 Movie Review Sentiment Analysis")

st.write(
    "Enter a movie review below to identify "
    "whether the sentiment is Positive or Negative."
)

st.divider()


# --------------------------------
# 3. User input
# --------------------------------

review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was fantastic and amazing!",
    height=150
)


# --------------------------------
# 4. Prediction
# --------------------------------

if st.button("Predict Sentiment", type="primary"):

    if review.strip():

        # Convert review into TF-IDF features
        review_vector = vectorizer.transform([review])

        # Predict sentiment
        prediction = model.predict(review_vector)[0]

        # Get probability scores
        probabilities = model.predict_proba(review_vector)[0]

        # Identify probability using actual class labels
        class_probabilities = dict(
            zip(model.classes_, probabilities)
        )

        positive_probability = (
            class_probabilities["pos"] * 100
        )

        negative_probability = (
            class_probabilities["neg"] * 100
        )

        # --------------------------------
        # 5. Display prediction result
        # --------------------------------

        st.subheader("Prediction Result")

        if prediction == "pos":

            st.success("😊 Positive Sentiment")

            confidence = positive_probability

        else:

            st.error("😞 Negative Sentiment")

            confidence = negative_probability

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2f}%"
        )

        st.divider()

        # --------------------------------
        # 6. Display probability scores
        # --------------------------------

        st.subheader("Sentiment Probability")

        st.write(
            f"Positive: {positive_probability:.2f}%"
        )

        st.progress(
            int(positive_probability)
        )

        st.write(
            f"Negative: {negative_probability:.2f}%"
        )

        st.progress(
            int(negative_probability)
        )

    else:

        st.warning("Please enter a movie review!")


# --------------------------------
# 7. Footer
# --------------------------------

st.divider()

st.caption(
    "Sentiment Analysis NLP Project | "
    "Machine Learning using TF-IDF and Logistic Regression"
)
