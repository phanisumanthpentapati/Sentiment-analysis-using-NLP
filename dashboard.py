
import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Page configuration
st.set_page_config(
    page_title="Model Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Sentiment Analysis - Model Dashboard")

st.write(
    "Evaluate the performance of our "
    "TF-IDF and Logistic Regression model."
)

# Load dataset
df = pd.read_csv("data/processed_reviews.csv")

# Load model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Prepare data
X = df["review"]
y = df["sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Transform test data
X_test_vector = vectorizer.transform(X_test)

# Predict
y_pred = model.predict(X_test_vector)

# Calculate metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label="pos"
)

recall = recall_score(
    y_test, y_pred, pos_label="pos"
)

f1 = f1_score(
    y_test, y_pred, pos_label="pos"
)

# Display metrics
st.subheader("Model Evaluation Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy*100:.2f}%")
col2.metric("Precision", f"{precision*100:.2f}%")
col3.metric("Recall", f"{recall*100:.2f}%")
col4.metric("F1 Score", f"{f1*100:.2f}%")

st.divider()

# Confusion matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["neg", "pos"]
)

fig, ax = plt.subplots(figsize=(6, 4))

ax.imshow(cm, interpolation="nearest", cmap="Blues")

ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("Actual Label")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(["Negative", "Positive"])
ax.set_yticklabels(["Negative", "Positive"])

for i in range(2):
    for j in range(2):
        ax.text(
            j, i, cm[i, j],
            ha="center",
            va="center",
            color="black"
        )

st.pyplot(fig)

# Classification report
st.subheader("Classification Report")

report = classification_report(
    y_test,
    y_pred,
    target_names=["Negative", "Positive"],
    labels=["neg", "pos"],
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df, use_container_width=True)

st.success("Model evaluation completed!")
