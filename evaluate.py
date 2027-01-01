
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/processed_reviews.csv")

print("Dataset columns:", df.columns)
print("Dataset shape:", df.shape)
# 2. Separate input and output
X = df["review"]
y = df["sentiment"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Load trained model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# 5. Transform test data
X_test_vector = vectorizer.transform(X_test)

# 6. Predict
y_pred = model.predict(X_test_vector)

# 7. Calculate metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="pos")
recall = recall_score(y_test, y_pred, pos_label="pos")
f1 = f1_score(y_test, y_pred, pos_label="pos")

print("MODEL PERFORMANCE")
print("-----------------")
print(f"Accuracy  : {accuracy:.2%}")
print(f"Precision : {precision:.2%}")
print(f"Recall    : {recall:.2%}")
print(f"F1 Score  : {f1:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 8. Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["neg", "pos"]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)

plt.title("Sentiment Analysis - Confusion Matrix")
plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")
