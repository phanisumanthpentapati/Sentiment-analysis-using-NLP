
import pandas as pd
import joblib

# Load model and vectorizer
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Display model information
print("\nMODEL CLASSES:")
print(model.classes_)

print("\nVECTORIZER SETTINGS:")
print(vectorizer.get_params())

print("\nVOCABULARY SIZE:")
print(len(vectorizer.vocabulary_))

# Display sample vocabulary
print("\nSAMPLE VOCABULARY:")
print(list(vectorizer.vocabulary_.keys())[:50])

# Test reviews
reviews = [
    "This movie was absolutely fantastic and amazing.",
    "The movie was boring and disappointing.",
    "Excellent acting and wonderful storyline.",
    "Waste of time. I did not enjoy this movie.",
    "One of the best movies I have ever watched."
]

# Transform reviews
vectors = vectorizer.transform(reviews)

print("\nREVIEW FEATURE ANALYSIS:")

for i, review in enumerate(reviews):

    print("\nReview:", review)

    print("Recognized features:", vectors[i].nnz)

    print(
        "Recognized words:",
        vectorizer.inverse_transform(vectors[i])[0]
    )

    print(
        "Prediction:",
        model.predict(vectors[i])[0]
    )

    print(
        "Probabilities:",
        model.predict_proba(vectors[i])[0]
    )


# Inspect processed dataset
df = pd.read_csv("data/processed_reviews.csv")

print("\nDATASET COLUMNS:")
print(df.columns.tolist())

print("\nDATASET SAMPLE:")
print(df.head())
