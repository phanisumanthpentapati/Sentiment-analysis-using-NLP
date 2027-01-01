
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load dataset
df = pd.read_csv("data/movie_reviews.csv")

# Initialize stopwords and stemmer
stop_words = set(stopwords.words("english"))

# Preserve negative words because they affect sentiment
stop_words = stop_words - {"not", "no", "nor"}

stemmer = PorterStemmer()

# Text preprocessing function
def preprocess_text(text):

    # 1. Convert to lowercase
    text = text.lower()

    # 2. Remove special characters and numbers
    text = re.sub(r"[^a-zA-Z\s]", "", text)

    # 3. Tokenization
    words = text.split()

    # 4. Remove stopwords
    words = [word for word in words if word not in stop_words]

    # 5. Stemming
    words = [stemmer.stem(word) for word in words]

    # Join words
    return " ".join(words)


# Apply preprocessing
df["cleaned_review"] = df["review"].apply(preprocess_text)

# Save processed dataset
df.to_csv("data/processed_reviews.csv", index=False)

print("Text preprocessing completed!")

print("\nOriginal review:")
print(df["review"].iloc[0])

print("\nCleaned review:")
print(df["cleaned_review"].iloc[0])

print("\nDataset shape:", df.shape)
