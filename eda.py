
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load processed dataset
df = pd.read_csv("data/processed_reviews.csv")

# 1. Dataset information
print("Dataset Information")
print("-------------------")

print("Total reviews:", len(df))
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

# 2. Count words in each review
df["word_count"] = df["cleaned_review"].apply(
    lambda review: len(review.split())
)

print("\nAverage review length:")
print(df["word_count"].mean())

print("\nMaximum review length:")
print(df["word_count"].max())

print("\nMinimum review length:")
print(df["word_count"].min())

# 3. Sentiment distribution graph
plt.figure(figsize=(6, 4))

sns.countplot(data=df, x="sentiment")

plt.title("Positive vs Negative Reviews")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.savefig("data/sentiment_distribution.png")
plt.show()

# 4. Review length distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="word_count",
    hue="sentiment",
    bins=30
)

plt.title("Review Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

plt.savefig("data/review_length_distribution.png")
plt.show()

print("\nEDA completed successfully!")
