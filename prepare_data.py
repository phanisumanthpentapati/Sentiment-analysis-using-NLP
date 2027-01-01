
import nltk
import pandas as pd

nltk.download("movie_reviews")

from nltk.corpus import movie_reviews

reviews = []
sentiments = []

for category in movie_reviews.categories():

    for file_id in movie_reviews.fileids(category):

        words = movie_reviews.words(file_id)

        review_text = " ".join(words)

        reviews.append(review_text)
        sentiments.append(category)

df = pd.DataFrame({
    "review": reviews,
    "sentiment": sentiments
})

df.to_csv("data/movie_reviews.csv", index=False)

print("Dataset downloaded successfully!")
print("Total reviews:", len(df))

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nFirst five reviews:")
print(df.head())
