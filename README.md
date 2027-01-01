# Movie Review Sentiment Analysis using NLP

## Project Overview

This project is an NLP-based Machine Learning application that classifies movie reviews into Positive and Negative sentiments.

It uses TF-IDF for text feature extraction and Logistic Regression for sentiment classification.

## Technologies Used

- Python
- Natural Language Processing (NLP)
- Pandas and NumPy
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Matplotlib

## Features

1. Single Movie Review Prediction
2. Batch Sentiment Prediction using CSV Upload
3. Prediction Confidence Scores
4. Positive and Negative Sentiment Probabilities
5. Model Performance Dashboard
6. Confusion Matrix Visualization
7. Classification Report
8. Downloadable Prediction Results

## Machine Learning Workflow

1. Dataset Collection
2. Text Cleaning and Preprocessing
3. Stopword Removal
4. Porter Stemming
5. TF-IDF Feature Extraction
6. Logistic Regression Model Training
7. Model Evaluation
8. Streamlit Application Development

## Model Performance

The initial trained model achieved:

- Accuracy: 85%
- Precision: 85%
- Recall: 85%
- F1-score: 85%

These are the previously observed evaluation results; final reported metrics should be verified using the original test split.

## Project Structure

```text
Sentiment-Analysis-NLP/
│
├── main.py
├── app.py
├── dashboard.py
├── batch_prediction.py
├── evaluate.py
│
├── data/
│   ├── movie_reviews.csv
│   └── processed_reviews.csv
│
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run main.py
```

## Future Enhancements

- Deep Learning-based sentiment classification
- Real-time review analysis
- More advanced NLP techniques
- Deployment with Streamlit Community Cloud

## Author

Sumanth Pentapati

