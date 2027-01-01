
# 🎬 Movie Review Sentiment Analysis using NLP

## 🚀 Project Overview

Movie Review Sentiment Analysis is an NLP-based Machine Learning application that classifies movie reviews into Positive and Negative sentiments.

It uses TF-IDF (Term Frequency-Inverse Document Frequency) for text feature extraction and Logistic Regression for sentiment classification.

An interactive web application is developed using Streamlit to analyze individual movie reviews and perform batch predictions.

## 🌐 Live Demo

Try the deployed application:

[Click Here to Open Sentiment Analysis App](https://sentiment-analysis-using-nlp-emmcus53d3vwvh3da4gjjn.streamlit.app/)

## 🛠️ Technologies Used

- Python
- Natural Language Processing (NLP)
- Pandas and NumPy
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Streamlit
- Matplotlib
- Joblib

## ✨ Features

1. Single Movie Review Prediction
2. Batch Sentiment Prediction using CSV Upload
3. Prediction Confidence Scores
4. Positive and Negative Sentiment Probabilities
5. Model Performance Dashboard
6. Confusion Matrix Visualization
7. Classification Report
8. Downloadable Prediction Results

## 🔄 Machine Learning Workflow

1. Dataset Collection
2. Text Cleaning and Preprocessing
3. Stopword Removal
4. Porter Stemming
5. TF-IDF Feature Extraction
6. Logistic Regression Model Training
7. Model Evaluation
8. Model Serialization
9. Streamlit Application Development
10. Deployment using Streamlit Community Cloud

## 📊 Model Performance

The initial trained model achieved:

| Metric | Score |
|---|---:|
| Accuracy | 85% |
| Precision | 85% |
| Recall | 85% |
| F1-score | 85% |

*Note: These are previously observed results. Final metrics should be verified using the original test split.*

## 📁 Project Structure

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

## ⚙️ Installation and Setup

### 1. Clone Repository

```bash
git clone https://github.com/phanisumanthpentapati/Sentiment-analysis-using-NLP.git
```

### 2. Navigate to Project Folder

```bash
cd Sentiment-analysis-using-NLP
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Application

```bash
python -m streamlit run main.py
```

Application runs at:

http://localhost:8501

## 📈 Future Enhancements

- Deep Learning-based sentiment classification
- Advanced NLP techniques
- Hyperparameter tuning
- Real-time review analysis
- Multi-class sentiment classification
- Improved visualization dashboard



## 📜 License

This project is developed for educational and portfolio purposes.
