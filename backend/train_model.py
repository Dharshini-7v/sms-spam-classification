import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
import nltk
from nltk.corpus import stopwords
import string
import os

# Download stopwords
nltk.download('stopwords')
nltk.download('punkt')

def preprocess_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = "".join([char for char in text if char not in string.punctuation])
    # Tokenize and remove stopwords
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

def train_model():
    print("Loading data...")
    # Get absolute path to the data file
    data_path = os.path.join(os.path.dirname(__file__), 'SMSSpamCollection')
    # The SMSSpamCollection file is tab-separated with no header
    df = pd.read_csv(data_path, sep='\t', names=['label', 'message'])
    
    print("Preprocessing messages...")
    df['processed_message'] = df['message'].apply(preprocess_text)
    
    # Encode labels: ham=0, spam=1
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    
    X = df['processed_message']
    y = df['label']
    
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Vectorizing text...")
    tfidf = TfidfVectorizer()
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)
    
    print("Training Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)
    
    print("Evaluating model...")
    y_pred = model.predict(X_test_tfidf)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("Saving model and vectorizer...")
    model_path = os.path.join(os.path.dirname(__file__), 'spam_model.pkl')
    tfidf_path = os.path.join(os.path.dirname(__file__), 'tfidf_vectorizer.pkl')
    joblib.dump(model, model_path)
    joblib.dump(tfidf, tfidf_path)
    print("Done!")

if __name__ == "__main__":
    train_model()
