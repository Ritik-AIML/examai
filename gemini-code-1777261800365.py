import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import classification_report

# Note: You must download the dataset from Kaggle locally before running this.
try:
    df = pd.read_csv('spam.csv', encoding='latin-1')
    
    # Selecting the Label (spam/ham) and Message (text) features [cite: 35, 36]
    df = df[['v1', 'v2']]
    df.columns = ['Label', 'Message']

    X = df['Message']
    y = df['Label']

    # Vectorize the text messages into numerical format
    vectorizer = TfidfVectorizer()
    X_vec = vectorizer.fit_transform(X)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X_vec, y, test_size=0.2, random_state=42)
    
    # Initialize and train Support Vector Machine model
    model = SVC(kernel='linear')
    model.fit(X_train, y_train)

    # Predict and evaluate
    predictions = model.predict(X_test)
    print(classification_report(y_test, predictions))
except FileNotFoundError:
    print("Error: Please download the SMS Spam dataset from Kaggle and save it as 'spam.csv' in the current directory.")