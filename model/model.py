import pandas as pd
import pickle
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


# Text cleaning function
def clean_text(text):

    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()

    return text


# Load dataset (PATH KEPT SAME)
data = pd.read_csv("dataset\dataset\spam.csv", encoding="latin-1")


# Keep required columns
data = data[['v1','v2']]
data.columns = ['label','message']


# Convert labels
data['label'] = data['label'].map({'ham':0, 'spam':1})


# Clean messages
data['message'] = data['message'].apply(clean_text)


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data['message'],
    data['label'],
    test_size=0.2,
    random_state=42
)


# TF-IDF vectorization (optimized)
vectorizer = TfidfVectorizer(
    stop_words='english',
    ngram_range=(1,2),
    max_df=0.7
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


# Train model
model = MultinomialNB(alpha=0.1, fit_prior=False)
model.fit(X_train_vec, y_train)


# Check accuracy
predictions = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy*100,2), "%")


# Save model (DIRECTORY KEPT SAME)
pickle.dump(model, open("model/spam_model.pkl","wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl","wb"))


print("Model trained and saved!")