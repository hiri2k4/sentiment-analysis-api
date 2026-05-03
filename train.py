import os
import pandas as pd
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE = r"C:\Users\Lenovo\Desktop\sentiment analysis"
os.makedirs(os.path.join(BASE, "model"), exist_ok=True)

print("Loading dataset...")
df = pd.read_csv(os.path.join(BASE, "IMDB Dataset.csv"))
print(f"Total reviews loaded: {len(df)}")
print(df['sentiment'].value_counts())

def clean_text(text):
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower().strip()
    return text

print("\nCleaning text...")
df['review'] = df['review'].apply(clean_text)

X = df['review']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

print("\nVectorizing text...")
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

print("Training model... (this takes 1-2 minutes)")
model = LogisticRegression(max_iter=1000, C=1.0)
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
print("\n─── Results ───────────────────────────────")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(classification_report(y_test, y_pred))

print("Saving model and vectorizer...")
with open(os.path.join(BASE, "model", "vectorizer.pkl"), "wb") as f:
    pickle.dump(vectorizer, f)

with open(os.path.join(BASE, "model", "model.pkl"), "wb") as f:
    pickle.dump(model, f)

print("\nDone! Files saved:")
print(f"  {os.path.join(BASE, 'model', 'vectorizer.pkl')}")
print(f"  {os.path.join(BASE, 'model', 'model.pkl')}")