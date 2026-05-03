import os, pickle

BASE = r"C:\Users\Lenovo\Desktop\sentiment analysis"

with open(os.path.join(BASE, "model", "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)

with open(os.path.join(BASE, "model", "model.pkl"), "rb") as f:
    model = pickle.load(f)

tests = [
    "This movie was absolutely fantastic! Loved every minute.",
    "Terrible film. Complete waste of time and money.",
    "It was okay, nothing special.",
]

for review in tests:
    vec = vectorizer.transform([review])
    label = model.predict(vec)[0]
    confidence = max(model.predict_proba(vec)[0])
    print(f"  {label.upper():8}  ({confidence:.0%})  →  {review[:50]}")