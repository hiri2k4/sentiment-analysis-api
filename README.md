# Sentiment Analysis Microservice 🎬

A production-ready Machine Learning API that detects whether a movie review is **positive** or **negative** — deployed live on the cloud.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Docker](https://img.shields.io/badge/Docker-ready-blue)
![Render](https://img.shields.io/badge/Deployed-Render-purple)
![Accuracy](https://img.shields.io/badge/Accuracy-88.88%25-brightgreen)

---

## 🌐 Live Demo

| | Link |
|---|---|
| **Live API docs** | https://sentiment-analysis-api-z8ko.onrender.com/docs |
| **Predict endpoint** | https://sentiment-analysis-api-z8ko.onrender.com/predict |

> Note: Free tier may take ~50 seconds to wake up after inactivity.

---

## 📌 What it does

Send any movie review text → get back sentiment label + confidence score instantly.

**Request:**
```json
{"text": "This movie was absolutely brilliant!"}
```

**Response:**
```json
{"label": "positive", "confidence": 0.9714}
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Machine Learning | Scikit-learn (Logistic Regression) |
| Model Saving | Pickle |
| API | FastAPI + Pydantic |
| Container | Docker |
| Cloud Deploy | Render |
| Version Control | GitHub |

---

## 📊 Model Performance

- **Dataset:** IMDB 50,000 movie reviews (Kaggle)
- **Algorithm:** Logistic Regression + TF-IDF Vectorizer
- **Accuracy:** 88.88%
- **Precision:** 0.90 (negative), 0.88 (positive)
- **Recall:** 0.87 (negative), 0.91 (positive)

---

## 📁 Project Structure

```
sentiment-microservice/
├── app/
│   ├── main.py          ← FastAPI app
│   ├── schemas.py       ← Pydantic request/response models
│   └── predictor.py     ← Loads pickle files, runs predictions
├── model/
│   ├── train.py         ← Model training script
│   ├── model.pkl        ← Trained classifier
│   └── vectorizer.pkl   ← TF-IDF vectorizer
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🚀 Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/hiri2k4/sentiment-analysis-api.git
cd sentiment-analysis-api
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Start the API**
```bash
uvicorn app.main:app --reload
```

**4. Test it**
```
http://localhost:8000/docs
```

---

## 🐳 Run with Docker

```bash
docker build -t sentiment-api .
docker run -p 8000:8000 sentiment-api
```

---

## 📬 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Check if API is running |
| POST | /predict | Predict sentiment of a review |

---

## 👤 Author

**Hiri Karan M**
GitHub: [@hiri2k4](https://github.com/hiri2k4)