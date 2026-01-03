import joblib
import re
import nltk

nltk.download("stopwords")
from nltk.corpus import stopwords

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\\S+", "", text)
    text = re.sub(r"[^a-zA-Z ]", "", text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)

print("Enter news text (or type EXIT to quit):")

while True:
    news = input("\nNews: ")
    if news.lower() == "exit":
        break

    cleaned = clean_text(news)

    word_count = len(cleaned.split())

    if word_count < 15:
        print("⚠️ Input text too short for reliable prediction.")
        print("Please provide a longer news paragraph.")
        continue

    vector = vectorizer.transform([cleaned])
    prob = model.predict_proba(vector)[0]

    fake_prob = prob[0]
    real_prob = prob[1]

    print(f"Word count: {word_count}")
    print(f"Confidence → Fake: {fake_prob:.2f}, Real: {real_prob:.2f}")

    if real_prob >= 0.60:
        print("Prediction: REAL NEWS 🟢")
    else:
        print("Prediction: FAKE NEWS 🔴")


