import pickle
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# ── Load model ────────────────────────────────────
with open("model/model.pkl",      "rb") as f: model      = pickle.load(f)
with open("model/vectorizer.pkl", "rb") as f: vectorizer = pickle.load(f)

stop_words = set(stopwords.words('english'))

def clean(text):
    text = str(text).lower()
    words = text.split()
    words = [w for w in words if w.isalpha() and w not in stop_words]
    return " ".join(words)

def predict(text):
    cleaned = clean(text)
    vec     = vectorizer.transform([cleaned])
    result  = model.predict(vec)[0]
    proba   = model.predict_proba(vec)[0]
    confidence = max(proba) * 100

    if result == 0:
        print(f"\n  💀 FAKE NEWS  ({confidence:.1f}% confidence)\n")
    else:
        print(f"\n  ✅ REAL NEWS  ({confidence:.1f}% confidence)\n")

# ── CLI loop ──────────────────────────────────────
print("=" * 55)
print("   Fake News Detector 🇵🇰 — by Hafsa Mubeen")
print("=" * 55)
print("Paste a news headline or paragraph and press Enter.")
print("Type 'quit' to exit.\n")

while True:
    text = input("📰 Enter news text: ").strip()
    if text.lower() == "quit":
        print("Khuda hafiz! 👋")
        break
    if not text:
        print("Kuch toh likho yaar 😅")
        continue
    predict(text)