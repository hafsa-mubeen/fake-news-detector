import pandas as pd
import nltk
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

print("=" * 50)
print("   Fake News Detector — Training")
print("=" * 50)

# ── Load data ─────────────────────────────────────
print("\n📂 Loading dataset...")

fake = pd.read_csv("data/Fake.csv")
real = pd.read_csv("data/True.csv")

fake["label"] = 0   # 0 = Fake
real["label"] = 1   # 1 = Real

df = pd.concat([fake, real], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

print(f"   Total articles loaded: {len(df)}")
print(f"   Fake: {len(fake)}  |  Real: {len(real)}")

# ── Clean text ────────────────────────────────────
print("\n🧹 Cleaning text...")
stop_words = set(stopwords.words('english'))

def clean(text):
    text = str(text).lower()
    words = text.split()
    words = [w for w in words if w.isalpha() and w not in stop_words]
    return " ".join(words)

df["clean_text"] = (df["title"] + " " + df["text"]).apply(clean)

# ── Split ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"], df["label"], test_size=0.2, random_state=42
)

# ── Vectorize ─────────────────────────────────────
print("🔢 Vectorizing text (TF-IDF)...")
vectorizer = TfidfVectorizer(max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ── Train ─────────────────────────────────────────
print("🤖 Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# ── Evaluate ──────────────────────────────────────
preds = model.predict(X_test_vec)
acc   = accuracy_score(y_test, preds)

print(f"\n✅ Training complete!")
print(f"   Accuracy: {acc * 100:.2f}%")
print("\n" + classification_report(y_test, preds, target_names=["Fake", "Real"]))

# ── Save model ────────────────────────────────────
os.makedirs("model", exist_ok=True)
with open("model/model.pkl",      "wb") as f: pickle.dump(model,      f)
with open("model/vectorizer.pkl", "wb") as f: pickle.dump(vectorizer, f)

print("💾 Model saved to model/ folder")
print("\nNow run: python3 predict.py")