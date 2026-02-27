import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("Step 1: Loading dataset...")
data = pd.read_csv("data/news.csv", low_memory=False)

# ---------------- LABEL CREATION (2 CLASSES GUARANTEED) ----------------
fake_subjects = ['politics', 'left-news', 'government', 'conspiracy', 'unknown']

data['label'] = data['subject'].apply(
    lambda x: 0 if any(word in str(x).lower() for word in fake_subjects) else 1
)

print("Step 2: Labels created")
print(data['label'].value_counts())  # sanity check

# ---------------- TEXT PREPARATION ----------------
data['content'] = (
    data['title'].fillna('') + " " + data['text'].fillna('')
)

X = data['content']
y = data['label']

# ---------------- FAST TF-IDF (NO NLTK LOOP) ----------------
print("Step 3: TF-IDF Vectorization (FAST)...")
vectorizer = TfidfVectorizer(
    max_features=2000,
    stop_words='english',
    lowercase=True
)
X_vec = vectorizer.fit_transform(X)

# ---------------- TRAIN / TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

# ---------------- MODEL TRAINING ----------------
print("Step 4: Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ---------------- SAVE MODEL ----------------
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))
pickle.dump(model, open("model/model.pkl", "wb"))

print("✅ Model trained successfully!")