import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle, json, os

df = pd.read_csv("data/legal_cases_full.csv")

texts = df["text"].astype(str).tolist()

vectorizer = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), stop_words="english")
matrix = vectorizer.fit_transform(texts)

os.makedirs("models", exist_ok=True)
with open("models/search_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)
with open("models/search_matrix.pkl", "wb") as f:
    pickle.dump(matrix, f)

meta = df[["id", "title", "court", "citation"]].to_dict(orient="records")
with open("data/search_metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
