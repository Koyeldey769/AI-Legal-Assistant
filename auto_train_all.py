import os
import json
import pickle
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

import torch
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sentence_transformers import SentenceTransformer

# ================= CONFIG ================= #
DATA_PATH = "data/legal_cases_full.csv"
REAL_WORLD_DIST = {"conviction": 0.70, "acquittal": 0.20, "other": 0.10}

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

print("\n📌 Loading dataset...")
df = pd.read_csv(DATA_PATH)

# Clean dataset
df["text"] = df["text"].fillna("").astype(str)
df["outcome_label"] = df["outcome_label"].fillna("other")

df = df[df["text"].str.strip() != ""]
df.reset_index(drop=True, inplace=True)
print("Data cleaned. Rows remaining:", len(df))

# ================= REAL-WORLD REDISTRIBUTION ================= #

print("\n📌 Rebalancing classes to match real-world distribution...")

target_size = len(df)
dist_map = {
    label: int(REAL_WORLD_DIST[label] * target_size)
    for label in REAL_WORLD_DIST
}

dfs = []
for label, target_count in dist_map.items():
    subset = df[df["outcome_label"] == label]
    if len(subset) > target_count:
        subset = subset.sample(target_count, random_state=42)
    else:
        subset = resample(subset, replace=True,
                          n_samples=target_count,
                          random_state=42)
    dfs.append(subset)

df = pd.concat(dfs).sample(frac=1, random_state=42).reset_index(drop=True)
print("Rebalanced dataset summary:")
print(df["outcome_label"].value_counts(normalize=True))

# ================= Label Encoding ================= #

label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["outcome_label"])

X_train, X_test, y_train, y_test = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

# ================= Train Logistic Regression ================= #

print("\n📌 Training Logistic Regression...")
vectorizer = TfidfVectorizer(max_features=60000, ngram_range=(1, 2),
                             stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
model_lr = LogisticRegression(max_iter=600, class_weight="balanced")
model_lr.fit(X_train_vec, y_train)

pickle.dump(model_lr, open("models/outcome_model.pkl", "wb"))
pickle.dump(vectorizer, open("models/tfidf_vectorizer.pkl", "wb"))

print("✔ Logistic Regression model saved.")

# ================= Train LegalBERT ================= #

print("\n⚙️ Initializing LegalBERT model...")
MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model_bert = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_encoder.classes_)
)

class LegalDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(texts, truncation=True, padding=True, max_length=512)
        self.labels = labels
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item
    def __len__(self):
        return len(self.labels)

train_data = LegalDataset(X_train, y_train)
test_data = LegalDataset(X_test, y_test)

training_args = TrainingArguments(
    output_dir="./bert_output",
    per_device_train_batch_size=2,
    num_train_epochs=2,
    logging_steps=20,
    save_total_limit=1,
    logging_dir="./logs"
)

trainer = Trainer(
    model=model_bert,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data
)

print("\n🚀 Training LegalBERT (2 Epochs)...")
trainer.train()

model_bert.save_pretrained("models/legalbert_model")
tokenizer.save_pretrained("models/legalbert_tokenizer")
pickle.dump(label_encoder, open("models/label_encoder.pkl","wb"))
print("✔ LegalBERT saved.")

# ================= Build Search Index ================= #

print("\n📌 Building search index...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
case_embeddings = embedder.encode(df["text"].tolist())
pickle.dump(case_embeddings, open("models/search_matrix.pkl","wb"))

meta = df[["title","court","citation"]].fillna("").to_dict(orient="records")
json.dump(meta, open("data/search_metadata.json","w",encoding="utf-8"), indent=2)

print("✔ Legal search index saved.")

print("\n🎯 AUTO-TRAIN COMPLETE SUCCESSFULLY!")
print("Models updated with REAL-WORLD distribution.\n")
