from flask import Flask, render_template, request, jsonify, session

import re
import json
import os
from collections import Counter

import pickle
import fitz  # PyMuPDF
import spacy

from sklearn.metrics.pairwise import linear_kernel, cosine_similarity

import torch
from transformers import BertTokenizer, BertForSequenceClassification
from sentence_transformers import SentenceTransformer

app = Flask(__name__)
app.secret_key = "SECURE_SECRET_CHANGE_THIS"

# ===================== IPC PUNISHMENT MAP ===================== #

IPC_PUNISHMENT_MAP = {
    "302": {"crime": "Murder",
            "punishment": "Death penalty or life imprisonment + fine"},
    "307": {"crime": "Attempt to murder",
            "punishment": "Up to 10 years imprisonment + fine (life if injuries caused)"},
    "323": {"crime": "Voluntarily causing hurt",
            "punishment": "Up to 1 year imprisonment or ₹1,000 fine or both"},
    "324": {"crime": "Causing hurt with dangerous weapon",
            "punishment": "Up to 3 years imprisonment + fine"},
    "325": {"crime": "Grievous hurt",
            "punishment": "Up to 7 years imprisonment + fine"},
    "326": {"crime": "Causing grievous hurt by dangerous weapon",
            "punishment": "Up to life imprisonment or 10 years + fine"},
    "326A": {"crime": "Acid attack",
             "punishment": "Minimum 10 years — may extend to life + fine"},
    "354": {"crime": "Outraging modesty of woman",
            "punishment": "Up to 2 years imprisonment + fine"},
    "354A": {"crime": "Sexual harassment",
            "punishment": "Up to 3 years imprisonment + fine"},
    "363": {"crime": "Kidnapping",
            "punishment": "Up to 7 years imprisonment + fine"},
    "364A": {"crime": "Kidnapping for ransom",
             "punishment": "Death penalty or life imprisonment"},
    "379": {"crime": "Theft",
            "punishment": "Up to 3 years imprisonment or fine or both"},
    "392": {"crime": "Robbery",
            "punishment": "Up to 10 years imprisonment + fine"},
    "394": {"crime": "Voluntarily causing hurt in robbery",
            "punishment": "Up to life imprisonment or 10 years + fine"},
    "420": {"crime": "Cheating",
            "punishment": "Up to 7 years imprisonment + fine"},
    "498A": {"crime": "Cruelty to married woman",
             "punishment": "Up to 3 years imprisonment + fine"},
    "506": {"crime": "Criminal intimidation",
            "punishment": "Up to 7 years imprisonment or fine"},
    "451": {"crime": "House-trespass",
            "punishment": "Up to 2 years imprisonment + fine"}
}

# ===================== LOAD NLP MODELS ===================== #

# Classic ML model (Logistic Regression + TF-IDF)
MODEL = None
VECTORIZER = None

try:
    with open(os.path.join("models", "outcome_model.pkl"), "rb") as f:
        MODEL = pickle.load(f)
    with open(os.path.join("models", "tfidf_vectorizer.pkl"), "rb") as f:
        VECTORIZER = pickle.load(f)
    print("Outcome ML model loaded.")
except Exception as e:
    print("⚠️ Fallback on rule-based prediction. Reason:", e)

# spaCy NER
try:
    NLP = spacy.load("en_core_web_sm")
    print("spaCy loaded.")
except Exception as e:
    NLP = None
    print("⚠️ spaCy missing. Run: python -m spacy download en_core_web_sm")
    print("Reason:", e)

# Optional: BERT Legal model (if you trained it)
BERT_MODEL = None
BERT_TOKENIZER = None
LABEL_ENCODER = None

try:
    BERT_MODEL = BertForSequenceClassification.from_pretrained("models/legalbert_model")
    BERT_TOKENIZER = BertTokenizer.from_pretrained("models/legalbert_tokenizer")
    with open("models/label_encoder.pkl", "rb") as f:
        LABEL_ENCODER = pickle.load(f)
    BERT_MODEL.eval()
    print("LegalBERT model loaded.")
except Exception as e:
    print("ℹ️ LegalBERT not available, will use ML / rules. Reason:", e)

# Optional: Semantic chat encoder
CHAT_EMBEDDER = None
try:
    CHAT_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    print("Semantic chat model loaded.")
except Exception as e:
    print("ℹ️ SentenceTransformer not available, will use simple chat. Reason:", e)

# ===================== UTILS ===================== #

def simple_summarize(text, max_sentences=5):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if len(sentences) <= max_sentences:
        return text
    words = re.findall(r'\w+', text.lower())
    freq = Counter(words)
    scores = []
    for sent in sentences:
        w = re.findall(r'\w+', sent.lower())
        if not w:
            continue
        score = sum(freq[x] for x in w) / len(w)
        scores.append((score, sent))
    top = sorted(scores, reverse=True)[:max_sentences]
    return " ".join([s for _, s in sorted(top, key=lambda x: sentences.index(x[1]))])


def extract_text_from_pdf(file):
    if not file:
        return ""
    pdf_bytes = file.read()
    if not pdf_bytes:
        return ""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = "".join([p.get_text() for p in doc])
    doc.close()
    return text


def extract_legal_entities(text):
    sections = re.findall(r'(Section\s+\d+[A-Z]?\s*(?:IPC|CrPC)?)', text, flags=re.I)
    ipc = re.findall(r'(Section\s+\d+[A-Z]?\s*IPC)', text, flags=re.I)
    crpc = re.findall(r'(Section\s+\d+[A-Z]?\s*CrPC)', text, flags=re.I)
    dates = re.findall(r'\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b', text)
    acts = re.findall(r'(NDPS Act|Evidence Act|IT Act|Companies Act|Income Tax Act|POCSO|NI Act|Domestic Violence Act)',
                      text, flags=re.I)

    plaintiff = re.findall(r'Plaintiff[:\- ]+([A-Za-z\s.]+)', text)
    defendant = re.findall(r'Defendant[:\- ]+([A-Za-z\s.]+)', text)

    entities = {
        "ipc_sections": sorted(set(ipc)),
        "crpc_sections": sorted(set(crpc)),
        "sections_all": sorted(set(sections)),
        "acts": sorted(set(acts)),
        "dates": sorted(set(dates)),
        "plaintiffs": [p.strip() for p in plaintiff],
        "defendants": [d.strip() for d in defendant],
        "persons": [],
        "orgs": [],
        "locations": [],
        "offence_map": {},
        "punishment_map": {}
    }

    # NER via spaCy
    if NLP:
        doc = NLP(text)
        entities["persons"] = sorted({e.text for e in doc.ents if e.label_ == "PERSON"})
        entities["orgs"] = sorted({e.text for e in doc.ents if e.label_ == "ORG"})
        entities["locations"] = sorted({e.text for e in doc.ents if e.label_ == "GPE"})

    # IPC section -> crime & punishment
    offence_map = {}
    punishment_map = {}
    for sec in entities["ipc_sections"]:
        m = re.search(r'Section\s+(\d+[A-Z]?)', sec, flags=re.I)
        if not m:
            continue
        num = m.group(1)
        if num in IPC_PUNISHMENT_MAP:
            offence_map[sec] = IPC_PUNISHMENT_MAP[num]["crime"]
            punishment_map[sec] = IPC_PUNISHMENT_MAP[num]["punishment"]

    entities["offence_map"] = offence_map
    entities["punishment_map"] = punishment_map

    return entities

# ===================== OUTCOME PREDICTION ===================== #

def dummy_outcome_prediction(text):
    t = text.lower()
    score = 0
    if "beyond reasonable doubt" in t:
        score += 2
    if "acquitted" in t or "benefit of doubt" in t:
        score -= 2
    if "eyewitness" in t or "recovered" in t:
        score += 1
    if "hostile witness" in t or "lack of evidence" in t:
        score -= 1

    if score >= 2:
        return {"predicted_outcome": "Likely Conviction (rule-based)", "confidence": 80.0}
    elif score <= -2:
        return {"predicted_outcome": "Likely Acquittal (rule-based)", "confidence": 80.0}
    else:
        return {"predicted_outcome": "Outcome uncertain (rule-based)", "confidence": 50.0}


def ml_outcome_prediction(text):
    if MODEL is None or VECTORIZER is None:
        return dummy_outcome_prediction(text)

    vec = VECTORIZER.transform([text])
    label = MODEL.predict(vec)[0]
    prob = max(MODEL.predict_proba(vec)[0])

    label_map = {
        "conviction": "Likely Conviction",
        "acquittal": "Likely Acquittal",
        "other": "Other / Mixed"
    }
    return {
        "predicted_outcome": label_map.get(label, label),
        "confidence": round(prob * 100, 1)
    }


def bert_outcome_prediction(text):
    if BERT_MODEL is None or BERT_TOKENIZER is None or LABEL_ENCODER is None:
        return ml_outcome_prediction(text)

    inputs = BERT_TOKENIZER(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    with torch.no_grad():
        outputs = BERT_MODEL(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).flatten().numpy()

    idx = probs.argmax()
    label = LABEL_ENCODER.inverse_transform([idx])[0]
    confidence = round(float(probs[idx]) * 100, 2)

    label_map = {
        "conviction": "Likely Conviction",
        "acquittal": "Likely Acquittal",
        "other": "Mixed Outcome / Judicial Discretion"
    }

    return {
        "predicted_outcome": label_map.get(label, label),
        "confidence": confidence
    }


def outcome_prediction(text):
    """
    Unified interface:
    1) Try BERT
    2) Else ML
    3) Else dummy rules
    """
    if BERT_MODEL is not None and BERT_TOKENIZER is not None and LABEL_ENCODER is not None:
        return bert_outcome_prediction(text)
    if MODEL is not None and VECTORIZER is not None:
        return ml_outcome_prediction(text)
    return dummy_outcome_prediction(text)

# ===================== PRECEDENT SEARCH ===================== #

SEARCH_VECTORIZER = None   # for TF-IDF-based index
SEARCH_MATRIX = None       # TF-IDF matrix OR sentence embeddings
SEARCH_META = []

def load_search():
    global SEARCH_VECTORIZER, SEARCH_MATRIX, SEARCH_META
    try:
        if os.path.exists("models/search_vectorizer.pkl"):
            with open("models/search_vectorizer.pkl", "rb") as f:
                SEARCH_VECTORIZER = pickle.load(f)
        else:
            SEARCH_VECTORIZER = None

        if os.path.exists("models/search_matrix.pkl"):
            with open("models/search_matrix.pkl", "rb") as f:
                SEARCH_MATRIX = pickle.load(f)
        else:
            SEARCH_MATRIX = None

        if os.path.exists("data/search_metadata.json"):
            with open("data/search_metadata.json", "r", encoding="utf-8") as f:
                SEARCH_META = json.load(f)
        else:
            SEARCH_META = []

        if SEARCH_MATRIX is not None and SEARCH_META:
            print("Precedent search index loaded.")
        else:
            print("ℹ️ Search index not fully available.")
    except Exception as e:
        print("ℹ️ No advanced precedent index found. Reason:", e)
        SEARCH_VECTORIZER = None
        SEARCH_MATRIX = None
        SEARCH_META = []

load_search()


def improved_precedent_search(text, outcome, ipc_sections, top_k=5):
    if not SEARCH_META or SEARCH_MATRIX is None:
        return []

    # Decide search mode:
    # 1) If TF-IDF vectorizer exists → use linear_kernel
    # 2) Else if CHAT_EMBEDDER exists and SEARCH_MATRIX are embeddings → use cosine_similarity
    if SEARCH_VECTORIZER is not None:
        q_vec = SEARCH_VECTORIZER.transform([text])
        sims = linear_kernel(q_vec, SEARCH_MATRIX)[0]
    else:
        if CHAT_EMBEDDER is None:
            return []
        q_vec = CHAT_EMBEDDER.encode([text])
        sims = cosine_similarity(q_vec, SEARCH_MATRIX)[0]

    ipc_nums = {re.search(r'(\d+)', s).group(1) for s in ipc_sections if re.search(r'(\d+)', s)}
    results = []

    for idx, base in enumerate(sims):
        meta = SEARCH_META[idx]
        title_lower = meta.get("title", "").lower()
        score = float(base)

        # section boost
        for num in ipc_nums:
            if num in title_lower:
                score += 0.25

        # outcome boost
        if ("convict" in outcome.lower() and "convict" in title_lower) or \
           ("acquit" in outcome.lower() and "acquit" in title_lower):
            score += 0.15

        results.append({
            "title": meta.get("title", ""),
            "court": meta.get("court", ""),
            "citation": meta.get("citation", ""),
            "score": round(score, 3)
        })

    return sorted(results, key=lambda x: x["score"], reverse=True)[:top_k]

# ===================== CHAT SUPPORT ===================== #

STOPWORDS = {"the","and","a","an","of","in","on","for","with","to","from","is","are","was","were"}

def simple_keyword_answer(q, text):
    q_words = [w.lower() for w in re.findall(r'\w+', q) if w.lower() not in STOPWORDS]
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    best = sorted(sents, key=lambda s: sum(w.lower() in s.lower() for w in q_words), reverse=True)
    return best[0] if best else "I couldn’t find that in this case."


def semantic_answer(q, text):
    if CHAT_EMBEDDER is None:
        return simple_keyword_answer(q, text)

    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    if not sents:
        return "No case text loaded."

    sent_embs = CHAT_EMBEDDER.encode(sents)
    q_emb = CHAT_EMBEDDER.encode([q])
    sims = cosine_similarity(q_emb, sent_embs)[0]
    top_idx = sims.argsort()[-3:][::-1]
    return " ".join(sents[i] for i in top_idx)


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json() or {}
    q = data.get("question", "").strip()
    text = session.get("case_text", "")
    if not q:
        return jsonify({"answer": "Ask a question about this case."})
    if not text:
        return jsonify({"answer": "Please upload or paste a case first, then try chatting."})
    ans = semantic_answer(q, text)
    return jsonify({"answer": ans})

# ===================== ROUTES ===================== #

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        case_text = request.form.get("case_text", "").strip()
        pdf = request.files.get("pdf_file")
        pdf_text = extract_text_from_pdf(pdf) if pdf else ""
        full = (pdf_text + "\n" + case_text).strip()

        if not full:
            return render_template("index.html", error="Upload a PDF and/or paste case details.")

        session["case_text"] = full

        summary = simple_summarize(full)
        entities = extract_legal_entities(full)
        prediction = outcome_prediction(full)
        similar = improved_precedent_search(full, prediction["predicted_outcome"], entities["ipc_sections"], 5)

        return render_template(
            "result.html",
            original_text=full,
            summary=summary,
            entities=entities,
            prediction=prediction,
            similar_cases=similar
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True, port=5090)
