# disease_model.py
import json
import re
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Download NLTK requirements (only first time)
import nltk
try:
    nltk.data.find('corpora/wordnet')
except:
    nltk.download('wordnet')
    nltk.download('stopwords')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# -------------------------------------
# 1. Synonym mapping (Very Important)
# -------------------------------------
synonyms = {
    "rashes": "rash",
    "rash": "rash",
    "skin allergy": "allergy",
    "cold": "common cold",
    "throat pain": "sore throat",
    "head hurting": "headache",
    "head pain": "headache",
    "light sensitive": "light sensitivity",
    "vomiting": "vomit",
    "throwing up": "vomit",
    "stomach pain": "abdominal pain",
    "stomach ache": "abdominal pain",
    "urination pain": "burning urination",
    "pee pain": "burning urination",
    "breathing problem": "shortness of breath",
    "breathless": "shortness of breath"
}

def apply_synonyms(text):
    text = text.lower()
    for word in synonyms:
        if word in text:
            text = text.replace(word, synonyms[word])
    return text

# -------------------------------------
# 2. Clean + preprocess user sentence
# -------------------------------------
def preprocess(text):
    text = text.lower()
    text = apply_synonyms(text)
    text = re.sub(r'[^a-zA-Z ]+', ' ', text)

    tokens = text.split()
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]

    return " ".join(tokens)

# -------------------------------------
# 3. Load diseases dataset
# -------------------------------------
with open("diseases.json", "r", encoding="utf-8") as f:
    diseases = json.load(f)

texts = []
labels = []

for disease, info in diseases.items():
    symptom_text = " ".join(info["symptoms"])
    full_text = preprocess(symptom_text + " " + info.get("description", ""))
    texts.append(full_text)
    labels.append(disease)

# -------------------------------------
# 4. TF-IDF + Logistic Regression
# -------------------------------------
vectorizer = TfidfVectorizer(ngram_range=(1,2))  # bi-grams better for NL
X = vectorizer.fit_transform(texts)

model = LogisticRegression(max_iter=300)
model.fit(X, labels)

# -------------------------------------
# 5. Prediction function
# -------------------------------------
def predict_disease(symptom_input):
    processed = preprocess(symptom_input)
    vec = vectorizer.transform([processed])
    pred = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]
    confidence = float(prob[list(model.classes_).index(pred)])
    
    return {
        "disease": pred,
        "confidence": round(confidence, 3)
    }
