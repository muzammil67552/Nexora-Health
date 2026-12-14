from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET = BASE_DIR / "datasets" / "symptoms.csv"
MODEL_PATH = BASE_DIR / "ai_models" / "disease_model.joblib"
VECTORIZER_PATH = BASE_DIR / "ai_models" / "symptom_vectorizer.joblib"


def expand_training_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        symptoms = [item.strip() for item in row["symptoms"].split("|")]
        rows.append({"text": " ".join(symptoms), "disease": row["disease"]})
        for symptom in symptoms:
            rows.append({"text": symptom, "disease": row["disease"]})
        rows.append({"text": f"{row['disease']} symptoms " + " ".join(symptoms), "disease": row["disease"]})
    return pd.DataFrame(rows)


def train() -> None:
    raw = pd.read_csv(DATASET)
    df = expand_training_rows(raw)
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["disease"], test_size=0.25, random_state=42, stratify=df["disease"]
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)
    model = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=120, random_state=42)),
            ("lr", LogisticRegression(max_iter=1000)),
            ("nb", MultinomialNB()),
        ],
        voting="soft",
    )
    model.fit(x_train_vec, y_train)
    print(classification_report(y_test, model.predict(x_test_vec), zero_division=0))
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
