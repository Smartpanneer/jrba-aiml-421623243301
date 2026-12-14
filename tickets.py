
import re
import sys
from pathlib import Path

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


# 1. Ticket categories
CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# 2. Clean ticket text
def clean_text(text):
    text = str(text).lower()

    # Keep only lowercase letters, numbers and spaces
    text = re.sub(r"[^a-z0-9 ]", " ", text)

    # Replace repeated spaces with one space
    text = re.sub(r"\s+", " ", text)

    # Remove leading and trailing spaces
    return text.strip()


# 3. Build TF-IDF and Naive Bayes pipeline
def build_text_model():

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                preprocessor=clean_text,
                ngram_range=(1, 2)
            )
        ),
        (
            "nb",
            MultinomialNB(alpha=0.1)
        )
    ])


# 4. Train and evaluate the model
def train_and_evaluate(df):

    X = df["text"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ), 3
        )
    }

    return model, metrics, X_test, y_test


# 5. Find the most important words for a category
def top_words(model, category, n=5):

    nb = model.named_steps["nb"]

    tfidf = model.named_steps["tfidf"]

    feature_names = tfidf.get_feature_names_out()

    # Find the category's position
    class_index = list(nb.classes_).index(category)

    # Get feature scores for this category
    scores = nb.feature_log_prob_[class_index]

    # Sort by highest score, then alphabetically
    ranked_indices = sorted(
        range(len(feature_names)),
        key=lambda i: (-scores[i], feature_names[i])
    )

    return [
        feature_names[i]
        for i in ranked_indices[:n]
    ]


# 6. Predict a new ticket with confidence threshold
def predict_ticket(model, text, min_confidence=0.5):

    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()

    category = model.classes_[best_index]

    probability = probabilities[best_index]

    # Send uncertain predictions to a human
    if probability < min_confidence:
        category = "needs_human"

    return category, round(float(probability), 2)


# 7. Main command-line function
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    # Handle missing ticket text
    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    # Join all command-line words into one ticket
    ticket_text = " ".join(argv)

    # Load ticket dataset
    data_path = Path("data") / "tickets.csv"

    df = pd.read_csv(data_path)

    # Train model using all available ticket records
    model = build_text_model()

    model.fit(
        df["text"],
        df["category"]
    )

    # Predict the new ticket
    category, probability = predict_ticket(
        model,
        ticket_text
    )

    # Print result
    if category == "needs_human":
        print(
            f"needs_human ({probability:.2f}) - send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
