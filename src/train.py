from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

if __package__:
    from .topics import SUPPORTED_TOPICS
else:
    from topics import SUPPORTED_TOPICS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student_questions.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "student_doubt_router.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def validate_dataset(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the question/label schema and return the unchanged dataset."""
    expected_columns = ["question", "topic"]
    if list(data.columns) != expected_columns:
        raise ValueError(f"Dataset columns must be {expected_columns}.")
    if data.empty:
        raise ValueError("Dataset must contain at least one labeled question.")
    if data[expected_columns].isna().any().any():
        raise ValueError("Dataset contains missing questions or topic labels.")

    questions = data["question"].astype("string").str.strip()
    if questions.eq("").any():
        raise ValueError("Dataset contains blank questions.")
    if questions.str.casefold().duplicated().any():
        raise ValueError("Dataset contains duplicate questions (ignoring case and whitespace).")

    labels = data["topic"].astype("string")
    unknown_labels = sorted(set(labels) - set(SUPPORTED_TOPICS))
    if unknown_labels:
        raise ValueError(f"Dataset contains unsupported topic labels: {unknown_labels}.")
    if labels.str.strip().ne(labels).any():
        raise ValueError("Topic labels must not have leading or trailing whitespace.")

    counts = labels.value_counts()
    insufficient = [topic for topic in SUPPORTED_TOPICS if counts.get(topic, 0) < 2]
    if insufficient:
        raise ValueError(f"Each topic needs at least two examples for stratified splitting: {insufficient}.")
    return data


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the labeled question dataset."""
    return validate_dataset(pd.read_csv(path))


def split_dataset(data: pd.DataFrame):
    """Create the reproducible, stratified 80/20 train-test split."""
    validate_dataset(data)
    return train_test_split(
        data["question"],
        data["topic"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data["topic"],
    )


def build_pipeline() -> Pipeline:
    """Build the complete TF-IDF and Logistic Regression classifier."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            ),
        ]
    )


def evaluate_predictions(y_true, y_pred) -> dict[str, float]:
    """Return accuracy and macro-averaged classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def save_pipeline(model: Pipeline, path: Path = MODEL_PATH) -> Path:
    """Persist the complete fitted pipeline and return its destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def main() -> None:
    data = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(data)
    model = build_pipeline()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results = pd.DataFrame(
        {
            "question": X_test.to_numpy(),
            "actual_topic": y_test.to_numpy(),
            "predicted_topic": y_pred,
        }
    )
    incorrect = results[results["actual_topic"] != results["predicted_topic"]]
    model_path = save_pipeline(model)

    print(f"Dataset rows: {len(data)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print("Metrics:", evaluate_predictions(y_test, y_pred))
    print(f"Misclassified samples: {len(incorrect)}")
    if incorrect.empty:
        print("No incorrect predictions on this held-out split.")
    else:
        print(incorrect.to_string(index=False))
    print(f"Saved fitted pipeline: {model_path}")


if __name__ == "__main__":
    main()
