from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

if __package__:
    from .topics import SUPPORTED_TOPICS
else:
    from topics import SUPPORTED_TOPICS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student_questions.csv"
TRAINING_DATA_PATH = PROJECT_ROOT / "dataset" / "training_questions.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "student_doubt_router.joblib"
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
LOGISTIC_REGULARIZATION_PARAMETER = (
    "alpha" if "alpha" in LogisticRegression().get_params() else "C"
)
LOGISTIC_REGULARIZATION_VALUES = (
    [2.0, 1.0, 0.5]
    if LOGISTIC_REGULARIZATION_PARAMETER == "alpha"
    else [0.5, 1.0, 2.0]
)

PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
    "tfidf__min_df": [1, 2],
    f"classifier__{LOGISTIC_REGULARIZATION_PARAMETER}": LOGISTIC_REGULARIZATION_VALUES,
}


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


def load_training_dataset(path: Path = TRAINING_DATA_PATH) -> pd.DataFrame:
    """Load and validate the augmented training-only dataset."""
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
    original_data = load_dataset()
    _, X_test, _, y_test = split_dataset(original_data)
    training_data = load_training_dataset()
    X_train = training_data["question"]
    y_train = training_data["topic"]

    heldout_questions = {question.casefold() for question in X_test}
    training_questions = {question.casefold() for question in X_train}
    if heldout_questions.intersection(training_questions):
        raise ValueError("Training data overlaps the fixed held-out questions.")

    search = GridSearchCV(
        estimator=build_pipeline(),
        param_grid=PARAM_GRID,
        scoring="f1_macro",
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        refit=True,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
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

    print(f"Original benchmark rows: {len(original_data)}")
    print(f"Augmented training rows: {len(training_data)}")
    print("Training labels:\n", y_train.value_counts().reindex(SUPPORTED_TOPICS))
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Best CV macro F1: {search.best_score_:.4f}")
    print("Best parameters:", search.best_params_)
    print("Metrics:", evaluate_predictions(y_test, y_pred))
    print(
        "Classification report:\n",
        classification_report(y_test, y_pred, labels=SUPPORTED_TOPICS, zero_division=0),
    )
    print(
        "Confusion matrix (rows=actual, columns=predicted; labels="
        f"{SUPPORTED_TOPICS}):\n{confusion_matrix(y_test, y_pred, labels=SUPPORTED_TOPICS)}"
    )
    print(f"Misclassified samples: {len(incorrect)}")
    if incorrect.empty:
        print("No incorrect predictions on this held-out split.")
    else:
        print(incorrect.to_string(index=False))
    print(f"Saved fitted pipeline: {model_path}")


if __name__ == "__main__":
    main()
