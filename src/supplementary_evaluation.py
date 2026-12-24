from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

if __package__:
    from .topics import SUPPORTED_TOPICS
    from .train import DATA_PATH, MODEL_PATH, load_dataset, validate_dataset
else:
    from topics import SUPPORTED_TOPICS
    from train import DATA_PATH, MODEL_PATH, load_dataset, validate_dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUPPLEMENTARY_DATA_PATH = PROJECT_ROOT / "dataset" / "supplementary_error_analysis.csv"


def load_supplementary_dataset(path: Path = SUPPLEMENTARY_DATA_PATH) -> pd.DataFrame:
    """Load labeled supplementary questions and reject overlap with the original corpus."""
    data = validate_dataset(pd.read_csv(path))
    original_questions = {
        question.strip().casefold() for question in load_dataset()["question"]
    }
    supplementary_questions = {
        question.strip().casefold() for question in data["question"]
    }
    overlap = sorted(original_questions.intersection(supplementary_questions))
    if overlap:
        raise ValueError(
            f"Supplementary questions overlap the original dataset: {overlap}."
        )
    return data


def evaluate_supplementary_questions(
    data_path: Path = SUPPLEMENTARY_DATA_PATH,
    model_path: Path = MODEL_PATH,
) -> pd.DataFrame:
    """Evaluate the saved fitted pipeline without fitting or modifying it."""
    data = load_supplementary_dataset(data_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model not found at {model_path}.")

    model = joblib.load(model_path)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected a scikit-learn Pipeline in {model_path}.")
    if set(model.classes_) != set(SUPPORTED_TOPICS):
        raise ValueError(
            f"Model labels {model.classes_.tolist()} do not match {SUPPORTED_TOPICS}."
        )

    results = data.rename(columns={"topic": "actual_topic"}).copy()
    results["predicted_topic"] = model.predict(results["question"])
    results["is_correct"] = results["actual_topic"] == results["predicted_topic"]
    return results
