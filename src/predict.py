
from functools import lru_cache
from math import isclose, isfinite
from pathlib import Path
from typing import Sequence

import joblib
from sklearn.pipeline import Pipeline

if __package__:
    from .topics import OUT_OF_SCOPE, SUPPORTED_TOPICS
else:
    from topics import OUT_OF_SCOPE, SUPPORTED_TOPICS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_doubt_router.joblib"
MIN_CONFIDENCE = 0.35
MIN_MARGIN = 0.05


@lru_cache(maxsize=1)
def _load_model() -> Pipeline:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. "
            "Run `python -m src.train` to create it."
        )
    model = joblib.load(MODEL_PATH)
    if not isinstance(model, Pipeline):
        raise TypeError(f"Expected a scikit-learn Pipeline in {MODEL_PATH}.")
    return model


def _classify_probabilities(
    probabilities: Sequence[float],
    classes: Sequence[str],
    min_confidence: float = MIN_CONFIDENCE,
    min_margin: float = MIN_MARGIN,
) -> str:
    if len(probabilities) != len(classes) or len(classes) < 2:
        raise RuntimeError("Model returned an invalid probability distribution.")

    ranked = sorted(
        ((float(probability), str(label)) for probability, label in zip(probabilities, classes)),
        reverse=True,
    )
    confidence, prediction = ranked[0]
    margin = confidence - ranked[1][0]
    if not isfinite(confidence) or not isfinite(margin):
        raise RuntimeError("Model returned non-finite class probabilities.")
    if prediction not in SUPPORTED_TOPICS:
        raise RuntimeError(f"Model returned unsupported topic label: {prediction!r}.")
    confidence_too_low = confidence < min_confidence and not isclose(
        confidence, min_confidence, rel_tol=0.0, abs_tol=1e-12
    )
    margin_too_low = margin < min_margin and not isclose(
        margin, min_margin, rel_tol=0.0, abs_tol=1e-12
    )
    if confidence_too_low or margin_too_low:
        return OUT_OF_SCOPE
    return prediction


def route(question: str) -> str:
    """
    Classify a student question into a topic.

    Args:
        question: Student's question.

    Returns:
        Predicted topic.
    """
    if not isinstance(question, str):
        raise TypeError("Question must be a string.")
    if not question.strip():
        raise ValueError("Please enter a valid question.")

    model = _load_model()
    probabilities = model.predict_proba([question.strip()])[0]
    return _classify_probabilities(probabilities, model.classes_)


if __name__ == "__main__":
    test_questions = [
        "How do I create a dictionary in Python?",
        "Explain binary search algorithm.",
        "What is the probability of getting a six on a dice?"
    ]

    for question in test_questions:
        print(f"Question: {question}")
        print(f"Predicted topic: {route(question)}")
        print("-" * 50)
