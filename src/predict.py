
from functools import lru_cache
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

if __package__:
    from .topics import SUPPORTED_TOPICS
else:
    from topics import SUPPORTED_TOPICS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_doubt_router.joblib"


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

    prediction = _load_model().predict([question.strip()])[0]
    if prediction not in SUPPORTED_TOPICS:
        raise RuntimeError(f"Model returned unsupported topic label: {prediction!r}.")
    return str(prediction)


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
