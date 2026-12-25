"""Threshold selection and held-out evaluation for out-of-scope rejection."""

from pathlib import Path
from typing import Sequence

import pandas as pd

if __package__:
    from .predict import _classify_probabilities, _load_model
    from .topics import OUT_OF_SCOPE, SUPPORTED_TOPICS
else:
    from predict import _classify_probabilities, _load_model
    from topics import OUT_OF_SCOPE, SUPPORTED_TOPICS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALIDATION_PATH = PROJECT_ROOT / "dataset" / "out_of_scope_validation.csv"
EVALUATION_PATH = PROJECT_ROOT / "dataset" / "out_of_scope_evaluation.csv"
MINIMUM_VALIDATION_ACCEPTANCE = 0.95
CONFIDENCE_CANDIDATES = tuple(value / 100 for value in range(20, 91, 5))
MARGIN_CANDIDATES = tuple(value / 100 for value in range(0, 51, 5))


def load_labeled_questions(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    if list(data.columns) != ["question", "topic"]:
        raise ValueError(f"{path} must have question and topic columns.")
    if data.empty or data["question"].isna().any() or data["topic"].isna().any():
        raise ValueError(f"{path} must contain non-empty questions and labels.")
    if data["question"].str.strip().eq("").any():
        raise ValueError(f"{path} contains blank questions.")
    if data["question"].str.strip().str.casefold().duplicated().any():
        raise ValueError(f"{path} contains duplicate questions.")
    labels = set(data["topic"])
    if not labels.issubset(set(SUPPORTED_TOPICS) | {OUT_OF_SCOPE}):
        raise ValueError(f"{path} contains unsupported topic labels.")
    if not data["topic"].eq(OUT_OF_SCOPE).any() or not data["topic"].isin(SUPPORTED_TOPICS).any():
        raise ValueError(f"{path} must contain both in-scope and out-of-scope questions.")
    return data


def predict_rows(
    data: pd.DataFrame,
    min_confidence: float,
    min_margin: float,
) -> list[str]:
    model = _load_model()
    probabilities = model.predict_proba(data["question"].tolist())
    return [
        _classify_probabilities(row, model.classes_, min_confidence, min_margin)
        for row in probabilities
    ]


def rejection_rates(
    data: pd.DataFrame,
    predictions: Sequence[str],
) -> tuple[float, float]:
    in_scope = data["topic"].isin(SUPPORTED_TOPICS)
    out_of_scope = data["topic"].eq(OUT_OF_SCOPE)
    if len(predictions) != len(data):
        raise ValueError("Prediction count must match the labeled question count.")
    in_scope_acceptance = sum(
        predicted != OUT_OF_SCOPE
        for predicted, expected in zip(predictions, data["topic"])
        if expected in SUPPORTED_TOPICS
    ) / int(in_scope.sum())
    out_of_scope_rejection = sum(
        predicted == OUT_OF_SCOPE
        for predicted, expected in zip(predictions, data["topic"])
        if expected == OUT_OF_SCOPE
    ) / int(out_of_scope.sum())
    return in_scope_acceptance, out_of_scope_rejection


def select_thresholds(data: pd.DataFrame) -> tuple[float, float]:
    model = _load_model()
    probabilities = model.predict_proba(data["question"].tolist())
    best: tuple[tuple[float, float, float, float], float, float] | None = None
    for confidence in CONFIDENCE_CANDIDATES:
        for margin in MARGIN_CANDIDATES:
            predictions = [
                _classify_probabilities(row, model.classes_, confidence, margin)
                for row in probabilities
            ]
            acceptance, rejection = rejection_rates(data, predictions)
            if acceptance < MINIMUM_VALIDATION_ACCEPTANCE:
                continue
            score = (rejection, acceptance, confidence, margin)
            if best is None or score > best[0]:
                best = (score, confidence, margin)
    if best is None:
        raise ValueError("No candidate thresholds meet the validation acceptance target.")
    return best[1], best[2]


def main() -> None:
    validation = load_labeled_questions(VALIDATION_PATH)
    evaluation = load_labeled_questions(EVALUATION_PATH)
    confidence, margin = select_thresholds(validation)
    validation_rates = rejection_rates(
        validation, predict_rows(validation, confidence, margin)
    )
    evaluation_rates = rejection_rates(
        evaluation, predict_rows(evaluation, confidence, margin)
    )
    print(f"Selected thresholds: confidence={confidence:.2f}, margin={margin:.2f}")
    print(
        "Validation: "
        f"in-scope acceptance={validation_rates[0]:.1%} "
        f"({int(validation_rates[0] * validation['topic'].isin(SUPPORTED_TOPICS).sum())}/"
        f"{validation['topic'].isin(SUPPORTED_TOPICS).sum()}), "
        f"out-of-scope rejection={validation_rates[1]:.1%} "
        f"({int(validation_rates[1] * validation['topic'].eq(OUT_OF_SCOPE).sum())}/"
        f"{validation['topic'].eq(OUT_OF_SCOPE).sum()})"
    )
    print(
        "Held-out evaluation: "
        f"in-scope acceptance={evaluation_rates[0]:.1%} "
        f"({int(evaluation_rates[0] * evaluation['topic'].isin(SUPPORTED_TOPICS).sum())}/"
        f"{evaluation['topic'].isin(SUPPORTED_TOPICS).sum()}), "
        f"out-of-scope rejection={evaluation_rates[1]:.1%} "
        f"({int(evaluation_rates[1] * evaluation['topic'].eq(OUT_OF_SCOPE).sum())}/"
        f"{evaluation['topic'].eq(OUT_OF_SCOPE).sum()})"
    )


if __name__ == "__main__":
    main()
