import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

import src.predict as predictor
from src.supplementary_evaluation import (
    evaluate_supplementary_questions,
    load_supplementary_dataset,
)
from src.train import (
    MODEL_PATH,
    build_pipeline,
    load_dataset,
    load_training_dataset,
    split_dataset,
    validate_dataset,
)
from src.topics import SUPPORTED_TOPICS


class DatasetValidationTests(unittest.TestCase):
    def test_dataset_has_expected_labels_and_reproducible_stratified_split(self):
        data = load_dataset()
        self.assertEqual(len(data), 90)
        self.assertEqual(data["topic"].value_counts().to_dict(), {topic: 30 for topic in SUPPORTED_TOPICS})

        first_split = split_dataset(data)
        second_split = split_dataset(data)
        for first, second in zip(first_split, second_split):
            pd.testing.assert_series_equal(first, second)
        self.assertEqual(first_split[3].value_counts().to_dict(), {topic: 6 for topic in SUPPORTED_TOPICS})

    def test_augmented_training_data_is_balanced_and_excludes_all_evaluation_questions(self):
        original = load_dataset()
        training = load_training_dataset()
        _, X_test, _, _ = split_dataset(original)
        supplementary = load_supplementary_dataset()

        self.assertEqual(len(training), 132)
        self.assertEqual(
            training["topic"].value_counts().to_dict(),
            {topic: 44 for topic in SUPPORTED_TOPICS},
        )
        training_questions = {question.strip().casefold() for question in training["question"]}
        heldout_questions = {question.strip().casefold() for question in X_test}
        supplementary_questions = {
            question.strip().casefold() for question in supplementary["question"]
        }
        self.assertFalse(training_questions.intersection(heldout_questions))
        self.assertFalse(training_questions.intersection(supplementary_questions))

        dsa_questions = set(
            training.loc[training["topic"] == "DSA", "question"].str.casefold()
        )
        for required_question in (
            "what is dsa?",
            "explain data structures.",
            "what is an algorithm?",
            "explain stack and queue.",
            "what is binary search?",
            "explain linked lists.",
            "what is time complexity?",
        ):
            self.assertIn(required_question, dsa_questions)

    def test_validation_rejects_duplicate_questions_case_insensitively(self):
        data = pd.DataFrame(
            {"question": ["What is a list?", " what is a LIST? "], "topic": ["Python Basics"] * 2}
        )
        with self.assertRaisesRegex(ValueError, "duplicate questions"):
            validate_dataset(data)

    def test_validation_rejects_unknown_labels_and_blank_questions(self):
        unknown = pd.DataFrame(
            {
                "question": ["Question A", "Question B", "Question C"],
                "topic": ["Unknown", "DSA", "Aptitude"],
            }
        )
        with self.assertRaisesRegex(ValueError, "unsupported topic"):
            validate_dataset(unknown)

        blank = pd.DataFrame(
            {"question": [" ", "Question 2", "Question 3"], "topic": list(SUPPORTED_TOPICS)}
        )
        with self.assertRaisesRegex(ValueError, "blank questions"):
            validate_dataset(blank)


class PredictionTests(unittest.TestCase):
    def tearDown(self):
        predictor._load_model.cache_clear()

    def test_route_classifies_new_questions_from_each_topic(self):
        questions = {
            "How do I define a Python dictionary comprehension?": "Python Basics",
            "What is the worst-case complexity of heap sort?": "DSA",
            "A fair die is rolled twice; what is the probability of two sixes?": "Aptitude",
        }
        for question, expected in questions.items():
            with self.subTest(topic=expected):
                self.assertEqual(predictor.route(question), expected)

    def test_route_recognizes_short_core_dsa_questions(self):
        questions = (
            "What is DSA?",
            "Explain data structures.",
            "What is an algorithm?",
            "Explain stack and queue.",
            "What is binary search?",
            "Explain linked lists.",
            "What is time complexity?",
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(predictor.route(question), "DSA")

    def test_route_rejects_non_string_and_blank_input(self):
        with self.assertRaisesRegex(TypeError, "must be a string"):
            predictor.route(None)
        with self.assertRaisesRegex(ValueError, "valid question"):
            predictor.route("  ")

    def test_missing_model_has_an_actionable_error(self):
        with TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.joblib"
            with patch.object(predictor, "MODEL_PATH", missing_path):
                with self.assertRaisesRegex(FileNotFoundError, "python -m src.train"):
                    predictor.route("How do I define a Python function?")

    def test_loaded_artifact_is_a_fitted_pipeline(self):
        model = predictor._load_model()
        self.assertIsInstance(model, Pipeline)
        self.assertEqual(set(model.classes_), set(SUPPORTED_TOPICS))


class SupplementaryEvaluationTests(unittest.TestCase):
    def test_supplementary_questions_are_balanced_and_disjoint(self):
        supplementary = load_supplementary_dataset()
        original = load_dataset()
        self.assertEqual(len(supplementary), 30)
        self.assertEqual(
            supplementary["topic"].value_counts().to_dict(),
            {topic: 10 for topic in SUPPORTED_TOPICS},
        )
        original_questions = {
            question.strip().casefold() for question in original["question"]
        }
        supplementary_questions = {
            question.strip().casefold() for question in supplementary["question"]
        }
        self.assertFalse(original_questions.intersection(supplementary_questions))

    def test_evaluation_matches_saved_model_without_fitting(self):
        supplementary = load_supplementary_dataset()
        saved_model = joblib.load(MODEL_PATH)
        expected_predictions = saved_model.predict(supplementary["question"])

        with patch.object(
            Pipeline,
            "fit",
            side_effect=AssertionError("Supplementary evaluation must not fit a model."),
        ), patch(
            "src.supplementary_evaluation.joblib.dump",
            side_effect=AssertionError("Supplementary evaluation must not save a model."),
        ):
            results = evaluate_supplementary_questions()

        self.assertEqual(len(results), len(supplementary))
        self.assertEqual(
            results["predicted_topic"].tolist(),
            expected_predictions.tolist(),
        )
        self.assertEqual(
            results["is_correct"].tolist(),
            (results["actual_topic"] == results["predicted_topic"]).tolist(),
        )

    def test_original_heldout_evaluation_remains_unchanged(self):
        original = load_dataset()
        _, X_test, _, y_test = split_dataset(original)
        X_train, _, y_train, _ = split_dataset(original)
        baseline_model = build_pipeline()
        baseline_model.fit(X_train, y_train)
        predictions = baseline_model.predict(X_test)

        self.assertEqual(int((predictions == y_test).sum()), 16)
        self.assertEqual(
            confusion_matrix(y_test, predictions, labels=SUPPORTED_TOPICS).tolist(),
            [[5, 1, 0], [1, 5, 0], [0, 0, 6]],
        )

    def test_loader_rejects_questions_already_in_original_data(self):
        supplementary = load_supplementary_dataset()
        supplementary.loc[0, "question"] = load_dataset().loc[0, "question"]
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "overlapping.csv"
            supplementary.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "overlap the original dataset"):
                load_supplementary_dataset(path)


if __name__ == "__main__":
    unittest.main()
