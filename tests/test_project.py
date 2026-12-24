import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from sklearn.pipeline import Pipeline

import src.predict as predictor
from src.train import load_dataset, split_dataset, validate_dataset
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


if __name__ == "__main__":
    unittest.main()
