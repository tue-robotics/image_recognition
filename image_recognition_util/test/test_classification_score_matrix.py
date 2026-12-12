#!/usr/bin/env python3
import tempfile
import unittest
from pathlib import Path
from image_recognition_util.classification_score_matrix import ClassificationScoreMatrix


class TestClassificationScoreMatrix(unittest.TestCase):

    def test_classification_score_matrix_write(self):
        classification_score_matrix = ClassificationScoreMatrix(["apple", "banana"])
        classification_score_matrix.add_classification("apple", [1.0, 2.0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.csv"
            classification_score_matrix.write_to_file(path)
            restored = ClassificationScoreMatrix.from_file(path)
        self.assertEqual(restored.labels, ["apple", "banana"])
        self.assertEqual(restored.classifications_ground_truth, ["apple"])
        self.assertEqual(restored.classifications_scores.tolist(), [[1.0, 2.0]])

    def test_classification_score_matrix_wrong_label(self):
        classification_score_matrix = ClassificationScoreMatrix(["apple", "banana"])
        self.assertRaises(ValueError, classification_score_matrix.add_classification, "pear", [1.0, 2.0])

    def test_classification_score_matrix_wrong_scores(self):
        classification_score_matrix = ClassificationScoreMatrix(["apple", "banana"])
        self.assertRaises(ValueError, classification_score_matrix.add_classification, "apple", [1.0, 2.0, 3.0])


if __name__ == '__main__':
    unittest.main()
