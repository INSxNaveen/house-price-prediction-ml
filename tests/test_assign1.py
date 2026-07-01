import unittest

from assign1 import load_dataset, preprocess_data, train_model


class Assign1SmokeTests(unittest.TestCase):
    def test_load_dataset_returns_valid_data(self):
        X, y, dataset_name = load_dataset()
        self.assertTrue(X.shape[0] > 0)
        self.assertTrue(y.shape[0] > 0)
        self.assertEqual(X.shape[0], y.shape[0])
        self.assertIsInstance(dataset_name, str)

    def test_preprocess_and_train_pipeline(self):
        X, y, _ = load_dataset()
        X_scaled, y_processed = preprocess_data(X, y)
        self.assertEqual(X_scaled.shape[0], y_processed.shape[0])
        model = train_model(X_scaled, y_processed)
        self.assertTrue(hasattr(model, "coef_"))
        self.assertTrue(hasattr(model, "intercept_"))


if __name__ == "__main__":
    unittest.main()
