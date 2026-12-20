"""Check geometric invariance, missing hands and portable embedded preprocessing."""
import tempfile
from pathlib import Path
import unittest
import numpy as np


class RobustFeatureTests(unittest.TestCase):
    def test_scale_translation_missing_hands_and_save_reload(self):
        import tensorflow as tf
        from robust_features import CanonicalHandFeatures
        layer = CanonicalHandFeatures()
        x = np.zeros((1, 30, 2, 21, 3), np.float32)
        x[:, :, 0] = np.random.default_rng(4).uniform(.2, .6, (1, 30, 21, 3))
        transformed = x.copy()
        transformed[:, :, 0] = transformed[:, :, 0] * 1.2 + np.array([.1, -.02, 0])
        x, transformed = x.reshape(1, 30, 126), transformed.reshape(1, 30, 126)
        np.testing.assert_allclose(layer(x), layer(transformed), rtol=1e-5, atol=1e-5)
        empty = np.asarray(layer(np.zeros_like(x)))
        self.assertEqual(empty.shape, (1, 30, 134))
        self.assertTrue(np.isfinite(empty).all())
        self.assertFalse(empty.any())
        model = tf.keras.Sequential([tf.keras.Input((30, 126)), layer,
                                     tf.keras.layers.GlobalAveragePooling1D(),
                                     tf.keras.layers.Dense(2, activation="softmax")])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.keras"
            model.save(path)
            restored = tf.keras.models.load_model(path, compile=False)
            np.testing.assert_allclose(model(x), restored(x), atol=1e-6)
