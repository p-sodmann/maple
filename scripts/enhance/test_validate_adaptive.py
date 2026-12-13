"""Small CPU checks for validation inputs and metrics."""
import unittest
import numpy as np
import validate_adaptive as v


class ValidationTests(unittest.TestCase):
    def test_chart_and_regions(self):
        target = v.chart()
        self.assertEqual(target.shape, (768, 768, 3))
        self.assertEqual(target.dtype, np.float32)
        self.assertTrue(((0 <= target) & (target <= 1)).all())
        masks = list(v.regions("chart"))
        self.assertEqual(len(masks), 4)
        for _, crop in masks:
            self.assertEqual(target[crop].shape, (320, 320, 3))

    def test_noise_is_reproducible(self):
        chart = v.chart()
        clean = v.degrade(chart, 0, 42)
        noisy = v.degrade(chart, 6, 42)
        np.testing.assert_array_equal(noisy, v.degrade(chart, 6, 42))
        self.assertAlmostEqual(float(np.std(noisy - clean)) * 255, 6, delta=0.1)

    def test_psnr_units(self):
        a = np.zeros((64, 64, 3), dtype=np.float32)
        self.assertAlmostEqual(v.score(a, a + 0.1), 20, places=5)
        with self.assertRaises(ValueError):
            v.score(a, a[:-1])
        with self.assertRaises(ValueError):
            v.score(a, a + np.nan)
