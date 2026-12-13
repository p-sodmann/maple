"""CPU checks for the Kandinsky sweep and its offline report."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import tune_kandinsky as tune


class TuningTests(unittest.TestCase):
    def test_ssim(self):
        image = np.random.default_rng(42).random((64, 64, 3), dtype=np.float32)
        self.assertAlmostEqual(tune.ssim(image, image), 1.0, places=5)
        self.assertLess(tune.ssim(image, 1 - image), 0.1)
        self.assertAlmostEqual(tune.ssim(image, image * .8), tune.ssim(image * .8, image))

    def test_variants_match_pipeline_and_preserve_sources(self):
        rng = np.random.default_rng(42)
        base = rng.random((72, 81, 3), dtype=np.float32)
        raw = rng.random(base.shape, dtype=np.float32)
        original = (base.copy(), raw.copy())
        results = dict(tune.variants(base, raw))
        self.assertEqual(len(results), 5)
        np.testing.assert_array_equal(results[0], raw)
        np.testing.assert_array_equal(results[3], tune.e.freq_blend(base, raw, 3))
        for image in results.values():
            self.assertTrue(((image >= 0) & (image <= 1)).all())
        np.testing.assert_array_equal(base, original[0])
        np.testing.assert_array_equal(raw, original[1])

    def test_report_contains_all_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            with (folder / "scores.csv").open("w") as stream:
                stream.write("region,noise,creativity,guard,psnr_db,ssim\n")
                for level in range(9):
                    for sigma in tune.GUARDS:
                        stream.write(f"flat,6,{level},{sigma},35.1,0.84\n")
            tune.report(folder)
            html = (folder / "index.html").read_text()
            self.assertNotIn("__DATA__", html)
            self.assertEqual(html.count('"35.1"'), 45)

    def test_sweep_reuses_models_for_previews(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            low = np.full((48, 48, 3), 0.4, dtype=np.float32)
            target = tune.e.resize(low, 96, 96)
            tune.e.save_image(low, folder / "inputs/00_scene_noise0.png", None, None, 100)
            tune.e.save_image(target, folder / "reference/00_scene.png", None, None, 100)

            def scaled(job):
                return tune.e.resize(job.clean, *job.target_wh)

            with patch.object(tune.e, "ensure_model"), patch.object(tune.e, "Net") as net, \
                    patch.object(tune.e.RealESRGAN, "run", side_effect=scaled), \
                    patch.object(tune.e, "Kandinsky") as model:
                net.return_value.side_effect = lambda x: x
                model.return_value.run.side_effect = scaled
                tune.run(folder, folder, tune.torch.device("cpu"), folder, previews=True)
                model.assert_called_once()
                self.assertEqual(model.return_value.run.call_count, 18)
            self.assertEqual(len((folder / "scores.csv").read_text().splitlines()), 46)
            self.assertEqual(len(list((folder / "previews/00_scene").glob("*.png"))), 47)
