"""Small CPU tests using deterministic stand-ins for the optional SR packages."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

import enhance
import sr_backends as sr


class BackendTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.png"
        Image.new("RGB", (37, 29), "red").save(self.source)

    def cli(self, *args):
        argv = ["enhance", str(self.source), "--device", "cpu", "--quiet", "--no-tone",
                "--no-denoise", "--no-jpeg", "-o", str(self.root), *args]
        with patch.object(sys, "argv", argv):
            enhance.main()

    def test_native_factors_and_reuse(self):
        def generate(image, upscale_factor, creativity, output_type):
            self.assertEqual(creativity, 3)
            self.assertEqual(output_type, "np")
            return SimpleNamespace(images=np.repeat(np.repeat(image, upscale_factor, 0), upscale_factor, 1)[None])
        pipe = Mock(side_effect=generate)
        backend = sr.Kandinsky(self.root, torch.device("cpu"), creativity=3)
        backend._load = Mock(return_value=pipe)
        rgb = np.full((29, 37, 3), 0.1234, dtype=np.float32)
        for size, factor in [((37, 29), 1), ((74, 58), 2), ((111, 87), 4), ((148, 116), 4)]:
            out = backend.run(SimpleNamespace(clean=rgb, target_wh=size))
            self.assertEqual(pipe.call_args.kwargs["upscale_factor"], factor)
            self.assertEqual(out.shape, (*size[::-1], 3))
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_allclose(out, 0.1234, atol=1e-6)
        backend._load.assert_called_once()

    def test_direct_kandinsky_skips_realesrgan(self):
        pipe = Mock(return_value=SimpleNamespace(images=np.ones((1, 58, 74, 3), np.float32)))
        with patch.object(sr.Kandinsky, "_load", return_value=pipe), patch.object(sr.RealESRGAN, "run") as fast:
            self.cli("--backend", "kandinsky", "--guard", "0", "--save-stages")
            fast.assert_not_called()
        self.assertTrue((self.root / "stages/source_5_kandinsky_raw.png").is_file())
        with Image.open(self.root / "source_enhanced.png") as im:
            self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))

    def test_guard_and_adaptive_use_shared_pipeline(self):
        with patch.object(sr.Kandinsky, "run", return_value=np.ones((58, 74, 3), np.float32)), \
             patch.object(sr.RealESRGAN, "run", return_value=np.zeros((58, 74, 3), np.float32)) as fast, \
             patch.object(enhance, "consistent_sr_weights", wraps=enhance.consistent_sr_weights) as adapt:
            self.cli("--mode", "gen", "--backend", "kandinsky", "--adaptive")
            fast.assert_called_once()
            adapt.assert_called_once()

    def test_legacy_and_explicit_routing(self):
        for backend, flags in [(sr.SeedVR2, ("--mode", "gen")), (sr.SeedVR2, ("--backend", "seedvr2")),
                               (sr.RealESRGAN, ("--mode", "fast")), (sr.RealESRGAN, ("--backend", "realesrgan"))]:
            with patch.object(backend, "run", return_value=np.zeros((58, 74, 3), np.float32)) as run:
                self.cli(*flags, "--guard", "0")
                run.assert_called_once()

    def test_disabled_backend_is_lazy(self):
        with patch.object(sr.Kandinsky, "_load") as load:
            self.cli("--backend", "kandinsky", "--sr-strength", "0")
            load.assert_not_called()

    def test_conflicting_options(self):
        with patch("sys.stderr"), self.assertRaises(SystemExit) as exc:
            self.cli("--mode", "fast", "--backend", "kandinsky")
        self.assertEqual(exc.exception.code, 2)

    def test_kandinsky_defaults_and_overrides(self):
        for flags, creativity, guard in [
            ([], 3, 6),
            (["--kandinsky-creativity", "0"], 0, 6),
            (["--guard", "1.5"], 3, 1.5),
        ]:
            pipe = Mock(return_value=SimpleNamespace(images=np.ones((1, 58, 74, 3), np.float32)))
            with self.subTest(flags=flags), patch.object(sr.Kandinsky, "_load", return_value=pipe), \
                 patch.object(sr.RealESRGAN, "run", return_value=np.zeros((58, 74, 3), np.float32)), \
                 patch.object(enhance, "freq_blend", wraps=enhance.freq_blend) as blend:
                self.cli("--backend", "kandinsky", *flags)
                self.assertEqual(pipe.call_args.kwargs["creativity"], creativity)
                self.assertEqual(blend.call_args.args[2], guard)

    def test_seedvr2_retains_scale_based_guard(self):
        image = np.zeros((58, 74, 3), np.float32)
        with patch.object(sr.SeedVR2, "run", return_value=image), \
             patch.object(sr.RealESRGAN, "run", return_value=image), \
             patch.object(enhance, "freq_blend", wraps=enhance.freq_blend) as blend:
            self.cli("--mode", "gen")
            self.assertEqual(blend.call_args.args[2], 3)
