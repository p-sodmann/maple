"""Offline regression tests. Run with .venv/bin/python -m unittest test_enhance."""
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

import enhance as e


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out"
        self.src = self.root / "photo[1].png"
        Image.new("RGB", (43, 35), "red").save(self.src)

    def cli(self, *args):
        argv = ["enhance", "--device", "cpu", "--quiet", "-o", str(self.out),
                "--jpeg-strength", "0", "--denoise-strength", "0", "--no-tone", *map(str, args)]
        with patch.object(sys, "argv", argv), patch.object(e, "ensure_model") as model:
            e.main()
            model.assert_not_called()

    def test_batch_continues_and_preserves_existing_files(self):
        other = self.root / "other" / self.src.name
        other.parent.mkdir()
        Image.new("RGB", (43, 35), "blue").save(other)
        bad = self.root / "bad.png"
        bad.write_bytes(b"bad")
        self.out.mkdir()
        original = self.out / "photo[1]_enhanced.png"
        original.write_bytes(b"existing")
        with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as exc:
            self.cli(self.src, bad, other, "--scale", "0.5", "--save-stages")
        self.assertEqual(exc.exception.code, 1)
        self.assertIn("bad.png", errors.getvalue())
        self.assertEqual(original.read_bytes(), b"existing")
        for i, pixel in [(2, (255, 0, 0)), (3, (0, 0, 255))]:
            for path in (self.out / f"photo[1]_enhanced_{i}.png", self.out / "stages" / f"photo[1]_{i}_4_sr.png"):
                with Image.open(path) as img:
                    self.assertEqual(img.getpixel((0, 0)), pixel)

    def test_invalid_args(self):
        for args in [("--zoom", "0,0,nan,1"), ("--scale", "nan"), ("--scale", "0"), ("--wb", "2"),
                     ("--overlap", "-1"), ("--jpeg-qf", "98"), ("--seedvr2-tile", "192")]:
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                self.cli(self.src, *args)
            self.assertEqual(exc.exception.code, 2)

    def test_tiff_failure_is_atomic(self):
        dst = self.root / "out.tif"
        before = set(self.root.iterdir())
        with patch.object(Path, "open", side_effect=OSError("disk full")), self.assertRaises(OSError):
            e.save_image(e.load_image(self.src).rgb, dst, None, None, 100)
        self.assertEqual(set(self.root.iterdir()), before)

    def test_unguarded_seedvr2(self):
        (self.root / "inference_cli.py").touch()

        def fake_cli(cmd, cwd):
            for src in Path(cmd[3]).glob("*.png"):
                tile = e.cv2.imread(str(src), e.cv2.IMREAD_UNCHANGED)
                self.assertEqual(tile.dtype, np.uint16)
                tile = e.cv2.resize(tile, None, fx=2, fy=2)
                self.assertTrue(e.cv2.imwrite(str(Path(cmd[5]) / src.name), tile))
            return SimpleNamespace(returncode=0)

        for tile in (32, 0):
            self.out = self.root / str(tile)
            with patch.object(e.subprocess, "run", fake_cli):
                self.cli(self.src, "--mode", "gen", "--guard", "0", "--seedvr2-dir", self.root,
                         "--seedvr2-tile", tile, "--seedvr2-tile-overlap", 8)
            with Image.open(self.out / "photo[1]_enhanced.png") as img:
                self.assertEqual(img.size, (86, 70))
                self.assertEqual(img.getextrema(), ((255, 255), (0, 0), (0, 0)))

    def test_non_upscaling_model(self):
        net = Mock(scale=1, desc=SimpleNamespace(input_channels=3, output_channels=3))
        rgb = e.load_image(self.src).rgb
        with self.assertRaises(ValueError):
            e.upscale(rgb, (86, 70), net)
        net.assert_not_called()
        net.scale = 4
        net.return_value = rgb
        with self.assertRaises(ValueError):
            e.upscale(rgb, (129, 105), net)

    def test_tile_reduction_matches_full_resize(self):
        net = e.Net.__new__(e.Net)
        net.scale, net.overlap, net.tile = 4, 3, 16
        net.device, net.dtype = e.torch.device("cpu"), e.torch.float32
        net.desc = lambda x: e.torch.nn.functional.interpolate(x, scale_factor=4, mode="nearest")
        rgb = np.random.default_rng(42).random((35, 43, 3), dtype=np.float32)
        np.testing.assert_allclose(net(rgb, output_scale=2), e.resize(net(rgb), 86, 70), atol=2e-7)

    def test_cuda_retry_is_bounded(self):
        net = e.Net.__new__(e.Net)
        net.name, net.tile, net.device = "test", 256, e.torch.device("cuda")
        net._infer = Mock(side_effect=e.torch.cuda.OutOfMemoryError())
        with redirect_stderr(io.StringIO()), patch.object(e.torch.cuda, "empty_cache"), self.assertRaises(e.torch.cuda.OutOfMemoryError):
            net(np.zeros((256, 256, 3), np.float32))
        self.assertEqual(net._infer.call_count, 3)
        self.assertEqual(net.tile, 64)

    def test_jpeg_defaults_and_overrides(self):
        args = SimpleNamespace(no_jpeg=False, jpeg=False, jpeg_qf=None, jpeg_strength=1)
        self.assertTrue(e.use_jpeg(Path("foo.JPEG"), args))
        for ext in ("HEIC", "png", "tiff"):
            self.assertFalse(e.use_jpeg(Path("foo." + ext), args))
        args.jpeg = True
        self.assertTrue(e.use_jpeg(self.src, args))
        args.jpeg_strength = 0
        self.assertFalse(e.use_jpeg(self.src, args))

    def test_tiff_preserves_icc_exif_and_16_bit_rgba(self):
        dst = self.root / "out.tif"
        exif = Image.Exif()
        exif[271] = "Example"
        exif[34665] = {40962: 99, 40963: 101, 36867: "2026:09:03 12:00:00"}
        icc = e.SRGB.tobytes()
        values = np.random.default_rng(42).random((20, 31, 4), dtype=np.float32)
        e.save_image(values[..., :3], dst, exif.tobytes(), icc, 95, values[..., 3])
        result = e.load_image(dst)
        self.assertEqual(result.icc, icc)
        np.testing.assert_allclose(np.dstack((result.rgb, result.alpha)), values, atol=1/65535)
        with Image.open(dst) as im:
            self.assertEqual(im.tag_v2[258], (16, 16, 16, 16))
            self.assertEqual(im.getexif()[271], "Example")
            self.assertEqual(im.getexif().get_ifd(34665)[40962], 31)
            self.assertEqual(im.getexif().get_ifd(34665)[36867], "2026:09:03 12:00:00")

    def test_zoom_preserves_alpha(self):
        im = Image.new("RGBA", (30, 30), (100, 150, 200, 57))
        im.putpixel((10, 10), (200, 100, 100, 10))
        im.save(self.src)
        self.cli(self.src, "--scale", "1", "--zoom", "10,10,12,12")
        with Image.open(self.out / "photo[1]_zoom_enhanced.png") as out:
            self.assertEqual(out.getpixel((0, 0))[3], 10)
            self.assertEqual(out.getpixel((1, 0))[3], 57)

    def test_tile_windows_partition_and_blend(self):
        for size in (1, 15, 16, 17, 33, 39, 48, 49):
            total = np.zeros(size * 3)
            for x in range(0, size, 16):
                a, b, weight = e.tile_window(x, min(x+16, size), size, 6, 3)
                total[a*3:b*3] += weight
                if size > 16:
                    self.assertTrue(np.any((weight > 0) & (weight < 1)))
            np.testing.assert_allclose(total, 1)

    def test_face_compositing_preserves_untouched_float_pixels(self):
        fixer = e.FaceFixer.__new__(e.FaceFixer)
        fixer.device = e.torch.device("cpu")
        rgb = np.full((18, 19, 3), 0.123456, np.float32)

        def paste(upsample_img):
            upsample_img[8, 8, 2] += 10
            return upsample_img

        helper = Mock(cropped_faces=[])
        helper.get_face_landmarks_5.return_value = 1
        helper.paste_faces_to_input_image.side_effect = paste
        module = "facexlib.utils.face_restoration_helper"
        with patch.dict(sys.modules, {module: SimpleNamespace(FaceRestoreHelper=Mock(return_value=helper))}):
            out, count = fixer(rgb, rgb)
        self.assertEqual(count, 1)
        self.assertAlmostEqual(out[8, 8, 0], rgb[8, 8, 0] + 10 / 255)
        self.assertEqual(np.count_nonzero(out != rgb), 1)

    def test_optional_check_failure_does_not_discard_output(self):
        with patch.object(e, "lpips_check", side_effect=RuntimeError("failed")), redirect_stderr(io.StringIO()):
            self.cli(self.src, "--scale", "1", "--check")
        self.assertTrue((self.out / "photo[1]_enhanced.png").exists())

    def test_16_bit_png_preserves_low_bits(self):
        raw = np.full((20, 20, 3), (12345, 65432, 127), np.uint16)
        self.assertTrue(e.cv2.imwrite(str(self.src), raw))
        expected = raw[..., ::-1].astype(np.float32) / 65535
        np.testing.assert_array_equal(e.load_image(self.src).rgb, expected)
        np.testing.assert_array_equal(e.read_seedvr2(self.src), expected)

    def test_zero_sr_strength_skips_both_backends(self):
        for mode in ("gen", "fast"):
            self.out = self.root / mode
            with patch.object(e, "run_seedvr2") as seed:
                self.cli(self.src, "--mode", mode, "--sr-strength", "0")
                seed.assert_not_called()
            with Image.open(self.out / "photo[1]_enhanced.png") as im:
                self.assertEqual(im.size, (86, 70))

    def test_sr_mix_preserves_input(self):
        low = np.full((24, 26, 3), 0.25, np.float32)
        for size in [(24, 26), (48, 52)]:
            high = np.full((*size, 3), 0.75, np.float32)
            mixed = e.mix_sr(low, high, 0.4)
            np.testing.assert_allclose(mixed, 0.45, atol=1e-6)
            self.assertTrue((low == 0.25).all())
            self.assertTrue((high == 0.75).all())

    def test_adaptive_flat_blur_and_texture(self):
        sharp = np.full((96, 96, 3), 0.25, np.float32)
        sharp[:, 48:] = 0.75
        blurred = e.cv2.GaussianBlur(sharp, (0, 0), 6)
        texture = np.tile(sharp[:, 44:52], (1, 12, 1))
        flat = np.ones_like(sharp)
        weights = [e.adaptive_weights(guide, 0.8, 1) for guide in (flat, blurred, texture, sharp)]
        for denoise, sr in weights:
            self.assertTrue(np.all((denoise >= 0) & (denoise <= 0.8)))
            self.assertTrue(np.all((sr >= 0) & (sr <= 1)))
            self.assertLess(np.abs(np.diff(sr, axis=1)).max(), 0.07)
        self.assertGreater(weights[0][0].mean(), weights[1][0][:, 48].mean())
        self.assertGreater(weights[1][0][:, 48].mean(), weights[2][0].mean())
        self.assertLess(weights[1][1][:, 48].mean(), weights[3][1][:, 48].mean())
        self.assertGreater(weights[2][1].mean(), weights[0][1].mean())

    def test_spatial_blend_resizes_without_strip_seams(self):
        base = np.full((301, 213, 3), 0.1, np.float32)
        processed = np.full_like(base, 0.9)
        weights = np.linspace(0, 1, 13 * 17, dtype=np.float32).reshape(13, 17)
        actual = e.spatial_blend(base, processed, weights)
        expected = 0.1 + 0.8 * e.cv2.resize(weights, (213, 301))
        for channel in range(3):
            np.testing.assert_allclose(actual[..., channel], expected, atol=1e-6)
        self.assertTrue((base == 0.1).all())

    def test_adaptive_disabled_models_and_maps(self):
        self.cli(self.src, "--adaptive", "--save-stages", "--sr-strength", "0")
        for stage in ("denoise_weight", "sr_weight"):
            with Image.open(self.out / "stages" / f"photo[1]_{stage}.png") as im:
                self.assertEqual(im.size, (43, 35))
                self.assertEqual(im.getextrema(), (0, 0))

    def test_adaptive_applies_after_generation(self):
        def generate(jobs, args, tmp):
            jobs[0].gen = np.zeros((70, 86, 3), np.float32)

        with patch.object(e, "run_seedvr2", generate):
            self.cli(self.src, "--adaptive", "--mode", "gen", "--guard", "0")
        with Image.open(self.out / "photo[1]_enhanced.png") as im:
            self.assertEqual(im.getpixel((20, 20)), (255, 0, 0))

    def test_roundoff_in_dark_regions(self):
        guide = np.zeros((96, 128, 3), np.float32)
        with patch.object(e.cv2, "blur", return_value=np.full(guide.shape[:2], -1e-12, np.float32)):
            denoise, sr = e.adaptive_weights(guide, 0.8, 1)
        np.testing.assert_allclose(denoise, 0.8)
        np.testing.assert_allclose(sr, 0.12)

    def test_sr_consistency_reduces_only_disagreement(self):
        clean = np.full((96, 128, 3), 0.5, np.float32)
        sr = np.full((192, 256, 3), 0.51, np.float32)
        sr[:, 128:] = 0.8
        prior = np.full(clean.shape[:2], 0.6, np.float32)
        weights = e.consistent_sr_weights(clean, sr, prior)
        np.testing.assert_array_equal(weights[:, :32], prior[:, :32])
        self.assertLess(weights[:, 96:].max(), 0.01)
        self.assertTrue(((0 <= weights) & (weights <= prior)).all())
        self.assertTrue((prior == 0.6).all())
