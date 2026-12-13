"""Offline tests for the persistent worker. Run with .venv/bin/python -m unittest test_maple_worker."""
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import maple_worker as mw


def run(lines, **kw):
    out = io.StringIO()
    with patch.object(mw, "_proto", out):
        mw.serve(io.StringIO("".join(json.dumps(x) + "\n" for x in lines)), device="cpu", **kw)
    return [json.loads(l) for l in out.getvalue().splitlines()]


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        rng = np.random.default_rng(1)
        self.img = rng.random((24, 32, 3), dtype=np.float32) * 0.6 + 0.2
        np.save(self.dir / "in.npy", self.img)

    def test_restore_then_upscale_without_models(self):
        events = run([
            {"v": 1, "id": "job-1", "op": "restore", "input": str(self.dir / "in.npy"),
             "output": str(self.dir / "r.npy"), "options": {"auto_tone": True}},
            {"v": 1, "id": "job-1", "op": "upscale", "input": str(self.dir / "r.npy"),
             "output": str(self.dir / "u.npy"), "target": [64, 48], "options": {"backend": "off"}},
            {"v": 1, "op": "shutdown"},
        ])
        self.assertEqual(events[0]["event"], "ready")
        done = [e for e in events if e.get("event") == "done"]
        self.assertEqual(len(done), 2, events)
        r = np.load(self.dir / "r.npy")
        self.assertEqual(r.shape, self.img.shape)
        # Maple owns tone now: a stale "auto_tone" from an older Maple is
        # ignored, and a restore with nothing else to do is the identity.
        np.testing.assert_allclose(r, self.img, atol=1e-6)
        u = np.load(self.dir / "u.npy")
        self.assertEqual(u.shape, (48, 64, 3))
        self.assertEqual(u.dtype, np.float32)
        self.assertTrue(any(e.get("event") == "stage" for e in events))
        self.assertEqual(events[-1]["event"], "bye")

    def test_a_failed_request_answers_and_the_worker_carries_on(self):
        events = run([
            {"v": 2, "id": "job-1", "op": "restore"},
            {"v": 1, "id": "job-2", "op": "transmogrify"},
            {"v": 1, "id": "job-3", "op": "restore", "input": str(self.dir / "missing.npy"),
             "output": str(self.dir / "x.npy"), "options": {}},
            {"v": 1, "id": "job-4", "op": "restore", "input": str(self.dir / "in.npy"),
             "output": str(self.dir / "ok.npy"), "options": {}},
        ])
        by_id = {e.get("id"): e for e in events if e.get("event") in ("done", "failed")}
        self.assertEqual(by_id["job-1"]["event"], "failed")
        self.assertIn("protocol", by_id["job-1"]["error"])
        self.assertEqual(by_id["job-2"]["event"], "failed")
        self.assertEqual(by_id["job-3"]["event"], "failed")
        self.assertEqual(by_id["job-4"]["event"], "done")
        # Neutral restore is the identity.
        np.testing.assert_array_equal(np.load(self.dir / "ok.npy"), self.img)

    def test_adaptive_restore_hands_its_weights_to_upscale(self):
        events = run([
            {"v": 1, "id": "j", "op": "restore", "input": str(self.dir / "in.npy"),
             "output": str(self.dir / "r.npy"), "options": {"adaptive": True, "use_sr": True,
                                                             "backend": "realesrgan"}},
        ])
        done = [e for e in events if e.get("event") == "done"][0]
        self.assertTrue(done["sr_weights"] and Path(done["sr_weights"]).exists())


class ArgumentTests(unittest.TestCase):
    def test_options_map_to_the_cli_with_explicit_zeroes(self):
        a = mw.args_for({"backend": "kandinsky", "creativity": 3, "guard": 6, "denoise": 0.8})
        self.assertEqual((a.backend, a.mode, a.kandinsky_creativity, a.guard), ("kandinsky", "gen", 3, 6.0))
        self.assertEqual(a.denoise_strength, 0.8)
        self.assertTrue(a.no_jpeg and a.no_tone)
        a = mw.args_for({"backend": "kandinsky", "creativity": 0, "guard": 0})
        self.assertEqual((a.kandinsky_creativity, a.guard), (0, 0.0), "zero means zero")
        a = mw.args_for({"backend": "seedvr2"})
        self.assertIsNone(a.guard, "SeedVR2 auto guard")
        a = mw.args_for({"backend": "seedvr2", "guard": 4.5})
        self.assertEqual(a.guard, 4.5)
        a = mw.args_for({"backend": "realesrgan", "sr_strength": 0.5, "jpeg": True, "faces": True})
        self.assertEqual((a.mode, a.sr_strength, a.jpeg, a.faces), ("fast", 0.5, True, True))
        a = mw.args_for({"backend": "off", "denoise": 0})
        self.assertEqual(a.sr_strength, 0.0)
        self.assertTrue(a.no_denoise)


class ModelTests(unittest.TestCase):
    def test_weights_are_reused_and_released_on_a_backend_switch(self):
        made = []

        class Fake:
            def __init__(self, *a, **kw):
                made.append(a[0])

        w = mw.Worker(Path("/nonexistent"), "cpu")
        a = w.models.mk("/m/net.pth", Fake)
        b = w.models.mk("/m/net.pth", Fake)
        self.assertIs(a, b)
        self.assertEqual(len(made), 1)
        w._switch("realesrgan")
        w._switch("realesrgan")
        self.assertEqual(len(w.models.nets), 1, "same backend keeps weights")
        w._switch("kandinsky")
        self.assertEqual(len(w.models.nets), 0, "switching releases")
        w.models.mk("/m/net.pth", Fake)
        w._switch("seedvr2")
        self.assertEqual(len(w.models.nets), 0, "SeedVR2 gets the VRAM")


class ProgressTests(unittest.TestCase):
    """What keeps Maple's inactivity timeout satisfied: heartbeats only
    around downloads, and SeedVR2's finished tiles as real progress."""

    def capture(self):
        out = io.StringIO()
        p = patch.object(mw, "_proto", out)
        p.start()
        self.addCleanup(p.stop)
        mw._current["id"] = "job-9"
        return lambda: [json.loads(l) for l in out.getvalue().splitlines()]

    def test_keepalive_beats_until_the_block_ends(self):
        events = self.capture()
        import time
        with mw.keepalive("downloading x", every=0.02):
            time.sleep(0.15)
        n = len(events())
        evs = events()
        self.assertEqual(evs[0], {"v": 1, "id": "job-9", "event": "stage", "stage": "downloading x"})
        self.assertGreaterEqual(sum(e["event"] == "alive" for e in evs), 3)
        time.sleep(0.08)
        self.assertEqual(len(events()), n, "no beats after the block")

    def test_seedvr2_tiles_are_reported_as_they_finish(self):
        events = self.capture()
        import time
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "enhance_x" / "sv_in_0").mkdir(parents=True)
            (root / "enhance_x" / "sv_out_0").mkdir(parents=True)
            (root / "enhance_x" / "sv_in_0" / "a.png").write_bytes(b"in")  # inputs don't count
            with mw.tile_progress(root, "upscaling (seedvr2)", every=0.02):
                for k in range(3):
                    time.sleep(0.06)
                    (root / "enhance_x" / "sv_out_0" / f"t{k}.png").write_bytes(b"out")
                time.sleep(0.06)
        stages = [e["stage"] for e in events() if e["event"] == "stage"]
        self.assertEqual(stages, ["upscaling (seedvr2) · 1 tile done", "upscaling (seedvr2) · 2 tiles done",
                                  "upscaling (seedvr2) · 3 tiles done"])

    def test_a_missing_model_is_announced_while_it_downloads(self):
        events = self.capture()

        class Fake:
            def __init__(self, *a, **kw):
                pass

        with tempfile.TemporaryDirectory() as td, \
                patch.object(mw, "ALIVE_SECS", 0.02), \
                patch.object(mw.e, "ensure_model", side_effect=lambda k, d: __import__("time").sleep(0.1) or Path(td) / "x"):
            w = mw.Worker(Path(td), "cpu")
            w.models.mk("scunet", Fake)
        evs = events()
        self.assertEqual(evs[0]["stage"], "downloading scunet_color_real_psnr.pth")
        self.assertTrue(any(e["event"] == "alive" for e in evs))


if __name__ == "__main__":
    unittest.main()
