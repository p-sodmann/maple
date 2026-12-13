#!/usr/bin/env python3
"""
maple_worker.py — the persistent enhancement worker Maple's export queue drives.

One process serves many photos so models load once, not once per photo.
Maple owns everything that is not a model: it decodes, applies the geometry,
applies the manual adjustments between the two calls below, resizes alpha
and encodes with its metadata policy. This worker runs only the steps that
need enhance.py, through the same functions its CLI uses:

    restore   FBCNN → SCUNet (fixed or adaptive) → automatic tone   (native size)
    upscale   SR backend → frequency guard → strength blend → faces (target size)

Protocol, version 1. One JSON object per line.
    stdin   {"v":1, "id":"job-7", "op":"restore"|"upscale"|"shutdown", ...}
    stdout  {"v":1, "event":"ready", "device":"..."}           once, on start
            {"v":1, "id":..., "event":"stage", "stage":"denoise"}
            {"v":1, "id":..., "event":"done", "output":..., "sr_weights":...}
            {"v":1, "id":..., "event":"failed", "error":"..."}
Images travel as float32 HWC .npy files in a directory Maple chooses, never
through the pipe. stdout carries protocol only: file descriptor 1 is pointed
at stderr before anything else runs, so logging, library chatter and the
SeedVR2 subprocess all land in Maple's worker log instead.

One request at a time; a failed request answers "failed" and the worker
carries on. Weights stay loaded across consecutive photos and are released
when the backend changes, or before SeedVR2 (its own process needs the VRAM).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import traceback
from pathlib import Path

PROTOCOL = 1

# Protocol on a private copy of stdout; everything else writes to stderr.
_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

import numpy as np  # noqa: E402
import torch  # noqa: E402

import enhance as e  # noqa: E402
from sr_backends import Kandinsky, RealESRGAN, SeedVR2  # noqa: E402


def emit(**msg) -> None:
    _proto.write(json.dumps({"v": PROTOCOL, **msg}) + "\n")
    _proto.flush()


def args_for(opts: dict) -> "argparse.Namespace":  # noqa: F821
    """Express a request's options as enhance.py arguments, so the CLI's own
    defaults and validation apply unchanged."""
    backend = opts.get("backend") or "off"
    argv = ["_", "--device", opts.get("device", "auto")]
    denoise = float(opts.get("denoise", 0))
    argv += ["--no-denoise"] if denoise <= 0 else ["--denoise-strength", str(denoise)]
    argv += ["--jpeg"] if opts.get("jpeg") else ["--no-jpeg"]
    if not opts.get("auto_tone"):
        argv += ["--no-tone"]
    if opts.get("adaptive"):
        argv += ["--adaptive"]
    sr = float(opts.get("sr_strength", 1.0)) if backend != "off" else 0.0
    argv += ["--sr-strength", str(sr), "--backend", "realesrgan" if backend == "off" else backend]
    if backend == "kandinsky":
        argv += ["--kandinsky-creativity", str(int(opts.get("creativity", Kandinsky.DEFAULT_CREATIVITY)))]
    if opts.get("guard") is not None and backend in ("kandinsky", "seedvr2"):
        argv += ["--guard", str(float(opts["guard"]))]
    if opts.get("faces"):
        argv += ["--faces", "--face-model", opts.get("face_model", "gfpgan")]
    ap = e.build_parser()
    return e.finalize_args(ap, ap.parse_args(argv))


class Models:
    """Weights kept between photos. Spandrel nets by key, one Kandinsky pipe."""

    def __init__(self, mdir: Path, device: torch.device, fp16: bool):
        self.mdir, self.device, self.fp16 = mdir, device, fp16
        self.nets: dict = {}
        self.kandinsky: Kandinsky | None = None

    def mk(self, key_or_path: str, cls=e.Net, **kw):
        k = (key_or_path, cls.__name__, tuple(sorted(kw.items())))
        if k not in self.nets:
            p = Path(key_or_path) if key_or_path not in e.MODELS else e.ensure_model(key_or_path, self.mdir)
            self.nets[k] = cls(p, self.device, self.fp16, 512, 32, **kw)
        return self.nets[k]

    def kandinsky_pipe(self, creativity: int) -> Kandinsky:
        if self.kandinsky is None:
            self.kandinsky = Kandinsky(self.mdir / e.KANDINSKY_MODEL, self.device, not self.fp16, creativity)
        self.kandinsky.creativity = creativity
        return self.kandinsky

    def release(self, keep_kandinsky: bool = False) -> None:
        self.nets.clear()
        if not keep_kandinsky:
            self.kandinsky = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class Worker:
    def __init__(self, model_dir: Path, device: str = "auto"):
        self.device = e.pick_device(device)
        self.models = Models(model_dir, self.device, fp16=True)
        self.last_backend: str | None = None

    def _switch(self, backend: str) -> None:
        # A different generator is a different set of weights: drop the old.
        if self.last_backend is not None and backend != self.last_backend:
            e.log(f"  [worker] backend {self.last_backend} → {backend}: releasing weights")
            self.models.release()
        if backend == "seedvr2":
            # SeedVR2 runs in its own process and needs the VRAM.
            self.models.release()
        self.last_backend = backend

    def restore(self, req: dict, stage) -> dict:
        opts = req.get("options", {})
        args = args_for(opts)
        img = np.load(req["input"])
        stage("restoring")
        out, sr_weights = e.restore(img, args, self.models.mk, jpeg=bool(opts.get("jpeg")),
                                    use_sr=bool(opts.get("use_sr")))
        np.save(req["output"], np.ascontiguousarray(out, dtype=np.float32))
        weights = None
        if sr_weights is not None:
            weights = req["output"] + ".srw.npy"
            np.save(weights, np.ascontiguousarray(sr_weights, dtype=np.float32))
        return {"output": req["output"], "sr_weights": weights}

    def upscale(self, req: dict, stage) -> dict:
        opts = req.get("options", {})
        args = args_for(opts)
        backend_name = opts.get("backend") or "off"
        self._switch(backend_name)
        img = np.load(req["input"])
        tw, th = (int(v) for v in req["target"])
        meta = e.Loaded(img, None, None)
        j = e.Job(Path(req.get("id", "photo")), str(req.get("id", "photo")).replace("/", "_"), meta,
                  original=img, clean=img, target_wh=(tw, th), target_short=min(tw, th))
        baseline = RealESRGAN(lambda: self.models.mk(args.sr_model or "realesrgan"))
        backend = baseline
        if backend_name == "seedvr2":
            backend = SeedVR2(lambda jobs, tmp: e.run_seedvr2(jobs, args, tmp))
        elif backend_name == "kandinsky":
            backend = self.models.kandinsky_pipe(args.kandinsky_creativity)
        sr_weights = np.load(req["sr_weights"]) if req.get("sr_weights") else None
        stage(f"upscaling ({backend_name})" if args.sr_strength else "resizing")
        result = e.upscale_stage(j, args, backend, baseline, self.models.mdir, self.device,
                                 sr_weights, bool(opts.get("use_sr", True)))
        if result.shape[:2] != (th, tw):
            result = e.resize(result, tw, th)
        np.save(req["output"], np.ascontiguousarray(result, dtype=np.float32))
        return {"output": req["output"], "notes": j.notes}


def serve(stdin=sys.stdin, model_dir: Path | None = None, device: str = "auto") -> None:
    if os.environ.get("MAPLE_WORKER_PIDFILE"):  # lets a test kill exactly this worker
        Path(os.environ["MAPLE_WORKER_PIDFILE"]).write_text(str(os.getpid()))
    mdir = model_dir or Path(__file__).resolve().parent / "models"
    w = Worker(mdir, device)
    name = torch.cuda.get_device_name(w.device) if w.device.type == "cuda" else str(w.device)
    emit(event="ready", device=name)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        jid = None
        try:
            req = json.loads(line)
            jid = req.get("id")
            if req.get("v") != PROTOCOL:
                raise ValueError(f"protocol {req.get('v')} not supported (worker speaks {PROTOCOL})")
            op = req.get("op")
            if op == "shutdown":
                emit(id=jid, event="bye")
                return
            handler = {"restore": w.restore, "upscale": w.upscale}.get(op)
            if handler is None:
                raise ValueError(f"unknown op {op!r}")
            e.log(f"  [worker] {jid}: {op}")
            result = handler(req, lambda s: emit(id=jid, event="stage", stage=s))
            emit(id=jid, event="done", **result)
        except SystemExit as exc:  # enhance.py reports some failures this way
            emit(id=jid, event="failed", error=str(exc) or "stopped")
        except Exception as exc:
            traceback.print_exc()
            emit(id=jid, event="failed", error=f"{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    serve(device=os.environ.get("MAPLE_ENHANCE_DEVICE", "auto"))
