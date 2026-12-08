"""SR model backends behind one streaming interface.

    backend = make_backend("realesrgan_x4plus", cfg)
    backend.check_available()          # raises ModelUnavailable with a fix hint
    backend.load("cuda")               # raises DeviceError if CUDA is needed but absent
    for sr in backend.upscale_stream(roi_frames_iter, n_frames, workdir): ...

Frames are RGB uint8 (H, W, 3); outputs are (H*s, W*s, 3) at the backend's native
scale s, one per input frame, in order. Kinds:

- "control"  bicubic: the no-SR control arm (separates "more pixels" from "SR detail").
- "frame"    Real-ESRGAN family via spandrel, frame by frame.
- "video"    BasicVSR++ (vendored), in overlapping temporal windows.
- "external" SeedVR2 / FlashVSR in their own Python environments (subprocess), GPU only.

There is no silent CPU fallback anywhere: a GPU-only model asked to run on the CPU
raises DeviceError.
"""
from __future__ import annotations

import os
import re
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import cv2
import numpy as np

from .common import DEFAULT_WEIGHTS_DIR, DeviceError, ensure_dir, guard, require_device
from .video import VideoEncoder
from .weights import WEIGHTS, verify_file, weight_path


class ModelUnavailable(RuntimeError):
    """Model cannot run: missing/corrupt weights, missing package or external install."""


class TemporalMisalignment(RuntimeError):
    pass


@dataclass
class SRConfig:
    weights_dir: Path = DEFAULT_WEIGHTS_DIR
    tile: int = 0                      # spandrel tile size (0 = whole ROI at once)
    half: bool = True                  # fp16 for spandrel models on CUDA
    bvsr_window: int = 40              # BasicVSR++ output frames per window
    bvsr_context: int = 8              # extra frames each side of a window
    seedvr2_repo: Optional[Path] = None
    seedvr2_python: Optional[Path] = None
    seedvr2_model: str = "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
    seedvr2_scale: int = 2
    seedvr2_batch: int = 21            # 4n+1
    seedvr2_extra: List[str] = field(default_factory=list)
    flashvsr_repo: Optional[Path] = None
    flashvsr_python: Optional[Path] = None
    flashvsr_sparse_ratio: float = 2.0
    flashvsr_local_range: int = 11
    external_timeout: int = 4 * 3600   # seconds per clip
    full_hash: bool = True             # verify weight sha256 in check_available


# --------------------------------------------------------------------------- helpers

def _to_tensor(frame: np.ndarray, device, dtype):
    import torch
    arr = frame if frame.flags.writeable and frame.flags.c_contiguous else np.array(frame, copy=True)
    t = torch.from_numpy(arr).to(device)
    return t.permute(2, 0, 1).unsqueeze(0).to(dtype).div_(255.0)


def _to_uint8(t) -> np.ndarray:
    return (t.squeeze(0).float().clamp(0, 1).mul(255.0).round().byte().permute(1, 2, 0)
            .cpu().numpy())


def _natural_key(name: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def check_temporal_alignment(lr: List[np.ndarray], out: List[np.ndarray], max_shift: int = 3,
                             n_probe: int = 12) -> int:
    """Best shift between input frames and (downscaled) output frames; must be 0.

    SR must not move frames in time: SyncNet and the word spans rely on frame k of
    the SR clip being frame k of the original.
    """
    n = len(lr)
    if n < 2 * max_shift + 3:
        return 0
    h, w = lr[0].shape[:2]
    small_out = [cv2.cvtColor(cv2.resize(o, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                 .astype(np.float32) for o in out]
    small_in = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in lr]
    probes = np.linspace(max_shift, n - 1 - max_shift, min(n_probe, n - 2 * max_shift)).astype(int)
    errs = {}
    for s in range(-max_shift, max_shift + 1):
        errs[s] = float(np.mean([np.abs(small_out[k + s] - small_in[k]).mean() for k in probes]))
    best = min(errs, key=errs.get)
    # A static shot gives near-identical errors at every shift: only a clear minimum counts.
    if best != 0 and errs[best] < 0.9 * errs[0]:
        raise TemporalMisalignment(f"output frames are shifted by {best} frame(s) "
                                   f"(mean abs err {errs[best]:.2f} vs {errs[0]:.2f} at shift 0)")
    return 0


class Backend:
    name = "base"
    kind = "frame"
    native_scale = 4
    needs_cuda = False

    def __init__(self, cfg: SRConfig):
        self.cfg = cfg
        self.device = None

    def weight_files(self):
        return WEIGHTS.get(self.weight_key, []) if hasattr(self, "weight_key") else []

    def check_available(self) -> None:
        for wf in self.weight_files():
            problem = verify_file(weight_path(self.cfg.weights_dir, wf), wf, self.cfg.full_hash)
            if problem:
                raise ModelUnavailable(
                    f"{self.name}: {problem}. Run test/download_weights.py "
                    f"--weights-dir {self.cfg.weights_dir} (see WINDOWS_SETUP.md).")

    def check_device(self, device: str) -> None:
        if self.needs_cuda and not device.startswith("cuda"):
            raise DeviceError(f"{self.name} runs only on CUDA; --device {device} given (no CPU fallback)")
        require_device(device)

    def load(self, device: str) -> None:
        self.check_device(device)
        self.device = device

    def upscale_stream(self, frames: Iterator[np.ndarray], n_frames: int,
                       workdir: Path) -> Iterator[np.ndarray]:
        raise NotImplementedError

    def unload(self) -> None:
        if self.device and self.device.startswith("cuda"):
            import torch
            torch.cuda.empty_cache()

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.kind, "native_scale": self.native_scale,
                "needs_cuda": self.needs_cuda}


class BicubicBackend(Backend):
    name, kind, native_scale = "bicubic", "control", 2

    def upscale_stream(self, frames, n_frames, workdir):
        for f in frames:
            h, w = f.shape[:2]
            yield cv2.resize(f, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)


class SpandrelBackend(Backend):
    kind = "frame"

    def __init__(self, cfg, name, weight_key, scale):
        super().__init__(cfg)
        self.name, self.weight_key, self.native_scale = name, weight_key, scale
        self._desc = None
        self._dtype = None

    def check_available(self):
        try:
            import spandrel  # noqa: F401
            import torch  # noqa: F401
        except ImportError as exc:
            raise ModelUnavailable(f"{self.name}: {exc}. Run this step with the SR environment "
                                   f"(see WINDOWS_SETUP.md).") from exc
        super().check_available()

    def load(self, device):
        super().load(device)
        import torch
        import spandrel
        path = weight_path(self.cfg.weights_dir, self.weight_files()[0])
        try:
            desc = spandrel.ModelLoader().load_from_file(str(path))
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailable(f"{self.name}: cannot load {path}: {exc!r} (corrupt file?)") from exc
        if desc.scale != self.native_scale:
            raise ModelUnavailable(f"{self.name}: {path} is a x{desc.scale} model, expected x{self.native_scale}")
        self._dtype = torch.float16 if (device.startswith("cuda") and self.cfg.half
                                        and desc.supports_half) else torch.float32
        self._model = desc.model.eval().to(device=device, dtype=self._dtype)
        self._req = desc.size_requirements
        self._desc = desc

    def _run(self, x):
        import torch
        import torch.nn.functional as F
        _, _, h, w = x.shape
        m = max(1, self._req.multiple_of)
        ph, pw = (-h) % m, (-w) % m
        mn = self._req.minimum
        ph, pw = max(ph, mn - h), max(pw, mn - w)
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect" if min(h, w) > max(ph, pw) else "replicate")
        with torch.inference_mode():
            y = self._model(x)
        s = self.native_scale
        return y[:, :, :h * s, :w * s]

    def _run_tiled(self, x, tile, overlap=16):
        import torch
        _, c, h, w = x.shape
        s = self.native_scale
        out = torch.zeros((1, c, h * s, w * s), device=x.device, dtype=x.dtype)
        for y0 in range(0, h, tile):
            for x0 in range(0, w, tile):
                ya, xa = max(0, y0 - overlap), max(0, x0 - overlap)
                yb, xb = min(h, y0 + tile + overlap), min(w, x0 + tile + overlap)
                part = self._run(x[:, :, ya:yb, xa:xb])
                ty, tx = (y0 - ya) * s, (x0 - xa) * s
                th, tw = (min(h, y0 + tile) - y0) * s, (min(w, x0 + tile) - x0) * s
                out[:, :, y0 * s:y0 * s + th, x0 * s:x0 * s + tw] = part[:, :, ty:ty + th, tx:tx + tw]
        return out

    def upscale_stream(self, frames, n_frames, workdir):
        for f in frames:
            x = _to_tensor(f, self.device, self._dtype)
            tile = self.cfg.tile
            y = self._run_tiled(x, tile) if tile and max(f.shape[:2]) > tile else self._run(x)
            yield _to_uint8(y)

    def unload(self):
        self._model = None
        self._desc = None
        super().unload()


class BasicVSRPPBackend(Backend):
    name, kind, native_scale, weight_key = "basicvsrpp", "video", 4, "basicvsrpp"

    def check_available(self):
        try:
            import torch  # noqa: F401
            import torchvision  # noqa: F401
        except ImportError as exc:
            raise ModelUnavailable(f"{self.name}: {exc}. Run with the SR environment.") from exc
        super().check_available()

    def load(self, device):
        super().load(device)
        from .basicvsrpp_arch import BasicVSRPlusPlus, load_official_checkpoint
        path = weight_path(self.cfg.weights_dir, self.weight_files()[0])
        model = BasicVSRPlusPlus()
        try:
            load_official_checkpoint(model, path)
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailable(f"{self.name}: cannot load {path}: {exc!r}") from exc
        self._model = model.eval().to(device)

    def _infer(self, clip: List[np.ndarray]) -> List[np.ndarray]:
        import torch
        x = torch.from_numpy(np.stack(clip)).to(self.device).permute(0, 3, 1, 2).float().div_(255.0)
        with torch.inference_mode():
            y = self._model(x.unsqueeze(0))[0]
        return [(y[i].clamp(0, 1).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy())
                for i in range(y.shape[0])]

    # Measured on the CPU test (ROI 328x376, 50-frame window, fp32): ~7.6 feature maps of
    # 64 x H x W float32 are alive per frame of a window; x1.3 for flows and temporaries.
    # A 190 px mid-tier face (ROI ~400x450) with the default 56-frame window would need ~19 GB.
    BYTES_PER_PIXEL_FRAME = 64 * 4 * 7.6 * 1.3
    window_used = None
    oom_retries = 0

    def plan_window(self, h: int, w: int) -> tuple:
        """(window, context) frames: the configured ones, shrunk to fit free VRAM on CUDA."""
        win, ctx = max(2, self.cfg.bvsr_window), max(0, self.cfg.bvsr_context)
        if self.device and self.device.startswith("cuda"):
            import torch
            free, _ = torch.cuda.mem_get_info(torch.device(self.device))
            fit = int((free * 0.85 - 512 * 2**20) // (h * w * self.BYTES_PER_PIXEL_FRAME))
            ctx = min(ctx, max(1, fit // 4))
            win = max(2, min(win, fit - 2 * ctx))
        return win, ctx

    def upscale_stream(self, frames, n_frames, workdir):
        import torch
        oom = getattr(torch.cuda, "OutOfMemoryError", None) or type("NoOOM", (Exception,), {})
        buf: Dict[int, np.ndarray] = {}
        it = iter(frames)
        read = 0

        def need(upto):
            nonlocal read
            while read < min(upto, n_frames):
                buf[read] = next(it)
                read += 1

        need(1)
        win, ctx = self.plan_window(*buf[0].shape[:2])
        self.window_used, self.oom_retries = (win, ctx), 0
        start = 0
        while start < n_frames:
            end = min(n_frames, start + win)
            a, b = max(0, start - ctx), min(n_frames, end + ctx)
            need(b)
            try:
                if b - a < 2:  # a 1-frame clip: give the network two identical frames
                    out = self._infer([buf[a], buf[a]])[:1]
                else:
                    out = self._infer([buf[k] for k in range(a, b)])[start - a:end - a]
            except oom as exc:  # shrink the window and redo it (frames are still buffered)
                if win <= 2:
                    raise RuntimeError("BasicVSR++ ran out of GPU memory even with a 2-frame window") from exc
                if self.device and self.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                win, ctx = max(2, win // 2), min(ctx, max(1, win // 4))
                self.window_used, self.oom_retries = (win, ctx), self.oom_retries + 1
                continue
            yield from out
            for k in [k for k in buf if k < end - ctx]:
                del buf[k]
            start = end

    def describe(self) -> dict:
        d = super().describe()
        d.update(window_used=self.window_used, oom_retries=self.oom_retries)
        return d

    def unload(self):
        self._model = None
        super().unload()


# --------------------------------------------------------------------------- external models

def _write_lossless(frames: List[np.ndarray], path: Path, fps: str = "25/1") -> None:
    h, w = frames[0].shape[:2]
    with VideoEncoder(path, w, h, fps, codec="ffv1") as enc:
        for f in frames:
            enc.write(f)


class ExternalBackend(Backend):
    kind = "external"
    needs_cuda = True
    _help_cache: Dict[str, str] = {}

    def _python(self, configured: Optional[Path], env_var: str) -> Path:
        p = configured or (Path(os.environ[env_var]) if os.environ.get(env_var) else None)
        if p is None:
            raise ModelUnavailable(f"{self.name}: no Python set; pass --{self.name}-python or set {env_var}")
        p = Path(p).expanduser()
        if not p.exists():
            raise ModelUnavailable(f"{self.name}: Python not found at {p}")
        return p

    def _repo(self, configured: Optional[Path], env_var: str) -> Path:
        p = configured or (Path(os.environ[env_var]) if os.environ.get(env_var) else None)
        if p is None:
            raise ModelUnavailable(f"{self.name}: repository not set; pass --{self.name}-repo or set {env_var}")
        p = Path(p).expanduser()
        if not p.is_dir():
            raise ModelUnavailable(f"{self.name}: repository folder not found: {p}")
        return p

    def _run(self, cmd: List, cwd: Path, log_path: Path) -> None:
        guard().check(log_path)
        env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            try:
                res = subprocess.run([os.fspath(c) for c in cmd], cwd=cwd, stdout=log,
                                     stderr=subprocess.STDOUT, env=env, timeout=self.cfg.external_timeout)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"{self.name} timed out after {self.cfg.external_timeout}s") from exc
        if res.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"{self.name} exited with {res.returncode}; log tail:\n{tail}")

    @staticmethod
    def _fit(out: np.ndarray, h: int, w: int) -> np.ndarray:
        if out.shape[:2] == (h, w):
            return out
        interp = cv2.INTER_AREA if out.shape[0] > h else cv2.INTER_CUBIC
        return cv2.resize(out, (w, h), interpolation=interp)


class SeedVR2Backend(ExternalBackend):
    """numz/ComfyUI-SeedVR2_VideoUpscaler `inference_cli.py`, run in its own environment."""
    name, weight_key = "seedvr2", "seedvr2"
    REQUIRED_FLAGS = ["--output", "--output_format", "--resolution", "--batch_size", "--dit_model",
                      "--model_dir", "--cuda_device", "--seed"]

    def __init__(self, cfg):
        super().__init__(cfg)
        self.native_scale = int(cfg.seedvr2_scale)
        if (cfg.seedvr2_batch - 1) % 4:
            raise ValueError(f"--seedvr2-batch must be 4n+1 (1, 5, 9, 13, 17, 21, ...), got {cfg.seedvr2_batch}")

    def paths(self):
        repo = self._repo(self.cfg.seedvr2_repo, "HRE_SEEDVR2_REPO")
        cli = repo / "inference_cli.py"
        if not cli.exists():
            raise ModelUnavailable(f"seedvr2: {cli} not found (wrong --seedvr2-repo?)")
        return repo, cli, self._python(self.cfg.seedvr2_python, "HRE_SEEDVR2_PYTHON")

    def check_available(self):
        repo, cli, py = self.paths()
        files = [wf for wf in WEIGHTS["seedvr2"] if Path(wf.rel).name in (self.cfg.seedvr2_model,
                                                                           "ema_vae_fp16.safetensors")]
        model_dir = self.cfg.weights_dir / "seedvr2"
        if not (model_dir / self.cfg.seedvr2_model).exists():
            raise ModelUnavailable(f"seedvr2: {model_dir / self.cfg.seedvr2_model} missing; run "
                                   f"test/download_weights.py --include seedvr2 (the pilot never lets the "
                                   f"CLI download weights by itself)")
        for wf in files:
            problem = verify_file(weight_path(self.cfg.weights_dir, wf), wf, self.cfg.full_hash)
            if problem:
                raise ModelUnavailable(f"seedvr2: {problem}")
        key = str(cli)
        if key not in self._help_cache:
            try:
                res = subprocess.run([os.fspath(py), os.fspath(cli), "--help"], cwd=repo,
                                     capture_output=True, text=True, encoding="utf-8", errors="replace",
                                     timeout=600, env=dict(os.environ, PYTHONUTF8="1"))
            except subprocess.TimeoutExpired as exc:
                raise ModelUnavailable("seedvr2: `inference_cli.py --help` timed out") from exc
            if res.returncode != 0:
                raise ModelUnavailable(f"seedvr2: `inference_cli.py --help` failed: "
                                       f"{(res.stderr or res.stdout)[-1500:]}")
            self._help_cache[key] = res.stdout
        missing = [f for f in self.REQUIRED_FLAGS if f not in self._help_cache[key]]
        if missing:
            raise ModelUnavailable(f"seedvr2: this inference_cli.py lacks flags {missing}; check out the "
                                   f"commit pinned in WINDOWS_SETUP.md")

    def build_command(self, py: Path, cli: Path, inp: Path, out_dir: Path, h: int, w: int) -> List:
        s = self.native_scale
        short = min(h, w) * s
        idx = self.device.split(":")[1] if self.device and ":" in self.device else "0"
        return [py, cli, inp, "--output", out_dir, "--output_format", "png",
                "--resolution", str(short), "--batch_size", str(self.cfg.seedvr2_batch),
                "--uniform_batch_size", "--dit_model", self.cfg.seedvr2_model,
                "--model_dir", self.cfg.weights_dir / "seedvr2", "--cuda_device", idx, "--seed", "42",
                *self.cfg.seedvr2_extra]

    def upscale_stream(self, frames, n_frames, workdir):
        repo, cli, py = self.paths()
        lr = list(frames)
        if len(lr) != n_frames:
            raise RuntimeError(f"seedvr2: got {len(lr)} input frames, expected {n_frames}")
        h, w = lr[0].shape[:2]
        inp = workdir / "seedvr2_in.mkv"
        out_dir = workdir / "seedvr2_out"
        _write_lossless(lr, inp)
        ensure_dir(out_dir)
        self._run(self.build_command(py, cli, inp, out_dir, h, w), repo, workdir / "seedvr2.log")
        pngs = sorted(out_dir.rglob("*.png"), key=lambda p: _natural_key(p.name))
        if len(pngs) != n_frames:
            raise RuntimeError(f"seedvr2: wrote {len(pngs)} frames for {n_frames} input frames")
        s = self.native_scale
        outs = []
        for p in pngs:
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"seedvr2: unreadable output {p}")
            outs.append(self._fit(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), h * s, w * s))
        check_temporal_alignment(lr, outs)
        yield from outs


class FlashVSRBackend(ExternalBackend):
    """OpenImagingLab/FlashVSR v1.1 tiny pipeline via flashvsr_driver.py in its own environment."""
    name, weight_key, native_scale = "flashvsr", "flashvsr", 4

    def paths(self):
        repo = self._repo(self.cfg.flashvsr_repo, "HRE_FLASHVSR_REPO")
        if not (repo / "examples" / "WanVSR").is_dir() or not (repo / "diffsynth").is_dir():
            raise ModelUnavailable(f"flashvsr: {repo} does not look like the FlashVSR repository")
        return repo, self._python(self.cfg.flashvsr_python, "HRE_FLASHVSR_PYTHON")

    def check_available(self):
        repo, py = self.paths()
        super().check_available()
        key = f"flashvsr-import:{py}"
        if key not in self._help_cache:
            # torch first: on Windows the extension's DLLs (c10, torch_cpu, cudart) are only found once
            # torch has put its lib directory on the DLL search path
            code = "import torch, block_sparse_attn; print('cuda', torch.cuda.is_available())"
            try:
                res = subprocess.run([os.fspath(py), "-c", code], cwd=repo, capture_output=True, text=True,
                                     encoding="utf-8", errors="replace", timeout=600)
            except subprocess.TimeoutExpired as exc:
                raise ModelUnavailable("flashvsr: import check timed out") from exc
            if res.returncode != 0:
                raise ModelUnavailable(
                    "flashvsr: `import block_sparse_attn` failed in its environment -- FlashVSR needs the "
                    "Block-Sparse-Attention CUDA extension (see WINDOWS_SETUP.md, known Windows issue): "
                    + (res.stderr or res.stdout)[-1200:])
            self._help_cache[key] = res.stdout
        if "cuda True" not in self._help_cache[key]:
            raise ModelUnavailable(f"flashvsr: torch in {py} does not see CUDA")

    # The driver keeps the whole clip (input on the GPU, output as float32 on the CPU), so a 1116-frame clip at
    # x4 needs ~25 GB of RAM and took the machine down. Long clips go through in windows; each window after
    # the first starts CHUNK_OVERLAP frames early and those frames are dropped (they have no left context).
    CHUNK_FRAMES = 65
    CHUNK_OVERLAP = 8

    def upscale_stream(self, frames, n_frames, workdir):
        lr = list(frames)
        if len(lr) != n_frames:
            raise RuntimeError(f"flashvsr: got {len(lr)} input frames, expected {n_frames}")
        h, w = lr[0].shape[:2]
        # kept frames of every window go to disk, not into one list: a 1116-frame clip at x4 is ~6 GB of uint8
        keep_files, total, start = [], 0, 0
        while start < n_frames:
            lo = max(0, start - self.CHUNK_OVERLAP)
            hi = min(n_frames, start + self.CHUNK_FRAMES)
            part = self._run_adaptive(lr[lo:hi], h, w, workdir)
            kept = part[start - lo:]
            if not keep_files:
                check_temporal_alignment(lr[:len(kept)], kept)
            f = guard().check(workdir / f"flashvsr_keep_{len(keep_files)}.npy")
            np.save(f, np.stack(kept))
            keep_files.append(f)
            total += len(kept)
            start = hi
            del part, kept
        if total != n_frames:
            raise RuntimeError(f"flashvsr: stitched {total} frames for {n_frames}")
        for f in keep_files:
            arr = np.load(f, mmap_mode="r")
            for k in range(arr.shape[0]):
                yield np.array(arr[k])
            del arr

    MIN_WINDOW = 17     # below this a failed window is a real failure, not a memory problem

    def _run_adaptive(self, lr, h, w, workdir):
        """One window; when the driver dies (a wide ROI at x4 can overflow the GPU) split it in two, overlapping
        by CHUNK_OVERLAP frames, and stitch."""
        try:
            return self._run_window(lr, h, w, workdir)
        except RuntimeError as exc:
            n = len(lr)
            if n < 2 * self.MIN_WINDOW:
                raise
            logging.getLogger("hre.sr_models").warning(f"flashvsr: window of {n} frames failed ({str(exc)[:80]!r}); retrying as two halves")
            mid = n // 2
            first = self._run_adaptive(lr[:mid + self.CHUNK_OVERLAP], h, w, workdir)[:mid]
            second = self._run_adaptive(lr[mid - self.CHUNK_OVERLAP:], h, w, workdir)[self.CHUNK_OVERLAP:]
            return first + second

    def _run_window(self, lr, h, w, workdir):
        repo, py = self.paths()
        n_frames = len(lr)
        inp, out = workdir / "flashvsr_in.npy", workdir / "flashvsr_out.npy"
        np.save(guard().check(inp), np.stack(lr))
        guard().check(out)
        if out.exists():
            out.unlink()
        # Run a copy from the scratch folder: launched from this package's folder, Python would put it on
        # sys.path and our common.py / video.py could shadow modules FlashVSR imports.
        driver = guard().check(workdir / "flashvsr_driver.py")
        driver.write_bytes((Path(__file__).resolve().parent / "flashvsr_driver.py").read_bytes())
        wdir = self.cfg.weights_dir / "flashvsr" / "FlashVSR-v1.1"
        idx = self.device.split(":")[1] if self.device and ":" in self.device else "0"
        cmd = [py, driver, "--repo", repo, "--weights", wdir, "--input", inp, "--output", out,
               "--sparse-ratio", str(self.cfg.flashvsr_sparse_ratio),
               "--local-range", str(self.cfg.flashvsr_local_range), "--cuda-device", idx]
        self._run(cmd, repo / "examples" / "WanVSR", workdir / "flashvsr.log")
        arr = np.load(out, mmap_mode="r")
        if arr.shape[0] != n_frames:
            raise RuntimeError(f"flashvsr: returned {arr.shape[0]} frames for {n_frames}")
        # np.array (a copy), not np.asarray (a view): on Windows a file that is still memory-mapped cannot be
        # replaced, and the sanity gate runs this backend twice in the same workdir
        outs = [self._fit(np.array(arr[k]), h * 4, w * 4) for k in range(n_frames)]
        del arr
        return outs


# --------------------------------------------------------------------------- registry

MODELS = {
    "bicubic": lambda cfg: BicubicBackend(cfg),
    "realesrgan_x4plus": lambda cfg: SpandrelBackend(cfg, "realesrgan_x4plus", "realesrgan_x4plus", 4),
    "realesrgan_x2plus": lambda cfg: SpandrelBackend(cfg, "realesrgan_x2plus", "realesrgan_x2plus", 2),
    "realesr_general_x4v3": lambda cfg: SpandrelBackend(cfg, "realesr_general_x4v3", "realesr_general_x4v3", 4),
    "basicvsrpp": lambda cfg: BasicVSRPPBackend(cfg),
    "seedvr2": lambda cfg: SeedVR2Backend(cfg),
    "flashvsr": lambda cfg: FlashVSRBackend(cfg),
}

# Which tiers each model is applied to by default (the high tier never gets SR).
DEFAULT_MODEL_TIERS = {
    "bicubic": ("low", "mid"),
    "realesrgan_x4plus": ("low", "mid"),
    "realesrgan_x2plus": ("low", "mid"),
    "realesr_general_x4v3": ("low", "mid"),
    "basicvsrpp": ("low", "mid"),
    "seedvr2": ("low",),
    "flashvsr": ("low",),
}
DEFAULT_MODELS = ["bicubic", "realesr_general_x4v3", "realesrgan_x4plus", "basicvsrpp", "seedvr2", "flashvsr"]
CPU_TEST_MODELS = ["bicubic", "realesr_general_x4v3", "realesrgan_x4plus", "basicvsrpp"]


def make_backend(name: str, cfg: SRConfig) -> Backend:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](cfg)
