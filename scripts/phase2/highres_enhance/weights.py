"""Where every model's weights come from and how they are verified.

Weights live in `--weights-dir` (default ~/sr_pilot/weights, %USERPROFILE%\\sr_pilot\\weights
on Windows), outside the repo and outside data/. Only test/download_weights.py writes
there; the pilot steps only read and verify. A sha256 of None means the publisher
gives none: the file is then checked by size and by loading it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .common import REPO


@dataclass(frozen=True)
class WeightFile:
    rel: str                  # path under weights-dir
    url: str
    sha256: Optional[str]
    min_bytes: int            # sanity floor (catches HTML error pages saved as weights)
    sha256_prefix: Optional[str] = None  # OpenMMLab encodes the hash prefix in the file name


WEIGHTS: Dict[str, List[WeightFile]] = {
    "realesrgan_x4plus": [WeightFile(
        "realesrgan/RealESRGAN_x4plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1", 60_000_000)],
    "realesrgan_x2plus": [WeightFile(
        "realesrgan/RealESRGAN_x2plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb", 60_000_000)],
    "realesr_general_x4v3": [WeightFile(
        "realesrgan/realesr-general-x4v3.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292", 4_000_000)],
    "basicvsrpp": [WeightFile(
        "basicvsrpp/basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth",
        "https://download.openmmlab.com/mmediting/restorers/basicvsr_plusplus/"
        "basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth",
        "db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549", 25_000_000,
        sha256_prefix="db622b2f")],
    # SeedVR2 (numz/ComfyUI-SeedVR2_VideoUpscaler model registry; hashes from its
    # src/utils/model_registry.py). The CLI looks for them in --model_dir.
    "seedvr2": [
        WeightFile("seedvr2/seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                   "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                   "3bf1e43ebedd570e7e7a0b1b60d6a02e105978f505c8128a241cde99a8240cff", 1_000_000_000),
        WeightFile("seedvr2/ema_vae_fp16.safetensors",
                   "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors",
                   "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1", 100_000_000),
    ],
    # FlashVSR v1.1 "tiny" pipeline (OpenImagingLab/FlashVSR, examples/WanVSR). No hashes published.
    "flashvsr": [
        WeightFile("flashvsr/FlashVSR-v1.1/diffusion_pytorch_model_streaming_dmd.safetensors",
                   "https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/resolve/main/"
                   "diffusion_pytorch_model_streaming_dmd.safetensors", None, 1_000_000_000),
        WeightFile("flashvsr/FlashVSR-v1.1/LQ_proj_in.ckpt",
                   "https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/resolve/main/LQ_proj_in.ckpt",
                   None, 1_000_000),
        WeightFile("flashvsr/FlashVSR-v1.1/TCDecoder.ckpt",
                   "https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1/resolve/main/TCDecoder.ckpt",
                   None, 1_000_000),
    ],
    # Phase 2's own weights. Phase 2 downloads them into <repo>/models on first use; the
    # pilot never lets it (that would be a write outside --out-root), so they must exist
    # either in <repo>/models (the Windows machine, after the real Phase 2 run) or here.
    "phase2": [
        WeightFile("phase2/face_landmarker.task",
                   "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                   "float16/latest/face_landmarker.task", None, 1_000_000),
        WeightFile("phase2/syncnet_v2.model",
                   "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
                   "961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442", 30_000_000),
    ],
}

REPO_PHASE2_WEIGHTS = {"face_landmarker.task": REPO / "models" / "face_landmarker.task",
                       "syncnet_v2.model": REPO / "models" / "syncnet_v2.model"}


def weight_path(weights_dir: Path, wf: WeightFile) -> Path:
    return Path(weights_dir) / Path(wf.rel)


def phase2_weight(weights_dir: Path, name: str) -> Optional[Path]:
    """Phase 2 weight file: the repo copy first (Windows), else weights-dir/phase2/."""
    repo = REPO_PHASE2_WEIGHTS[name]
    if repo.exists():
        return repo
    alt = Path(weights_dir) / "phase2" / name
    return alt if alt.exists() else None


def verify_file(path: Path, wf: WeightFile, full_hash: bool = True) -> Optional[str]:
    """None if the file looks right, else a human-readable problem."""
    from .common import sha256_file
    if not path.exists():
        return f"missing: {path}"
    size = path.stat().st_size
    if size < wf.min_bytes:
        return f"too small ({size} bytes < {wf.min_bytes}): {path} (truncated download or an error page?)"
    if full_hash and (wf.sha256 or wf.sha256_prefix):
        digest = sha256_file(path)
        if wf.sha256 and digest != wf.sha256:
            return f"sha256 mismatch for {path}: {digest} != {wf.sha256}"
        if wf.sha256_prefix and not digest.startswith(wf.sha256_prefix):
            return f"sha256 {digest[:8]}... does not start with {wf.sha256_prefix} for {path}"
    return None
