"""FlashVSR v1.1 (tiny pipeline) on a stack of frames -- runs INSIDE the FlashVSR env.

Called by sr_models.FlashVSRBackend as a subprocess:

    <flashvsr-python> flashvsr_driver.py --repo <FlashVSR> --weights <FlashVSR-v1.1>
        --input in.npy --output out.npy [--sparse-ratio 2.0 --local-range 11 --cuda-device 0]

Input: uint8 (N, H, W, 3) RGB. Output: uint8 (N, 4H, 4W, 3), frame k <-> input frame k.

Mirrors examples/WanVSR/infer_flashvsr_v1.1_tiny.py (init_pipeline + the pipe call),
with two changes needed here: (1) the frame count is padded UP to 8k+1 (>= N+4 and
>= 25) by repeating the last frame and the output is cut back to N, where the official
script truncates the clip to the largest 8k+1 <= N+4 and so drops tail frames;
(2) the frame is edge-padded to a multiple of 32 px before the x4 bicubic resize, where
the official script centre-crops to a multiple of 128, which would shift the face.

The pipeline returns F-4 frames for F input frames, aligned at frame 0 (its colour fix
compares output frame i with input frame i). Heavy imports live in main(), so the
padding helpers can be unit-tested without the FlashVSR environment.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

SCALE = 4
SPATIAL_MULTIPLE = 32     # 32 * 4 = 128, the pipeline's spatial multiple
MIN_FRAMES = 25           # process_total_num = (F-1)//8 - 2 must be >= 1


def padded_frame_count(n: int) -> int:
    """Smallest F = 8k+1 with F - 4 >= n and F >= MIN_FRAMES."""
    need = max(n + 4, MIN_FRAMES)
    return ((need - 1 + 7) // 8) * 8 + 1


def pad_spatial(h: int, w: int) -> tuple:
    return (-h) % SPATIAL_MULTIPLE, (-w) % SPATIAL_MULTIPLE


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sparse-ratio", type=float, default=2.0)
    p.add_argument("--local-range", type=int, default=11)
    p.add_argument("--kv-ratio", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cuda-device", default="0")
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    from PIL import Image
    if not torch.cuda.is_available():
        sys.exit("FlashVSR needs CUDA; torch.cuda.is_available() is False")
    torch.cuda.set_device(int(args.cuda_device))
    wan = args.repo / "examples" / "WanVSR"
    sys.path[:0] = [str(args.repo), str(wan)]
    from diffsynth import FlashVSRTinyPipeline, ModelManager
    from utils.TCDecoder import build_tcdecoder
    from utils.utils import Causal_LQ4x_Proj

    frames = np.load(args.input)
    n, h, w, _ = frames.shape
    ph, pw = pad_spatial(h, w)
    F = padded_frame_count(n)
    th, tw = (h + ph) * SCALE, (w + pw) * SCALE
    idx = list(range(n)) + [n - 1] * (F - n)
    dev, dtype = "cuda", torch.bfloat16
    lq = []
    for i in idx:
        img = np.pad(frames[i], ((0, ph), (0, pw), (0, 0)), mode="edge")
        up = Image.fromarray(img).resize((tw, th), Image.BICUBIC)
        t = torch.from_numpy(np.asarray(up, np.uint8)).to(dev, torch.float32).permute(2, 0, 1)
        lq.append((t / 255.0 * 2.0 - 1.0).to(dtype))
    lq = torch.stack(lq, 0).permute(1, 0, 2, 3).unsqueeze(0)  # 1 C F H W

    mm = ModelManager(torch_dtype=dtype, device="cpu")
    mm.load_models([str(args.weights / "diffusion_pytorch_model_streaming_dmd.safetensors")])
    pipe = FlashVSRTinyPipeline.from_model_manager(mm, device=dev)
    pipe.denoising_model().LQ_proj_in = Causal_LQ4x_Proj(in_dim=3, out_dim=1536, layer_num=1).to(dev, dtype=dtype)
    pipe.denoising_model().LQ_proj_in.load_state_dict(
        torch.load(str(args.weights / "LQ_proj_in.ckpt"), map_location="cpu"), strict=True)
    pipe.denoising_model().LQ_proj_in.to(dev)
    pipe.TCDecoder = build_tcdecoder(new_channels=[512, 256, 128, 128], new_latent_channels=16 + 768)
    print(pipe.TCDecoder.load_state_dict(torch.load(str(args.weights / "TCDecoder.ckpt")), strict=False))
    pipe.to(dev)
    pipe.enable_vram_management(num_persistent_param_in_dit=None)
    pipe.init_cross_kv()
    pipe.load_models_to_device(["dit", "vae"])

    video = pipe(prompt="", negative_prompt="", cfg_scale=1.0, num_inference_steps=1, seed=args.seed,
                 LQ_video=lq, num_frames=F, height=th, width=tw, is_full_block=False, if_buffer=True,
                 topk_ratio=args.sparse_ratio * 768 * 1280 / (th * tw), kv_ratio=args.kv_ratio,
                 local_range=args.local_range, color_fix=True)
    out = ((video.float() + 1) * 127.5).clamp(0, 255).to(torch.uint8)      # C T H W
    out = out.permute(1, 2, 3, 0).cpu().numpy()                            # T H W C
    if out.shape[0] < n:
        sys.exit(f"FlashVSR returned {out.shape[0]} frames, fewer than the {n} requested")
    out = out[:n, :h * SCALE, :w * SCALE]
    tmp = args.output.with_name(args.output.stem + ".partial.npy")
    np.save(tmp, np.ascontiguousarray(out))
    tmp.replace(args.output)
    print(f"done: {n} frames {w}x{h} -> {w * SCALE}x{h * SCALE} (F={F}, pad {pw}x{ph})")


if __name__ == "__main__":
    main()
