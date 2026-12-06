"""Gate G4: official AV-HuBERT checkpoint -> models/avhubert/<name>.pt + <name>.json.

Reads the fairseq checkpoint WITHOUT fairseq (a restricted Unpickler stubs every fairseq /
omegaconf class; nothing from the pickle is imported or executed), maps the encoder
tensors 1:1 onto lipspot's plain-PyTorch AV-HuBERT, folds the weight-normed positional
convolution, drops pretraining-only tensors, and loads the result with strict=True: a
missing or unexpected key aborts. Records the source sha256, the architecture and the
pretraining image normalisation (task.image_mean / image_std, expected 0.421 / 0.165).

Parity (`--golden`): tools/avhubert_golden.py, run once in any fairseq environment (e.g.
Colab), stores fairseq's encoder outputs for a fixed random input; here the converted
model must reproduce them within --tol (1e-3) for AV, V-only and A-only input. Result in
artifacts/phase4/cache/avhubert_parity.json. The weights are under AV-HuBERT's own
licence: they are never committed or redistributed (models/avhubert/ is gitignored).

    uv run python scripts/phase4/tools/convert_avhubert.py --checkpoint C:/weights/large_vox_iter5.pt
    uv run python scripts/phase4/tools/convert_avhubert.py --checkpoint C:/weights/large_vox_iter5.pt --golden C:/weights/golden_large_vox_iter5.npz
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipspot import paths  # noqa: E402
from lipspot.models.avhubert import convert as CV  # noqa: E402
from lipspot.models.avhubert.encoder import AVHubertEncoder  # noqa: E402
from lipspot.utils.atomic import sha256_file, torch_save, write_json  # noqa: E402
from lipspot.utils.logging import Report, utf8_stdout  # noqa: E402

EXPECT_NORM = (0.421, 0.165)


def convert(checkpoint: Path, out_dir: Path, name: str, rep) -> dict:
    src_sha = sha256_file(checkpoint)
    rep(f"loading {checkpoint.name} ({checkpoint.stat().st_size / 1e9:.2f} GB, "
        f"sha256 {src_sha[:16]}) with the stub unpickler")
    ck = CV.load_stub(checkpoint)
    cfg = CV.model_cfg(ck)
    sd, dropped = CV.convert_state(CV.state_of(ck))
    arch = CV.arch_from(cfg, sd)
    rep(f"  architecture: {arch}")
    if arch.get("modality_fuse") not in (None, "concat"):
        raise SystemExit(f"unsupported modality_fuse {arch['modality_fuse']} (concat only)")
    if arch.get("layer_norm_first") is False:
        raise SystemExit("unsupported: layer_norm_first = False (Large/Base use True)")
    enc = AVHubertEncoder(arch)
    res = enc.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        raise SystemExit(f"strict load FAILED\n  missing: {res.missing_keys[:20]}\n"
                         f"  unexpected: {res.unexpected_keys[:20]}")
    enc.load_state_dict(sd, strict=True)
    task = cfg.get("task", {}) or {}
    norm = (task.get("image_mean"), task.get("image_std"))
    if None in norm:
        rep(f"  image_mean/std not in the checkpoint's task config: assuming {EXPECT_NORM}")
        norm = EXPECT_NORM
    elif tuple(round(float(x), 3) for x in norm) != EXPECT_NORM:
        rep(f"  WARNING: image_mean/std {norm} != {EXPECT_NORM}: set [norm] in "
            f"configs/models/avhubert_lora.toml accordingly")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_save({k: v.contiguous() for k, v in sd.items()}, out_dir / f"{name}.pt")
    meta = {"arch": arch, "source_file": checkpoint.name, "source_sha256": src_sha,
            "image_mean": float(norm[0]), "image_std": float(norm[1]),
            "stack_order_audio": task.get("stack_order_audio", 4),
            "dropped_keys": dropped, "n_tensors": len(sd),
            "n_params": int(sum(v.numel() for v in sd.values())),
            "converted": dt.datetime.now().isoformat(timespec="seconds")}
    write_json(out_dir / f"{name}.json", meta)
    rep(f"  strict load OK: {len(sd)} tensors, {meta['n_params'] / 1e6:.1f} M parameters; "
        f"dropped {dropped}")
    rep(f"  wrote {paths.show(out_dir / (name + '.pt'))} + .json")
    return meta


def parity(pt: Path, golden: Path, tol: float, rep) -> dict:
    from lipspot.models.avhubert.lora import load_converted
    sd, meta = load_converted(pt)
    enc = AVHubertEncoder(meta["arch"]).eval()
    enc.load_state_dict(sd, strict=True)
    g = np.load(golden, allow_pickle=False)
    video = torch.from_numpy(g["video"]).float()
    audio = torch.from_numpy(g["audio"]).float()
    out = {"golden": golden.name, "tol": tol, "max_abs_diff": {}}
    with torch.no_grad():
        for mod in ("av", "v", "a"):
            if mod not in g.files:
                continue
            x = enc.extract(video if "v" in mod else None, audio if "a" in mod else None)
            ref = torch.from_numpy(g[mod]).float()
            if ref.shape != x.shape:
                ref = ref.reshape(x.shape)
            out["max_abs_diff"][mod] = float((x - ref).abs().max())
    out["passed"] = bool(out["max_abs_diff"]) and all(v <= tol for v in out["max_abs_diff"].values())
    write_json(paths.cache() / "avhubert_parity.json", out)
    rep(f"G4 parity vs {golden.name}: " + ", ".join(f"{k} {v:.2e}" for k, v in
                                                     out["max_abs_diff"].items())
        + f" -> {'PASSED' if out['passed'] else 'FAILED'} (tol {tol})")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", type=Path, help="official fairseq .pt")
    ap.add_argument("--name", help="output name (default: the checkpoint's stem)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default models/avhubert/")
    ap.add_argument("--golden", type=Path, help="npz from tools/avhubert_golden.py")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    utf8_stdout()
    rep = Report()
    out_dir = args.out_dir or paths.avhubert_dir()
    name = args.name or (args.checkpoint.stem if args.checkpoint else None)
    if args.checkpoint:
        convert(args.checkpoint, out_dir, name, rep)
    if args.golden:
        if not name:
            raise SystemExit("--golden needs --name (or --checkpoint) to find the converted file")
        ok = parity(out_dir / f"{name}.pt", args.golden, args.tol, rep)["passed"]
        sys.exit(0 if ok else 4)


if __name__ == "__main__":
    main()
