"""Gate G4 reference: fairseq AV-HuBERT encoder outputs on a fixed random input.

Runs ONLY in an environment with fairseq + the official av_hubert repo (e.g. Colab with
Python 3.8-3.10; it does not build on this repo's Python 3.12 / torch 2.5). It never
imports lipspot. Writes an npz with the inputs (video (1,1,T,88,88), audio (1,104,T)) and
the encoder outputs (`extract_finetune`, eval mode) for AV, V-only and A-only input; copy
it to the Windows box and run tools/convert_avhubert.py --golden <file>.

    git clone https://github.com/facebookresearch/av_hubert && cd av_hubert
    git submodule init && git submodule update && pip install -e fairseq
    python avhubert_golden.py --checkpoint large_vox_iter5.pt --avhubert-dir av_hubert/avhubert --out golden_large_vox_iter5.npz
"""
import argparse
import json

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--avhubert-dir", required=True, help="path to av_hubert/avhubert")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=29)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    from fairseq import checkpoint_utils, utils
    utils.import_user_module(argparse.Namespace(user_dir=args.avhubert_dir))
    models, cfg, task = checkpoint_utils.load_model_ensemble_and_task([args.checkpoint])
    model = models[0]
    if hasattr(model, "encoder") and hasattr(model.encoder, "w2v_model"):
        model = model.encoder.w2v_model          # fine-tuned seq2seq checkpoint
    model.eval().float()
    rng = np.random.default_rng(args.seed)
    T = args.frames
    video = rng.standard_normal((1, 1, T, 88, 88)).astype(np.float32)
    audio = rng.standard_normal((1, 104, T)).astype(np.float32)
    v, a = torch.from_numpy(video), torch.from_numpy(audio)
    out = {"video": video, "audio": audio}
    with torch.no_grad():
        for mod, src in (("av", {"video": v, "audio": a}), ("v", {"video": v, "audio": None}),
                         ("a", {"video": None, "audio": a})):
            x, _ = model.extract_finetune(source=src, padding_mask=None, mask=False)
            out[mod] = x.float().numpy()
    meta = {"checkpoint": args.checkpoint, "seed": args.seed, "frames": T,
            "torch": torch.__version__}
    np.savez(args.out, meta=np.array(json.dumps(meta)), **out)
    print(f"wrote {args.out}: " + ", ".join(f"{k} {out[k].shape}" for k in ("av", "v", "a")))


if __name__ == "__main__":
    main()
