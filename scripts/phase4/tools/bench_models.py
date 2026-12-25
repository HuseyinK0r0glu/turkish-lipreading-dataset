"""Gate G2: model throughput + the overfit-256 check (plan §7.3).

Per model (full-size config from configs/, real GPU, bf16 autocast as in training):
  * training clips/s: synthetic uint8 batches through GPU augmentation, forward,
    backward, AdamW step; peak GPU memory; inference clips/s;
  * overfit-256: 256 seeded real train clips (lemma), no augmentation, the model's own
    optimiser settings; pass = train accuracy >= 98 % within 300 steps.
The throughput table (cache/bench_models.json) replaces the plan's §4.2 estimates in
--dry-run and in bench_loader.py's G1 criterion. AV-HuBERT needs the converted
checkpoint (G4) unless --random-init (throughput only).

    uv run python scripts/phase4/tools/bench_models.py
    uv run python scripts/phase4/tools/bench_models.py --models resnet_mstcn swinlip --skip-overfit
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipspot import models, paths  # noqa: E402
from lipspot.datasets import fbank as FB, manifest as M  # noqa: E402
from lipspot.datasets.gpu_augment import GpuAugment, prep_audio  # noqa: E402
from lipspot.datasets.sampler import BatchList, EpochStream  # noqa: E402
from lipspot.datasets.windows import WordWindows, make_loader  # noqa: E402
from lipspot.spotting.embed import autocast, infer_words  # noqa: E402
from lipspot.trainers.trainer import param_groups  # noqa: E402
from lipspot.utils import config, hardware  # noqa: E402
from lipspot.utils.atomic import read_json, write_json  # noqa: E402
from lipspot.utils.logging import Report, utf8_stdout  # noqa: E402
from lipspot.utils.seed import step_generator  # noqa: E402


def _inputs(cfg, B, W, device, gen):
    v = torch.randint(0, 256, (B, W, 88, 88), dtype=torch.uint8, generator=gen).to(device)
    a = torch.randn(B, W, 104, generator=gen).to(device) if "a" in cfg["data"]["modalities"] else None
    return v, a


def throughput(name, cfg, device, steps=30, warmup=5) -> dict:
    t, W = cfg["train"], int(cfg["data"]["window"])
    B = int(t["batch"])
    model = models.build(name, cfg, 496).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg), lr=t["lr"])
    aug = GpuAugment(cfg["augment"], 0.42, 0.17)
    gen = torch.Generator().manual_seed(0)
    labels = torch.randint(0, 496, (B,), generator=gen).to(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()
    model.train()
    v, a = _inputs(cfg, B, W, device, gen)      # once: drawing it on the CPU takes ~40 ms
    for i in range(warmup + steps):
        if i == warmup:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        x = aug.train(v, step_generator(0, 0, i))
        with autocast(device, t["precision"]):
            out = model(x, prep_audio(a) if a is not None else None)
            loss, _ = model.loss(out, labels, None, 0.1, 0.5)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_rate = steps * B / (time.time() - t0)
    model.eval()
    v, a = _inputs(cfg, 2 * B, W, device, gen)
    with torch.no_grad():
        for i in range(warmup + steps):
            if i == warmup:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
            with autocast(device, t["precision"]):
                model(aug.eval(v), prep_audio(a) if a is not None else None)
        if device.type == "cuda":
            torch.cuda.synchronize()
    infer_rate = steps * 2 * B / (time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    return {"train_clips_per_s": round(train_rate, 1), "infer_clips_per_s": round(infer_rate, 1),
            "peak_mem_gb": round(mem, 2), "batch": B, "W": W,
            "params": models.count_parameters(model)}


def overfit(name, cfg, device, n=256, max_steps=300, every=25, seed=2026) -> dict:
    ci = M.class_index("lemma", write_cache=False)
    table = M.load_words("train", ci)
    fb = FB.FbankStore.from_cache(paths.cache()) if "a" in cfg["data"]["modalities"] else None
    rows = np.sort(np.random.default_rng(seed).choice(len(table), min(n, len(table)), replace=False))
    t, W = cfg["train"], int(cfg["data"]["window"])
    B = min(int(t["batch"]), len(rows))
    model = models.build(name, cfg, len(ci)).to(device)
    opt = torch.optim.AdamW(param_groups(model, cfg), lr=t["lr"], weight_decay=0.0)
    noaug = GpuAugment({"pad": 0, "flip_p": 0, "brightness": 0, "contrast": 0, "time_masks": 0},
                       0.42, 0.17)
    stream = EpochStream(table.label, len(ci), seed, steps_per_epoch=max_steps, batch=B,
                         alpha=0.0, jitter=0, rows=rows)
    ds = WordWindows(table, W, fbank=fb)
    dl = make_loader(ds, batch_sampler=BatchList(stream.batches(0)),
                     workers=min(4, hardware.default_workers()), pin=device.type == "cuda")
    mods = cfg["data"]["modalities"]
    acc, history, step = 0.0, [], 0
    for b in dl:
        model.train()
        video, meta = b[0], b[-1]
        v = noaug.eval(video.to(device)) if "v" in mods else None
        a = prep_audio(b[1].to(device)) if len(b) == 3 and "a" in mods else None
        with autocast(device, t["precision"]):
            out = model(v, a)
            loss, _ = model.loss(out, meta[:, 0].long().to(device), None, 0.0, 0.5)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % every == 0 or step == max_steps:
            r = infer_words(model, table, W, noaug, device, fbank=fb, modality=mods, rows=rows,
                            batch=64, precision=t["precision"])
            acc = float((r["logits"].argmax(1) == r["label"]).mean())
            history.append((step, round(acc, 4)))
            if acc >= 0.98:
                break
    return {"steps": step, "train_acc": round(acc, 4), "passed": acc >= 0.98,
            "history": history, "n_clips": int(len(rows))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", nargs="+", default=list(config.MODELS))
    ap.add_argument("--budget", default="full")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--skip-overfit", action="store_true")
    ap.add_argument("--random-init", action="store_true",
                    help="AV-HuBERT without converted weights (throughput only)")
    args = ap.parse_args()
    utf8_stdout()
    rep = Report()
    device = hardware.pick_device(args.device)
    out = read_json(paths.cache() / "bench_models.json", {}) or {}
    rep(f"G2 model bench on {device} ({hardware.env_info().get('gpu', 'cpu')})")
    failed = []
    for name in args.models:
        cli = {"model.allow_random_init": True, "model.checkpoint": ""} \
            if (name == "avhubert_lora" and args.random_init) else None
        cfg = config.resolve(name, "lemma", args.budget, cli=cli)
        try:
            res = throughput(name, cfg, device, args.steps)
        except SystemExit as e:
            rep(f"  {name}: skipped ({e})")
            continue
        rep(f"  {name:14} train {res['train_clips_per_s']:8.1f} clips/s, infer "
            f"{res['infer_clips_per_s']:8.1f} clips/s, peak {res['peak_mem_gb']} GB, batch "
            f"{res['batch']}")
        if not args.skip_overfit and not (name == "avhubert_lora" and args.random_init):
            res["overfit256"] = overfit(name, cfg, device)
            o = res["overfit256"]
            rep(f"  {name:14} overfit-256: {o['train_acc']:.3f} after {o['steps']} steps -> "
                f"{'PASS' if o['passed'] else 'FAIL'}")
            if not o["passed"]:
                failed.append(name)
        res["device"] = str(device)
        out[name] = res
        write_json(paths.cache() / "bench_models.json", out)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    rep("G2 " + ("PASSED" if not failed else f"FAILED: {failed}"))
    sys.exit(0 if not failed else 5)


if __name__ == "__main__":
    main()
