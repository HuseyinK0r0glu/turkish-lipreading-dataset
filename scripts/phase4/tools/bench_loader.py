"""Gate G1: training-loader throughput on the real npz crops, spawn workers (plan §7.3).

Runs the exact training input path (EpochStream -> WordWindows -> DataLoader with spawn
workers -> pinned uint8 batches) for a number of batches per worker count and reports
samples/s. Pass: the best setting sustains >= 1.2x the slowest GPU-bound model's
training clips/s (cache/bench_models.json from bench_models.py, else the plan's 220/s
estimate) AND >= 400/s. conv3d_bigru may be loader-bound. If it fails, the fallback is
the optional tools/repack_crops.py (raw uint8 shards; not built until G1 says so).
Writes cache/loader_bench.json.

    uv run python scripts/phase4/tools/bench_loader.py --workers 4 8 12
    uv run python scripts/phase4/tools/bench_loader.py --workers 8 --audio      # AV input
"""
import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipspot import paths  # noqa: E402
from lipspot.datasets import fbank as FB, manifest as M  # noqa: E402
from lipspot.datasets.sampler import BatchList, EpochStream  # noqa: E402
from lipspot.datasets.windows import WordWindows, make_loader  # noqa: E402
from lipspot.utils import hardware  # noqa: E402
from lipspot.utils.atomic import read_json, write_json  # noqa: E402
from lipspot.utils.logging import Report, utf8_stdout  # noqa: E402

GPU_BOUND = ("resnet_mstcn", "swinlip", "avkt", "avhubert_lora")
PLAN_ESTIMATE = 220.0
FLOOR = 400.0


def required_rate() -> tuple:
    bench = read_json(paths.cache() / "bench_models.json", {}) or {}
    rates = [bench[m]["train_clips_per_s"] for m in GPU_BOUND
             if m in bench and bench[m].get("train_clips_per_s")]
    slowest = min(rates) if rates else PLAN_ESTIMATE
    src = "bench_models.json" if rates else "plan estimate (run bench_models.py for the real one)"
    return max(FLOOR, 1.2 * slowest), slowest, src


def bench(workers: int, batches: int, batch: int, W: int, labeling: str, audio: bool,
          seed: int, warmup: int = 5) -> dict:
    ci = M.class_index(labeling, write_cache=False)
    table = M.load_words("train", ci)
    fb = FB.FbankStore.from_cache(paths.cache()) if audio else None
    stream = EpochStream(table.label, len(ci), seed, steps_per_epoch=batches + warmup,
                         batch=batch, jitter=2)
    ds = WordWindows(table, W, fbank=fb)
    dl = make_loader(ds, batch_sampler=BatchList(stream.batches(0)), workers=workers,
                     pin=torch.cuda.is_available())
    t_start = time.time()
    n, t0 = 0, None
    for i, b in enumerate(dl):
        if i == warmup:
            t0, n = time.time(), 0
        n += b[0].shape[0]
    dt = time.time() - (t0 or t_start)
    return {"workers": workers, "samples_per_s": round(n / dt, 1), "batches": batches,
            "batch": batch, "W": W, "audio": audio,
            "startup_s": round((t0 or time.time()) - t_start, 1)}


def run(workers_list, batches=200, batch=64, W=29, labeling="lemma", audio=False, seed=2026,
        rep=None) -> dict:
    rep = rep or Report()
    need, slowest, src = required_rate()
    rep(f"G1 loader bench: {batches} batches of {batch} at W={W}, "
        f"{hardware.cpu_count()} cores; need >= {need:.0f} samples/s "
        f"(1.2 x {slowest:.0f} from {src}, floor {FLOOR:.0f})")
    results = []
    for w in workers_list:
        r = bench(w, batches, batch, W, labeling, audio, seed)
        results.append(r)
        rep(f"  workers {w:2d}: {r['samples_per_s']:8.1f} samples/s "
            f"(startup {r['startup_s']} s)")
    best = max(results, key=lambda r: r["samples_per_s"])
    passed = best["samples_per_s"] >= need
    out = {"results": results, "best": best, "required": round(need, 1),
           "slowest_model_clips_per_s": slowest, "source": src, "passed": passed,
           "machine": hardware.env_info()}
    write_json(paths.cache() / "loader_bench.json", out)
    rep(f"G1 {'PASSED' if passed else 'FAILED'}: best {best['samples_per_s']:.0f}/s with "
        f"{best['workers']} workers" + ("" if passed else
                                         " -> build shards (optional tools/repack_crops.py)"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, nargs="+", default=[hardware.default_workers()])
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--window", type=int, default=29)
    ap.add_argument("--label", default="lemma", choices=["lemma", "surface"])
    ap.add_argument("--audio", action="store_true", help="also load fbank rows (AV models)")
    args = ap.parse_args()
    utf8_stdout()
    out = run(args.workers, args.batches, args.batch, args.window, args.label, args.audio)
    sys.exit(0 if out["passed"] else 3)


if __name__ == "__main__":
    main()
