"""Phase 5 step 5b (plan §3.5, optional): speaker-fold study for a real speaker spread.

The official test holds two speakers, both large-face personal channels, so it cannot say
how performance varies across speakers, studios or face sizes. This builds K extra
"folds", each holding out a different group of TRAIN speakers (whole channel-linked
units, so test stays channel-disjoint), and runs ONE Phase 4 model on each. No Phase 3 or
Phase 4 code is changed: every fold is its own root under artifacts/phase5/cv/fold_<k>/

  data/phase2     -> link to the real data/phase2       (junction on Windows, symlink else)
  data/lip_crops  -> link to the real data/lip_crops
  data/phase3/    written by scripts/phase3/build_splits.py --out ... and
                  build_spotting_set.py --out ...; release/norm_stats.json copied from the
                  main split so every fold normalises like the main runs
  phase4/         Phase 4 artifacts (LIPSPOT_ROOT=<fold>, LIPSPOT_ARTIFACTS=<fold>/phase4)

Fold rules: the official val AND test speakers are put in each fold's VAL (so they never
train and calibration has three speakers); each fold's TEST is a set of channel-linked
units holding ~10% of the kept word clips, with at least one TV-studio unit whose median
face is under 150 px when one is left; the unit of the largest train speaker is never held
out. Model: resnet_mstcn, lemma, V-only, 3 M training samples (the ablation budget):
~4 GPU-h per fold by the Phase 4 plan's conservative rate, plus embed / spot.

    uv run python scripts/phase5/make_cv_folds.py                 # plan only: cv/folds.json
    uv run python scripts/phase5/make_cv_folds.py --prepare       # fold roots + Phase 3 files
    uv run python scripts/phase5/make_cv_folds.py --run           # Phase 4 on every fold
    uv run python scripts/phase5/make_cv_folds.py --run --folds 1 # one fold

analyze_speakers.py picks the results up from artifacts/phase5/cv/.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

REPO = C.HERE.parents[1]
P3_SCRIPTS = REPO / "scripts" / "phase3"
P4_RUNNER = REPO / "scripts" / "phase4" / "run_pipeline.py"
SMALL_FACE = 150
MODEL, LABEL, SAMPLES = "resnet_mstcn", "lemma", 3_000_000
STAGES = ("audit", "prep", "train", "embed", "spot", "eval")


def channel_types() -> dict:
    t = pd.read_csv(C.HERE / "channel_types.csv", keep_default_na=False)
    return dict(zip(t.channel, t.channel_type))


def units(words: pd.DataFrame):
    """Connected components of the speaker-channel graph (union-find)."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for spk, ch in words[["speaker_id", "channel"]].drop_duplicates().itertuples(index=False):
        a, b = find(("s", spk)), find(("c", ch))
        if a != b:
            parent[a] = b
    groups = {}
    for spk in words.speaker_id.unique():
        groups.setdefault(find(("s", spk)), []).append(spk)
    return [sorted(v) for v in groups.values()]


def plan(k=4, share=0.10, seed=None, never=None):
    seed = C.seed_from_splits() if seed is None else seed
    info = C.read_json(C.require(C.phase3() / "splits.json", "build_splits.py"))
    official_val = list(info["speakers"]["val"]) + list(info["speakers"]["test"])
    w = pd.concat([C.read_csv(C.phase3() / f"word_{s}.csv",
                              usecols=["speaker_id", "channel", "face_height_px"])
                   for s in C.SPLITS], ignore_index=True)
    w["face_height_px"] = pd.to_numeric(w.face_height_px, errors="coerce")
    total = len(w)
    types = channel_types()
    train_spk = set(info["speakers"]["train"])
    size = w[w.speaker_id.isin(train_spk)].speaker_id.value_counts()
    largest = size.index[0]                       # e.g. cuneyt_ozdemir: never held out
    never = set(never or []) | {largest}
    rows = []
    for u in units(w):
        part = w[w.speaker_id.isin(u)]
        chans = sorted(set(part.channel))
        rows.append({"speakers": u, "channels": chans, "words": len(part),
                     "studio": any(types.get(c) == "outlet" for c in chans),
                     "median_face": float(part.face_height_px.median()),
                     "eligible": not (set(u) & (set(official_val) | never))})
    U = pd.DataFrame(rows)
    elig = U[U.eligible].copy()
    target = share * total
    folds = [{"units": [], "words": 0} for _ in range(k)]
    small = elig[elig.studio & (elig.median_face < SMALL_FACE)].sort_values("median_face")
    used = set()
    for i, (idx, r) in enumerate(small.iterrows()):
        if i >= k:
            break
        folds[i]["units"].append(idx)
        folds[i]["words"] += r.words
        used.add(idx)
    rng = np.random.default_rng(seed)
    rest = elig.drop(index=list(used))
    rest = rest.iloc[rng.permutation(len(rest))].sort_values("words", ascending=False,
                                                               kind="stable")
    for idx, r in rest.iterrows():
        f = min(range(k), key=lambda j: folds[j]["words"])
        if folds[f]["words"] + r.words <= 1.3 * target:
            folds[f]["units"].append(idx)
            folds[f]["words"] += r.words
    out = []
    for j, f in enumerate(folds, 1):
        sub = U.loc[f["units"]] if f["units"] else U.iloc[0:0]
        test = sorted(s for u in sub.speakers for s in u)
        out.append({"fold": j, "test": test, "val": official_val, "words": int(f["words"]),
                    "share": round(f["words"] / total, 4),
                    "studio_units": int(sub.studio.sum()) if len(sub) else 0,
                    "min_median_face": float(sub.median_face.min()) if len(sub) else None,
                    "channels": sorted(c for cs in sub.channels for c in cs)})
    res = {"k": k, "target_share": share, "seed": seed, "never_held_out": sorted(never),
           "official_val_and_test_in_fold_val": official_val, "total_words": total,
           "folds": [f for f in out if f["test"]]}
    C.write_json(C.p5() / "cv" / "folds.json", res)
    return res


def link(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True,
                       capture_output=True)
    else:
        os.symlink(src, dst, target_is_directory=True)


def run_py(args, env=None, log=None):
    cmd = [sys.executable] + [str(a) for a in args]
    if log:
        log("    $ " + " ".join(cmd))
    p = subprocess.run(cmd, cwd=REPO, env=env)
    if p.returncode != 0:
        raise SystemExit(f"failed ({p.returncode}): {' '.join(cmd)}")


def fold_root(j) -> Path:
    return C.p5() / "cv" / f"fold_{j}"


def prepare(res, rep, min_positives=5, split_args=()):
    for f in res["folds"]:
        root = fold_root(f["fold"])
        p3 = root / "data" / "phase3"
        link(C.phase2(), root / "data" / "phase2")
        link(C.data() / "lip_crops", root / "data" / "lip_crops")
        rep(f"  fold {f['fold']}: test {len(f['test'])} speakers ({f['share']:.1%} of words)")
        if not (p3 / "splits.json").exists():
            run_py([P3_SCRIPTS / "build_splits.py", "--words", C.phase2() / "word_clips.csv",
                    "--out", p3, "--val", *f["val"], "--test", *f["test"], "--no-search",
                    *split_args], log=rep)
        if not (p3 / "spotting_gt" / "classes.csv").exists():
            run_py([P3_SCRIPTS / "build_spotting_set.py", "--sentences",
                    C.phase2() / "sentence_clips.csv", "--out", p3,
                    "--min-positives", min_positives], log=rep)
        norm = C.phase3() / "release" / "norm_stats.json"
        if norm.exists():
            (p3 / "release").mkdir(parents=True, exist_ok=True)
            shutil.copy2(norm, p3 / "release" / "norm_stats.json")


def expect(p3: Path) -> list:
    out = []
    for lab in C.LABELINGS:
        with open(p3 / f"vocab_{lab}.csv", "rb") as f:
            out.append(f"{lab}={sum(1 for _ in f) - 1}")
    return out


def run_folds(res, rep, only=None, budget="full", samples=SAMPLES):
    for f in res["folds"]:
        if only and f["fold"] not in only:
            continue
        root = fold_root(f["fold"])
        p3 = root / "data" / "phase3"
        if not (p3 / "splits.json").exists():
            raise SystemExit(f"fold {f['fold']} is not prepared: run with --prepare first")
        env = dict(os.environ, LIPSPOT_ROOT=str(root), LIPSPOT_ARTIFACTS=str(root / "phase4"))
        common = ["--model", MODEL, "--label", LABEL, "--budget", budget,
                  "--expect", *expect(p3)]
        if samples:
            common[6:6] = ["--set", f"train.samples={samples}"]
        rep(f"  fold {f['fold']}: Phase 4 {MODEL}/{LABEL} under {C.show(root)}")
        for st in STAGES:
            run_py([P4_RUNNER, "--stage", st] + common, env=env, log=rep)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--share", type=float, default=0.10)
    ap.add_argument("--never", nargs="*", default=None,
                    help="speakers never held out (the largest train speaker always is)")
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--min-train", type=int, default=None,
                    help="build_splits.py --min-train (default: Phase 3's own, 300)")
    ap.add_argument("--min-speakers", type=int, default=None,
                    help="build_splits.py --min-speakers (default: Phase 3's own, 5)")
    ap.add_argument("--min-positives", type=int, default=5,
                    help="build_spotting_set.py: positive test sentences for a class to count")
    ap.add_argument("--budget", default="full", choices=("smoke", "pilot", "full"),
                    help="Phase 4 budget (smoke = CPU plumbing test)")
    ap.add_argument("--samples", type=int, default=SAMPLES,
                    help="training samples per fold (0 = the budget's own)")
    args = ap.parse_args()
    C.utf8_stdout()
    rep = C.Report()
    res = plan(args.k, args.share, never=args.never)
    rep(f"Phase 5 make_cv_folds: {len(res['folds'])} folds (never held out: "
        f"{res['never_held_out']})")
    for f in res["folds"]:
        rep(f"  fold {f['fold']}: {len(f['test'])} test speakers, {f['words']:,} words "
            f"({f['share']:.1%}), studio units {f['studio_units']}, smallest median face "
            f"{f['min_median_face']}")
    if args.prepare or args.run:
        extra = []
        if args.min_train is not None:
            extra += ["--min-train", args.min_train]
        if args.min_speakers is not None:
            extra += ["--min-speakers", args.min_speakers]
        prepare(res, rep, args.min_positives, extra)
    if args.run:
        run_folds(res, rep, args.folds, args.budget, args.samples)


if __name__ == "__main__":
    main()
