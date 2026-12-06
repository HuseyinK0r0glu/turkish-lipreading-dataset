"""Gate G0: audit the Phase 2/3 inputs before anything trains (plan §1.2, §7.3).

Checks, and aborts (exit 2) when one fails:
  * vocab_surface.csv / vocab_lemma.csv have the expected class counts (354 / 496);
  * splits.json's input sha256 equals the current data/phase2/word_clips.csv;
  * a seeded sample of npz_paths exists;
  * the core-span invariant (lipspot.contract) holds on >= 99.9% of word rows, and
    exactly (with the clip length from the npz) on the sampled rows.
Prints, and records in artifacts/phase4/cache/audit.json and core_stats.json: row counts
per split and labeling, per-class train counts (min/median/max), the core-length
distribution (C-bar, the effective context padding of each W arm), the share of words
longer than each W, mp4 (audio) coverage, whether release/norm_stats.json exists, the
spotting GT counts, free disk, CPU cores, RAM and the GPU.

    uv run python scripts/phase4/tools/audit_inputs.py
    uv run python scripts/phase4/tools/audit_inputs.py --sample 2000 --expect surface=354 lemma=496
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipspot import contract as K, paths  # noqa: E402
from lipspot.datasets import crops, manifest as M  # noqa: E402
from lipspot.utils import hardware  # noqa: E402
from lipspot.utils.atomic import sha256_file, write_json  # noqa: E402
from lipspot.utils.logging import Report, utf8_stdout  # noqa: E402

DEFAULT_EXPECT = {"surface": 354, "lemma": 496}
WINDOWS = (19, 29, 39, 49)
INVARIANT_MIN = 0.999


def parse_expect(items):
    out = dict(DEFAULT_EXPECT)
    for it in items or []:
        k, v = it.split("=")
        out[k] = int(v)
    return out


def run(expect=None, sample=1000, seed=2026, rep=None, write=True) -> dict:
    rep = rep or Report()
    expect = expect or dict(DEFAULT_EXPECT)
    p2, p3 = paths.phase2(), paths.phase3()
    fails, out = [], {"root": paths.root().as_posix()}
    rep(f"Phase 4 G0 audit  root={paths.root().as_posix()}")

    # ---- files ----
    needed = [p3 / f"word_{s}.csv" for s in K.SPLITS] + [
        p3 / "vocab_surface.csv", p3 / "vocab_lemma.csv", p3 / "splits.json",
        p3 / "surface_to_lemma.csv", p3 / "sentence_val.csv", p3 / "sentence_test.csv",
        p3 / "spotting_gt" / "queries.csv", p3 / "spotting_gt" / "negatives.csv",
        p3 / "spotting_gt" / "classes.csv", p2 / "word_clips.csv"]
    missing = [paths.show(p) for p in needed if not p.exists()]
    if missing:
        rep("MISSING inputs: " + ", ".join(missing))
        raise SystemExit(2)

    # ---- classes ----
    out["classes"] = {}
    for lab in K.LABELINGS:
        names = M.vocab_names(lab)
        out["classes"][lab] = len(names)
        ok = len(names) == expect[lab]
        rep(f"  {'OK ' if ok else 'BAD'} {lab:8} classes {len(names)} (expected {expect[lab]})")
        if not ok:
            fails.append(f"{lab} classes {len(names)} != {expect[lab]}")
        if len(set(names)) != len(names):
            fails.append(f"duplicate class names in vocab_{lab}.csv")

    # ---- manifest hash ----
    info = M.splits_info()
    current = sha256_file(p2 / "word_clips.csv")
    recorded = info.get("input", {}).get("sha256", "")
    ok = current == recorded
    rep(f"  {'OK ' if ok else 'BAD'} splits.json input sha256 {recorded[:12]} vs current "
        f"word_clips.csv {current[:12]}")
    if not ok:
        fails.append("data/phase2/word_clips.csv changed since build_splits.py ran")
    out["manifest_sha256"] = current

    # ---- rows, per-class counts, core spans ----
    cols = ["clip_id", "npz_path", "frame_start", "frame_end", "speaker_id", "syncnet_offset",
            "word_start_sec", "word_end_sec", "track_ok", "in_vocab_surface", "in_vocab_lemma",
            "label_surface", "label_lemma", "manual_review", "source_clip"]
    frames = {s: M.read_csv(p3 / f"word_{s}.csv", usecols=cols) for s in K.SPLITS}
    out["rows"], out["train_per_class"], core_stats = {}, {}, {}
    rep("\n  rows (in-vocab surface / lemma):")
    all_core, inv_ok, inv_n = {}, 0, 0
    for s, df in frames.items():
        n_s = int((df.in_vocab_surface == "1").sum())
        n_l = int((df.in_vocab_lemma == "1").sum())
        out["rows"][s] = {"all": len(df), "surface": n_s, "lemma": n_l,
                          "manual_review": int((df.manual_review == "1").sum())}
        rep(f"    {s:5} {len(df):10,} rows  {n_s:10,} / {n_l:10,}  "
            f"manual_review {out['rows'][s]['manual_review']:,}")
        if s != "train" and out["rows"][s]["manual_review"]:
            fails.append(f"word_{s}.csv contains manual_review == 1 rows")
        fe = df.frame_end.astype(int).to_numpy()
        fs = df.frame_start.astype(int).to_numpy()
        c0, c1 = K.core_span(df.word_start_sec.astype(float).to_numpy(),
                             df.word_end_sec.astype(float).to_numpy(),
                             df.syncnet_offset.astype(int).to_numpy(), fe)
        good = K.core_invariant(c0, c1, fs, fe, df.track_ok.astype(int).to_numpy())
        inv_ok += int(good.sum())
        inv_n += len(df)
        df["_core0"], df["_core1"] = c0, c1
        all_core[s] = (c1 - c0)[(df.in_vocab_lemma == "1").to_numpy()]
    frac = inv_ok / max(inv_n, 1)
    ok = frac >= INVARIANT_MIN
    rep(f"\n  {'OK ' if ok else 'BAD'} core-span invariant on {frac:.4%} of {inv_n:,} rows "
        f"(need >= {INVARIANT_MIN:.1%})")
    if not ok:
        fails.append(f"core-span invariant {frac:.4%} < {INVARIANT_MIN:.1%}")
    out["core_invariant"] = round(frac, 6)

    for lab in K.LABELINGS:
        tr = frames["train"]
        counts = tr.loc[tr[f"in_vocab_{lab}"] == "1", f"label_{lab}"].value_counts()
        out["train_per_class"][lab] = {"min": int(counts.min()) if len(counts) else 0,
                                       "median": float(counts.median()) if len(counts) else 0,
                                       "max": int(counts.max()) if len(counts) else 0}
        t = out["train_per_class"][lab]
        rep(f"  train examples per {lab} class: min {t['min']:,}, median {t['median']:,.0f}, "
            f"max {t['max']:,}")

    rep("\n  core length (frames, in-vocab lemma rows):")
    for s, c in all_core.items():
        if not len(c):
            continue
        q = np.percentile(c, [5, 25, 50, 75, 95])
        bins = {name: round(float(((c >= lo) & (c < hi)).mean()), 4) for lo, hi, name in K.LENGTH_BINS}
        longer = {f"W{w}": round(float((c > w).mean()), 5) for w in WINDOWS}
        core_stats[s] = {"n": int(len(c)), "mean": round(float(c.mean()), 2),
                         "median": float(q[2]), "p5": float(q[0]), "p25": float(q[1]),
                         "p75": float(q[3]), "p95": float(q[4]), "bins": bins,
                         "longer_than_window": longer}
        rep(f"    {s:5} median {q[2]:.0f} (p5 {q[0]:.0f}, p95 {q[4]:.0f}), bins {bins}, "
            f"longer than W: {longer}")
    cbar = core_stats.get("train", {}).get("median", float("nan"))
    core_stats["effective_padding"] = {f"W{w}": round((w - cbar) / 2, 1) for w in WINDOWS}
    rep(f"    C-bar (train median) {cbar}: effective padding per side "
        f"{core_stats['effective_padding']}")

    # ---- sampled npz: existence + exact invariant with T ----
    allw = pd.concat(frames.values(), ignore_index=True)
    rng = np.random.default_rng(seed)
    uniq = allw.npz_path.unique()
    pick = rng.choice(len(uniq), size=min(sample, len(uniq)), replace=False)
    sampled = set(uniq[pick])
    exist, t_of = 0, {}
    for p in sampled:
        f = paths.resolve(p)
        if f.exists():
            exist += 1
            try:
                t_of[p] = crops.npz_length(f)
            except Exception as e:   # noqa: BLE001 - reported, not fatal per file
                rep(f"    unreadable {p}: {type(e).__name__}: {e}")
    ok = exist == len(sampled)
    rep(f"\n  {'OK ' if ok else 'BAD'} sampled npz files present: {exist}/{len(sampled)}")
    if not ok:
        fails.append(f"{len(sampled) - exist} sampled npz files missing")
    sub = allw[allw.npz_path.isin(t_of)]
    if len(sub):
        T = sub.npz_path.map(t_of).to_numpy()
        exact = K.core_invariant(sub._core0, sub._core1, sub.frame_start.astype(int),
                                 sub.frame_end.astype(int), sub.track_ok.astype(int), T)
        in_clip = (sub.frame_end.astype(int).to_numpy() <= T)
        frac_e = float((exact & in_clip).mean())
        rep(f"  {'OK ' if frac_e >= INVARIANT_MIN else 'BAD'} exact invariant (with T) on "
            f"{len(sub):,} rows of the sampled clips: {frac_e:.4%}")
        if frac_e < INVARIANT_MIN:
            fails.append(f"exact core invariant {frac_e:.4%}")
        out["core_invariant_exact"] = round(frac_e, 6)

    # ---- audio coverage ----
    src = allw.drop_duplicates("npz_path").set_index("npz_path").source_clip
    have = sum(paths.resolve(src[p]).exists() for p in sampled)
    out["mp4_coverage"] = round(have / max(len(sampled), 1), 4)
    rep(f"  source mp4 (audio) present for {have}/{len(sampled)} sampled clips "
        f"-> AV models {'can' if have else 'CANNOT'} train")

    # ---- sentences + GT ----
    gt = paths.spotting_gt()
    out["sentences"] = {s: len(M.read_csv(p3 / f"sentence_{s}.csv", usecols=["clip_id"]))
                        for s in ["val", "test"]}
    cl = M.read_csv(gt / "classes.csv")
    out["evaluable"] = {lab: int(((cl.labeling == lab) & (cl.evaluable == "1")).sum())
                        for lab in K.LABELINGS}
    out["verified_gt"] = (gt / "test_gt_verified.csv").exists()
    out["norm_stats_json"] = (p3 / "release" / "norm_stats.json").exists()
    rep(f"\n  sentences val {out['sentences']['val']:,} / test {out['sentences']['test']:,}; "
        f"evaluable classes {out['evaluable']}; test_gt_verified.csv "
        f"{'present' if out['verified_gt'] else 'absent (GT is the auto seed)'}")
    rep(f"  release/norm_stats.json {'present' if out['norm_stats_json'] else 'absent -> cache/norm.json will be computed'}")

    # ---- machine ----
    out["machine"] = {**hardware.env_info(), "ram_gb": round(hardware.ram_gb(), 1),
                      "free_disk_gb": round(hardware.free_disk_gb(paths.artifacts()), 1)}
    m = out["machine"]
    rep(f"  machine: {m['cpu_count']} cores, {m['ram_gb']} GB RAM, "
        f"{m['free_disk_gb']} GB free at artifacts/, torch {m['torch']}, "
        f"GPU {m.get('gpu', 'none')}")

    out["fails"] = fails
    out["passed"] = not fails
    if write:
        write_json(paths.cache() / "audit.json", out)
        write_json(paths.cache() / "core_stats.json", core_stats)
    rep("\nG0 " + ("PASSED" if not fails else "FAILED: " + "; ".join(fails)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--expect", nargs="*", help="labeling=count, default surface=354 lemma=496")
    ap.add_argument("--sample", type=int, default=1000, help="npz files to open")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    utf8_stdout()
    out = run(parse_expect(args.expect), args.sample, args.seed)
    sys.exit(0 if out["passed"] else 2)


if __name__ == "__main__":
    main()
