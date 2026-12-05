"""Phase 5 step 0 (plan §3.0): find the Phase 4 runs, check provenance, measure inputs.

Reads artifacts/phase4/**/done.json, data/phase3/ and (if present) data/reporter_clips.csv;
writes artifacts/phase5/inputs.json, inputs_distributions.csv and inputs_report.txt.

  * every Phase 4 run: model, labeling, kind, inference modalities, finished eval GT tags,
    the manifest sha256 its embeddings were made from and the checkpoint sha256;
  * refuses (exit 2) when a main run's embeddings come from different Phase 3 files than
    the ones on disk now (`--allow-stale` overrides), and picks ONE ground-truth tag for
    the whole analysis (`--gt best` = verified when every main run has it, else auto);
  * prints the numbers the plan marks *measure*: total hours, per-split quantiles of
    |yaw|, pitch, face height and mouth width, npz bytes on disk, which normalisation
    stats Phase 4 used, and whether the manual verification exists yet.

    uv run python scripts/phase5/collect_inputs.py
    uv run python scripts/phase5/collect_inputs.py --gt verified
"""
import argparse

import numpy as np
import pandas as pd

import common as C

QCOLS = ["mean_yaw", "mean_pitch", "face_height_px", "mouth_width_px", "word_sync_conf",
         "confidence", "syncnet_score", "n_frames"]
QS = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)
GT_TAGS = ("auto", "verified", "verified-only")


def choose_gt(main, wanted):
    tags = [set(r.eval_tags()) for r in main if r.has_embeddings()]
    common_tags = set.intersection(*tags) if tags else set()
    if wanted == "best":
        return "verified" if "verified" in common_tags else "auto", sorted(common_tags)
    return wanted, sorted(common_tags)


def distributions(rep):
    rows = []
    for split in C.SPLITS:
        path = C.phase3() / f"word_{split}.csv"
        if not path.exists():
            continue
        head = pd.read_csv(path, nrows=0).columns
        cols = ["speaker_id", "npz_path"] + [c for c in QCOLS if c in head]
        w = C.read_csv(path, usecols=cols)
        for col in [c for c in QCOLS if c in w.columns]:
            v = pd.to_numeric(w[col], errors="coerce")
            series = {"": v}
            if col == "mean_yaw":
                series["abs_"] = v.abs()
            if col == "mean_pitch":
                series["centred_"] = v - v.groupby(w.speaker_id).transform("median")
            for prefix, s in series.items():
                s = s.dropna()
                rec = {"split": split, "column": prefix + col, "n": len(s),
                       "missing": int(v.isna().sum())}
                for q in QS:
                    rec[f"q{int(q * 100):02d}"] = C.fnum(s.quantile(q)) if len(s) else np.nan
                rec["mean"] = C.fnum(s.mean())
                rows.append(rec)
    df = pd.DataFrame(rows)
    for r in df.itertuples(index=False):
        if r.column in ("abs_mean_yaw", "mean_pitch", "centred_mean_pitch", "face_height_px"):
            rep(f"  {r.split:5} {r.column:20} median {r.q50}  5-95% [{r.q05}, {r.q95}]  "
                f"min/max [{r.q00}, {r.q100}]  (n {r.n:,}, missing {r.missing:,})")
    return df


def hours(rep):
    path = C.data() / "reporter_clips.csv"
    if not path.exists():
        rep("  data/reporter_clips.csv not here: hours not measured")
        return {}
    rc = C.read_csv(path, usecols=["reporter", "duration_sec"])
    h = pd.to_numeric(rc.duration_sec, errors="coerce").sum() / 3600
    out = {"clips": int(len(rc)), "hours": round(float(h), 2),
           "reporters": int(rc.reporter.nunique())}
    rep(f"  reporter_clips.csv: {out['clips']:,} clips, {out['hours']:.1f} h, "
        f"{out['reporters']} reporters")
    return out


def npz_bytes(rep, stat=True):
    seen = set()
    for split in C.SPLITS:
        path = C.phase3() / f"word_{split}.csv"
        if path.exists():
            seen |= set(C.read_csv(path, usecols=["npz_path"]).npz_path)
    if not stat or not seen:
        return {"npz_files": len(seen)}
    size, missing = 0, 0
    for p in seen:
        f = C.resolve(p)
        try:
            size += f.stat().st_size
        except OSError:
            missing += 1
    out = {"npz_files": len(seen), "npz_missing": missing, "npz_gb": round(size / 1e9, 2)}
    rep(f"  lip crops referenced by word rows: {len(seen):,} npz, {out['npz_gb']} GB on disk, "
        f"{missing:,} missing")
    return out


def norm_sources(rep):
    rel = C.read_json(C.phase3() / "release" / "norm_stats.json")
    cache = C.read_json(C.p4() / "cache" / "norm.json")
    out = {"release_norm_stats": rel, "phase4_cache_norm": cache}
    if rel and cache:
        same = abs(rel["mean"] - cache["mean"]) < 1e-6 and abs(rel["std"] - cache["std"]) < 1e-6
        out["consistent"] = bool(same)
        rep(f"  normalisation: release {rel['mean']}/{rel['std']}, phase4 cache "
            f"{cache['mean']}/{cache['std']} -> {'same' if same else 'DIFFERENT'}")
    elif rel:
        out["consistent"] = True
        rep(f"  normalisation: release/norm_stats.json {rel['mean']}/{rel['std']} "
            f"(Phase 4 reads it, no cache/norm.json)")
    elif cache:
        out["consistent"] = None
        rep(f"  normalisation: only Phase 4 cache/norm.json {cache['mean']}/{cache['std']}: "
            f"release/norm_stats.json does not exist yet")
    else:
        out["consistent"] = None
        rep("  normalisation: no stats file yet")
    return out


def run(gt="best", allow_stale=False, stat=True, rep=None) -> dict:
    rep = rep or C.Report()
    rep("Phase 5 collect_inputs")
    runs = C.discover_runs(kind="all")
    main = [r for r in runs if r.kind == "main"]
    cur = None
    if all((C.phase3() / f).exists() for f in ["splits.json", "vocab_lemma.csv"]):
        cur = C.manifest_sha256()
    rep(f"  Phase 4 runs: {len(main)} main, {len(runs) - len(main)} ablation "
        f"({C.show(C.p4())})")
    table, stale = [], []
    for r in runs:
        ms = r.meta.get("manifest_sha256")
        ok = (ms == cur) if (ms and cur) else None
        rec = {"rel": r.rel, "model": r.model, "labeling": r.labeling, "kind": r.kind,
               "mods": r.mods, "trained_modality": r.trained_modality,
               "eval_tags": r.eval_tags(), "has_embeddings": r.has_embeddings(),
               "manifest_sha256": ms, "manifest_matches": ok,
               "checkpoint_sha256": r.meta.get("checkpoint_sha256")}
        table.append(rec)
        if r.kind == "main" and ok is False:
            stale.append(r.rel)
        if r.kind == "main":
            rep(f"    {r.rel:28} mods {','.join(r.mods):8} eval {','.join(r.eval_tags()) or '-':22}"
                f" embeddings {'yes' if r.has_embeddings() else 'no '}"
                f" manifest {'ok' if ok else ('STALE' if ok is False else '?')}")
    tag, tags = choose_gt(main, gt)
    rep(f"  ground truth for this analysis: {tag} (finished on every main run: "
        f"{', '.join(tags) or 'none'})")
    if gt != "best" and tag not in tags and main:
        rep(f"  WARNING: --gt {tag} is not finished on every main run; runs without it are "
            f"skipped by the spotting analyses")
    rep("\nMeasured inputs:")
    out = {"created": pd.Timestamp.now().isoformat(timespec="seconds"),
           "root": C.root().as_posix(), "phase4": C.p4().as_posix(), "gt_tag": tag,
           "gt_tags_available": tags, "phase3_manifest_sha256": cur, "runs": table,
           "stale_main_runs": stale}
    out["hours"] = hours(rep)
    out["crops"] = npz_bytes(rep, stat)
    out["norm"] = norm_sources(rep)
    ver = C.phase3() / "verification" / "verified.csv"
    vgt = C.phase3() / "spotting_gt" / "test_gt_verified.csv"
    out["verification"] = {"verified_csv": ver.exists(), "test_gt_verified": vgt.exists()}
    rep(f"  manual verification: verified.csv {'yes' if ver.exists() else 'NO'}, "
        f"test_gt_verified.csv {'yes' if vgt.exists() else 'NO'}")
    rep("  distributions (word rows):")
    dist = distributions(rep) if cur else pd.DataFrame()
    C.write_json(C.p5() / "inputs.json", out)
    if len(dist):
        C.write_csv(dist, C.p5() / "inputs_distributions.csv")
    rep.save(C.p5() / "inputs_report.txt")
    if stale and not allow_stale:
        rep(f"\nSTOP: {len(stale)} main run(s) were embedded from other Phase 3 files: "
            f"{stale[:3]}. Re-run Phase 4 embed/eval or pass --allow-stale.")
        out["passed"] = False
        return out
    out["passed"] = True
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gt", default="best", choices=("best",) + GT_TAGS)
    ap.add_argument("--allow-stale", action="store_true")
    ap.add_argument("--no-stat", action="store_true", help="do not stat every npz file")
    args = ap.parse_args()
    C.utf8_stdout()
    res = run(args.gt, args.allow_stale, not args.no_stat)
    raise SystemExit(0 if res["passed"] else 2)


if __name__ == "__main__":
    main()
