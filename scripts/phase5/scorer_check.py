"""Check that the release scorer (benchmark_eval.py) reproduces Phase 4's own numbers.

Takes one Phase 4 main run and rebuilds a "submission" from its persisted artifacts the
way Phase 4's eval stage does (window scores from the persisted embeddings / logits and
prototypes, class_median decoding, the val threshold -> detections with `positive`; the
per-sentence window maximum -> sentence scores; read-only use of lipspot, no model call).
The clip ids are mapped to release ids through the private id map, the submission is
scored by benchmark_eval.py against the package's resolved GT and compared with
metrics_<gt>.json (26 metrics, tolerance 1e-6). Phase 4's own detections CSV is not used:
it rounds frames and scores, which flips ties. Used by the Phase 5 smoke test; run it on
the real package after Phase 4 to show the scorer is the benchmark's definition.

    uv run python scripts/phase5/scorer_check.py --run resnet_mstcn/lemma --gt auto
"""
import argparse
import importlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

TOL = 1e-6


def submission(run, tag, mod="v"):
    """Detections and sentence scores exactly as Phase 4's eval stage builds them (from the
    persisted window embeddings / logits, prototypes and val thresholds; no model call),
    unrounded: the CSV Phase 4 writes rounds frames and scores, which flips ties."""
    import json

    from lipspot import stages as S
    from lipspot.spotting import calibrate as CAL
    from lipspot.spotting import engine as E
    from lipspot.spotting import gt as G
    ctx = S.Ctx(log=lambda *a, **k: None)
    r4 = S.Run(run.model, run.labeling, run.cfg, run.rel, run.done.get("key", {}))
    sfx = r4.sfx(mod)
    cols = S._eval_cols(ctx, r4)
    gt = G.load(tag, "test", run.labeling, S._nframes(ctx, "test"))
    inp, pools = S._pools(ctx, r4, "test", gt)
    thr = json.loads((run.dir / "spotting" / f"thresholds{sfx}.json").read_text("utf-8"))
    P = S._load(run.dir / "embeddings" / f"prototypes{sfx}.npy")
    lazy, _ = S._score_mats(r4, "test", mod, cols, P, keep=thr["score_type"])
    Sm = lazy[thr["score_type"]]
    CAL.apply_stats(pools, thr["stats"])
    det = E.detections(Sm, inp, pools, "class_median", run.window, int(thr["nms_radius"]))
    Mx = E.sentence_max_matrix(Sm, inp)
    mu = np.array([p.mu for p in pools])[det.cls]
    sd = np.array([p.sd for p in pools])[det.cls]
    clip = np.asarray(inp.table.clip_id, dtype=object)
    names = np.array([p.cls for p in pools], dtype=object)
    d = pd.DataFrame({"class": names[det.cls], "clip_id": clip[det.sent],
                      "start_frame": det.start, "end_frame": det.end, "score": det.score,
                      "positive": ((det.score - mu) / sd >= float(thr["threshold"])).astype(int)})
    rows = []
    for k, p in enumerate(pools):
        for i in np.r_[p.pos, p.neg].astype(int):
            rows.append((p.cls, clip[i], float(Mx[i, k])))
    ss = pd.DataFrame(rows, columns=["class", "clip_id", "score"])
    return d, ss


def compare(run, tag, package: Path, mod="v") -> dict:
    private = C.p5() / "release" / "private"
    idmap = C.read_table(private / f"id_map_{Path(package).name}.csv.gz",
                         dtype={"orig_clip_id": str, "clip_id": str})
    m = dict(zip(idmap.orig_clip_id, idmap.clip_id))
    det, ss = submission(run, tag, mod)
    det = det[det.clip_id.isin(m)].assign(clip_id=lambda d: d.clip_id.map(m))
    ss = ss[ss.clip_id.isin(m)].assign(clip_id=lambda d: d.clip_id.map(m))
    sys.path.insert(0, str(package))
    try:
        be = importlib.reload(importlib.import_module("benchmark_eval"))
    finally:
        sys.path.pop(0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        det.to_csv(td / "det.csv", index=False)
        ss.to_csv(td / "ss.csv", index=False)
        ours = be.score_spotting(package, td / "det.csv", run.labeling, tag, td / "ss.csv")
    p4 = C.read_json(run.dir / "spotting" / f"metrics_{tag}.json")
    ref = p4["modalities"][mod]["decode"]["class_median"]
    pairs = []
    for k in ("macro_ap", "macro_ap_reweighted", "macro_auc", "macro_auc_reweighted"):
        pairs.append((f"sentence.{k}", ours["sentence"][k], ref["sentence"][k]))
    for t in ("0.25", "0.5", "0.75"):
        for k in ("map", "map_reweighted", "p_micro", "r_micro", "f1_micro", "f1_macro"):
            pairs.append((f"loc{t}.{k}", ours["localisation"][t][k], ref["localisation"][t][k]))
    for r in ("4", "8"):
        for k in ("ap", "f1_micro"):
            pairs.append((f"hit{r}.{k}", ours["hit"][r][k], ref["hit"][r][k]))
    diffs = {}
    for name, a, b in pairs:
        both_nan = (a is None or (isinstance(a, float) and np.isnan(a))) and \
                   (b is None or (isinstance(b, float) and np.isnan(b)))
        if not both_nan and (a is None or b is None or abs(float(a) - float(b)) > TOL):
            diffs[name] = (a, b)
    return {"compared": len(pairs), "diffs": diffs, "run": run.rel, "gt": tag}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default="resnet_mstcn/lemma")
    ap.add_argument("--gt", default="auto")
    ap.add_argument("--package", type=Path, default=None)
    args = ap.parse_args()
    C.utf8_stdout()
    runs = {r.rel: r for r in C.discover_runs()}
    if args.run not in runs:
        raise SystemExit(f"no Phase 4 run {args.run}; have {sorted(runs)}")
    pkg = args.package or C.p5() / "release" / "v1.0"
    res = compare(runs[args.run], args.gt, pkg)
    print(f"compared {res['compared']} metrics: "
          + ("all equal" if not res["diffs"] else f"DIFFERENT {res['diffs']}"))
    raise SystemExit(1 if res["diffs"] else 0)


if __name__ == "__main__":
    main()
