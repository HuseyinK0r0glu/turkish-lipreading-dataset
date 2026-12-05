"""Phase 5 runner: error analysis, figures, paper numbers, release package (PHASE5_PLAN.md).

Reads data/phase2/, data/phase3/ and artifacts/phase4/ (never writes them); writes only
artifacts/phase5/. Zero model calls: everything comes from Phase 4's persisted
predictions, so the whole analysis takes minutes on a CPU and is simply re-run when
Phase 4 finishes, or after the GT swap (--gt verified).

  inputs     step 0: find the Phase 4 runs, check provenance, pick the GT tag (gate P1)
  items      step 1: per-item tables (gate P2)
  analysis   steps 2-8: spotting errors, pose, length, confusions, speakers, label
             noise / sync, modality (gate P3)
  figures    PNG figures + their data tables
  paper      paper/numbers.json + LaTeX tables
  release    stage the HuggingFace package (make_hf_release.py)   -- not part of `all`
  check      check_release.py on the staged package                -- not part of `all`

    uv run python scripts/phase5/run_phase5.py                       # inputs .. paper
    uv run python scripts/phase5/run_phase5.py --gt verified         # after the GT swap
    uv run python scripts/phase5/run_phase5.py --stage release       # then --stage check
    uv run python scripts/phase5/run_phase5.py --smoke-test          # CPU, synthetic, ~15 min

Exit codes: 0 done, 1 smoke test or release check failed, 2 inputs refused (stale runs).
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import common as C

STAGES = ("inputs", "items", "analysis", "figures", "paper", "release", "check")
DEFAULT = ("inputs", "items", "analysis", "figures", "paper")


def analysis(runs, tag, log):
    import analyze_confusions
    import analyze_label_noise
    import analyze_length
    import analyze_modality
    import analyze_pose
    import analyze_speakers
    import analyze_spotting_errors
    analyze_spotting_errors.run(runs, tag, log)      # first: pose / length read its tables
    analyze_pose.run(runs, tag, log)
    analyze_length.run(runs, tag, log)
    analyze_confusions.run(runs, log)
    analyze_speakers.run(runs, tag, log)
    analyze_label_noise.run(runs, log)
    analyze_modality.run(runs, log)


def pipeline(args, log) -> int:
    t0 = time.time()
    tag = None
    if "inputs" in args.stages:
        import collect_inputs
        res = collect_inputs.run(args.gt, args.allow_stale, not args.no_stat, log)
        if not res["passed"]:
            return 2
        tag = res["gt_tag"]
    tag = tag or (args.gt if args.gt != "best" else
                  (C.read_json(C.p5() / "inputs.json", {}) or {}).get("gt_tag", "auto"))
    runs = C.discover_runs()
    if "items" in args.stages:
        import join_items
        join_items.run(runs, log)
    if "analysis" in args.stages:
        analysis(runs, tag, log)
    if "figures" in args.stages:
        import figures
        figures.run(runs, tag, log)
    if "paper" in args.stages:
        import make_paper_tables
        make_paper_tables.run(runs, tag, log)
    rc = 0
    if "release" in args.stages:
        import make_hf_release
        make_hf_release.build(args.package, speakers=args.speakers,
                              with_crops=not args.no_crops,
                              clips_per_shard=args.clips_per_shard, rep=log)
    if "check" in args.stages:
        import check_release
        res = check_release.run(args.package, args.full_check, rep=log)
        rc = 0 if res["passed"] else 1
    log(f"\nPhase 5 [{', '.join(args.stages)}] done in {time.time() - t0:.0f} s, GT {tag}; "
        f"outputs in {C.show(C.p5())}")
    return rc


def smoke(args, log) -> int:
    """The whole Phase 5 on the synthetic fixture (tools/make_p5_fixture.py: Phase 4's own
    fixture with varied covariates, Phase 4's smoke pipeline run on it, Phase 3's stats and
    release scripts run on it), with auto and then verified GT, a release package with
    crops, check_release, and the scorer-vs-Phase 4 comparison."""
    sys.path.insert(0, str(C.HERE / "tools"))
    import make_p5_fixture
    t0 = time.time()
    root = Path(args.smoke_dir) if args.smoke_dir else Path(tempfile.mkdtemp(prefix="p5_smoke_"))
    for k in ("LIPSPOT_ROOT", "LIPSPOT_ARTIFACTS", "PHASE5_ARTIFACTS"):
        os.environ.pop(k, None)
    info = make_p5_fixture.build(root, log=log)
    log(f"smoke fixture: {info}")
    os.environ["LIPSPOT_ROOT"] = str(root)
    os.environ["LIPSPOT_ARTIFACTS"] = str(root / "artifacts" / "phase4")
    os.environ["PHASE5_ARTIFACTS"] = str(root / "artifacts" / "phase5")
    problems = []
    for gt in ("auto", "verified"):
        a = argparse.Namespace(**{**vars(args), "stages": list(DEFAULT), "gt": gt,
                                  "allow_stale": False, "no_stat": False})
        if pipeline(a, log):
            problems.append(f"pipeline --gt {gt} failed")
    # gate P5 rehearsal: a one-speaker mini package, then the full one
    mini = C.p5() / "release" / "mini"
    a = argparse.Namespace(**{**vars(args), "stages": ["release", "check"], "package": mini,
                              "speakers": ["spk_t1"], "no_crops": False, "clips_per_shard": 20,
                              "full_check": True})
    if pipeline(a, log):
        problems.append("mini release check failed")
    a = argparse.Namespace(**{**vars(args), "stages": ["release", "check"], "package": None,
                              "speakers": None, "no_crops": False, "clips_per_shard": 20,
                              "full_check": True})
    if pipeline(a, log):
        problems.append("release check failed")
    p5 = C.p5()
    need = ["inputs.json", "items/resnet_mstcn_lemma/test_v.csv.gz",
            "items/avkt_lemma/test_av.csv.gz",
            "analysis/spotting_errors/fp_categories_auto.csv",
            "analysis/spotting_errors/fp_categories_verified.csv",
            "analysis/spotting_errors/misses_by_verified.csv",
            "analysis/spotting_errors/per_class_spearman_verified.csv",
            "analysis/pose/top1_by_pose.csv", "analysis/pose/regression.csv",
            "analysis/pose/range.csv", "analysis/length/top1_by_length.csv",
            "analysis/length/within_lemma_errors.csv", "analysis/confusions/top_pairs.csv",
            "analysis/confusions/category_shares.csv",
            "analysis/confusions/dataset_homophones.csv",
            "analysis/speakers/word_by_speaker.csv",
            "analysis/speakers/spotting_by_speaker_verified.csv",
            "analysis/label_noise/verified.csv", "analysis/label_noise/top1_by_sync.csv",
            "analysis/label_noise/gt_delta.csv", "analysis/modality/agreement.csv",
            "figures/pose_top1.png", "figures/length_top1.png", "figures/spotting_fp.png",
            "figures/speakers_top1.png", "figures/confusion_categories.png",
            "paper/numbers.json", "paper/tables/tab_main_results.tex",
            "paper/tables/tab_dataset.tex", "release/v1.0/README.md",
            "release/v1.0/crops_index.csv", "release/private/speaker_map.csv",
            "release/check_report.txt"]
    for f in need:
        if not (p5 / f).exists():
            problems.append(f"missing artifacts/phase5/{f}")
    if not any((p5 / "figures").glob("montage_*.png")):
        problems.append("no crop montage written")
    nums = C.read_json(p5 / "paper" / "numbers.json", {}) or {}
    if nums.get("gt_tag") != "verified" or not nums.get("numbers"):
        problems.append("paper/numbers.json is not the verified-GT version")
    import scorer_check
    runs = {r.rel: r for r in C.discover_runs()}
    for rel, tag in (("resnet_mstcn/lemma", "auto"), ("conv3d_bigru/surface", "verified")):
        res = scorer_check.compare(runs[rel], tag, p5 / "release" / "v1.0")
        log(f"  scorer vs Phase 4 [{rel}, {tag}]: {res['compared']} metrics, "
            f"{'all equal' if not res['diffs'] else res['diffs']}")
        if res["diffs"]:
            problems.append(f"scorer differs from Phase 4 on {rel} [{tag}]: {res['diffs']}")
    log(f"\nPhase 5 smoke test {'PASSED' if not problems else 'FAILED'} in "
        f"{time.time() - t0:.0f} s (fixture {root.as_posix()})")
    for p in problems:
        log(f"  - {p}")
    if not problems and not args.keep and not args.smoke_dir:
        shutil.rmtree(root, ignore_errors=True)
    return 0 if not problems else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", default="all", choices=("all",) + STAGES)
    ap.add_argument("--gt", default="best", choices=("best", "auto", "verified", "verified-only"))
    ap.add_argument("--allow-stale", action="store_true")
    ap.add_argument("--no-stat", action="store_true", help="do not stat every npz in step 0")
    ap.add_argument("--package", type=Path, default=None, help="release folder (default "
                    "artifacts/phase5/release/v1.0)")
    ap.add_argument("--speakers", nargs="*", default=None,
                    help="release: real speaker slugs for a mini package (gate P5)")
    ap.add_argument("--no-crops", action="store_true")
    ap.add_argument("--clips-per-shard", type=int, default=500)
    ap.add_argument("--full-check", action="store_true", help="check: open every shard")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--smoke-dir", default=None)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)
    C.utf8_stdout()
    args.stages = list(DEFAULT) if args.stage == "all" else [args.stage]
    log = C.Report()
    if args.smoke_test:
        return smoke(args, log)
    return pipeline(args, log)


if __name__ == "__main__":
    sys.exit(main())
