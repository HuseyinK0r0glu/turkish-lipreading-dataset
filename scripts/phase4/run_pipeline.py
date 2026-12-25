"""Phase 4 master runner: baselines, word spotting, ablations, report (plans/PHASE4_PLAN.md).

One command runs everything in order and, re-run after any crash or reboot, continues
where it stopped (done.json per run directory; training resumes from its checkpoint):

  audit   gate G0 on the Phase 2/3 inputs                (tools/audit_inputs.py)
  prep    cache/norm.json, class lists, sync quantiles, fbank cache (AV runs only)
  train   Stage A, every selected model x labeling       -> artifacts/phase4/<model>/<label>/
  embed   word + sentence-window embeddings / logits (persisted)
  spot    prototypes, val calibration, window scores
  eval    Stage A + spotting metrics on test for --gt (zero model calls)
  ablate  the Stage C matrix (train..eval per arm)       -> artifacts/phase4/ablations/
  report  tables, figures, report.md                     -> artifacts/phase4/report/

    uv run python scripts/phase4/run_pipeline.py --stage all --budget full
    uv run python scripts/phase4/run_pipeline.py --dry-run
    uv run python scripts/phase4/run_pipeline.py --budget pilot --model resnet_mstcn --label lemma
    uv run python scripts/phase4/run_pipeline.py --stage eval --gt verified     # re-score only
    uv run python scripts/phase4/run_pipeline.py --smoke-test                    # CPU, synthetic

Exit codes: 0 done, 2 G0 failed, 130 stopped by Ctrl+C (a checkpoint was written).
"""
import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lipspot import contract as K  # noqa: E402
from lipspot import paths  # noqa: E402
from lipspot.utils import config, hardware, state  # noqa: E402
from lipspot.utils.atomic import read_json, write_json  # noqa: E402
from lipspot.utils.logging import Report, utf8_stdout  # noqa: E402

STAGES = ("audit", "prep", "train", "embed", "spot", "eval", "ablate", "report")
RUN_STAGES = ("train", "embed", "spot", "eval")


# ----------------------------------------------------------------- run list ----
def labelings(arg):
    return list(K.LABELINGS) if arg in ("both", "auto") else [arg]


def main_runs(args):
    from lipspot.stages import Run
    models_ = list(config.MODELS) if args.model == "all" else [args.model]
    out = []
    for m in models_:
        for lab in labelings(args.label):
            cfg = config.resolve(m, lab, args.budget, cli=args.set)
            out.append(Run(m, lab, cfg, f"{m}/{lab}",
                           {"model": m, "labeling": lab, "budget": args.budget, "kind": "main"}))
    return out


def ablation_runs(args):
    from lipspot.ablations import arms, matrix
    from lipspot.stages import Run
    base = config.load_toml(paths.CONFIGS / "base.toml")
    names = None if args.ablation == "all" else [args.ablation]
    out = []
    for a in matrix.expand(names, tuple(base["ablation"]["ref_seeds"])):
        cfg = arms.resolve(a, args.budget, cli=args.set)
        out.append(Run(a.model, a.labeling, cfg, a.rel,
                       {**a.key, "budget": args.budget, "kind": "ablation",
                        "uses": [list(u) for u in a.uses]}))
    return out


# ------------------------------------------------------------------ dry run ----
def _rows_estimate():
    audit = read_json(paths.cache() / "audit.json", {}) or {}
    rows = audit.get("rows")
    if rows:
        return rows
    est = {}
    for s in K.SPLITS:
        p = paths.phase3() / f"word_{s}.csv"
        if p.exists():
            with open(p, "rb") as f:
                n = sum(1 for _ in f) - 1
            est[s] = {"lemma": n, "surface": n}
    return est


def _windows_estimate():
    n = 0
    for s in ("val", "test"):
        p = paths.phase3() / f"sentence_{s}.csv"
        if p.exists():
            import pandas as pd
            df = pd.read_csv(p, usecols=["n_frames"])
            n += int(sum(len(range(0, k, 4)) + 1 for k in df.n_frames))
    return n


_PARAMS = {}


def _params(run) -> int:
    """Parameter count for the disk estimate (AV-HuBERT Large: 325 M, not built here)."""
    from lipspot import models
    if run.model == "avhubert_lora":
        return 325_000_000
    key = (run.model, str(run.cfg["model"]))
    if key not in _PARAMS:
        _PARAMS[key] = models.count_parameters(models.build(run.model, run.cfg, 479))["total"]
    return _PARAMS[key]


def dry_run(args, runs, abl, log):
    bench = read_json(paths.cache() / "bench_models.json", {}) or {}
    b = config.budget(args.budget)
    est = b.get("estimate_clips_per_s", {})
    rows = _rows_estimate()
    n_windows = _windows_estimate()
    total_h, total_gb = 0.0, 0.0
    log(f"DRY RUN: budget '{args.budget}', GT '{args.gt}', artifacts {paths.show(paths.artifacts())}")
    log(f"  throughput source: {'cache/bench_models.json (G2)' if bench else 'plan estimates (run tools/bench_models.py for real ones)'}")
    log(f"  {'stage':6} {'run':52} {'status':9} {'samples':>10} {'est h':>7} {'disk GB':>8}")

    def rate(model):
        r = (bench.get(model) or {}).get("train_clips_per_s") or est.get(model) or 200
        return float(r)

    for stage, group in (("train", runs), ("ablate", abl)):
        if stage not in args.stages:
            continue
        for r in group:
            st = state.stage_entry(r.dir, "train")
            status = st.get("status", "todo") if st else "todo"
            samples = int(r.cfg["train"]["samples"])
            n_words = sum((rows.get(s) or {}).get(r.labeling, 0) for s in K.SPLITS)
            mods = len(r.mods)
            infer = (n_words + n_windows) * mods / (3 * rate(r.model))
            h = (0 if status == "done" else samples / rate(r.model)) / 3600 + infer / 3600
            params = _params(r)
            # last + last.prev (weights, EMA, two Adam moments) + best (weights, EMA)
            ckpt_gb = params * 4 * (4 * 2 + 2) / 1e9 if r.model != "avhubert_lora" else 0.2
            dim = {"conv3d_bigru": 512, "avhubert_lora": 1024, "avkt": 512}.get(r.model, 768)
            n_eval = sum((rows.get(s) or {}).get(r.labeling, 0) for s in ("val", "test"))
            emb_gb = ((n_words + n_windows) * dim            # train logits are not stored
                      + (n_eval + n_windows) * 500) * 2 * mods / 1e9
            total_h += h
            total_gb += ckpt_gb + emb_gb
            log(f"  {stage:6} {r.rel:52} {status:9} {samples:10,} {h:7.1f} {ckpt_gb + emb_gb:8.1f}")
    free = hardware.free_disk_gb(paths.artifacts())
    log(f"  TOTAL  ~{total_h:.1f} GPU-h (conservative), ~{total_gb:.0f} GB of artifacts; "
        f"{free:.0f} GB free -> {'OK' if free > total_gb * 1.2 else 'NOT ENOUGH DISK'}")
    log(f"  runs: {len(runs)} main ({', '.join(sorted({r.model for r in runs}))} x "
        f"{', '.join(sorted({r.labeling for r in runs}))}), {len(abl)} ablation runs; stages "
        f"{', '.join(args.stages)}")
    return {"hours": total_h, "disk_gb": total_gb, "main_runs": len(runs), "ablation_runs": len(abl)}


# -------------------------------------------------------------------- stages ----
def run_stage(stage, run, ctx, args, log_dir):
    from lipspot import stages as S
    log = Report(log_dir / f"{stage}_{run.rel.replace('/', '_')}.log")
    ctx.log = log
    t0 = time.time()
    fn = {"train": S.stage_train, "embed": S.stage_embed, "spot": S.stage_spot,
          "eval": lambda c, r: S.stage_eval(c, r, args.gt, args.gt_file)}[stage]
    from lipspot.trainers.trainer import LOADER_RETRIES, worker_died
    for attempt in range(LOADER_RETRIES + 1):
        try:
            out = fn(ctx, run)            # stages are idempotent: a retry redoes the stage
            break
        except RuntimeError as err:
            if not worker_died(err) or attempt == LOADER_RETRIES:
                raise
            log(f"  {stage} {run.rel}: DataLoader worker died ({str(err)[:120]}); "
                f"retrying the stage ({attempt + 1}/{LOADER_RETRIES})")
    if out.get("skipped"):
        print(f"  {stage:5} {run.rel}: done (inputs unchanged), skipped", flush=True)
    else:
        log(f"  {stage:5} {run.rel}: finished in {time.time() - t0:.0f} s")
    return out


def pipeline(args, log) -> int:
    from lipspot import stages as S
    from lipspot.trainers.signals import Interrupted
    runs = main_runs(args) if any(s in args.stages for s in ("prep",) + RUN_STAGES) else []
    abl = ablation_runs(args) if "ablate" in args.stages or args.dry_run else []
    if args.dry_run:
        dry_run(args, runs or main_runs(args), abl, log)
        return 0
    root = paths.artifacts()
    lock = state.PipelineLock(root).acquire(break_lock=args.break_lock)
    try:
        for rd, st in state.interrupted(root):
            log(f"  interrupted earlier: {paths.show(rd)} [{st}] -> resuming")
        if args.force:
            for r in runs + abl:
                if "train" in args.stages or ("ablate" in args.stages and r in abl):
                    dest = state.supersede(r.dir, root)
                    if dest:
                        log(f"  --force: {r.rel} archived to {paths.show(dest)}")
        ctx = S.Ctx(args.budget, args.force, log, args.set, args.gt, args.gt_file)
        log_dir = root / "logs"
        if "audit" in args.stages:
            import audit_inputs
            res = audit_inputs.run(args.expect, rep=Report(log_dir / "audit.log"))
            if not res["passed"]:
                return 2
        if "prep" in args.stages:
            S.stage_prep(ctx, runs + abl, Report(log_dir / "prep.log"))
        for stage in RUN_STAGES:
            if stage in args.stages:
                for r in runs:
                    run_stage(stage, r, ctx, args, log_dir)
        if "ablate" in args.stages:
            todo = abl if not args.smoke_one_arm else [a for a in abl if a.rel.startswith(
                "ablations/context/W19")][:1]
            log(f"  ablation matrix: {len(abl)} runs enumerated, {len(todo)} executed")
            for r in todo:
                for stage in RUN_STAGES:
                    run_stage(stage, r, ctx, args, log_dir)
        if "report" in args.stages:
            from lipspot.evaluation import report
            report.build(root, log=Report(log_dir / "report.log"))
        state.regenerate_index(root)
        return 0
    except Interrupted as e:
        log(f"\n  stopped: {e}. Re-run the same command to continue.")
        state.regenerate_index(root)
        return 130
    except KeyboardInterrupt:
        log("\n  interrupted outside training: the stage that was running restarts on the "
            "next run (its outputs are written atomically).")
        state.regenerate_index(root)
        return 130
    finally:
        lock.release()


# ---------------------------------------------------------------- smoke test ----
def smoke(args, log) -> int:
    """Plan §7.2: the whole pipeline on the synthetic fixture, CPU, every model, both
    labelings, the ablation matrix enumerated with one arm executed, report, a verified-GT
    re-score with zero model calls; asserts the artifact tree and word Top-1 above
    budget_smoke.toml [smoke_min_top1] for the training modality (0.9; SwinLip 0.5) and
    above 0.3 for an AV model's other inference modalities (see there)."""
    import make_smoke_fixture
    from lipspot import models
    t0 = time.time()
    root = Path(args.smoke_dir) if args.smoke_dir else Path(tempfile.mkdtemp(prefix="lipspot_smoke_"))
    if root.exists() and any(root.iterdir()) and not (root / "data").exists():
        raise SystemExit(f"--smoke-dir {root} is not empty")
    if not (root / "data").exists():
        info = make_smoke_fixture.build(root)
        log(f"smoke fixture: {info}")
    os.environ["LIPSPOT_ROOT"] = str(root)
    os.environ["LIPSPOT_ARTIFACTS"] = str(root / "artifacts" / "phase4")
    args.budget, args.stages, args.gt = "smoke", list(STAGES), "auto"
    args.expect = {"surface": len(make_smoke_fixture.WORDS),
                   "lemma": len({w[2] for w in make_smoke_fixture.WORDS})}
    args.smoke_one_arm = True
    rc = pipeline(args, log)
    if rc:
        return rc
    calls = models.BUILD_CALLS
    args.stages, args.gt = ["eval", "report"], "verified"
    rc = pipeline(args, log)
    if rc:
        return rc
    art = paths.artifacts()
    problems = []
    if models.BUILD_CALLS != calls:
        problems.append(f"--gt verified re-score built {models.BUILD_CALLS - calls} models")
    need = ["done.json", "config.resolved.json", "meta.json", "checkpoints/last.pt",
            "checkpoints/best_val_top1.pt", "metrics/train_log.jsonl", "metrics/val_log.jsonl",
            "embeddings/test_index.csv", "spotting/metrics_auto.json",
            "spotting/metrics_verified.json"]
    top1 = {}
    for r in main_runs(argparse.Namespace(model=args.model, label=args.label, budget="smoke",
                                          set=args.set)):
        for f in need:
            if not (r.dir / f).exists():
                problems.append(f"missing {r.rel}/{f}")
        sfx, W = r.sfx(r.mods[0]), r.cfg["data"]["window"]
        for f in (f"embeddings/train_emb{sfx}.npy", f"embeddings/prototypes{sfx}.npy",
                  f"spotting/emb_test_W{W}{sfx}.npy",
                  f"spotting/thresholds{sfx}.json", f"spotting/detections_auto{sfx}.csv"):
            if not (r.dir / f).exists():
                problems.append(f"missing {r.rel}/{f}")
        m = read_json(r.dir / "spotting" / "metrics_verified.json", {}) or {}
        for mod, s in (m.get("modalities") or {}).items():
            if "whisper_time" not in s:
                problems.append(f"{r.rel} [{mod}]: metrics_verified lacks whisper_time")
        if m.get("model_calls"):
            problems.append(f"{r.rel}: metrics_verified made {m['model_calls']} model calls")
        bar = config.budget("smoke").get("smoke_min_top1", {})
        trained = r.cfg["data"].get("modalities", "v")
        for mod, res in (m.get("word") or {}).items():
            t1 = ((res or {}).get("test") or {}).get("top1", 0.0)
            top1[f"{r.rel}[{mod}]"] = round(t1, 3)
            # the training modality must reach the bar; an AV model's V-only / A-only only
            # far above chance (audio-derived labels: the audio branch dominates, plan §0.4)
            floor = float(bar.get(r.model, bar.get("default", 0.9))) if mod == trained \
                else float(bar.get("other_modality", 0.3))
            if t1 <= floor:
                problems.append(f"{r.rel} [{mod}]: word test Top-1 {t1:.3f} <= {floor} on the "
                                f"planted fixture")
    for f in ("report/report.md", "report/tables/stageA.csv", "report/tables/spotting_auto.csv",
              "report/tables/spotting_verified.csv", "pipeline_state.json",
              "cache/norm.json", "cache/clip_index.csv", "cache/windows_W29_S4_test.csv"):
        if not (art / f).exists():
            problems.append(f"missing artifacts/phase4/{f}")
    log(f"\nsmoke test: word test Top-1 per run [inference modality] {top1}")
    log(f"smoke test {'PASSED' if not problems else 'FAILED'} in {time.time() - t0:.0f} s "
        f"(fixture {root.as_posix()})")
    for p in problems:
        log(f"  - {p}")
    if not problems and not args.keep and not args.smoke_dir:
        shutil.rmtree(root, ignore_errors=True)
    return 0 if not problems else 1


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        import tomllib
        try:
            out[k] = tomllib.loads(f"x = {v}")["x"]
        except tomllib.TOMLDecodeError:
            out[k] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", default="all", choices=("all",) + STAGES)
    ap.add_argument("--model", default="all", choices=("all",) + config.MODELS)
    ap.add_argument("--label", default="both", choices=("lemma", "surface", "both", "auto"))
    ap.add_argument("--ablation", default="all")
    ap.add_argument("--budget", default="full", choices=("smoke", "pilot", "full"))
    ap.add_argument("--gt", default="auto", choices=("auto", "verified", "verified-only"))
    ap.add_argument("--gt-file", type=Path, default=None)
    ap.add_argument("--resume", action="store_true", default=True,
                    help="default: continue from done.json / checkpoints")
    ap.add_argument("--force", action="store_true",
                    help="redo the selected stages; train archives the run to _superseded/")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--break-lock", action="store_true")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--smoke-dir", default=None, help="keep the smoke fixture here")
    ap.add_argument("--keep", action="store_true", help="keep the smoke fixture temp dir")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="config override, e.g. runtime.num_workers=8 train.batch=48")
    ap.add_argument("--expect", nargs="*", default=None, help="G0 class counts, labeling=n")
    args = ap.parse_args(argv)
    utf8_stdout()
    args.set = parse_set(args.set)
    args.stages = list(STAGES) if args.stage == "all" else [args.stage]
    args.smoke_one_arm = False
    if args.expect is not None:
        import audit_inputs
        args.expect = audit_inputs.parse_expect(args.expect)
    log = Report()
    if args.smoke_test:
        return smoke(args, log)
    return pipeline(args, log)


if __name__ == "__main__":
    sys.exit(main())
