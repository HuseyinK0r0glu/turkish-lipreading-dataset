# Phase 5 — error analysis, paper numbers, release package

Plan: `plans/PHASE5_PLAN.md`. What was decided while the owner was away, and what other
phases would need: `plans/PHASE5_REPORT.md`.

Phase 5 **reads** `data/phase2/`, `data/phase3/` and `artifacts/phase4/` and **writes only**
`artifacts/phase5/` (gitignored). It never changes Phase 1–4 code or data and makes
**zero model calls**: everything comes from Phase 4's persisted predictions, so the whole
analysis takes minutes on a CPU.

Commands are for the Windows data machine (PowerShell, repo root); they work the same on
Linux.

## Gates (each blocks the next)

| Gate | Command | Pass |
|---|---|---|
| P0 | `uv run python scripts/phase5/run_phase5.py --smoke-test` | `Phase 5 smoke test PASSED` (CPU, ~15 min: builds a fixture, runs Phase 4's smoke pipeline on it, then all of Phase 5) |
| P1 | `uv run python scripts/phase5/run_phase5.py --stage inputs` | 10 main runs found, `manifest ok` on each, one GT tag |
| P2 | `uv run python scripts/phase5/run_phase5.py --stage items` | per-item Top-1 equals Phase 4's `word_test.json` |
| P3 | `uv run python scripts/phase5/run_phase5.py` | all analysis tables + figures + `paper/numbers.json` (auto GT: provisional) |
| P4 | after Phase 3 verification and Phase 4 `--stage eval --gt verified`: `uv run python scripts/phase5/run_phase5.py --gt verified` | only GT-dependent tables change |
| P5 | `uv run python scripts/phase5/make_hf_release.py --speakers yilmaz_ozdil --out artifacts/phase5/release/mini` then `uv run python scripts/phase5/check_release.py --package artifacts/phase5/release/mini --full` | `check_release: PASSED` (the license warning stays until one is chosen) |
| P6 | full package: `run_phase5.py --stage release`, `--stage check --full-check`, `scorer_check.py`; upload only after a license is set | remote checksums equal `checksums.sha256` |

Unit tests: `uv run python -m unittest discover -s scripts/phase5/tests -v` (seconds, no data).

## What runs in which order

```powershell
uv run python scripts/phase5/run_phase5.py                    # inputs, items, analysis, figures, paper
uv run python scripts/phase5/run_phase5.py --gt verified      # after the GT swap
uv run python scripts/phase5/run_phase5.py --stage release    # stage the HF package (large)
uv run python scripts/phase5/run_phase5.py --stage check --full-check
uv run python scripts/phase5/scorer_check.py --run resnet_mstcn/lemma --gt auto
```

`--gt best` (the default) uses `verified` when every main Phase 4 run has finished
`eval:verified`, else `auto`. Every table and `numbers.json` records the tag; auto-GT
spotting numbers are provisional.

Each step is also its own script (`collect_inputs.py`, `join_items.py`,
`analyze_{spotting_errors,pose,length,confusions,speakers,label_noise,modality}.py`,
`figures.py`, `make_paper_tables.py`, `make_hf_release.py`, `check_release.py`).

## Outputs (`artifacts/phase5/`)

| Path | Contents |
|---|---|
| `inputs.json`, `inputs_report.txt`, `inputs_distributions.csv` | runs found, hashes, GT tag; measured hours, pose / face-size quantiles, npz bytes, which normalisation Phase 4 used |
| `items/<model>_<labeling>/<split>_<mod>.csv.gz` | one row per evaluated word clip: prediction, rank, log p(true), covariates, label features, verification verdicts |
| `analysis/pose/` | Top-1 by \|yaw\| and pitch bins (clustered CIs), logistic regression with cluster-robust CIs, spotting recall by pose |
| `analysis/length/` | Top-1 by characters / syllables / core frames / suffix length, within-lemma errors, per-class Spearman |
| `analysis/confusions/` | top confused pairs with viseme categories, observed vs expected category shares + permutation p, pairs shared by ≥ 3 models |
| `analysis/speakers/` | per-speaker Top-1 and spotting AP, spread, speaker-fold results |
| `analysis/label_noise/` | verified-label floor, Top-1 by sync / ASR confidence / SyncNet / lip motion, auto vs verified GT deltas |
| `analysis/spotting_errors/` | per-occurrence and per-false-positive tables, FP categories, recall slices, per-class AP vs features |
| `analysis/modality/` | V / A agreement and the AV − V gap by slice |
| `figures/*.png` + `*.csv` | figures and the exact rows each one plots; crop-only montages |
| `paper/numbers.json`, `paper/tables/*.tex|csv` | every number the paper cites, with its source |
| `release/v1.0/` | the public package (see below) |
| `release/private/` | pseudonym and id maps, **never published** |
| `cv/` | optional speaker-fold study (`make_cv_folds.py`) |

## The release package

`make_hf_release.py` builds it from Phase 3's `data/phase3/release/` (run
`scripts/phase3/make_release.py` first, **with** its normalisation statistics), the Phase 3
word / sentence files (covariates) and `data/lip_crops/`:

* speakers and channels are pseudonyms (`spk_NN`, `ch_NN`) with a `channel_type`
  column (`outlet` / `personal`, `scripts/phase5/channel_types.csv`);
* crops are stored **normalised** as the project plan PDF says: `(pixel/255 − mean)/std`,
  float16, in tar shards of 500 source clips (`crops/<split>/<split>-NNNNN.tar`);
* clip ids are opaque (`spk_07_<sha1[:10]>_w12`); the old ids carried episode titles;
* `spotting_gt/resolved/<gt>_<labeling>.csv` is the ground truth `benchmark_eval.py`
  scores against (built with Phase 4's own GT loader);
* no license is set yet: `check_release.py` warns, and the card says not to publish.

Size: normalised float16 is twice the bytes of uint8 before compression. Run
`make_hf_release.py --dry-run` first; it prints the source clip count and a lower bound.

## Optional speaker-fold study (plan §3.5, ~4 GPU-h per fold)

```powershell
uv run python scripts/phase5/make_cv_folds.py              # plan only -> artifacts/phase5/cv/folds.json
uv run python scripts/phase5/make_cv_folds.py --prepare    # fold roots (junctions) + Phase 3 files
uv run python scripts/phase5/make_cv_folds.py --run        # Phase 4 resnet_mstcn/lemma on each fold
uv run python scripts/phase5/analyze_speakers.py           # picks the results up
```
