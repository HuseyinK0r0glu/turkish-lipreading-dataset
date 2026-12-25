# Phase 4 — baselines, word spotting, ablations (`scripts/phase4/`)

Implements `plans/PHASE4_PLAN.md`: five word-level baselines (Stage A),
sliding-window keyword spotting over sentence clips (Stage B), five ablations (Stage C)
and the report.

> **Status: implemented; no training run on the real data yet.** G0 passed on the Windows
> GPU box (2026-12-08). Gates G1-G6 are still to be run there. No accuracy or spotting
> number for the real corpus exists yet.

## Layout

```
scripts/phase4/
  run_pipeline.py            master runner (all stages, resumable, --dry-run, --smoke-test)
  run_all.cmd / run_all.sh   thin wrappers: uv run python scripts/phase4/run_pipeline.py <args>
  configs/                   TOML (stdlib tomllib): base, budget_{smoke,pilot,full},
                             models/<model>.toml, ablations/<ablation>.toml
  lipspot/                   the package (never imports Phase 2/3 code, whisper, dlib, ...)
    paths.py contract.py     ROOT/DATA/ARTIFACTS; frame math copied from segments.py
    datasets/                manifests -> numpy tables, npz crops, W-frame windows, fbank,
                             sample stream f(seed, epoch), GPU augmentation, sentences
    models/                  conv3d_bigru, resnet_mstcn, swinlip, avkt, avhubert/ (+ LoRA)
    trainers/                trainer, checkpoints (atomic, last/prev/best), EMA, schedule,
                             Ctrl+C handling
    spotting/                windows, embeddings, prototypes, scores, decode, NMS,
                             calibration, GT kinds, engine (re-scoring), AVKT native path
    evaluation/              classification + spotting metrics, null baselines,
                             bootstrap, report
    ablations/               the Stage C matrix and its arms
    stages.py                train / embed / spot / eval / prep for one run directory
    utils/                   config, done.json + lock, atomic writes, seeds, hardware, logs
  tools/                     audit_inputs (G0), bench_loader (G1), bench_models (G2),
                             extract_fbank, convert_avhubert + avhubert_golden (G4),
                             make_smoke_fixture
  tests/                     stdlib unittest (CPU, no data)
```

Outputs go to `artifacts/phase4/` (gitignored; `LIPSPOT_ARTIFACTS` moves it, `LIPSPOT_ROOT`
moves the data root). Layout: plan §3.1.

```
artifacts/phase4/
  pipeline_state.json pipeline.lock logs/ cache/ report/
  <model>/<lemma|surface>/      done.json config.resolved.json meta.json
                                checkpoints/ metrics/ embeddings/ spotting/
  ablations/<ablation>/<arm>/<model>/<label>/   and   ablations/ref/s<seed>/resnet_mstcn/lemma/
```

## Tests on any machine (CPU, no data)

```powershell
uv run python -m unittest discover -s scripts/phase4/tests     # 81 unit tests (~1-2 min)
uv run python scripts/phase4/run_pipeline.py --smoke-test       # whole pipeline, synthetic data (~15 min on 16 CPU cores)
uv run python scripts/phase4/run_pipeline.py --dry-run          # what would run, hours, disk
```

`--smoke-test` builds a miniature repo (8 speakers, 16 surface / 12 lemma classes with
Turkish letters, planted visual patterns and tones, words at clip edges, track gaps,
negative and positive SyncNet offsets) in a temp dir. On it, it runs audit → prep → train
(all five models, both labelings; training loaders use spawn workers like on Windows) →
embed → spot → eval → ablate (all 19 arms enumerated, one executed) → report. It then
re-scores with `--gt verified` and checks that the re-score makes zero model calls.
Finally it asserts the artifact tree and word test Top-1 above 0.9 for each run's
training modality, with two exceptions. SwinLip must only clear 0.5: chance is 0.06-0.08,
the tiny Swin trained from scratch needs far more steps than a CPU budget allows, and G2
is its real check. The AV models' V-only and A-only inference must clear 0.3: on the
planted tones the audio branch learns first, the effect plan §0.4 warns about. Both are
in the plan's Deviations. `--keep` leaves the temp dir; `--smoke-dir <dir>` puts it
somewhere fixed.

## On the Windows GPU box

Everything is PowerShell. The environment is the repo's `uv` env
(`scripts/phase2/highres_enhance/WINDOWS_SETUP.md` on the `feature/phase2-sr-pilot` branch):

```powershell
$REPO = "C:\Users\project2026\turkish-lipreading-dataset"   # adjust
cd $REPO
$env:PYTHONUTF8 = "1"
uv sync --frozen
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 2.5.1+cu121 True
nvidia-smi
ffmpeg -version          # needed by extract_fbank (AV models); winget install Gyan.FFmpeg
```

Facts the owner should confirm first (the code adapts to each answer; G0 prints them):
the solo-clip mp4s (`data/<reporter>_solo_clips/`, the audio source for the AV models)
are on this PC; CPU cores / RAM / free disk (the full run needs ~140 GB, see
`--dry-run` and "Before a long run"); whether `data/phase3/release/norm_stats.json` exists (otherwise prep
computes `cache/norm.json`); whether the official AV-HuBERT Large checkpoint can be
downloaded here.

### Before a long run (measured 2026-12-25)

- **GPU cooling.** The A4000 reached 98 °C within 40 s of full load with the fan at 100 %,
  and dropped from 1560 to 345 MHz. Fix the cooling before G2, and watch it:
  `nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv -l 5`.
  Throughput measured on a throttled card is meaningless.
- **Disk.** One drive must hold the whole artifact tree, unless `artifacts/phase4/ablations`
  is a directory junction to another drive (`cmd /c mklink /J <link> <target>`; run
  discovery follows it). `--dry-run` compares the need with the drive of `artifacts/phase4`
  only.

### Gates (in order; each one blocks the next)

| Gate | Command | Pass |
|---|---|---|
| G0 audit | `uv run python scripts/phase4/tools/audit_inputs.py` | 334 / 479 classes; `splits.json` sha256 = current `word_clips.csv`; sampled npz exist; core-span invariant >= 99.9 %. Prints counts, C-bar, disk, cores, mp4 coverage |
| G1 loader | `uv run python scripts/phase4/tools/bench_loader.py --workers 4 8 12` (add `--audio` after prep for AV) | best >= max(400, 1.2 x slowest GPU-bound model) samples/s |
| G2 models | `uv run python scripts/phase4/tools/bench_models.py` | each model >= 98 % train acc on 256 clips within 300 steps; writes `cache/bench_models.json` (used by G1 and `--dry-run`) |
| G3 pilot | see "G3, pilot" below | word Top-1 clearly above 1/479 and rising (`metrics/val_log.jsonl`); spotting macro AP above both null baselines (`report/tables/spotting_auto.csv`); all artifacts written |
| G4 AV-HuBERT | see below | strict load; parity <= 1e-3 vs the fairseq reference |
| G5 resume | start G3 (or any run), press Ctrl+C mid-epoch, re-run the same command | `checkpoint (stop requested)` logged, exit 130; the restart logs `resumed from last.pt: epoch e step s`; `train_log.jsonl` continues within noise |
| G6 GT swap | `uv run python scripts/phase4/run_pipeline.py --stage eval --gt verified` (on the pilot: see "G3, pilot"), then `--stage report`. Ablation runs are re-scored by `--stage ablate --gt verified` | runs without any model inference (`"model_calls": 0` in `spotting/metrics_verified.json`); tables tagged `verified` |

Order: G0, prep, G4, G2, G1, then G3 with G5 and G6. G2 needs the fbank cache (prep) for AVKT
and AV-HuBERT and the converted weights (G4); G1 compares against the rates G2 measured.
`--stage prep` must run once before G1 `--audio` and before any AV model (it builds the
fbank cache, ~3.6 GB):

```powershell
uv run python scripts/phase4/run_pipeline.py --stage audit
uv run python scripts/phase4/run_pipeline.py --stage prep --model all
```

**G3, pilot.** Use a separate artifact folder: the pilot has another budget, so in the same
folder the full run would refuse to resume it. Name the stages: `--stage all` would also run
the 19 ablation arms (`--model` restricts only the main runs).

```powershell
$env:LIPSPOT_ARTIFACTS = "$REPO\artifacts\phase4_pilot"
$P = "--budget","pilot","--model","resnet_mstcn","--label","lemma"
foreach ($s in "train","embed","spot","eval","report") {
  uv run python scripts/phase4/run_pipeline.py --stage $s @P
  if ($LASTEXITCODE -ne 0) { break }
}
uv run python scripts/phase4/run_pipeline.py --stage eval --gt verified @P      # G6
uv run python scripts/phase4/run_pipeline.py --stage report @P
Remove-Item Env:LIPSPOT_ARTIFACTS      # before the full run
```

For G5, press Ctrl+C during `train` and run the block again.

**G4, AV-HuBERT Large.** Download the official pretrained checkpoint from the AV-HuBERT
page (`large_vox_iter5.pt`, "AV-HuBERT Large, LRS3 + VoxCeleb2", pretrained). Check its
licence: the weights are never committed or redistributed (`models/avhubert/` is
gitignored). Convert them with the stub unpickler (fairseq is not needed and is not
installed):

```powershell
uv run python scripts/phase4/tools/convert_avhubert.py --checkpoint C:\weights\large_vox_iter5.pt
```

This writes `models/avhubert/large_vox_iter5.pt` + `.json`, the path that
`configs/models/avhubert_lora.toml` expects. A different checkpoint name works through
`--set model.checkpoint=models/avhubert/<name>.pt` or by editing the TOML. Parity needs
a reference produced once with fairseq. That works on this Windows box without compiling
fairseq, in its own Python 3.9 environment outside the repo (checked 2026-12-25 with a
random-weight Large model: the port matched fairseq within 5e-6):

```powershell
mkdir C:\weights\fq; cd C:\weights\fq
git clone --depth 1 https://github.com/facebookresearch/av_hubert
cd av_hubert
git config submodule.fairseq.url https://github.com/facebookresearch/fairseq
git submodule update --init --depth 1
cd ..
uv venv --python 3.9 env
uv pip install --python env\Scripts\python.exe torch==2.0.1 numpy==1.23.5 omegaconf==2.0.6 hydra-core==1.0.7 scipy opencv-python-headless==4.7.0.72 python_speech_features sentencepiece editdistance sacrebleu==2.0.0 bitarray regex tqdm cffi cython scikit-learn "setuptools<70"
$env:PYTHONPATH = "C:\weights\fq\av_hubert\fairseq"
env\Scripts\python.exe $REPO\scripts\phase4\tools\avhubert_golden.py --checkpoint C:\weights\large_vox_iter5.pt --avhubert-dir av_hubert/avhubert --out C:\weights\golden_large_vox_iter5.npz
Remove-Item Env:PYTHONPATH
cd $REPO
```

then:

```powershell
uv run python scripts/phase4/tools/convert_avhubert.py --name large_vox_iter5 --golden C:\weights\golden_large_vox_iter5.npz
```

### The single command

```powershell
uv run python scripts/phase4/run_pipeline.py --dry-run --budget full      # the bill first
uv run python scripts/phase4/run_pipeline.py --stage all --budget full    # or scripts\phase4\run_all.cmd
```

Re-running the identical command after a crash, reboot or Ctrl+C continues where it
stopped: completed stages are skipped (their inputs hash is unchanged), and training
resumes from `last.pt` (or `last.prev.pt`) with the same sample stream. If a DataLoader
worker dies (killed, out of memory, or torch's own start-up assert "getCount is
non-monotonic", which happened once on the dev box), training rebuilds the loader at the
same step (up to 3 times per epoch), and other stages are retried. Useful options:

| Option | Effect |
|---|---|
| `--model resnet_mstcn --label lemma` | restrict the main runs (default: all five x both labelings, D9) |
| `--stage train` (`audit, prep, train, embed, spot, eval, ablate, report`) | one stage only |
| `--ablation context` | one ablation in the `ablate` stage (default all 19 runs) |
| `--gt verified` / `--gt verified-only` [`--gt-file PATH`] | spotting GT (eval re-scores, no model calls) |
| `--set runtime.num_workers=8 runtime.eval_batch=512` | config overrides (`runtime.*` is not hashed: safe across a resume) |
| `--force` | redo the selected stages; with `train` the old run directory is moved to `artifacts/phase4/_superseded/<time>/` (never deleted) |
| `--break-lock` | remove a `pipeline.lock` left by a crash (only when no other run is active) |

A changed config, manifest or class list makes training refuse to resume, printing the
difference. `--force` starts over.

## What is NOT verified

Everything that needs the real data or a GPU: G0-G6 above, real throughput (CPU numbers
from the smoke test say nothing about the A4000), bf16/cudnn behaviour, Windows file
locking under Defender, all accuracy and spotting numbers. The AV-HuBERT port matches
fairseq's naming and the published size (324.6 M parameters for Large). Its numerical
parity on the official weights is only established by G4. Spotting numbers on the `auto` GT
are provisional; `test_gt_verified.csv` exists since 2026-12-24 (`--gt verified`).

**Reading `verified` localisation.** Whisper times run about 3.5 frames early, and the
training windows are centred on them. Against the corrected spans even a perfect copy of the
Whisper spans reaches IoU 0.5 on only 39.5 % of the verified occurrences (82.5 % after a
3.5-frame shift). Eval on a verified GT therefore also reports `whisper_time`
(`map@0.5_whisper_time` in the report): the same detections, with the corrected spans moved
back by `spot.whisper_lead_frames`.

## Deviations and notes

Recorded in `plans/PHASE4_PLAN.md` (section "Deviations"):

- **AVKT.** The paper's method differs from plan §4.2. The plan's design is the default
  (`model.head = "class_queries"`); the paper's CLS-token classifier is
  `model.head = "cls_token"`.
- **SwinLip stem.** It has no max-pool (88 → 44 → 2x2 patch-embed → 22x22 tokens). That is
  the only reading of the plan's sizes that works.
- **AV-HuBERT AV training.** It uses CE on the fused output only: AV-HuBERT is early-fusion
  and has no branches. A dropped modality's features are zeros, as in AV-HuBERT itself.
- **Small eval pools.** A random ranking scores above prevalence on pools this small, and
  higher still with the length bias (positives are longer). So spotting AP is reported
  against the random-score null as `(AP - AP_null) / (1 - AP_null)`, next to
  `(AP - prevalence) / (1 - prevalence)`.
- **Not built** (optional plan step 9, only on request after G3): AVKT stage A2 and
  `tools/make_sentence_train.py`, the literal `boundary_pad` context arm,
  `tools/repack_crops.py` (only if G1 fails), VTP pooling.
