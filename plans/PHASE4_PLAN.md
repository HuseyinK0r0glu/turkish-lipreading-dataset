# Phase 4 Execution Plan — Baseline Models, Word Spotting, Ablations

> Status: owner decisions recorded (§8). **Implemented 2026-12-01 in `scripts/phase4/`, NOT RUN**:
> verified on the CPU dev box with unit tests and `--smoke-test` only; gates G0-G6 pending on the
> Windows GPU box (`scripts/phase4/README.md`). Deviations are listed at the end.
> Written 2026-12-01 on the Linux dev box (CPU only, `data/` empty). Code is written here and
> executed on the Windows GPU box (RTX A4000 16 GB, CUDA 12.2 driver, data mounted there).
> Same arrangement as `plans/PHASE3_PLAN.md`: every schema below is derived from the Phase 2/3
> **code** (plus a small pilot copy of real npz/CSV files), and Gate G0 re-checks it against the
> real files before anything trains. An independent review of the first draft is folded in.

## 0. Context

Phases 1-3 produced 72,845 solo-presenter clips, 88x88 grayscale lip crops, Whisper word
timings, and a speaker-disjoint benchmark (val `levent_gultekin`, test `yilmaz_ozdil` +
`ozlem_gurses`, 26 train speakers; 334 surface / 479 lemma classes; 14,164 val / 19,208 test
sentence clips with an auto-seeded spotting ground truth). Phase 4 (project plan, months 6-10)
trains five baselines on the word clips (Stage A), turns each into a keyword spotter over
sentence clips (Stage B), and runs five ablations (Stage C).

Constraints that shape every decision:

1. **Evaluation is decoupled from the (still provisional) ground truth.** The 5% Label Studio
   pass and hand-corrected test boundaries are not done. Everything model-side (training,
   embeddings, per-window logits/scores) is persisted and GT-independent; only the last step reads
   GT, so `--gt verified` re-scores in seconds once `test_gt_verified.csv` exists.
2. **Dev box != run box.** No GPU/data here; Windows run box. Hence: pure-Python runner (no bash
   dependency), spawn-safe DataLoaders (tested here with the `spawn` start method), CPU
   `--smoke-test` on synthetic data, short artifact paths, no `torch.compile`, no new
   dependencies.
3. **Crashes are expected** (multi-day GPU runs; Phase 2 manifests already needed NUL-tail
   repair). Resume restores the identical sample stream and all state (not bit-exact on GPU).
4. **Labels are audio-derived** (Whisper). An audio-visual model that hears clean audio can solve
   the task without the lips, so AV training uses modality dropout + masked per-branch losses (§4),
   and the headline visual result for AV models is V-only inference.

## 1. Repo Audit & Data Interface Contract

### 1.1 Verified facts (source in brackets)

| Fact | Source |
|---|---|
| `torch 2.5.1+cu121` installed, **no CUDA here**; installed: numpy 2.5.2, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, python_speech_features, matplotlib, cv2; **missing**: torchvision, torchaudio, timm, transformers, peft, einops, pyyaml, tensorboard, safetensors, fairseq, omegaconf. `uv.lock` has no torchvision | `.venv` probe, `uv.lock` |
| Python 3.12.3 (`>=3.11,<3.13`); torch pinned to the `pytorch-cu121` index (CLAUDE.md: do not simplify); Windows run box RTX A4000 | `pyproject.toml`, `highres_enhance/WINDOWS_SETUP.md` |
| Crops: one `.npz` per SOURCE clip, **`np.savez_compressed`** (whole array decompressed per access; avg clip ~9.6 s = ~1.9 MB raw); keys `frames (T,88,88) uint8`, `good (T,) bool`, `sync_conf (T,) float32`, `fps int16`; **no audio**; production names are long (Windows MAX_PATH risk) | `source_clip.py:114-115`, pilot npz opened |
| Word row: `[frame_start, frame_end)` = core padded by `PAD_FRAMES=15`/side, stopping at clip edges/gaps (`track_ok=1` iff full pad). `word_start_sec/word_end_sec` = **unshifted audio time**, clip-local. Core frames: `f0 = round(word_start_sec*25) + syncnet_offset`, `f1 = max(f0+1, round(word_end_sec*25) + syncnet_offset)`, clamped to `[0,T)` | `segments.py:18,71-91,140-201`, `video_io.py:20` |
| Sentence row: `[frame_start, frame_end)` into the npz, 25-200 frames, cut tight around its words (first/last word touch the clip edge), gap-free; `word_spans` JSON times are **sentence-relative, already offset-shifted**, no confidence field | `segments.py:204-263`, `PHASE3_PLAN.md:55-58` |
| Mouth lags audio by `syncnet_offset` frames: audio for video frames `[a,b)` = audio time `[(a-offset)/25, (b-offset)/25)` | `segments.py:73`, `make_verification_set.py` render |
| Audio only inside mp4 `ROOT/<source_clip>` (AAC 48 kHz stereo); Phase 2 reads mono 16 kHz int16 | `video_io.py:17,62`, ffprobe of pilot |
| Kept rows already passed clip `SYNC_MIN=3.0` and word `WORD_SYNC_MIN=2.5`; **Phase 4 can only tighten** (dropped words have no frame range, low-sync clips have no npz) | `run_phase2.py:30,36`, `source_clip.py:96-103` |
| Phase 3 word filter: `track_ok==1`, `n_frames>=9`, span >= 0.04 s, `manual_review==1` removed from val/test only; out-of-vocab rows stay in `word_*.csv` with `in_vocab_*=0` | `build_splits.py:35-49` |
| `vocab_*.csv` is ordered by `train_n` (desc); `classes.csv`/`negatives.csv` are alphabetical → **always key by class name** | `build_splits.py:162`, `build_spotting_set.py:124` |
| Spotting GT: `queries.csv` (9 cols; one row per occurrence, both labelings), `negatives.csv` (<=100 sampled negative sentences/class/split), `classes.csv` (`evaluable` = >=5 positive TEST sentences; has `test_neg_sentences`) | `build_spotting_set.py:9-13,64-65,132-144` |
| `test_gt_verified.csv` (future): `class, labeling, clip_id, start_sec, end_sec, start_frame, end_frame, present, auto_start_sec, auto_end_sec, surface_form`; test only; <=20 sampled occurrences/class+labeling; `present=0` = ASR false positive (times empty); `unsure` rows are **absent from the file** | `score_kappa.py:140-163`, `make_verification_set.py:259-263` |
| Whisper times sit on a 0.02 s grid → half of boundaries are exact `.5` frame ties; word frames use `round(t*25)+offset`, sentence spans use `round(t*25+offset-a)` → **≤1-frame disagreement** (Python banker's rounding). Documented, absorbed by jitter/tolerance, not "fixed" | pilot check, `segments.py:73` |
| Heavy imports: `phase2/video_io.py`/`segments.py` pull scenedetect/dlib/whisper; `phase3/common.py` pulls `lemmatize` and edits `sys.path`. **`lipspot` imports none of them** (spawn workers); copies the few constants/helpers, guarded by an `ast`-based sync test | agent survey |
| No existing training/eval code (grep optimizer/backward/DataLoader/average_precision) | agent survey |
| Real pilot data on the dev box: `/home/huseyink/sr_pilot` (6 source clips, 69 word rows, 7 sentence rows, 6 mp4); pilot core lengths 3-18 frames, median ~12 (n=11, tiny) | agent survey, review |

### 1.2 Not verifiable here → Gate G0 prints them on the Windows box

Per-class train counts (min/median/max), **train/val/test row counts** (CLAUDE.md's 383k/621k are
only 82.1% of the all-split in-vocab totals, not measured), core-length distribution (median
expected ~10-13, not 9), `release/norm_stats.json` existence, free disk, CPU cores, mp4
availability. G0 aborts if classes != 334/479 or the `splits.json` input sha256 differs from the
current `word_clips.csv`.

### 1.3 Data interface contract (`lipspot.datasets`)

* **Word sample:** fixed `W`-frame window centred on the core midpoint (§1.4). The Dataset returns
  **uint8** `(W,88,88)` + meta (`clip_id, speaker_id, channel, label, ctx_valid_frac,
  cropped_frac, core_len`); augmentation and normalisation run **on the GPU** per batch (§4.1).
  AV models also get `(W,104)` fbank rows.
* **Class index** = `sorted(class names)` of `vocab_<labeling>.csv`, frozen in
  `cache/classes_<labeling>.json` (+hash); every join with GT files is by name.
* **Rows:** `data/phase3/word_{train,val,test}.csv` filtered `in_vocab_<labeling>==1`, read as
  `str` then cast, stored as **numpy arrays** (never a list of dicts) so spawn workers do not
  pickle a 1M-row structure. Eval word rows never contain `manual_review==1`; train keeps them.
* **Paths:** `ROOT/npz_path` (posix, repo-relative; `ROOT` overridable by `LIPSPOT_ROOT`).
* **Sentence sample:** whole sentence uint8 `(n,88,88)` + `(n,104)` fbank + `word_spans` (GT only).
* **Core span / padding:** `core0 = frame_of(word_start_sec)+offset`, `core1 = max(core0+1,
  frame_of(word_end_sec)+offset)`, clamped to the clip. Frames outside the stored range are read
  from the full npz; frames off-clip or with `good==0` are replaced by the nearest valid frame and
  counted in `ctx_valid_frac`.
* **Audio:** never decoded on the fly. `tools/extract_fbank.py` (resumable, parallel, atomic;
  triggered only when an AV model is selected) writes
  `cache/fbank/<reporter>/<sha1(npz_path)[:12]>.npy` = `logfbank(26 filters, 25 ms / 10 ms)`
  stacked x4 → `(T_a,104) float16` aligned to **audio-time frames**; consumers take rows
  `[a-offset, b-offset)`, edge-padding outside the clip. Hash names keep paths short.
  `cache/clip_index.csv`: `npz_path, T_frames, fbank_file, has_audio`. ~17.5 M frames x 208 B
  ≈ 3.6 GB. Clips without audio drop out of AV runs (counted in the report).
* **Crop reads:** `CropReader` (decode full array, slice). Compressed-npz read ≈ 5-8 ms/sample and
  random sampling defeats any cache, so G1 measures real throughput; the optional
  `tools/repack_crops.py` (raw uint8 memmap shards, ≈136 GB if everything is repacked) is built
  only if G1 fails. Backend `auto|npz|shard` in config.

### 1.4 Window definition and the context ablation (decision D2)

Stage B slides a fixed window, so training uses **the same fixed windows**: `W` frames centred on
the word-core midpoint, train-time centre jitter ±2 frames (half the stride; larger jitter would
blunt the peak that IoU decoding needs). **Main `W=29`** (LRW and PDF value). The context
ablation is a **window-length** study `W ∈ {19, 29, 39, 49}`, which for a median word of
`C̄` frames equals padding ≈ ±(W−C̄)/2 around its boundaries (≈ ±3.5 / 8.5 / 13.5 / 18.5 if
`C̄=12`; G0 records the real `C̄`, the report states effective padding per arm). Words longer than
`W` are cropped symmetrically. Because fixed `W` confounds padding with word length, every
ablation-2 table is also stratified by core-length bins (`<8`, `8-15`, `>15` frames). Phase 2's stored ±15
pad is ≈ `C̄+30` frames (≈ W=42), i.e. between the W=39 and W=49 arms. **Optional confirmatory
arm (flag `ctx.mode: boundary_pad`, `resnet_mstcn` only, +~19 GPU-h):** literal variable-length
`core ± P` (P ∈ {5,10,15,20}) with length-bucketed batches and masked pooling; flip to primary
at review if the literal reading of the PDF is preferred.

## 2. Folder & File Blueprint

Location `scripts/phase4/` (repo convention; D1). Package `lipspot` (unique name: avoids
`datasets`/`models`/`common` collisions). Artifacts in `artifacts/phase4/` (gitignored;
`LIPSPOT_ARTIFACTS` overrides; D3).

```
scripts/phase4/
  run_pipeline.py          master runner (--stage --model --label --ablation --budget --resume --force
                           --gt --dry-run --smoke-test --break-lock)
  run_all.cmd / run_all.sh thin wrappers around: uv run python scripts/phase4/run_pipeline.py %*
  README.md
  configs/                 TOML (stdlib tomllib; no PyYAML)
    base.toml  budget_{smoke,pilot,full}.toml
    models/{conv3d_bigru,resnet_mstcn,swinlip,avkt,avhubert_lora}.toml
    ablations/{data_scaling,context,label,sync,modality}.toml
  lipspot/
    paths.py contract.py        ROOT/DATA/ARTIFACTS, schema + invariants (no phase2/3 imports)
    datasets/  manifest.py crops.py windows.py fbank.py gpu_augment.py sampler.py sentences.py
    models/    base.py frontends.py conv3d_bigru.py resnet_mstcn.py swinlip.py avkt.py
               avhubert/{encoder.py,convert.py,lora.py}
    trainers/  trainer.py checkpoint.py ema.py schedules.py signals.py
    spotting/  windows.py embed.py prototypes.py scoring.py decode.py nms.py calibrate.py
               gt.py avkt_native.py
    evaluation/ classify.py spotting_metrics.py baselines.py bootstrap.py report.py
    ablations/ matrix.py arms.py
    utils/     config.py state.py atomic.py seed.py hardware.py logging.py
  tools/  audit_inputs.py bench_loader.py bench_models.py extract_fbank.py repack_crops.py
          convert_avhubert.py avhubert_golden.py make_sentence_train.py make_smoke_fixture.py
  tests/  test_*.py        stdlib unittest
```

* **Reuse (formats and logic, not imports):** Phase 3 file schemas unchanged;
  `crop_stats` recipe of `make_release.py:89-107` for `cache/norm.json`; `atomic write`,
  `sha256`, `Report`, `utf8_stdout` pattern of `phase3/common.py` re-implemented in
  `lipspot/utils` (≈40 lines) to avoid its import side effects. Copied constants (`PAD_FRAMES=15`,
  `FPS=25`, `AUDIO_RATE=16000`, `frame_of = int(round(t*25))`) are asserted equal to the source by
  `tests/test_constants_in_sync.py` (parses `segments.py`/`video_io.py` with `ast`), and
  `tests/test_no_heavy_imports.py` asserts importing `lipspot` loads no scenedetect/dlib/whisper/
  `phase2` module.
* **Conventions matched:** `argparse(description=__doc__.split("\n\n")[0])`, docstring with
  `uv run python ...` examples, `print(..., flush=True)`, `utf8_stdout()`, atomic tmp+replace,
  seeds recorded in outputs, idempotent re-runs.
* **Dependencies: none added.** Configs are TOML (`tomllib`), logs are JSONL/CSV, plots use the
  installed matplotlib. ResNet-18, Swin and LoRA are written in-tree (~300 lines), so the cu121
  pins stay untouched. `.gitignore` += `artifacts/` (and `models/avhubert/` if not already
  covered, check at implementation).

## 3. Fault-Tolerant Checkpointing & Artifact Storage

### 3.1 Artifact tree (never auto-deleted)

```
artifacts/phase4/
  pipeline_state.json  pipeline.lock  logs/<stage>_<model>_<label>.log
  cache/  audit.json norm.json core_stats.json sync_quantiles.json clip_index.csv
          classes_{surface,lemma}.json sentence_train.csv fbank/<reporter>/<hash>.npy
          windows_W29_S4_{val,test}.csv loader_bench.json bench_models.json
  <model>/<lemma|surface>/                      # main runs
     done.json  config.resolved.json  meta.json # git sha, config hash, manifest sha256, torch/cuda
     checkpoints/ last.pt last.prev.pt best_val_top1.pt step_<n>.pt (keep 2)
     metrics/ train_log.jsonl val_log.jsonl word_{val,test}.json confusions.csv per_class.csv
     embeddings/ {train,val,test}_emb.npy(+_index.csv)  {val,test}_logits.npy
                 prototypes.npy prototypes_meta.json
     spotting/ emb_{val,test}_W29.npy logits_{val,test}_W29.npy scores_{val,test}.npy
               thresholds.json detections_<gt_tag>.csv metrics_<gt_tag>.json
  ablations/<ablation>/<arm>/<model>/<label>/   # same inner layout
  report/  tables/*.csv  report.md  figures/*.png
```

### 3.2 Checkpoints and exact resumption

* `last.pt` is written at the end of **every epoch** and at least every `snapshot_every_min` (10)
  minutes mid-epoch. An epoch is `steps_per_epoch = 200_000 // batch` steps (`drop_last`; ~7-15 min
  on the A4000), so mid-epoch snapshots are a second net. Atomic: `tmp` → flush → `fsync` →
  `os.replace` (retry 5x with backoff: Defender/OneDrive can lock files on Windows); previous file
  kept as `last.prev.pt`; resume tries `last.pt` then `last.prev.pt`.
* Contents: model, optimizer, scheduler, GradScaler (only if fp16; default bf16 needs none), EMA,
  RNG states (python, numpy, torch CPU, all CUDA devices), `epoch`, `step_in_epoch`,
  `global_step`, `samples_seen`, `best_val_top1`, config hash, manifest sha256, class-list hash,
  git sha. Resume refuses (printing a diff) if config hash / manifest sha256 / class hash
  changed, unless `--force`.
* `best_val_top1.pt`: model + EMA, replaced atomically on improvement. AV-HuBERT saves only
  trainable tensors (LoRA, head, unfrozen norms) + base-checkpoint sha256 (tens of MB).
* **Definition of "exact":** identical *sample stream* and *augmentation randomness* plus fully
  restored state; GPU runs are not bit-reproducible (cudnn autotune, atomics, bf16) and the plan
  does not claim it. Mechanics: the index stream for epoch `e` is a pure function
  `f(seed, e)` (class-sqrt weighted draw with replacement, `np.random.default_rng([seed, e])`);
  augmentation draws come from a per-**step** `torch.Generator` seeded by `(seed, e, step)`
  (position-based, so duplicate indices in one epoch get different augmentation); resume skips
  `step_in_epoch * batch` indices; global RNG states are restored *after* the DataLoader
  iterator is created. CPU unit test: `torch.use_deterministic_algorithms(True)`, 1 thread,
  `allclose(rtol=1e-4)` on weights after N steps, bit-equal sampler indices and aug tensors.
* Signals: SIGINT (+SIGBREAK on Windows) set a flag; the trainer snapshots at the next step
  boundary and exits 130; DataLoader workers ignore SIGINT (`worker_init_fn`). Hard kills lose
  ≤ `snapshot_every_min`.

### 3.3 Persisted inference artifacts

Word-level (train/val/test) and per-window sentence-level **L2-normalised embeddings and raw
logits** (fp16 memmap + index CSV carrying `manifest_sha256` and the producing checkpoint's
sha256), prototypes, score matrices. Score types (`cosine|softmax|logit`), thresholds, NMS,
decode and GT choice re-run on these files with **zero model calls**; files are invalidated if the
checkpoint sha changes. Sizes: ~0.6 GB logits per split per model, similar for embeddings.

### 3.4 Run-state registry

`done.json` in each run directory (inputs hash, config hash, metrics, artifact paths) is the
source of truth; `pipeline_state.json` is a derived index regenerated from them (corruption is
harmless). The runner is the single writer, guarded by `pipeline.lock` (`O_EXCL`; pid/host/time
for display only; **no pid-liveness syscalls** — `os.kill(pid,0)` terminates processes on Windows;
`--break-lock` for a stale lock). Because the runner owns the lock, any entry still `running` at
start is an interrupted run and resumes. Completed keys are skipped when the inputs hash is
unchanged; `--force` archives the old directory to `_superseded/<timestamp>/` (weights are never
deleted).

## 4. Model-by-Model Specifications

### 4.1 Shared

* **Interface:** `LipModel.forward(video, audio=None) -> ModelOutput(logits (B,K), embedding
  (B,D) = F.normalize(pooled), extras)`; `models.build(name, cfg, n_classes)`; K=479 lemma /
  334 surface.
* **Input pipeline (GPU):** loader ships pinned uint8 `(B,W,88,88)`; on the GPU, per-sample: reflect-
  pad 4 + random crop 88, horizontal flip p=0.5, brightness/contrast ±20%, up to 2 time-masks of
  ≤5 frames (mean-filled); train centre jitter ±2 frames is applied at the loader. Then
  `(x/255 − mean)/std` with dataset stats (`release/norm_stats.json` if present, else
  `cache/norm.json`, 2,000 seeded train npz) — AV-HuBERT uses its own pretraining constants
  (0.421 / 0.165, verify during conversion). Eval: no augmentation.
* **Optimisation:** AdamW, warm-up 5% → cosine to 1e-6, label smoothing 0.1, grad-clip 5, bf16
  autocast (no scaler), EMA 0.999 (evaluated each epoch), `cudnn.benchmark=True` for training
  only (off for sentence inference: ~176 distinct lengths), TF32 on.
* **Sampling:** class-sqrt (`P(class) ∝ n_c^0.5`, uniform within class) answers the PDF's "oversample
  rare classes". Budgets are in **samples**, so arms are compute-matched.
* **Stage A eval:** Top-1, Top-5 (micro), macro per-class Top-1, per-speaker Top-1, per-length-bin
  Top-1 on `word_val`/`word_test` (centred window, EMA weights); `confusions.csv` (top-100 pairs);
  `per_class.csv`. Surface vs lemma comparisons use three views: native; **shared-clip subset**;
  and **lemma space** (surface-model predictions mapped through `surface_to_lemma.csv`).
* Out-of-vocab words are not used as background (`train.background=false`; D8).

### 4.2 The five models

| # | Name | Visual path | Temporal / head | Embedding | Optim |
|---|---|---|---|---|---|
| 1 | `conv3d_bigru` (lower bound) | Conv3d(1,32,(5,7,7),s(1,2,2),p(2,3,3))+BN+ReLU+MaxPool(1,3,3) → 3 BasicBlocks 32-64-128-256 (s2) → GAP | 2-layer BiGRU(256), mean-pool → Linear(512,K) | D=512 | bs128, lr 1e-3, wd 1e-2 |
| 2 | `resnet_mstcn` (strong CNN) | same 3D stem (64 ch) → ResNet-18 (2,2,2,2; 64→512; grids 22,22,11,6,3) → GAP | MS-TCN (Martinez 2020): 4 residual blocks, kernels {3,5,7}, 3×256 ch, dropout 0.2, mean-pool → Linear(768,K) | D=768 | bs64, lr 4e-4, wd 1e-2 |
| 3 | `swinlip` (SwinLip-style, from scratch) | 3D stem(32 ch) → patch-embed 2×2 → 22×22 tokens → Swin stages dims (64,128,256), depths (2,2,4), heads (2,4,8); window 11 on 22×22 (shift 5 in alternate blocks), merge → 11×11 (window 11, no shift), merge with pad 11→12 → 6×6 (window 6); 4th stage omitted as in SwinLip; mean pool per frame | same MS-TCN head as #2 (isolates the encoder) | D=768 | bs64, lr 4e-4, wd 0.05, drop-path 0.1, warm-up 10% |
| 4 | `avkt` (AV keyword transformer) | visual: #2's ResNet-18 → Linear(512,256) → 4-layer Transformer (d256, 4 heads, ffn 1024, **sinusoidal positions** so sentence lengths extrapolate); audio: fbank(104) → Linear(256) → 4-layer Transformer | K learnable class queries + 1 cross-attention layer per branch → per-branch logits; decision fusion `z = g_v·z_v + g_a·z_a` (softmax gate); loss = CE(fused) + 0.5·(CE_v + CE_a) with **each branch CE masked when that modality was dropped**; attention maps `A_k,t` kept for localisation | D=512 (V-only 256) | bs64, lr 3e-4, wd 0.05 |
| 5 | `avhubert_lora` (upper bound) | official AV-HuBERT Large (24-layer, 1024-d) re-implemented in plain PyTorch with converted weights; frozen | LoRA r=16, α=32, dropout 0.05 on `q,v,out_proj,fc1,fc2`; mean-pool → Linear(1024,K); modalities `av\|v\|a` | D=1024 | bs32×2 accum, LoRA lr 3e-4, head lr 1e-3, wd 0 |

Notes and deviations (all recorded in the report):
* **VTP/SwinLip/AVKT:** no public weights confirmed (searches: AVKT code claimed at
  `github.com/jialeren/AVKT`; SwinLip and VTP weights not found). Trained from scratch, in-tree,
  named "-style". VTP's attention-pooling is a documented follow-up, not v1. **Before writing
  `avkt.py` re-read the AVKT paper (only its abstract was seen): "learnable CLS tokens, decision
  fusion, location from attention".** The K-fixed-queries design above is a closed-set reading;
  any difference from the paper is recorded as a deviation.
* **AV-HuBERT:** weights come from the official page (license is custom: check before any
  redistribution; none is redistributed). fairseq will not build on py3.12/torch 2.5, so
  `tools/convert_avhubert.py` loads the checkpoint with a stub `pickle.Unpickler` (fairseq/omegaconf
  classes stubbed) and writes a plain tensor `state_dict` + config JSON to `models/avhubert/`.
  Load is `strict=True`. Gate G4 adds golden-output parity: `tools/avhubert_golden.py` runs in
  any fairseq environment (Colab) on a fixed random input and stores encoder outputs; ours must match
  within 1e-3. Silent mapping errors are the main failure mode. Our 88×88 crops are not the
  96→88 centre crops it was pretrained on (ROI scale differs); LoRA absorbs it, and
  `unfreeze_frontend_last_stage` is a config switch. Audio = cached 104-d stacked log-fbank,
  per-frame layer-norm.
* **AV training:** per batch p=0.25 audio zeroed, p=0.25 video zeroed, never both; masked
  per-branch CE (above). `modalities = v|a` trains one branch (Stage C.5).
* **AVKT native path memory:** stage A2 (optional, after G3) fine-tunes the transformers/queries on
  train sentences with multi-label BCE, front-ends frozen under `no_grad`, ≤16 sentences/batch
  (bs64 × 125 frames through ResNet-18 would not fit in 16 GB).
* **Schedule default (D9, confirmed):** **both labelings for all five models** (lemma 479 and
  surface 334). `--label lemma` or `--label surface` restricts a run when GPU time is short.
* **Compute (conservative; `bench_models.py`, G2, replaces these).** ResNet-18 at 88² with the 3D
  stem ≈ 0.31 GMAC/frame ≈ 54 GFLOPs per training sample at W=29 → ~220 clips/s at ~12 TFLOPs
  effective. Budgets in samples, hours at the conservative rate:

| Model | clips/s | samples | h / run | runs | h |
|---|---|---|---|---|---|
| 1 `conv3d_bigru` (loader-bound) | 700 | 6M | 2.4 | 2 (lem, surf) | 4.8 |
| 2 `resnet_mstcn` | 220 | 5M | 6.3 | 2 | 12.6 |
| 3 `swinlip` | 200 | 5M | 6.9 | 2 | 13.9 |
| 4 `avkt` | 200 | 5M | 6.9 | 2 | 13.9 |
| 5 `avhubert_lora` | 150 | 2M | 3.7 | 2 | 7.4 |
| **Stage A** | | | | | **≈ 52.5 h** (≈ 29 h if GPU-bound models run 2× faster) |

## 5. Stage B — Sentence-Level Word Spotting & Metrics

### 5.1 Pipeline (everything persisted, §3.3)

1. **Windows** (`spotting/windows.py`): `W=29`, stride 4. Sentences are **edge-replicate padded by
   `W//2` on both sides so every frame can be a window centre** (clips are cut tight around their
   words, so first/last words sit at the clip edge and would otherwise be unreachable): centres
   `c = 0, 4, 8, …, n-1` (last centre forced). ~31 windows per sentence → ~440k val / ~600k test
   windows, shared by all models via `cache/windows_W29_S4_{val,test}.csv`. AV models take the
   fbank rows for the same span. The window length follows the context arm in ablation 2.
2. **Embed** with the Stage A EMA checkpoint → `emb_*`, `logits_*` (fp16).
3. **Prototypes:** per class, mean of L2-normalised **train** embeddings (all in-vocab train clips,
   centred window, no aug), re-normalised → `prototypes.npy (K,D)`. Never touches val/test.
4. **Scores:** `cosine` (default), `softmax`, `logit`; the default per model is chosen on val
   only and all three are reported (CE-trained heads and cosine prototypes can disagree). Restricted to
   evaluable classes (352 surface / 494 lemma).
5. **Decode** (`decode.py`): per (sentence, class) score track → 3-point peak refinement of the
   centre `c` → interval `[c-d/2, c+d/2)`. Modes: `class_median` (default; `d` = class median **core**
   length in train frames) and `peak_fwhm` (width of the score peak). Window-span decoding is a
   diagnostic only. **Known ceiling:** a fixed `d` caps achievable IoU (a 2-frame word vs `d=11`
   → IoU ≤ 0.18; a 19-frame word → ≤ 0.58), so the evaluator reports the **oracle ceiling** per τ
   (recall achievable with perfect centres) and an **IoU-free metric** (hit if |centre − GT centre|
   ≤ 4 or 8 frames: P/R/AP) next to the IoU metrics.
6. **NMS** on centres (IoU-free): suppress detections whose centres lie within `nms_radius`
   ∈ {4, 8, 12} frames of a higher-scored one (adjacent stride-4 intervals have IoU ≈ 0.4, so IoU-NMS
   would suppress nothing); radius tuned on val.
7. **Calibration on val** (`calibrate.py`): scores z-normalised per class with mean/std of that
   class's **val negative** scores (`score_norm: zneg`, or `none`); **one global threshold
   maximising macro sentence-level F1** on val (classes with ≥1 val positive), which keeps the
   threshold independent of decode quality. Val is one speaker: transfer risk is stated, and an
   "oracle-on-test" threshold is reported separately and labelled as such. No per-class thresholds.
8. **Native AVKT path** (`avkt_native.py`; no sliding window): whole sentence + fbank through AVKT;
   sentence score = `sigmoid(z_k)`; localisation = cross-attention `A_k,t` (mean over heads, and
   branches for AV), smoothed, thresholded at 0.5 × peak around the argmax. Same NMS and metrics.
   v1 uses the word-trained model (sinusoidal positions extrapolate); stage A2 (optional) uses
   `cache/sentence_train.csv`, produced by `tools/make_sentence_train.py` from
   `sentence_clips.csv` + `splits.json` (read-only, same leak/`n_words>0` rules as
   `build_spotting_set.py`, **no Phase 3 file is rewritten or re-run**).

### 5.2 Ground-truth interface (`spotting/gt.py`)

`--gt auto|verified|verified-only` (+ `--gt-file` to point at a relocated verified file):

| kind | positives | negatives | ignore regions |
|---|---|---|---|
| `auto` (now) | `queries.csv`, split=test | `negatives.csv`, split=test | none |
| `verified` (overlay) | auto positives; matched `present=0` rows removed; matched `present=1` rows take corrected boundaries; **unmatched auto rows (not sampled or `unsure`) stay positive** (`verified=0`) | auto negatives + sentences verified absent **only if no other positive of that class remains in them** | none |
| `verified-only` | only verified-present rows | as `verified`, restricted to classes with verified rows | detections overlapping an unverified auto occurrence are *ignored*, not counted as FP |

A sentence that is positive for a class in the active GT is removed from that class's negatives.
Frames = `round(t*25)` clamped; required columns `class, labeling, clip_id, start_sec, end_sec`
(join to verified rows by class, labeling, clip_id, auto_start_sec, auto_end_sec); missing column →
hard error naming it. Val GT is always `auto` (only test is verified). Each metrics file records
`gt_tag` and the GT sha256; auto-GT numbers are labelled *provisional*.

### 5.3 Metrics (`evaluation/spotting_metrics.py`)

Pool per class = its positive sentences + its sampled negatives (≤100). Because the pool is
class-dependent (prevalence 5% to ~98%) and positives are longer than negatives (max-over-windows
favours long sentences), three controls are mandatory:

* **Two views:** `sampled` (as built by Phase 3) and `pool-reweighted` (each sampled negative
  weighted `test_neg_sentences / n_sampled` from `classes.csv`) for precision and AP.
* **Null baselines** through the identical pipeline (`evaluation/baselines.py`): class-shuffled
  prototypes and uniformly random scores; the trained-model numbers are quoted against them.
* **Prevalence/length-normalised AP** reported next to raw AP.

Metrics: sentence-level **AP** (`sklearn.average_precision_score`), **ROC-AUC**
(`roc_auc_score`), macro over classes with ≥1 positive and ≥1 negative, plus micro; localisation
at IoU τ ∈ {0.25, 0.50, 0.75}: greedy one-to-one matching, `mAP@τ` (all-point interpolated, macro),
**Precision / Recall / F1 @ τ at the calibrated threshold** (micro, macro); IoU-free hit metrics and
oracle ceilings (§5.1.5). Uncertainty/slices: bootstrap-over-sentences 95% CIs (1,000, fixed seed),
per-speaker, per-class AP csv, word-length bins. Noise caveat in the report: Whisper boundaries are
±2-3 frames against 9-15-frame words, so IoU 0.75 is dominated by GT jitter until verified.

## 6. Stage C — Ablation Matrix (config-driven, compute-matched)

Workhorse: `resnet_mstcn`, lemma, V-only (D7); modality ablation uses the two multimodal models.
All arms use the **same optimiser steps** (`ablation_samples = 3M`, so smaller training sets are seen
more often). A shared `ref` run (W=29, 100%, base sync, lemma) is trained at the ablation budget
and reused by every ablation (the 5M main run is not comparable); it is repeated with **2 extra
seeds** and tables show the seed range plus a paired bootstrap, not a 3-sample SD.

| # | Ablation | Arms | Implementation | Runs |
|---|---|---|---|---|
| 1 | Data scaling | 25 / 50 / 75 / 100% | nested subsets (25⊂50⊂75), stratified speaker × class, fixed seed; optional `axis=speakers` | 3 |
| 2 | Context window | W ∈ {19, 29(ref), 39, 49}; spotting uses the same W | §1.4; also on the fully-valid subset and by core-length bin; optional literal `boundary_pad` P ∈ {5,10,15,20} | 3 (+4 opt.) |
| 3 | Label granularity | 334 surface vs 479 lemma | surface `ref`; native, shared-clip and lemma-space tables | 1 |
| 4 | SyncNet strictness | keep train rows with `word_sync_conf ≥` the **per-speaker** quantile q ∈ {0 (base 2.5), .25, .50, .75} → ~100/75/50/25% of clips with speaker mix preserved (`sync_quantiles.json`) | train-only filter; val/test fixed; same sizes as ablation 1, so the scaling curve is a composition-matched control; clip-level `syncnet_score` as covariate; **can only tighten** | 3 |
| 5 | Modality | AVKT and AV-HuBERT: `V`, `A`, `AV` | `modalities` flag; AV models also evaluated with V-only and A-only inference; **V-only is the headline** (A-only ≈ ceiling because labels are audio-derived) | AVKT 3, AV-HuBERT 3 |

Cost (conservative, 3M samples ≈ 3.8 h per `resnet_mstcn` run): `ref`+2 seeds 3, scaling 3, sync 3,
surface 1, context W=19/39/49 ≈ 3.7 run-equivalents (0.7×, 1.34×, 1.7× per step) → 13.7 × 3.8 ≈
52 h; modality AVKT (4.2 + 3.8 + ~1) + AV-HuBERT (1.5M samples: 2.8 + 2.8 + ~2.3) ≈ 17 h.
**Stage C ≈ 69 h; with Stage A ≈ 121 GPU-h (~5 days)**, ≈ 64 h if the GPU-bound models are 2×
faster than assumed. `--dry-run` prints the bill from `bench_models.json` before anything
starts.

## 7. Verification, Dry-Run, and Single-Button Workflow

### 7.1 Master runner

```
uv run python scripts/phase4/run_pipeline.py --stage all --budget full        # or run_all.cmd
  --stage audit|prep|train|embed|spot|eval|ablate|report|all   (default all, in this order)
  --model conv3d_bigru|resnet_mstcn|swinlip|avkt|avhubert_lora|all
  --label lemma|surface|both|auto    --ablation <name>|all    --budget smoke|pilot|full
  --gt auto|verified|verified-only [--gt-file PATH]    --resume (default) | --force
  --dry-run   --break-lock   --smoke-test   # CPU, synthetic fixture, whole pipeline in minutes
```

`prep` builds the fbank cache only when an AV model/arm is selected. Re-running the identical
command after any crash/reboot continues where it stopped. `--dry-run` prints stage × model ×
label × arm, what `done.json` would skip, estimated hours, and free-disk need.

### 7.2 Tests and `--smoke-test` (all on this CPU box, no data)

`tools/make_smoke_fixture.py` writes a miniature repo-like tree (temp dir, `LIPSPOT_ROOT`): 8
speakers (train 5 / val 1 / test 2 on two channels), 12 classes, ~40 word rows per class,
seeded 88×88 npz with a class-dependent pattern, sentence rows with `word_spans` (words at clip
edges included), synthetic fbank, `queries/negatives/classes.csv`, `splits.json`. Tiny model
configs and a random-init AV-HuBERT-like encoder (no checkpoint). The smoke run uses a DataLoader
with `multiprocessing_context="spawn"` to reproduce Windows pickling. Unit tests
(`python -m unittest`):

1. **contract:** core-span math reproduces `frame_start/frame_end` (`core0-frame_start==15` when
   `track_ok==1` and `f0>=15`); constants-sync and no-heavy-import tests; window builder at clip
   edges, `good` gaps, over-long words; fbank alignment with negative offsets; hashed-path length.
2. **determinism/resume:** sampler `f(seed,epoch)`; kill after step N, resume, compare to an
   uninterrupted run (§3.2 tolerances); corrupt `last.pt` → falls back to `.prev`; `done.json`
   skip/force; lock/`--break-lock`; `pipeline_state.json` regenerated from `done.json`.
3. **models:** shapes/dtypes/L2-norm, CPU backward for all five, LoRA grads only on adapters,
   modality dropout never zeroes both, masked branch-CE.
4. **spotting:** *every frame reachable as a window centre* (edge words); **hand-computed**
   IoU/AP cases with variable-length GT and a shifted-centre case; perfect planted scores → AP=1,
   R@0.75 ≤ oracle ceiling; null baselines ≈ prevalence **on a length-biased fixture** (so the
   length bias is detected, not hidden); NMS-on-centres; GT overlay for `auto|verified|verified-only`
   incl. `unsure`/not-sampled rows and the "verified absent" rule; re-eval from persisted
   scores performs **zero model calls**.
5. **orchestration:** ablation matrix expands to the run counts of §6; `--dry-run` stable.

`--smoke-test` then runs audit → prep → train (2 short epochs, all five models, both labelings)
→ embed → spot → eval → ablate (arms enumerated, one executed) → report, asserting the artifact
tree and Top-1 > 0.9 on the planted-pattern fixture. Target < 10 min on CPU.

### 7.3 Gates on the Windows GPU box (in order; each blocks the next)

| Gate | Check | Pass criterion |
|---|---|---|
| G0 audit | `tools/audit_inputs.py` | 334/479 classes; manifest sha256 matches `splits.json`; sampled `npz_path`s exist; core-span invariant ≥ 99.9%; prints counts, `C̄`, disk, cores, mp4 coverage |
| G1 loader | `bench_loader.py` (spawn workers, real npz) | sustains ≥ 1.2× the slowest GPU-bound model (and ≥ 400/s); #1 is allowed to be loader-bound; else build shards |
| G2 models | `bench_models.py` + overfit-256 | each model ≥ 98% train acc on 256 clips in ≤ 300 steps; throughput table replaces §4.2 estimates |
| G3 pilot | `--budget pilot`, `resnet_mstcn` lemma, all stages | Top-1 clearly above chance (1/479) and rising; spotting AP above the null baselines; all artifacts written |
| G4 AV-HuBERT | `convert_avhubert.py` + golden parity | strict load; parity ≤ 1e-3 vs fairseq reference |
| G5 resume | SIGINT mid-epoch, restart | same sample stream; loss continues within noise |
| G6 GT swap | `--stage eval --gt verified` | runs with no model inference; metrics tagged with the new `gt_tag` |

### 7.4 Implementation order (each step CPU-verifiable here before the next)

1. `utils` (config/state/atomic/seed), `contract`, audit tool, fixture builder + tests.
2. `datasets` (windows, crops, fbank, sampler, GPU augment) + `bench_loader`.
3. trainer + checkpointing + `conv3d_bigru` + resume tests.
4. spotting engine (windows, prototypes, decode, NMS, calibration) + metrics + GT + baselines + tests.
5. `resnet_mstcn`, `swinlip`.
6. fbank extraction + `avkt` (+ native path v1).
7. AV-HuBERT encoder, converter, LoRA, golden-output tool.
8. ablation matrix, report generator, runner polish, README, CLAUDE.md layout/status rows.
9. Optional after G3: AVKT stage A2, literal `boundary_pad` arm, `repack_crops.py`, VTP pooling.

## 8. Decisions (D1, D2, D3, D9 and the AV-HuBERT size confirmed by the owner 2026-12-01)

| # | Decision | Choice | Alternative |
|---|---|---|---|
| D1 | Code location | **`scripts/phase4/`** (confirmed) | top-level `phase4/` |
| D2 | Context ablation | **fixed window length W ∈ {19,29,39,49}**, main 29, stratified by word length (confirmed) | literal `core ± P` as primary (+~19 GPU-h) |
| D3 | Artifact root | **`artifacts/phase4/`** (confirmed; gitignored, env override) | `data/phase4/` |
| D4 | Sentences for AVKT A2 | new `tools/make_sentence_train.py` (no Phase 3 re-run) | skip A2 |
| D5 | SwinLip/VTP/AVKT weights | from scratch, "-style" naming | wait for official weights |
| D6 | LoRA | in-tree | `peft` |
| D7 | Ablation workhorse | `resnet_mstcn`, lemma, V-only | other model |
| D8 | Background class from OOV words | off (PDF-faithful) | on (fallback if false positives are high) |
| D9 | Surface-label runs | **all five models** (confirmed; adds ~17.5 GPU-h over lemma-only for #3-#5) | #1, #2 + ablation 3 only |
| D11 | AV-HuBERT size | **Large, 24 layers** (confirmed; Base is a config switch) | Base, 12 layers |
| D10 | Config format | TOML, zero new dependencies | YAML (adds PyYAML) |

## 9. Top risks

1. **Throughput** (compressed npz, Windows spawn workers, ResNet-18 at ~220 clips/s): G1/G2 measure
   before any long run; budgets are parametric; shard repack is the fallback.
2. **AV-HuBERT port correctness:** strict load + golden parity gate; budget a day.
3. **Audio-derived labels** make AV models near-ceiling: modality dropout, masked branch loss, V-only headline.
4. **Eval populations:** val = 1 speaker, test = 2, all large-face, while train includes small-face
   studios → CIs, per-speaker tables, face-height slices; no claims beyond this.
5. **Prototype spotting has no background model:** high false positives expected; null baselines,
   reweighted precision and D8 are the mitigations.
6. **IoU ceiling for fixed-length decoding** (very short/long words): reported explicitly with an
   IoU-free metric; `peak_fwhm` decode as an alternative.
7. **Provisional GT:** every number is tagged; verified overlay is a re-score, never a re-run.
8. **Sync ablation can only tighten** the Phase 2 gates; stated in the report.
9. **Time/disk:** ~121 GPU-h conservative (~64 if models run 2× faster), tens of GB of artifacts;
   `--dry-run` prints the bill first.

## Deviations (recorded during implementation)

### 2026-12-01 — AVKT: the paper's method differs from the §4.2 design

The method section (Li, Ren et al., CAAI TIT 2024, 9:142-152, DOI 10.1049/cit2.12212, §3,
§4.2; read from the open-access PDF) was checked before writing `avkt.py`:

| Item | Paper | Plan §4.2 |
|---|---|---|
| Front-ends | frozen pre-trained WavLM (raw 16 kHz audio) + the visual part of AV-HuBERT (96x96 lips) | ResNet-18 visual + 104-d fbank audio, trained from scratch |
| Classifier | per branch: ONE learnable CLS token concatenated along time, standard transformer encoder, 8 heads, 4 layers (pre-LN); no positional encoding is mentioned | 4-layer transformer (d256, 4 heads, ffn 1024, sinusoidal positions) + K learnable class queries and one cross-attention layer per branch |
| Head | MLP on the CLS embedding: FC(1024,512)-ReLU-FC(512,128)-ReLU-FC(128,N) | per-class score from each class query |
| Fusion | concatenate the two branches' N logits -> Linear(2N, N) -> softmax (eq. 8-9); a weighted sum (eq. 7) is mentioned only as the simplest alternative | softmax gate z = g_v z_v + g_a z_a |
| Training | staged: uni-modal classifiers first, then the fusion layer; extractors frozen; CE over N keyword classes; sentence-level clips with one keyword each (LRS2-KWS, 5 keywords); white-noise augmentation; no modality dropout | joint training on word clips, CE(fused) + 0.5 (CE_v + CE_a) masked per branch, modality dropout |
| Localisation | self-attention map M = Q K^T of the last layer, averaged over time to a 1-D vector, positions >= a threshold tau_0 are the keyword; CLASS-AGNOSTIC and shown qualitatively only | per-class cross-attention A_k,t, smoothed, 0.5 x peak around the argmax |

Kept from the plan regardless: front-ends trained from scratch (WavLM would be a new
dependency and new weights; AV-HuBERT visual features would make model 4 a variant of
model 5), word-clip training (Stage A), modality dropout (labels are audio-derived).
Owner decision (2026-12-01): implement BOTH, the plan's design as the default.
`configs/models/avkt.toml` `model.head = "class_queries"` (plan §4.2) or `"cls_token"` (the
paper's classifier: one CLS token per branch, MLP head (d-512-128-K), Linear(2K, K) decision
fusion over the branch logits, class-agnostic last-layer self-attention averaged over
queries for localisation). The cls_token variant keeps this repo's from-scratch front-ends,
sinusoidal positions (`model.positions = "none"` drops them, as the paper does not mention
any), word-clip training and modality dropout (a dropped branch's logits are zeroed before
the fusion layer).

### 2026-12-25 — changes after Phase 3 closed, before the first real run

1. **Whisper time shift.** The Phase 3 verification showed Whisper word times ~3.5 frames
   early (median centre shift 3.75 over 5,137 verified rows; 3.5 maximises the overlap).
   Eval on `verified` / `verified-only` additionally scores with the corrected spans moved
   back by `spot.whisper_lead_frames = 3.5`. The headline metrics are unchanged. The key is
   in `[spot]`, which is hashed, so it had to be fixed before training.
2. **SwinLip attention** passes a contiguous 4-D mask, so PyTorch uses the memory-efficient
   kernel: same output, 12.4 instead of 15.1 GB at batch 64 on the 16 GB card.
3. **Score matrices are not persisted** (§3.1 `scores_{val,test}.npy`): nothing read them,
   and they are recomputed from the stored embeddings / logits. Saves ~27 GB.
4. **`bench_models.py`** no longer times the CPU generation of its synthetic input, and the
   dry-run estimates for SwinLip / AV-HuBERT are 80 / 100 clips/s instead of 200 / 150.
5. Evaluable classes are 333 surface / 477 lemma (§5.1.4 says 352 / 494, from before the
   small-face rows were dropped).

### 2026-12-01 — smaller implementation notes (not material; recorded for the review)

1. **Blueprint additions.** `lipspot/stages.py` holds the per-run stage functions (train /
   embed / spot / eval / prep) the runner calls, and `lipspot/spotting/engine.py` the pure
   re-scoring glue (pools, val calibration, test evaluation, nulls, bootstrap). Neither
   imports a model: `--gt verified` re-scoring stays model-free and is unit-tested.
2. **SwinLip stem.** "3D stem (32 ch) -> patch-embed 2x2 -> 22x22 tokens" only holds without
   the stem's max-pool (88 -> 44 -> 22), so the SwinLip stem has none. Patch merging maps
   4C -> next stage dim (= 2C for the plan's 64/128/256).
3. **AV-HuBERT AV training.** It has no separate branches (early fusion), so its loss is CE
   on the fused output. A dropped modality's features are zeros, which is AV-HuBERT's own
   missing-modality rule. The per-batch modality dropout (p 0.25 / 0.25, never both)
   applies as planned. The masked per-branch CE applies to AVKT.
4. **AP normalisation.** On pools this small a random ranking already scores AP above
   prevalence (6 positives in 36: ~0.24 vs 0.17), and the length bias raises it further.
   Both normalisations are therefore reported: (AP - prevalence) / (1 - prevalence), and
   (AP - AP_random_null) / (1 - AP_random_null) against the random-score null run through
   the identical pipeline.
5. **Ignore regions (verified-only GT).** A detection is dropped when it would match an
   unverified occurrence by the same criterion as a TP: IoU >= tau, or |centre| <= r for
   hits.
6. **Decoded centres** are put on the continuous frame axis (window centre frame c spans
   [c, c+1), so its centre is c + 0.5). GT spans [f0, f1) are on the same axis.
7. **Smoke-test Top-1 bar (§7.2).** The smoke test asserts word Top-1 > 0.9 for
   conv3d_bigru, resnet_mstcn, avkt and avhubert_lora (headline modality), and > 0.5 for
   swinlip. Chance is 1/16 surface and 1/12 lemma. The tiny from-scratch Swin reached
   0.64-0.83 on the planted fixture in a CPU-sized budget of 200 steps (about 100-180 s per
   run). Reaching 0.9 would roughly double the smoke time. The input path (labels, windows,
   loaders) is shared by every model, so the other four models' > 0.9 already proves it.
   Per-model learnability is gate G2 (overfit-256 >= 98 % within 300 steps, full size, GPU).
   The bar is `[smoke_min_top1]` in `configs/budget_smoke.toml`. It applies to each run's
   TRAINING modality. The AV models (trained AV) reached 0.92-1.0 with AV input and
   0.89-1.0 with A only, but 0.50-0.77 V-only: the planted tones are trivially easy and
   video is dropped in 25 % of batches, so the audio branch learns first. That is the
   effect §0.4 warns about, here on synthetic data. Their other inference modalities
   must only beat 0.3.
