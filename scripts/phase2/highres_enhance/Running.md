# Running the SR pilot

How to run the super-resolution pilot, on the Windows GPU machine (the real run) or on any
machine for a CPU smoke test. Installation (environments, weights, SeedVR2, FlashVSR) is in
[`WINDOWS_SETUP.md`](WINDOWS_SETUP.md); what the pilot measures is in [`README.md`](README.md).

Rules the code enforces whatever you type:

- `data\` is only read. Outputs go to `--out-root` (default `data\phase2_sr_test\`, the only
  folder allowed inside `data\`; any other folder inside the repo is refused).
- Finished outputs are never overwritten; every step resumes where it stopped.
- `--device cuda` without a working CUDA is an error, never a silent CPU fallback.

## 1. Every terminal (PowerShell)

```powershell
$REPO = "C:\Users\project2026\turkish-lipreading-dataset"
$SR   = "$env:USERPROFILE\sr_pilot\venv-sr\Scripts\python.exe"     # SR environment
$P2   = "$REPO\.venv\Scripts\python.exe"                           # repo environment (Phase 2)
$T    = "$REPO\scripts\phase2\highres_enhance\test"
$env:PYTHONUTF8 = "1"
$env:HRE_SEEDVR2_REPO   = "$env:USERPROFILE\sr_pilot\seedvr2"                       # if installed
$env:HRE_SEEDVR2_PYTHON = "$env:USERPROFILE\sr_pilot\seedvr2\.venv\Scripts\python.exe"
cd $REPO
```

## 2. Check -> dry run -> real run

```powershell
& $SR "$T\check_env.py" --device cuda                    # must end with 0 FAIL (or only models you skip)
& $SR -m unittest discover -s $T -p "test_*.py"          # unit + smoke tests (~1 min)
& $SR "$T\run_all_test.py" --dry-run --device cuda       # shows the plan, writes nothing
& $SR "$T\run_all_test.py" --device cuda --per-tier 25   # the pilot
```

Useful options of `run_all_test.py` (also accepted by the single steps):

| option | meaning |
|---|---|
| `--models bicubic realesr_general_x4v3 realesrgan_x4plus basicvsrpp seedvr2` | which SR arms (default also `flashvsr`) |
| `--skip-unavailable` | go on without a model whose install / weights check failed (reported as not run) |
| `--ignore-sanity-fail` | also run models that do not beat bicubic in the PSNR gate (reported as failed gate) |
| `--t-low 100 --t-high 190` | tier thresholds by hand (default: suggested from the data by step 01) |
| `--per-tier 25` | clips per tier |
| `--seedvr2-batch 13`, `--seedvr2-extra="--blocks_to_swap 16"` | SeedVR2 memory knobs (keep the `=` form) |
| `--phase2-workers 2` | parallel clips in step 04 |
| `--out-root data\phase2_sr_test\run2` | a separate run with other settings |
| `--force-report` | regenerate step 05's comparison and report |

## 3. Step by step (same result, one command per step)

```powershell
& $SR "$T\integrity_check.py" snapshot              # once, before step 01: records data\ state
& $SR "$T\01_face_height_histogram.py"              # tiers from face_height_px
& $SR "$T\02_sample_clips.py" --per-tier 25         # stratified sample, copied locally
& $SR "$T\03_run_sr.py" --device cuda               # SR + PSNR gate + timing / VRAM
& $P2 "$T\04_run_phase2_compare.py" --device cuda   # real Phase 2 on baseline + SR arms (repo env!)
& $SR "$T\05_compare_report.py"                     # comparison, visuals, REPORT.md, integrity check
```

After step 02, the Phase 2 harness test can run on a real sample clip:

```powershell
$env:HRE_TEST_SAMPLE_ROOT = "$REPO\data\phase2_sr_test"
& $P2 -m unittest discover -s $T -p "test_phase2_harness.py"
```

## 4. CPU smoke test (any machine, a few minutes per model)

Linux example; the SeedVR2/FlashVSR arms need CUDA and are left out.

```bash
SR=~/sr_pilot/venv-sr/bin/python; T=scripts/phase2/highres_enhance/test
$SR $T/run_all_test.py --out-root ~/sr_pilot/smoke --device cpu --per-tier 1 --max-seconds 2 \
    --models bicubic realesr_general_x4v3 basicvsrpp --ignore-sanity-fail --integrity-quick
```

`--max-seconds` copies only the first seconds of each clip (re-encoded losslessly so the
timeline stays uniform); `--integrity-quick` skips the sha256 of the large manifests on a slow
mount. Numbers from such a run only show that the pipeline works, not which model helps.

## 5. What you get (`data\phase2_sr_test\`)

| path | content |
|---|---|
| `report\REPORT.md` | the report: tiers, models (installed / gate / errors), time + VRAM + projection, paired SR vs baseline tables, recommendation, data-integrity proof |
| `histogram\` | histograms, `tiers.json`, tier and reporter summaries |
| `samples\` | `samples.csv` and the local clip / transcript copies |
| `sr_clips\<model>\` | SR clips (`<clip>.mp4`, x2 canvas, original audio) + `<clip>.json`, `_runs.csv` (time, VRAM), `_errors.csv`, `_sanity_v2.json/png`, `roi_native\` |
| `phase2_baseline\`, `phase2_sr\<model>\` | Phase 2's own CSVs, crops, `diag\` (per-frame track, crops, SyncNet), `_inputs.csv` |
| `comparison\` | `summary_tier_model.csv`, `paired.csv`, `per_clip.csv`, `words_paired.csv`, `timing.csv`, plots, `contact_sheets\`, `faces\`, `videos\`, `visuals_index.csv` |
| `_logs\` | every step's log |

## 6. If something goes wrong on the first run

1. **`check_env` says CUDA FAIL** -- the SR env got CPU torch: reinstall
   `torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121` into it.
2. **Step 03 stops at preflight** (`UNAVAILABLE`) -- read the reason (missing weights ->
   `download_weights.py`; SeedVR2/FlashVSR path not set -> the `HRE_*` variables above). Fix it, or
   add `--skip-unavailable`.
3. **A model fails the PSNR gate and is skipped** -- expected for GAN/diffusion models
   (Real-ESRGAN failed it on the CPU test). Decide, then rerun with `--ignore-sanity-fail`; the
   gate result stays in the report either way.
4. **SeedVR2 out of memory** -- `--seedvr2-batch 13` (or 9, 5) and/or
   `--seedvr2-extra="--blocks_to_swap 16 --dit_offload_device cpu --vae_offload_device cpu"`.
5. **FlashVSR does not install** (Block-Sparse-Attention build) -- leave it out or run its step 03
   in WSL2 (see WINDOWS_SETUP.md section 6).

Any per-clip error is logged (`_errors.csv`) and the run continues; rerunning retries only the
failed clips. Ctrl+C is safe: nothing half-written is left under a final name.

## 7. Verified on the Linux test machine (CPU, no GPU), 2026-11-29

| what | result |
|---|---|
| `run_all_test.py` end to end (steps 0-5), fresh out-root, 1 clip/tier, 2 s copies, models bicubic / realesr_general_x4v3 / realesrgan_x4plus / basicvsrpp | all steps exit 0 (1 h 31 min, almost all of it CPU SR) |
| conservation of SR clips (frame count, fps, per-frame timestamps, start times, audio packets) | 8 / 8 identical to the original |
| Phase 2 harness vs production `data/phase2` on 6 full clips (2 per tier) | same status, SyncNet offset, good frames and kept words; SyncNet score within 0.0005 (CPU vs GPU) |
| Phase 2 with `--workers 2` (spawn) vs 1 worker | identical results |
| PSNR gate (antialiased-bicubic 4x downscale of a sharp face) | BasicVSR++ +4.83 dB PASS (area downscale: -3.71 dB); Real-ESRGAN x4plus -5.18 dB FAIL; realesr-general-x4v3 -6.63 dB FAIL |
| unit / smoke tests | SR env: 34 tests OK (2 harness tests skipped there); repo env: guard + Phase 2 harness tests OK |
| `--dry-run` | nothing written (the out-root did not exist afterwards) |
| data integrity (start vs end snapshot, size + mtime; sampled source files sha256) | unchanged; `data/` is also a read-only mount on that machine |

Not verified there, because they need the GPU machine:

- SeedVR2 with the real CLI -- only a fake CLI with the same flags / PNG output was used
  (subprocess, frame count, temporal alignment and resize logic are tested).
- FlashVSR -- only its padding math and the clear errors when it is missing are tested.
- CUDA-only paths: fp16, peak-VRAM recording, the BasicVSR++ window fitted to free VRAM
  (its shrink-on-out-of-memory retry is tested with a simulated OOM).
- Windows itself: the code uses pathlib, `tempfile`, no shell, UTF-8 everywhere and spawn-safe
  workers, and `check_env.py` computes the longest path (256 chars for the default out-root,
  under the 260 limit), but none of it was executed on Windows.
- CPU timings are not a basis for the 190 h projection; the GPU run's `timing.csv` is.
