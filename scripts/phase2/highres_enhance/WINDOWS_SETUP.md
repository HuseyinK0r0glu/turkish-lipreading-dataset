# SR pilot on the Windows GPU machine (RTX A4000)

Everything below is PowerShell, copy-paste ready. Nothing here edits the repo's
`pyproject.toml` / `uv.lock` or any existing file under `data\`; all pilot output goes to
`data\phase2_sr_test\` (the only folder the scripts may write inside `data\`).

Environments (all separate):

| env | what runs in it | where |
|---|---|---|
| repo `.venv` (uv, existing) | step 04 (real Phase 2: MediaPipe + SyncNet) | `<repo>\.venv` |
| SR env | steps 01, 02, 03, 05, `run_all_test.py`, `check_env.py`, Real-ESRGAN, BasicVSR++ | `%USERPROFILE%\sr_pilot\venv-sr` |
| SeedVR2 env | SeedVR2 CLI (called by step 03 as a subprocess) | `%USERPROFILE%\sr_pilot\seedvr2\.venv` |
| FlashVSR env (optional) | FlashVSR (called by step 03 as a subprocess) | `%USERPROFILE%\sr_pilot\flashvsr\.venv` |

Model weights: `%USERPROFILE%\sr_pilot\weights` (the scripts' default `--weights-dir`).

## 0. Variables (run in every new terminal)

```powershell
$REPO   = "C:\Users\project2026\turkish-lipreading-dataset"   # adjust if the repo lives elsewhere
$SRROOT = "$env:USERPROFILE\sr_pilot"
$SR     = "$SRROOT\venv-sr\Scripts\python.exe"
$P2     = "$REPO\.venv\Scripts\python.exe"
$T      = "$REPO\scripts\phase2\highres_enhance\test"
$env:PYTHONUTF8 = "1"
cd $REPO
```

## 1. Prerequisites

```powershell
nvidia-smi                 # driver + CUDA 12.2 expected (cu121 wheels match it)
ffmpeg -version            # if missing: winget install Gyan.FFmpeg ; then open a NEW terminal
ffprobe -version
uv --version               # if missing: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
git --version
```

## 2. Repo environment (Phase 2) -- normally already there

```powershell
uv sync --frozen           # --frozen: uses uv.lock as is, never rewrites it
& $P2 -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # expect 2.5.1+cu121 True
```

## 3. SR environment

```powershell
uv venv "$SRROOT\venv-sr" --python 3.12
uv pip install --python $SR torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python $SR -r "$REPO\scripts\phase2\highres_enhance\requirements-sr.txt"
& $SR -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If a pinned version in `requirements-sr.txt` has no Windows wheel, install unpinned:
`uv pip install --python $SR spandrel safetensors einops numpy opencv-python-headless matplotlib pillow`.

## 4. Weights

```powershell
& $SR "$T\download_weights.py" --include realesrgan basicvsrpp
Test-Path "$REPO\models\face_landmarker.task", "$REPO\models\syncnet_v2.model"   # Phase 2 weights
& $SR "$T\download_weights.py" --include phase2       # ONLY if one of the two above is False
& $SR "$T\download_weights.py" --include seedvr2      # 3B fp8 DiT + VAE (several GB)
& $SR "$T\download_weights.py" --include flashvsr     # only if you install FlashVSR (section 6)
```

Every file is sha256-checked where the publisher gives a hash. Existing files are verified, never replaced.

## 5. SeedVR2 (3B)

Pinned to the commit the integration was written against
(`numz/ComfyUI-SeedVR2_VideoUpscaler`, f7362118, 2026-11-26).

```powershell
git clone https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler "$SRROOT\seedvr2"
git -C "$SRROOT\seedvr2" checkout f7362118d67db1045f4374428a0f5c814c7d0b7a
uv venv "$SRROOT\seedvr2\.venv" --python 3.12
$SV = "$SRROOT\seedvr2\.venv\Scripts\python.exe"
uv pip install --python $SV torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python $SV -r "$SRROOT\seedvr2\requirements.txt"
& $SV -c "import torch; print(torch.__version__, torch.cuda.is_available())"     # must still be +cu121 True
& $SV "$SRROOT\seedvr2\inference_cli.py" --help | Select-Object -First 5
$env:HRE_SEEDVR2_REPO   = "$SRROOT\seedvr2"
$env:HRE_SEEDVR2_PYTHON = $SV
```

Known issues and what to do:

- **Out of memory on 16 GB.** The defaults are fp8 3B, `--seedvr2-batch 21`, x2 output of a
  ~200-600 px face region. On OOM add `--seedvr2-batch 13` (or 9, 5) and/or
  `--seedvr2-extra="--blocks_to_swap 16 --dit_offload_device cpu --vae_offload_device cpu"`
  (same flags for `run_all_test.py` and `03_run_sr.py`; keep the `=` form, the value starts with `--`).
  Last resort: the GGUF Q8 model -- download
  `https://huggingface.co/AInVFX/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b-Q8_0.gguf` into
  `$SRROOT\weights\seedvr2\` and pass `--seedvr2-model seedvr2_ema_3b-Q8_0.gguf`.
- **fp8 on Ampere.** The A4000 has no fp8 compute; the CLI stores weights in fp8 and computes in
  16-bit. It works, just slower than on newer GPUs.
- **`pip` replaced torch with a CPU build** (`torch.cuda.is_available()` False after step 5's
  requirements): rerun the cu121 torch line above.
- **The CLI wants a newer torch** (an import error mentioning a torch feature): give the SeedVR2
  env torch 2.6 cu124 (`uv pip install --python $SV torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`).
  CUDA 12.x minor-version compatibility usually lets cu124 run on the 12.2 driver; if
  `torch.cuda.is_available()` is then False, update the NVIDIA driver. Only the SeedVR2 env changes.
- flash-attn / SageAttention / triton are NOT needed (the CLI defaults to PyTorch SDPA).
- The pilot never lets the CLI download weights itself: missing weights make the preflight fail.

## 6. FlashVSR (optional; expected to be hard on Windows)

FlashVSR imports the `block_sparse_attn` CUDA extension unconditionally; its authors validated
it only on A100/A800/H200, it builds from source (CUDA toolkit + MSVC + ninja), and Windows
builds of this flash-attention-style extension often fail. Try it, and if the build fails use
one of the alternatives below -- the report will list FlashVSR as "not run" with the reason.

```powershell
git clone https://github.com/OpenImagingLab/FlashVSR "$SRROOT\flashvsr"
git -C "$SRROOT\flashvsr" checkout 0d403ee351905cb1d5eb802855cc4c1f0f4cf929
uv venv "$SRROOT\flashvsr\.venv" --python 3.11
$FV = "$SRROOT\flashvsr\.venv\Scripts\python.exe"
uv pip install --python $FV -r "$SRROOT\flashvsr\requirements.txt" --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
uv pip install --python $FV -e "$SRROOT\flashvsr"
uv pip install --python $FV packaging ninja setuptools wheel
# needs: CUDA Toolkit 12.4 (nvcc on PATH) + "Visual Studio 2022 Build Tools" with C++; run from a
# "x64 Native Tools Command Prompt"/Developer PowerShell. Compiling takes long and much RAM.
git clone https://github.com/mit-han-lab/Block-Sparse-Attention "$SRROOT\bsa"
cd "$SRROOT\bsa"; $env:MAX_JOBS = "4"; & $FV setup.py install; cd $REPO
& $FV -c "import block_sparse_attn, torch; print('ok', torch.cuda.is_available())"
$env:HRE_FLASHVSR_REPO   = "$SRROOT\flashvsr"
$env:HRE_FLASHVSR_PYTHON = $FV
```

Alternatives if the build fails:

1. **Skip it.** Leave `flashvsr` out of `--models` (or pass `--skip-unavailable`).
2. **WSL2 (Ubuntu) on the same PC.** CUDA works in WSL2 with the Windows driver and the
   extension builds with gcc. Install ffmpeg + an SR env + FlashVSR inside WSL, then run ONLY
   step 03 for FlashVSR from WSL against the same out-root (the scripts are OS-independent;
   paths in the outputs are relative):
   `python3 /mnt/c/Users/project2026/turkish-lipreading-dataset/scripts/phase2/highres_enhance/test/03_run_sr.py --data-dir /mnt/c/Users/project2026/turkish-lipreading-dataset/data --models flashvsr --device cuda --flashvsr-repo ~/FlashVSR --flashvsr-python ~/FlashVSR/.venv/bin/python --weights-dir /mnt/c/Users/project2026/sr_pilot/weights`
   then come back to Windows for steps 04 and 05.
3. Community ports with other attention backends (e.g. ComfyUI-FlashVSR_Ultra_Fast) exist but are
   not integrated here.

## 7. Check, test, dry run, real run

```powershell
# environment check (nothing is written except a temp folder)
& $SR "$T\check_env.py" --device cuda
# unit + smoke tests (SR env; Phase 2 harness test needs step 02's samples, see below)
& $SR -m unittest discover -s $T -p "test_*.py"
# plan only -- writes nothing
& $SR "$T\run_all_test.py" --dry-run --device cuda
# the real run (default out-root: $REPO\data\phase2_sr_test); add --skip-unavailable to go on
# without a model whose install failed (it is then reported as not run)
& $SR "$T\run_all_test.py" --device cuda --per-tier 25
```

PSNR gate policy (decide before the real run): a model is counted as "working" only if it beats
bicubic PSNR on a downscaled sharp face. On the CPU test, BasicVSR++ passed and both Real-ESRGAN
models failed (GAN models trade PSNR for perceptual sharpness); SeedVR2/FlashVSR may fail too.
Strict (default) skips failing models; `--ignore-sanity-fail` runs them and the report still marks
the failure.

Step by step instead of run_all (same results, each step resumable):

```powershell
& $SR "$T\integrity_check.py" snapshot                 # once, BEFORE step 01
& $SR "$T\01_face_height_histogram.py"
& $SR "$T\02_sample_clips.py" --per-tier 25
& $SR "$T\03_run_sr.py" --device cuda                  # --models ..., --skip-unavailable, --ignore-sanity-fail
& $P2 "$T\04_run_phase2_compare.py" --device cuda      # NOTE: repo .venv python
& $SR "$T\05_compare_report.py"                        # also re-checks data\ integrity
$env:HRE_TEST_SAMPLE_ROOT = "$REPO\data\phase2_sr_test"
& $P2 -m unittest discover -s $T -p "test_phase2_harness.py"   # harness test on a real sample clip
```

Rerunning any command continues where it stopped: finished clips are skipped, failed ones retried.
To start over with other settings, use a new `--out-root` (e.g. `data\phase2_sr_test\run2`).

## 8. Results

- `data\phase2_sr_test\report\REPORT.md` -- the report (tables, timing, projection, recommendation,
  integrity proof). Visual notes are left for you to fill in after looking at:
- `comparison\contact_sheets\`, `comparison\faces\`, `comparison\videos\` (`visuals_index.csv`
  maps the short file ids back to clip names).
- `sr_clips\<model>\_runs.csv` (time + VRAM per clip), `_errors.csv`, `_sanity_v2.png`.
- `_logs\` -- every step's log.
