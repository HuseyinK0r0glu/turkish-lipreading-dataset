# highres_enhance -- super-resolution pilot

Question: does super-resolving low-quality solo-presenter clips HELP or HURT the lip-reading
data that Phase 2 produces (tracking, SyncNet, kept words, crop stability)? A small paired
pilot, not a dataset-wide SR pass. Setup and commands for the GPU machine: `WINDOWS_SETUP.md`.

## Safety

- `data/` is read only. Every write goes through `common.guard()`, which allows only the
  `--out-root` (default `data/phase2_sr_test`; elsewhere in the repo or elsewhere in `data/`
  is refused) and scratch folders the process created with `tempfile`.
- Finished outputs are never overwritten (resume skips them); writes go to a temp sibling and
  are renamed into place, so a crash leaves no half-written file under a final name.
- No Phase 1/2/3 file is edited. Phase 2 runs unmodified; `phase2_harness.py` changes three
  module globals at run time in its own process (decode cap for SR arms, a capture wrapper
  around `track_clip`, `manifests.PROJECT` while writing) -- see its docstring.
- `integrity_check.py snapshot` (before) + step 05 (after) prove `reporter_clips.csv`,
  `data/phase2/*.csv` and the sampled source files are unchanged (size, mtime, sha256).

## Steps (`test/`)

| script | env | does |
|---|---|---|
| `integrity_check.py snapshot` | SR | records the data folder's state, once |
| `01_face_height_histogram.py` | SR | hour-weighted `face_height_px` histogram; thresholds from the 88x88 crop geometry (T_high: crop cut from 88 source px; T_low: 2x upsampled); `--t-low/--t-high` override |
| `02_sample_clips.py` | SR | N clips per tier, round-robin over reporters, copied locally; `--max-seconds` trims copies for smoke tests |
| `03_run_sr.py` | SR | preflight, PSNR gate, SR of the face region, x2 canvas with original audio; frames/fps/timestamps/audio verified |
| `04_run_phase2_compare.py` | repo `.venv` | real Phase 2 on baseline + every SR arm |
| `05_compare_report.py` | SR | paired metrics, plots, contact sheets, videos, `report/REPORT.md`, integrity check |
| `run_all_test.py` | SR | all of the above; `--dry-run` writes nothing |
| `check_env.py`, `download_weights.py` | SR | setup |
| `test_*.py` | SR / repo | unit + smoke tests (`python -m unittest discover -s test -p "test_*.py"`) |

## Models

`bicubic` (control: plain x2, separates "more pixels" from "SR detail"), `realesr_general_x4v3`,
`realesrgan_x4plus`, `realesrgan_x2plus` (spandrel), `basicvsrpp` (vendored, official REDS
weights), `seedvr2` (numz CLI, own env), `flashvsr` (official v1.1 tiny, own env). Low tier: all;
mid tier: all but SeedVR2/FlashVSR (`--model-tiers` changes that). The high tier is never SR'd.
