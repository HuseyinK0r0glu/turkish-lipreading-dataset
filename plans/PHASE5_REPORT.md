# Phase 5 — implementation report (2026-12-05, for the owner)

Written for the morning check. Phase 5 is implemented in `scripts/phase5/` from
`plans/PHASE5_PLAN.md`. **Nothing was committed or pushed.** No file of Phase 1–4 was
changed (code, data or docs), and neither were `CLAUDE.md`, `pyproject.toml` and `uv.lock`.
Everything below that another phase would need is a suggestion, not a change.

## 1. What exists now

| Piece | File(s) | State |
|---|---|---|
| Step 0: inputs, provenance, GT tag, measured numbers | `collect_inputs.py` | tested on fixture |
| Step 1: per-item tables (model side + covariates + label features) | `join_items.py` | tested; per-item Top-1/Top-5 equal Phase 4's `word_test.json` |
| Head pose (PDF item 1) | `analyze_pose.py` | tested on fixture |
| Word length / syllables / suffixes (PDF item 2) | `analyze_length.py` | tested on fixture |
| Visual homophones (PDF item 3) | `analyze_confusions.py`, `visemes.py` | tested on fixture |
| Speakers / channels (PDF item 4) | `analyze_speakers.py`, `make_cv_folds.py` (optional folds) | tested on fixture; folds: `--prepare` and one fold `--run` (smoke budget) tested on the fixture, not on real data (needs the GPU box) |
| Label noise, sync, ASR confidence | `analyze_label_noise.py` | tested on fixture |
| Spotting error taxonomy | `analyze_spotting_errors.py` | tested on fixture |
| Modality (V / A / AV) | `analyze_modality.py` | tested on fixture |
| Figures (validated palette, CSV next to each PNG, crop-only montages) | `figures.py` | tested on fixture |
| Paper numbers + LaTeX tables | `make_paper_tables.py` | tested on fixture |
| HuggingFace package | `make_hf_release.py`, `channel_types.csv` | tested on fixture (with crops) |
| Release checker | `check_release.py` | tested on fixture |
| Official scorer (ships in the package) | `benchmark_eval.py`, `scorer_check.py` | equals Phase 4's metrics on the fixture (see §6) |
| Runner | `run_phase5.py` (`--smoke-test`) | see §6 |
| Fixture builder | `tools/make_p5_fixture.py` | used by the smoke test |
| Tests | `tests/test_phase5.py` | 21 tests (+2 that run with `P5_FIXTURE`) |
| How to run | `scripts/phase5/README.md` | gates P0–P6 in PowerShell |

Outputs go only to `artifacts/phase5/` (already gitignored through `artifacts/`).

**Not done (needs the Windows box or you):** no Phase 5 step has run on real data (Phase 4
has not run, `data/` is empty here); nothing was uploaded; the speaker-fold GPU runs were
not started.

## 2. Your decisions, as applied

| # | You said | What the code does |
|---|---|---|
| Speaker names | pseudonyms | Speakers → `spk_NN`, channels → `ch_NN`, plus a `channel_type` column (`outlet` / `personal`). The numbers are assigned in a seeded random order (not alphabetical, so they do not hint at names). The map lives in `artifacts/phase5/release/private/` and is **re-used on every rebuild**, so a speaker keeps the same pseudonym in later versions. **Keep that folder backed up and never publish it.** |
| Normalisation | do what the PDF says | Crops are shipped **already normalised**: `x = (pixel/255 − mean)/std`, float16, mean/std from Phase 3's `release/norm_stats.json`. `norm_stats.json` in the package states the formula and the inverse. Cost: float16 is 2 bytes a pixel vs 1 for uint8, so the crops are roughly twice as large before compression (upper bound ~272 GB raw for the ~17.5 M frames; the compressed size is measured when you build it). |
| License | none for now; list the options | No license file, no license in the dataset card. The card says "License: not chosen yet, do not publish", and `check_release.py` warns. Options are in §5. |
| YouTube IDs / `video_links.csv` | not sure | Default taken: **not in the dataset package** (see §3, D4). |

## 3. Decisions I took on your behalf (change any of them; each is one place in the code)

| # | Decision | Why | Where to change |
|---|---|---|---|
| D3 | **Opaque clip ids** `spk_07_<sha1(source clip)[:10]>_w12` instead of the current ids | Current ids contain the episode title (some editorial) and are long (Windows MAX_PATH, as in Phase 4). The map to the real ids is private. | `make_hf_release.source_key` / `new_clip_id` |
| D4 | **No YouTube video ids in the dataset** | Owner unsure → the reversible choice: ids can be added in v1.1, never taken back. LRS/VoxCeleb-style datasets do publish ids; if you want them, add a `source_video` column from the private id map. | `make_hf_release.WORD_OUT` |
| D4b | **Code repo:** `video_links.csv` (all 7,413 URLs, with presenter names) is committed. Making the GitHub repo public publishes it. | Not changed (it is Phase 1's input). Before the repo goes public, decide: keep it (reproducibility) or move it out of the public history. | — |
| D6 | **No model checkpoints in the package** | Phase 4 has not run. Models 1–4 can be added later; AV-HuBERT LoRA weights only if its license allows. | later |
| D7 | **Test labels are public** | As LRW / LRS; hiding them needs an evaluation server. | — |
| D8 | **Speaker-fold study is optional, not in `run_phase5.py all`** | ~4 GPU-h a fold, and it needs Phase 4 to work first. Recommended after the main run. Rules: official val+test speakers go into every fold's val; the largest train speaker (cuneyt_ozdemir) is never held out; a TV-studio unit with a small face is put in each fold where possible. | `make_cv_folds.py` |
| D9 | **`huggingface_hub` not added** to `pyproject.toml` | That file and `uv.lock` are shared by all phases. Upload without a project dependency: `uvx --from huggingface_hub hf upload-large-folder <user>/<dataset> artifacts/phase5/release/v1.0 --repo-type dataset` (check `--help` first: older versions name the command `huggingface-cli upload-large-folder`). It is resumable. | — |
| — | `release` and `check` are **not** part of `run_phase5.py` (default = analysis only) | The package is large and needs the license first. | `run_phase5.STAGES` |
| — | Shards of **500 source clips** per tar (~1–2 GB) | Avoids ~67k loose files and huge folders on HuggingFace. | `--clips-per-shard` |
| — | Crop npz keeps `frames`, `good`, `sync_conf` (float16), `fps` | `sync_conf` is the per-frame SyncNet confidence: derived from audio but not audio, useful for filtering. Drop it if you prefer. | `make_hf_release.write_shard` |
| — | Package metadata **adds covariates** (face height, mouth width, yaw, pitch, word sync, ASR confidence, SyncNet score) | Lets others reproduce the error analysis; no personal data. | `WORD_OUT`, `SENT_OUT` |
| — | **Transcripts are not scrubbed** of names | Changing the text would change labels. The checker counts sentences in which a presenter's full name is spoken (warning only). | — |
| — | Viseme map (9 classes) frozen in `visemes.py`, with a coarse (6) and fine (12) variant as a sensitivity check | Turkish spelling is near-phonemic; standard lip-shape groups. Review it once: it is the basis of the "homophone" claims. | `visemes.py` |
| — | `channel_types.csv`: 9 outlets (A Haber, atv Haber, CNN Türk, Halk TV, Sözcü TV, TV100, KOZA Televizyonu, Medyascope, NOW Haber), the 18 presenters' own channels `personal` | From `video_links.csv`. Please check Medyascope and Fatih Portakal TV. | `channel_types.csv` |
| — | Pose bins: quintiles of the **test** distribution + fixed 5° bins (tail merged to ≥ 200 items); pitch also speaker-centred | Phase 1 kept only near-frontal faces, so fixed LRW-1000-style bins would be empty. | `analyze_pose.py` |
| — | Statistics: clustered bootstrap over source clips (1,000, seed 2026), cluster-robust logistic regression | Items cut from one clip are not independent. | `common.py` |
| — | `--gt best` default: verified when every main run has it, else auto; every table carries the tag | So the morning run after the GT swap needs no flag. | `collect_inputs.choose_gt` |

## 4. Things other phases need (NOT changed — please decide)

Ordered by importance.

1. **Run `scripts/phase3/make_release.py` (with its default `--norm-sample 2000`) BEFORE the
   Phase 4 full run.** Phase 4 normalises with `release/norm_stats.json` if it exists, else
   it computes its own `cache/norm.json`. The released crops are normalised with
   `release/norm_stats.json`, so the baselines must be trained with exactly those numbers.
   No code change is needed, only this order. `collect_inputs.py` and `make_hf_release.py`
   warn if the two differ.
2. **`CLAUDE.md` is not updated** (you said not to touch other parts). Suggested edits:
   - layout: add `scripts/phase5/` ("Phase 5: reads data/phase2-3 + artifacts/phase4, writes
     artifacts/phase5 only; ENTRY POINT run_phase5.py; make_hf_release.py, check_release.py,
     benchmark_eval.py") and `plans/PHASE5_PLAN.md`, `PHASE5_REPORT.md`;
   - Status row 5: "Implemented 2026-12-05, NOT RUN (smoke test only). Owner decisions:
     pseudonyms, normalised crops as in the PDF, no license yet.";
   - the "What lands in data/" table could mention `artifacts/phase5/`.
3. **Phase 3 annotation load** (from the plan): the default 5% sample is ≈ 37,900 words +
   1,680 sentences + ≤ 16,920 boundary items ≈ 235–260 annotator-hours. A smaller train
   share would need a per-split `--fraction` in `make_verification_set.py` (Phase 3 change).
   Recommended order: test spotting boundaries first.
4. **Phase 4, cosmetic:** `metrics_<gt>.json` keys `per_speaker_macro_ap` by integer speaker
   codes ("0", "1"), not names. Phase 5 maps them back (sorted test speakers with words, the
   same order Phase 4 uses), so nothing breaks; a later Phase 4 edit could write names.
5. **Phase 3, minor:** `make_release.py`'s `crop_stats` divides by zero if no npz can be
   opened (it resolves paths against the real repo root). Only matters on a machine
   without crops; the Phase 5 fixture runs it with `--norm-sample 0`.
6. **Phase 3, edge case:** `build_spotting_set.py` crashes (`'DataFrame' object has no
   attribute 'labeling'`) when NO class reaches `--min-positives` in a test split, because
   the empty class table has no columns. Real data never gets there; it showed up on the
   tiny synthetic fold. `make_cv_folds.py` has pass-through options for such tests.
7. **Phase 4, by design but worth knowing:** `detections_<gt>.csv` rounds frames to 2
   decimals and scores to 5. That is fine for the error analysis, but rescoring from that
   CSV flips a few ties (up to ~0.006 in mAP@0.75 on the fixture). `scorer_check.py`
   therefore rebuilds detections exactly as the eval stage does.
8. **No `LICENSE` file** in the repo (code is MIT per the PDF): add it when you decide.
9. **Before making the GitHub repo public:** `video_links.csv` (D4b), `TODO.txt` and
   `plans/PHASE2_PLAN.md` (an annotator's name in a file name), the Colab notebook's
   stored outputs. `cookies.txt` was never committed (checked).
10. **Docs drift:** `CLAUDE.md` says 7,117 CSV rows; `video_links.csv` has 7,413 today
   (8 pipeline-1, 1,588 completed + 5,817 pending pipeline-2).

## 5. License options (none chosen — your list)

Data (the crops + metadata); code stays MIT as the PDF says.

| Option | What it allows | Fits when |
|---|---|---|
| **CC BY-NC 4.0** | research and other non-commercial use, with attribution | the usual choice for broadcast-derived lip-reading data (the source footage is not yours to license commercially) |
| **CC BY-NC-SA 4.0** | as above, and derivatives must keep the same license | you want derived datasets to stay non-commercial too |
| **CC BY-NC-ND 4.0** | non-commercial, no modified versions may be shared | strictest of the CC family; blocks people re-releasing cleaned or extended versions |
| **Custom research-only terms + HF gated access** | users must accept terms (research only, no re-identification of speakers, delete on request) before download | closest to how LRW / LRS are distributed (signed agreement); most protection, most friction |
| CC BY 4.0 / ODC-By | any use incl. commercial, with attribution | probably NOT appropriate: you do not hold the broadcasters' rights |

Whatever you choose, it may need the institution's (TÜBİTAK project office / legal) OK, and the
card needs a contact address for takedown requests (placeholder in the card now).

## 6. Test results on this machine (CPU, synthetic data, 2026-12-05)

All on the Linux dev box; **no real data exists here**, so these prove the plumbing, not
any result.

| Check | Result |
|---|---|
| Unit tests (`python -m unittest discover -s scripts/phase5/tests`) | **21 passed**, 2 skipped without a fixture; with `P5_FIXTURE` set, the 2 fixture tests also pass (per-item Top-1 / Top-5 equal Phase 4's `word_test.json`) |
| `run_phase5.py --smoke-test` from scratch (gate P0) | **PASSED** in 13.8 min (12.6 min of it is Phase 4's own smoke pipeline on the fixture: all 5 models, both labelings, auto + verified GT). Re-run on the final code (Phase 4 part reused): **PASSED** in 52 s |
| What the smoke test covers | inputs → items → all analyses → figures → paper numbers with auto, then verified GT; a one-speaker mini package and the full package, each with crops, through `check_release.py --full` (**both PASSED**, the only warning is the missing license); scorer vs Phase 4 |
| Scorer vs Phase 4 (`scorer_check.py`) | **26 of 26 metrics equal** (tolerance 1e-6) for resnet_mstcn/lemma, conv3d_bigru/surface, swinlip/lemma, swinlip/surface, each with auto and verified GT |
| Speaker folds (`make_cv_folds.py`) | 2 folds prepared with Phase 3's own `build_splits.py` / `build_spotting_set.py` (`--out`), fold 1 run through Phase 4 (smoke budget; G0 passed on the linked fold root), result picked up by `analyze_speakers.py` |
| Figures | looked at by eye: legends below the panels, hollow markers for bins under 200 items, one colour + marker per model (palette validated for colour-blind separation) |
| `git status` | only new files: `scripts/phase5/`, `plans/PHASE5_PLAN.md` (the plan, with your decisions recorded), this report. Nothing else changed. |

Runtime to expect on real data (estimates, not measured): steps 0–8 + figures + paper
≈ 10–30 min CPU (the clustered bootstraps dominate). The release with crops reads ~67k npz
files and recompresses them as float16: hours, resumable per shard.

The synthetic fixtures are in the session scratchpad (temporary); nothing was left in the
repo's `data/` or `artifacts/`.

## 7. Morning checklist on the Windows box

1. `uv run python -m unittest discover -s scripts/phase5/tests -v`
2. `uv run python scripts/phase5/run_phase5.py --smoke-test` (P0, ~15 min CPU: measured 13.8 min here)
3. Phase 3 `make_release.py` (§4.1), then the Phase 4 gates and full run as planned.
4. `uv run python scripts/phase5/run_phase5.py` (P1–P3) → look at
   `artifacts/phase5/inputs_report.txt` and `figures/`.
5. After Label Studio + Phase 4 `--stage eval --gt verified`: `run_phase5.py --gt verified`.
6. License + contact → `run_phase5.py --stage release`, `--stage check --full-check`,
   `scorer_check.py`, then upload (D9).
