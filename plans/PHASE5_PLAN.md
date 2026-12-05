# Phase 5 — Analysis, Dissemination, and Documentation

> Status: **implemented 2026-12-05 in `scripts/phase5/`, NOT RUN on real data.** Verified on
> the Linux dev box only: unit tests and `run_phase5.py --smoke-test` (a synthetic fixture
> built on Phase 4's own smoke fixture, with Phase 4's smoke pipeline and Phase 3's stats /
> release scripts run on it). Owner decisions of 2026-12-05 and every decision taken on the
> owner's behalf are in `plans/PHASE5_REPORT.md`; how to run is in `scripts/phase5/README.md`.
> Written 2026-12-05 on the Linux dev box (CPU only, `data/` empty), the same arrangement as
> the Phase 3 and Phase 4 plans: every input below is taken from the code that writes it and
> from the numbers recorded in `CLAUDE.md` and `plans/PHASE{2,3,4}_PLAN.md`. Phase 4 has
> produced **no real-data number** yet and the Phase 3 manual verification is open, so every
> Phase 5 step is built to run first on provisional inputs (auto ground truth, the Phase 4
> smoke fixture) and to re-run unchanged when the final inputs land, the same decoupling
> Phase 4 uses for its ground truth.

## 0. Goal (project plan, months 10–12)

Three deliverables from the project plan PDF:

1. **Error analysis:** performance by head pose (yaw/pitch), by word length and syllable count,
   the most confused word pairs (Turkish visual homophones), and the variance across speakers
   and channels.
2. **Public release on HuggingFace Datasets:** 88×88 grayscale lip crops normalised with a global
   mean/variance (LRW-1000 convention), per-clip metadata `{label, lemma, start_sec, end_sec,
   speaker_id, channel, split}`, speaker-independent split files, word frequency statistics and
   the vocabulary with the surface → lemma mapping; the full pipeline code on GitHub under MIT.
   Never released: raw video, full-face or upper-body frames, audio.
3. **Paper and documentation:** LREC-COLING, ACM Multimedia or an ECCV/ICCV workshop (PDF);
   month 11 error analysis + writing, month 12 revision + release + presentation.

---

## 1. Inputs — what each phase left behind, with its current values

"State" says whether a number is final, provisional (will change when an open step finishes) or
not produced yet. Numbers marked *measure* are not recorded anywhere on this box; Step 0 (§3.0)
prints them on the data machine.

### 1.1 Phase 1 — download + Whisper (this round done 2026-10-18)

| Output | Value | State |
|---|---|---|
| `video_links.csv` | 7,413 rows today: 8 pipeline-1 (all completed), 7,405 pipeline-2 (1,588 completed, 5,817 pending) | final for v1; pending rows are not part of v1 |
| `reporter_clips.csv` | 72,865 solo clips after the 2026-10-18 additions; 72,845 after removing the split-screen video `Lp9NGIgjUFE` (20 clips) on 2026-10-19 | final |
| Hours | 180.0 h at 67,563 clips (2026-10-09); total after the +5,302 clips *measure* | final, partly unmeasured |
| Speakers | 30 reporters have completed rows; `selcuk_tepeli` gave 1 clip (NOW keeps a sign-language interpreter box on screen) and is excluded → **29 speakers** | final |
| Channels | 26 channel names among the 29: 18 presenters' own YouTube channels and 8 outlets (A Haber, atv Haber, CNN Türk, Halk TV, Sözcü TV, TV100, KOZA Televizyonu, Medyascope). `cuneyt_ozdemir` spans his own channel and CNN Türk; `ismail_kucukkaya` spans Halk TV and Sözcü TV, which ties those two channels into one 6-speaker split unit | final |
| Face size (`face_height_px`) | 18% of clips < 150 px, 43% < 220 px; TV studios small (`serdar_cebe` 126 px, `kubra_par` 137 px), personal channels large (`yilmaz_ozdil` 535 px, `fatih_altayli` 534 px) | final (measured on the 180 h corpus) |
| Gates that bound the analysis | one person on screen, identity match, **yaw ≤ 0.30** (nose-position ratio, 0 frontal, 1 profile) on every 0.2 s sample, ≥ 720p; **pitch is not gated** | final |

### 1.2 Phase 2 — lip crops + SyncNet (done 2026-11-25)

| Output | Value | State |
|---|---|---|
| Source clips, run 3 | 72,865 processed, 0 failed: 66,912 ok / 5,720 low_sync (no npz) / 233 no_words; 72,845 after the 2026-10-19 removal | final |
| Items | 1,142,706 word and 174,653 sentence items (Phase 3 read 1,142,556 word rows after the removal) | final |
| Sync gates | clip `SYNC_MIN` 3.0, word `WORD_SYNC_MIN` 2.5; 31,922 words dropped as off-screen speech, 76.5% of them (24,425) in the 0–2.5 band, which no hand check sampled | final; residual noise unmeasured |
| Off-screen hand checks | words just above 2.5: 97/100 and 93/100 on-screen; far above (8–10.7): 50/50; far below 0: 8/50 | final |
| Alignment audit (run 3) | 50 words, all automatic rules pass; word spans overshoot the sentence window by > 0.05 s in 2% of sentences (max 0.16 s) | final |
| Per-item covariates | `mean_yaw`, `mean_pitch` (**degrees**, MediaPipe transformation matrix, mean over the item's padded frame range), `face_height_px`, `mouth_width_px`, `lip_motion`, `word_sync_conf`, `syncnet_score`, `syncnet_offset`, `confidence`, `track_ok` | final; yaw/pitch distribution *measure* |
| Crops | `data/lip_crops/<reporter>/<stem>.npz`, one per source clip: `frames (T,88,88) uint8`, `good`, `sync_conf`, `fps`; **not normalised**. ~17.5 M frames ≈ 136 GB as raw uint8 (Phase 4 plan); compressed size on disk *measure* | final |

### 1.3 Phase 3 — splits + benchmark (code run 2026-11-12; manual verification open)

| Output | Value | State |
|---|---|---|
| Word rows | 1,118,242 kept of 1,142,556 = 82.1 / 8.4 / 9.5 % train/val/test; dropped 8,217 track gaps, 6,617 spans < 0.04 s, 61 without label, 9,419 `manual_review` rows in val/test | final |
| Split | val `levent_gultekin`; test `yilmaz_ozdil` + `ozlem_gurses`; train 26 speakers. **All three eval speakers are personal channels with large faces; no TV studio is in eval.** Train cap 15% removes nothing (largest `cuneyt_ozdemir` 12.3%) | final |
| Vocabulary | **354 surface / 496 lemma** classes (≥ 300 train examples, ≥ 5 train speakers, no digit tokens, `stoplist.txt`); 466,503 / 757,173 in-vocab word clips over all splits | final |
| Spotting pool | 14,164 val / 19,367 test sentence clips; 352 surface / 494 lemma classes with ≥ 5 positive test sentences; ≤ 100 sampled negatives per class | final |
| Spotting GT | `spotting_gt/queries.csv` = Whisper auto seed; `test_gt_verified.csv` **does not exist** | provisional |
| Verification | only a 12-item trial rendered; no κ; no `verified.csv` | not produced |
| `stats/` | `class_frequency_*` (counts, chars, syllables = vowel count, top-speaker share), `per_speaker`, `per_channel`, `word_length`, `hist_*` (face height, mouth width, confidence, word_sync_conf, syncnet_score, n_frames, word duration), `phase2_discards`. **No yaw/pitch histogram.** | final; re-run after verification |
| `release/` | metadata only + `norm_stats.json` (mean/std over 2,000 seeded train npz), README, a no-media assert. Open: speaker slugs released as-is | provisional |

### 1.4 Phase 4 — baselines, spotting, ablations (implemented 2026-12-01, NOT RUN)

| Output | Value | State |
|---|---|---|
| Real-data numbers | none. Chance Top-1 is 1/496 = 0.20% (lemma), 1/354 = 0.28% (surface) | not produced |
| Budget | ~121 GPU-h conservative (Stage A ≈ 52.5 h, Stage C ≈ 69 h), ≈ 64 h if the GPU-bound models run 2× faster | estimate |
| Main runs | 5 models × 2 labelings = 10 runs; AV models also scored V-only and A-only (V-only is the headline) | not produced |
| Per item, persisted (what Phase 5 reads) | `embeddings/{val,test}_index.csv` (`clip_id, label, speaker, core_len, row`) + `{val,test}_logits*.npy` (fp16) | not produced |
| Per run | `metrics/word_*.json` (Top-1/5, macro, per-speaker, per core-length bin `<8`/`8-15`/`>15` frames), `per_class.csv`, `confusions.csv` (top-100 pairs), `spotting/detections_<gt_tag>.csv` (`class, clip_id, score, z, start/end/centre frame, above_threshold, tp@0.5, ignored`), `per_class_spotting_<gt_tag>.csv`, `metrics_<gt_tag>.json` (recall@0.5 by length, per-speaker macro AP, CIs, nulls) | not produced |
| Report | `artifacts/phase4/report/` tables + figures; every spotting number tagged with `gt_tag` (auto = provisional) | not produced |

### 1.5 What these values mean for Phase 5

1. **The evaluation population is three people.** Val is 1 speaker, test 2, all with large faces on
   personal channels. "Variance across speakers and channels" cannot be measured on the official
   split beyond n = 2. Phase 5 reports per-speaker numbers with CIs and offers a supplementary
   speaker-fold study (§3.5) for a real spread. The official split stays the benchmark.
2. **Head pose is truncated.** Phase 1 kept only near-frontal samples (yaw ratio ≤ 0.30), so the
   pose study is a within-frontal sensitivity study, not LRW-1000's full-range one. Pitch was
   never gated and is likely the wider axis. Bins come from the measured distribution, not from
   other datasets.
3. **Face size cannot be studied on the official test.** Small faces exist only in train.
4. **Labels are ASR.** Until verification, an "error" means disagreement with Whisper. Every error
   table carries that caveat. Once `verified.csv` exists, errors split into model errors and
   label errors (§3.6).
5. **Spotting ground truth is automatic.** Spotting error analysis is tagged with `gt_tag` and
   re-run on `verified`, which needs no model calls.
6. **The vocabulary is frequency-selected,** so it is skewed towards short, frequent words
   (`dataset_stats.py` counts the 1–2 letter and one-syllable classes). Length bins report their
   class counts.
7. **The release crops are un-normalised uint8 + `norm_stats.json`**, which differs from the PDF
   wording (decision D1).
8. **Phase 4 normalises with `release/norm_stats.json` if it exists, else `cache/norm.json`.** The
   release must publish exactly the stats the released baselines were trained with (§4.2).

---

## 2. Outputs — where Phase 5 writes

Code in **`scripts/phase5/`**; outputs in **`artifacts/phase5/`** (gitignored, since `.gitignore` already
covers `artifacts/`). Phase 5 **never writes** `data/` (Phase 1–3 territory) or
`artifacts/phase4/`. It imports Phase 3 and Phase 4 code read-only (`lipspot.evaluation`,
`lipspot.contract`, `phase3/common.py` helpers), never edits it, the rule Phase 2 to 4 followed.
Pure Python, posix paths, no bash-only tooling: it must run on the Linux dev box (smoke fixture)
and on the Windows data machine.

```
artifacts/phase5/
├── inputs.json                 runs found, their gt_tag, manifest + checkpoint sha256, phase3 hashes
├── items/<model>_<label>/<split>_<mod>.csv.gz      per-item joined table (§3.1)
├── analysis/{pose,length,confusions,speakers,label_noise,sync,spotting_errors,modality}/*.csv
├── cv/                         optional speaker-fold roots and their Phase 4 artifacts (§3.5)
├── figures/*.png               plots + crop-only montages
├── paper/numbers.json          every number the paper cites, with its source file
├── paper/tables/*.csv|*.tex
├── release/v1.0/               the staged HuggingFace package (large, §4)
└── release/check_report.txt
```

---

## 3. Error analysis

The analysis reads persisted Phase 4 artifacts only: zero model calls, minutes on a CPU. Run
first on the Phase 4 smoke fixture (`LIPSPOT_ROOT`) during development, then on the real runs
with `gt_tag=auto`, then again with `gt_tag=verified`.

### 3.0 Step 0 — Inputs and provenance (`collect_inputs.py`)

- Discover the Phase 4 runs through their `done.json`. Check that each run's `meta.json` manifest
  sha256 matches the current `data/phase3/splits.json` input hash, and refuse to mix GT tags in
  one analysis.
- Print the values this box could not measure (§1, *measure*): total hours; per-split quantiles of
  `|mean_yaw|`, `mean_pitch`, `face_height_px`, `mouth_width_px`; npz bytes on disk.
- Write `inputs.json`. Every later table carries its `gt_tag`, manifest sha256 and checkpoint
  sha256.

### 3.1 Step 1 — Per-item table (`join_items.py`)

For each main run and each inference modality, join `{split}_index.csv` + `{split}_logits.npy`
with `data/phase3/word_{split}.csv` on `clip_id`:

- **Model side:** prediction, Top-1 and Top-5 hit, true-class probability, true-class rank, margin
  to the runner-up.
- **Item side:** `speaker_id, channel, mean_yaw, mean_pitch, face_height_px, mouth_width_px,
  word_sync_conf, syncnet_score, confidence, lip_motion, n_frames`, and `core_len` from the index.
- **Label side:** characters, syllables (vowel count, `common.syllables`), viseme string (§3.4),
  lemma, suffix length (`len(surface) - len(lemma)` when the surface starts with the lemma, else
  empty), and the class's train count.
- Asserts: one row per index row, every `clip_id` found, index label == word-row label.

### 3.2 Step 2 — Head pose (PDF item 1)

- **Distribution first.** Per split, quantiles of `|yaw|` and signed pitch in degrees. Expect a
  narrow yaw range: report the range the Phase 1 gate allowed, and claim nothing beyond it.
- **Bins.** `|yaw|`: quintiles of the test distribution, and fixed 5° bins where every bin holds
  ≥ 200 items. Pitch: signed quintiles, both absolute and **speaker-centred** (pitch minus that
  speaker's median). Camera height differs per studio, so absolute pitch mixes the set-up with
  head motion.
- **Measures.** Word Top-1, mean true-class log-probability (stable even at low accuracy), and for
  spotting, recall@0.5 of GT occurrences binned by the sentence's `mean_yaw` / `mean_pitch`
  (sentence rows carry the same pose columns).
- **Confounds.** Test pose is tied to two speakers. Per-speaker tables come first. A pooled logistic
  regression (scikit-learn, already installed) fits `hit ~ |yaw| + pitch_c + log face_height +
  log train_n + syllables + speaker`, with coefficient CIs from the clustered bootstrap (§3.9).

### 3.3 Step 3 — Word length and syllables (PDF item 2)

- **Bins:** characters (1–2, 3–4, 5–6, 7–8, 9+), syllables (1, 2, 3, 4+), and Phase 4's core-length
  frame bins. Both labelings: a surface form is longer than its lemma, so the same clip changes
  bin.
- **Turkish-specific:** accuracy of the surface model against suffix length, and the share of
  surface errors that stay **within the lemma** ("ekonomide" predicted as "ekonomi"). This links
  directly to Phase 4 ablation 3 (surface vs lemma).
- **Per class:** `per_class.csv` Top-1 against characters, syllables and log train count, with
  Spearman ρ (scipy is installed). Spotting: per-class AP against the same features, and recall
  by length extended from frames to characters and syllables.
- Every bin shows its class count, because frequency selection makes long classes rare.

### 3.4 Step 4 — Visual homophones (PDF item 3)

- **Full confusion counts** from the logits (Phase 4 keeps only the top 100), as a symmetric pair
  rate `c(a,b) = (n(a→b) + n(b→a)) / (n_a + n_b)`.
- **Turkish viseme map** in `visemes.py`. Turkish spelling is near-phonemic, so letters map
  straight to visemes. Proposed classes: bilabial {p b m}, labiodental {f v}, alveolar
  {t d n s z l r}, postalveolar {c ç ş j}, velar/glottal {k g ğ h}, glide {y}, open unrounded
  vowels {a e}, close unrounded {ı i}, rounded {o ö u ü}. **Freeze the map before looking at
  results**, and report a coarser and a finer variant as a sensitivity check.
- **Pair categories:**
  - (a) same lemma, different surface (surface labeling only): morphological;
  - (b) identical viseme strings;
  - (c) viseme edit distance 1;
  - (d) other.

  Compare each category's share among the top-N confused pairs with its share over all pairs
  weighted by class frequency (permutation test, fixed seed).
- **Outputs:**
  - top-50 pairs per labeling (words, rate, category, viseme strings);
  - pairs confused by ≥ 3 of the 5 models, which are dataset-level homophones rather than one
    model's quirk;
  - crop-only montages of the top 10 pairs.

### 3.5 Step 5 — Speakers and channels (PDF item 4)

- **Official split:** per-speaker Top-1 and spotting AP for the 2 test speakers and the val speaker,
  with CIs, across all models. State plainly that n = 3.
- **Supplementary speaker-fold study (optional, decision D8).** This is the only way to measure a
  spread across speakers, channels, studios and face sizes. It needs no code change in Phase 3 or
  Phase 4:
  1. `make_cv_folds.py` creates one fold root per fold under `artifacts/phase5/cv/fold_<k>/`, with
     `data/phase2` and `data/lip_crops` as directory junctions (`mklink /J`, no admin rights) or
     symlinks on Linux.
  2. It runs `scripts/phase3/build_splits.py --out <fold>/data/phase3 --val … --test …` and
     `build_spotting_set.py --out …`. Both already take `--out`, and `build_splits.py` already
     moves channel-linked speakers as one unit.
  3. It runs Phase 4 under `LIPSPOT_ROOT=<fold root>` and `LIPSPOT_ARTIFACTS=<fold>/phase4`, with
     `run_pipeline.py --expect surface=<n> lemma=<m>`, because each fold's vocabulary differs and G0
     checks class counts.
- **Fold design:** 4 folds. Each holds out about 10% of word clips, channel-disjoint from train,
  with at least one TV-studio speaker whose median face is < 150 px (`kubra_par`, the
  Halk TV + Sözcü TV unit, …). `cuneyt_ozdemir` is never held out. Use `stats/split_search.csv` to
  pick the folds.
- **Model:** `resnet_mstcn`, lemma, V-only, at the ablation budget (3 M samples, ≈ 3.8 h a run
  conservative) plus embed/spot, ≈ **15–20 GPU-h** in total. Results are reported on the classes
  shared with the main vocabulary and labelled supplementary.
- **Gives:** about 15 held-out speakers, studio vs personal channel, and a face-size slice down to
  ~120 px.

### 3.6 Step 6 — Label noise and sync (supports all four items)

- **Once `verification/verified.csv` exists:**
  - verdict shares on test items;
  - Top-1 on the verified-correct subset;
  - the share of model errors whose label is `wrong_word` or `offscreen`. This is the
    label-error floor every error table is read against.
- **Before verification,** use sync and ASR proxies: accuracy by `word_sync_conf` bin (2.5–3, 3–4, 4–6,
  6+), by Whisper `confidence` (0.7–1.0, since val/test exclude < 0.7) and by clip `syncnet_score`.
  Test rows all passed the 2.5 gate, so these slices cannot see the unsampled 0–2.5 band (§1.2).
- **Spotting:** auto vs verified GT differences come from Phase 4's `--gt verified` re-score.
  Phase 5 reads both tags and reports the delta.

### 3.7 Step 7 — Spotting error taxonomy

From `detections_<gt_tag>.csv` joined with the test sentence `word_spans`. The spans hold every
Whisper word, including out-of-vocabulary ones, so the word under a detection is known.

- **False positives** (above threshold, not matched), by what lies under the detection centre:
  1. the class word itself at IoU < 0.5 (a localisation error);
  2. the same lemma in another surface form;
  3. a viseme-identical or edit-distance-1 word;
  4. unrelated speech;
  5. an ignored region (`verified-only` GT).
- **Misses:** by core length, by position (first or last word at the clip edge), by pose, and against
  Phase 4's oracle ceiling for fixed-length decoding.
- **Per-class AP** against train count, syllables, and viseme neighbourhood density (the number of
  vocabulary classes within viseme edit distance ≤ 1).

### 3.8 Step 8 — Modality (interpreting Phase 4 ablation 5)

V-only vs A-only vs AV numbers come from Phase 4. Phase 5 adds the per-item V/A agreement and the
V-only gap by pose and length. Caveat, as in Phase 4: labels come from audio, so A-only is near
the ceiling by construction, and V-only is the visual result.

### 3.9 Statistics rules

- **Word-level CIs:** clustered bootstrap over **source clips** (`npz_path`): items cut from one clip
  share a face, studio and minute, so they are not independent. 1,000 resamples, seed from
  `splits.json`. Spotting CIs stay Phase 4's bootstrap over sentences.
- **Thin bins:** bins with < 200 items are merged with a neighbour or shown greyed out.
- **Pre-registered slices:** the slices in §3.2–3.8 are fixed by this plan. Anything added after
  looking at results is labelled exploratory.
- **Low accuracy:** if Top-1 is low, read the rank-based measures (true-class rank and
  log-probability); hit rates near chance are noise.

---

## 4. Public release

### 4.1 PDF list vs what exists

| PDF release item | Exists now | Phase 5 work |
|---|---|---|
| 88×88 gray crops, normalised with global mean/var | `data/lip_crops/` uint8, un-normalised; `release/norm_stats.json` | packaging, shards, normalisation decision D1 (§4.2) |
| Per-clip metadata | `release/words_{train,val,test}.csv`, `sentences_{val,test}.csv` | release IDs (D3), speaker/channel naming (D2), covariate columns (§4.3) |
| Speaker-independent splits | `release/splits.json` (local paths removed), `speaker_table.csv` | re-check from the shipped files alone (§4.8) |
| Word frequency stats + vocab + surface → lemma | `release/vocab_*.csv`, `surface_to_lemma.csv`, `stats/` | none |
| Pipeline code on GitHub (MIT) | code in this repo; **no LICENSE file**; repo private | §4.6 |
| (added) Spotting GT | `queries.csv`, `negatives.csv`, `classes.csv` | `test_gt_verified.csv` after annotation |
| (added) Verification + κ | not produced | from Phase 3 step 6 |
| (added) Official scorer, dataset card, checksums, baseline checkpoints | none | §4.4, §4.7, §4.8, D6 |

### 4.2 Crops (`make_hf_release.py`)

- **What ships:** only the npz files referenced by a released row. Every referenced file must exist;
  unreferenced ones are counted and left out. Arrays: `frames`, `good`, `fps`, and `sync_conf`, the
  per-frame SyncNet confidence, which comes from audio but is not audio; useful for filtering.
- **Normalisation (D1, owner 2026-12-05: as the PDF says):** crops ship normalised,
  `x = (pixel/255 - mean)/std` as float16, with `norm_stats.json` holding the values and the
  inverse. This doubles the bytes of uint8 before compression; the plan's earlier
  recommendation (uint8 + stats) remains the alternative.
- **Same stats as the baselines:**
  - run `scripts/phase3/make_release.py` **before** Phase 4's full run, so Phase 4 `prep` picks up
    `release/norm_stats.json` instead of computing `cache/norm.json`;
  - at packaging time, assert that the shipped stats equal the normaliser recorded by the released
    runs.
- **Layout:** group the per-source-clip npz files into tar shards of ~1–2 GB by split and speaker
  (WebDataset style), with an index CSV mapping clip → shard → member. This avoids ~67k loose files
  and very large folders (`cuneyt_ozdemir`). Check HuggingFace's current repository limits at
  upload time.
- **Size and upload:** ~136 GB as raw uint8 is the upper bound; the compressed size is *measured*
  by Step 0. Measure the uplink first: at 1 MB/s, 136 GB takes ~1.6 days. Use `huggingface_hub`'s
  resumable large-folder upload, added through uv as a release-only dependency group (a new
  dependency: owner OK needed).

### 4.3 Metadata

- **Release IDs (D3):** current `clip_id`s embed the sanitised episode title
  (`<reporter>_<title>_scene_<idx>_<start>-<end>_w<k>`). They are long (the Windows MAX_PATH issue
  in Phase 4) and carry editorial titles. Recommended: opaque stable IDs
  `<speaker>_<sha1(source_clip)[:10]>_{w,s}<k>`, with the mapping kept in `artifacts/phase5/`
  and never shipped.
- **Speakers and channels (D2):** real names, or pseudonyms (`spk_01`, `ch_01`) plus a
  `channel_type` column (outlet / personal). Pseudonyms are the reversible choice: names can be
  published later, never unpublished.
- **Provenance (D4):** whether YouTube video IDs ship. This is coupled to the code release,
  because `video_links.csv` (every URL) is committed in this repo.
- **Covariates:** add `face_height_px, mouth_width_px, mean_yaw, mean_pitch, word_sync_conf,
  confidence, syncnet_score` to the word and sentence files, so users can repeat §3. They are
  numbers about the clip, not personal data beyond what the release already holds.
- **Verification:** `verified` and `label_fix` columns (already joined by `make_release.py`) and
  `verification_kappa.txt`.
- **Test labels (D7):** public, as in LRW/LRS. Hiding them would need an evaluation server.

### 4.4 Dataset card (datasheet)

Every number in the card is generated from the shipped files. Sections:

- motivation;
- composition (the §1 tables);
- collection pipeline and its gates;
- labels: Whisper large-v3, the verification error estimate and κ, and the off-screen residual
  from the Phase 2 hand checks;
- splits and intended benchmark use;
- loading code and the official scorer;
- license, contact and takedown, versioning.

**Limitations, stated plainly:**

- speaker imbalance (`cuneyt_ozdemir` 12.3% of train after the cap);
- domain: political talk and commentary across outlets with different editorial lines;
- sources differ from the PDF's list (TRT Haber, NTV and Habertürk are not in v1);
- the evaluation is 3 large-face speakers;
- pose is limited to near-frontal;
- labels are ASR output;
- context-free lemmas.

**Speaker demographics:** record gender and age bands from the owner's knowledge. Do not infer them
from names.

### 4.5 Legal and ethics checklist (owner and institution)

- **Copyright:** the crops-only release is the PDF's position. Confirm it with the institution
  (TÜBİTAK project office or legal) if their rules require it.
- **Personal data:** the presenters are public figures, but crops plus names are personal data under
  KVKK/GDPR. D2 and a takedown procedure address this.
- **Data license (D5):** for example CC BY-NC 4.0 or research-only terms, optionally with HF
  gated access (users accept terms). The code is MIT.
- **Takedown:** a contact address in the card. Removing a speaker means rebuilding without them and
  bumping the version (`build_splits.py` and `make_release.py` already rebuild from scratch).
- **AV-HuBERT:** its weights are never redistributed (already gitignored under `models/avhubert/`).
  LoRA adapters trained on top of them ship only if its license allows (D6).

### 4.6 Code release (GitHub, MIT)

- **License:** add `LICENSE` (MIT). Third-party code and models:
  - `scripts/phase2/syncnet_model.py` is vendored MIT with its header kept;
  - `models/face_detection_yunet_2023mar.onnx` is committed: check its upstream license;
  - MediaPipe and SyncNet weights are downloaded at run time, not committed.
- **Pre-publication sweep:**
  - git history (50 commits on this branch) for secrets: `cookies.txt` was never committed
    (checked 2026-12-05);
  - `TODO.txt` and the plans for internal notes and people's names (an annotator's name appears in
    a file name cited in `PHASE2_PLAN.md`);
  - the Colab notebook's stored outputs;
  - `video_links.csv` (D4).
- **README:** a reproduction path phase by phase, with the measured runtimes from `CLAUDE.md`
  ("Runtime reality") and the Phase 4 GPU budget.
- **Tag:** tag the release commit (`v1.0`) and cite it in the dataset card.

### 4.7 Official scorer (`eval_benchmark.py`)

Standalone, numpy/pandas/scikit-learn only. It ships in both the HF repo and GitHub.

- **Word classification:** a submission CSV of `clip_id` + top-5 predictions → Top-1, Top-5, macro
  Top-1.
- **Spotting:** a submission of `class, clip_id, start_frame, end_frame, score` → sentence AP and
  ROC-AUC, mAP@{0.25, 0.5, 0.75}, P/R/F1, against `auto` or `verified` GT.
- **Consistency:** it reuses the `lipspot.evaluation` functions (copied into the release package),
  and a test asserts identical numbers to Phase 4's own metrics on its persisted detections.

### 4.8 Release checks (`check_release.py`, runs before every upload)

- **No media:** nothing but crop npz files (extends `make_release.py`'s banned-suffix assert); every
  `frames` array is `(T,88,88) uint8`; no audio array; nothing from `verification/`.
- **No identifying leftovers:** no local paths, no episode titles (if D3), no annotator names.
- **Re-asserted from the shipped files alone:** row counts against §1, speaker-disjoint splits, and
  no channel shared between train and test.
- **Checksums:** sha256 per shard; the card's numbers are regenerated, not typed.
- **Fresh load test:** in a clean environment, download one shard, then run the README loader and
  the scorer.

---

## 5. Paper and documentation

- **Venue (D11):** the PDF lists LREC-COLING, ACM Multimedia and ECCV/ICCV workshops. LREC is
  biennial and its 2026 edition is past, so check the 2027 calendar (ICCV 2027 workshops, ACM MM
  2027, Interspeech 2027, NeurIPS Datasets & Benchmarks) before committing to a schedule.
- **Numbers:** every number in the paper comes from `paper/numbers.json` and the generated tables
  (`make_paper_tables.py`), never typed by hand, so the switch from auto to verified GT
  regenerates the paper's numbers. Until then each spotting number is marked provisional.
- **Figures:**
  - pipeline schematic;
  - dataset statistics (hours and clips per speaker and channel, class frequency, face size);
  - pose and length curves;
  - homophone table;
  - spotting PR curves;
  - ablation curves (Phase 4 `report/figures`);
  - crop montages.

  **The release rule applies to the paper too:** no full-frame or full-face broadcast screenshots
  without the broadcaster's permission; show crops.
- **Contents checklist:** the §1 statistics, splits, both vocabularies, Stage A/B baselines next to
  the null baselines with CIs, the ablations, the §3 analysis, limitations (§1.5, §4.4) and an
  ethics statement (§4.5).
- **Double-blind review:** an anonymised dataset link during review if the venue asks for one.
- **Docs:** `CLAUDE.md` status and layout, a README release section, the dataset card, this plan.

---

## 6. Scripts (all in `scripts/phase5/`)

| Script | Does |
|---|---|
| `common.py` | paths (`data/phase3` and `artifacts/phase4` read-only, `artifacts/phase5` write), run discovery via `done.json`, `gt_tag` handling, clustered bootstrap, atomic writes |
| `run_phase5.py` | entry point: `--stage inputs\|items\|analysis\|figures\|paper\|release\|check\|all`, `--gt auto\|verified`, `--smoke-test` (Phase 4 smoke fixture) |
| `collect_inputs.py` | §3.0 |
| `join_items.py` | §3.1 |
| `visemes.py` | viseme map, viseme strings, pair categories (pure, unit-tested) |
| `analyze_pose.py`, `analyze_length.py`, `analyze_confusions.py`, `analyze_speakers.py`, `analyze_label_noise.py`, `analyze_spotting_errors.py` | §3.2–3.8 |
| `make_cv_folds.py` | §3.5 fold roots, junctions, the Phase 3 and Phase 4 commands per fold (optional) |
| `figures.py` | matplotlib (installed) figures and crop-only montages |
| `make_paper_tables.py` | `numbers.json` + CSV/LaTeX tables |
| `make_hf_release.py` | §4.2–4.4: shards, ID remap, metadata, card, checksums |
| `check_release.py` | §4.8 |
| `eval_benchmark.py` | §4.7, also shipped in the release |
| `tests/` | stdlib unittest: visemes and categories, joins and asserts on the smoke fixture, clustered bootstrap, the release checker on a mini package, scorer == Phase 4 metrics |

Conventions as in Phases 3 and 4: `argparse(description=__doc__.split("\n\n")[0])`, `uv run python
…` examples in docstrings, `utf8_stdout()`, fixed seeds recorded in outputs, idempotent re-runs.
No new dependencies except `huggingface_hub` for the upload (D9).

---

## 7. Order of work

Three tracks run in parallel; the first two are the critical path.

**Track A — GPU box.**

1. `make_release.py`, to freeze `norm_stats.json` (§4.2).
2. Phase 4 gates G0–G6, then the full run (~121 GPU-h conservative, ≈ 64 h if the models are 2×
   faster).
3. Optional speaker folds (§3.5, ~15–20 GPU-h).

**Track B — annotators (Phase 3 step 6).** The default sample of `make_verification_set.py` is
large:

| Item kind | Count | Assumed time | Annotator-hours |
|---|---|---|---|
| Words: 5% of ≥ 757,173 in-vocab clips | ≥ 37,900 | 8 s each | ≈ 84 h |
| Sentences: 5% of 33,531 | ≈ 1,680 | 20 s each | ≈ 9 h |
| Spotting boundaries: ≤ 20 per evaluable class × labeling | ≤ 16,920 | 30 s each | ≈ 141 h |
| **Total** | | | **≈ 235 h** (≈ 260 h with the 10% double-annotated overlap) |

The times per item are assumptions; time the first 100 items. The PDF assigns this to a group of
two students, so this is likely the longest track. Recommended order:

1. Test spotting boundaries, which gate the headline spotting numbers.
2. Val/test word and sentence items, which give the label-noise estimate for evaluation.
3. Train words. A smaller train fraction would need a per-split `--fraction` in
   `make_verification_set.py`, a Phase 3 change (D10).

**Track C — dev box, can start now.**

- Phase 5 code against the Phase 4 smoke fixture.
- Freeze the viseme map.
- Dataset card skeleton.
- `LICENSE` and the repo sweep.
- Owner decisions §8.

**Gates (each blocks the next):**

| Gate | Check | Pass |
|---|---|---|
| P0 | `--smoke-test` on the CPU box | all stages run on the fixture; tables deterministic across two runs |
| P1 | `collect_inputs` on real runs | 10 main runs found, hashes match `splits.json`, one `gt_tag` |
| P2 | `join_items` | row counts equal index rows; no unmatched `clip_id` |
| P3 | analysis, `gt_tag=auto` | all §3 tables written, tagged provisional; paper draft can start |
| P4 | GT swap | Phase 4 `--gt verified` re-score, then Phase 5 re-run: only GT-dependent tables change |
| P5 | release dry run | `check_release` passes on a one-speaker mini package; fresh-environment load + scorer test |
| P6 | upload | remote checksums equal local; card numbers equal the files |

---

## 8. Decisions for the owner (numbered for this plan)

| # | Decision | Recommended | Alternative |
|---|---|---|---|
| D1 | Crop normalisation in the release | **OWNER 2026-12-05: as the PDF says**, float16 with mean/var applied (`norm_stats.json` says how to undo it) | uint8 + `norm_stats.json` + loader (the plan's first recommendation) |
| D2 | Speaker and channel names | **OWNER 2026-12-05: pseudonyms** + `channel_type` | real slugs and channel names |
| D3 | Release clip IDs | **opaque stable IDs**, mapping kept private | current stems with episode titles |
| D4 | YouTube source IDs / `video_links.csv` | **owner unsure; default taken: not in the dataset** (see PHASE5_REPORT.md); the code repo is affected too | publish the IDs |
| D5 | Data license | **OWNER 2026-12-05: none yet**; options listed in PHASE5_REPORT.md; the package must not be uploaded before one is set | — |
| D6 | Baseline checkpoints | **models 1–4 released**; AV-HuBERT LoRA only if its license allows | none |
| D7 | Test labels | **public** | hidden + evaluation server |
| D8 | Speaker-fold study (§3.5, ~15–20 GPU-h) | **yes**, after the main run | per-speaker tables on n = 3 only |
| D9 | `huggingface_hub` dependency | **not added** (would change the shared `pyproject.toml` / `uv.lock`); upload via `uvx`, see PHASE5_REPORT.md | release-only uv group |
| D10 | Annotation scope | **5% as in the PDF, in the §7 priority order** | smaller train share (Phase 3 code change) |
| D11 | Venue and deadline | check the 2027 calendar first | — |

---

## 9. Risks

1. **Annotation is the critical path** (≈ 235–260 annotator-hours by the §7 estimate). It is
   mitigated by the priority order and by Phase 4's GT-independent artifacts, so nothing waits on
   it except the verified numbers.
2. **Weak baselines** (Top-1 near chance) make confusion analysis noise. Rank and log-probability
   measures and the cross-model homophone rule keep the analysis meaningful.
3. **Pose range too narrow to show an effect.** That is a finding about the Phase 1 gate, reported
   as such, not a failure.
4. **Three evaluation speakers.** Per-speaker CIs, no population claims; D8 gives the spread.
5. **Release size and upload time.** Shards, a resumable upload, the uplink measured first.
6. **Legal or personal-data review takes longer than the release window.** D2, D4 and D5 are
   decided early; the release can ship metadata and code first if the crops wait.
7. **Upstream re-runs.** A Phase 2/3 re-run changes clip IDs and hashes. Every Phase 5 output
   records its input hashes, and Step 0 refuses a mismatch.
8. **Venue calendar:** LREC is biennial, so no 2027 edition is expected; confirm the venue
   before planning around its deadline.

## 10. Definition of done

- `artifacts/phase5/analysis/` holds the four PDF analyses (pose, length/syllables, homophones,
  speakers/channels) plus label noise and the spotting error taxonomy, on **verified** GT, each
  table tagged with its inputs.
- A HuggingFace dataset v1.0 is live with crops, metadata, splits, vocabularies, statistics,
  verified spotting GT, κ, the scorer and the dataset card; `check_release.py` passes, and remote
  checksums match.
- The GitHub repository is public under MIT with `LICENSE`, the reproduction README and the `v1.0`
  tag.
- Paper submitted, with every number traceable to `paper/numbers.json`.
- `CLAUDE.md`: Phase 5 status row, `scripts/phase5/` and `artifacts/phase5/` in the layout, this
  plan listed under `plans/`.
