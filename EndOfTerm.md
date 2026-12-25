# End of Term Report

| | |
|---|---|
| **Project** | Offer 25: Turkish Lip Reading with a New Large-Scale Visual Speech Dataset |
| **Supervisor** | Hacer Yalım Keleş |
| **Group members** | Hasan Can Zorlu (2220356047), Hüseyin Köroğlu (2220356069), Erkan Tan (2220356098) |

## Current State (40 points)

### 1. Summary

Solution plan steps 1–4 (data collection, ASR, lip crops and clips, benchmark design) are complete. Steps 5–6 are implemented but not yet trained: only the input check of the training pipeline has been run on the real data, so there is no accuracy or spotting result yet. Step 7 has not started, apart from the release package.

| Step (solution plan) | Planned (Months & Weeks) | State | Result |
|---|---|---|---|
| 1. Collection + solo-presenter filtering | Month 1–3 (Weeks 1–12) | Done | 72,845 clips, 190.7 h, 30 presenters |
| 2. ASR labelling | Month 1–3 (Weeks 1–12) | Done | Word-level transcripts for every clip |
| 3. Mouth crops + SyncNet | Month 2–5 (Weeks 5–20) | Done | 1,142,556 word clips, 174,635 sentence clips |
| 4. Dataset + benchmark | Month 4–7 (Weeks 13–28) | Done, with departures (section 4) | 334 surface / 479 lemma classes, 1,074,541 word clips |
| 5. Word classifiers | Month 5–10 (Weeks 17–40) | In progress: code written, not trained yet | None yet |
| 6. Spotting + ablations | Month 8–11 (Weeks 29–44) | Code written, not run | None yet |
| 7. Analysis + release | Month 10–12 (Weeks 37–48) | Not started | Release metadata and crops prepared |

### 2. Progress since the proposal

| Measure | In the proposal | Now |
|---|---|---|
| Single-presenter clips | 67,563 | 72,845 |
| Presenters | 29 | 30 (29 with word clips) |
| Word clips (before selection) | 1,100,215 | 1,142,556 |
| Sentence clips | 163,399 | 174,635 |
| Classes with ≥ 300 examples (surface / lemma) | 466 / 605 | 334 / 479 |

**Correction to the proposal.** The proposal gave 466/605 classes as counted under a speaker-independent split. These numbers in fact include the validation and test speakers. Counting training speakers only gives 367/507, and the quality filters of step 4 reduce this to 334/479. The drop in the table is therefore a counting correction and stricter filtering, not a loss of data.

### 3. What was done, and how

#### Step 1 – Video collection and solo-presenter filtering

- Videos are downloaded with yt-dlp at 720p–1080p. Lower resolutions are skipped.
- PySceneDetect splits each broadcast into scenes. Every 0.2 s a sample must show exactly one face (YuNet), matching the presenter's reference photo (dlib face embeddings) and looking toward the camera. Passing parts of at least 2 s become clips; the source video is deleted.

#### Step 2 – ASR labelling

- Whisper large-v3 with word timestamps and confidences; Unicode-normalised text; lemmas from zeyrek; words with confidence below 0.7 are flagged.

#### Step 3 – Mouth crops, synchronisation and clips

- YuNet finds the head, MediaPipe Face Landmarker gives the mouth landmarks, and an 88×88 grayscale crop is saved at 25 fps.
- SyncNet discards clips scoring below 3; a per-word threshold (2.5) removes off-screen speech. About 92% of the clips passed.
- Word clips are the word span ±15 frames; sentence clips are 1–8 s.
- Checks: contact sheets, a hand-labelled off-screen test (at the threshold 93 of 100 words were on screen, far below it 8 of 50) and a 50-item alignment audit.

#### Step 4 – Dataset compilation and benchmark design

| Item | Result |
|---|---|
| Speaker split | 26 train / 1 validation / 2 test; no channel shared between train and test |
| Word clips (train / val / test) | 875,899 / 93,396 / 105,246 (81.5 / 8.7 / 9.8%) |
| Vocabulary (≥ 300 train examples, ≥ 5 train speakers) | 334 surface / 479 lemma classes |
| Word clips in vocabulary | 441,741 surface / 722,059 lemma |
| Spotting sentence clips (val / test) | 14,164 / 19,208 |
| Classes usable for spotting | 333 surface / 477 lemma |
| Release package | Metadata with anonymous ids and 63,796 crop files (78.7 GB) |

#### Super-resolution pilot and the small-face data

The proposal did not filter by face size. Small faces give a blurry mouth crop, so we tested whether super-resolution (SR) could recover them. We split the data by face height with two thresholds taken from the 88×88 crop geometry:

| Tier | Face height | Hours | Share | Decision |
|---|---|---|---|---|
| Low | under 100 px | 7.23 | 3.8% | Removed from the benchmark |
| Mid | 100–190 px | 18.62 | 9.8% | Kept without SR |
| High | 190 px and above | 164.88 | 86.4% | Kept (no SR needed) |

On 25 clips per tier we ran the real step 3 pipeline on the original and on each SR version, with plain bicubic upscaling as a control. Values are changes against the original (median SyncNet score; total words kept). Negative is worse.

| Method | SyncNet change (low / mid) | Words kept change (low / mid) | SR compute for the low tier |
|---|---|---|---|
| Bicubic (control) | +0.005 / −0.017 | 0 / −1 | 7 h |
| Real-ESRGAN general x4v3 | −0.115 / −0.189 | 0 / −12 | 17 h |
| Real-ESRGAN x4plus | −0.033 / −0.099 | −7 / −6 | 151 h |
| BasicVSR++ | −0.017 / −0.012 | −1 / −2 | 191 h |
| SeedVR2 | −0.327 / not run | −13 / not run | 345 h |
| FlashVSR | −0.082 / not run | −7 / not run | 1,561 h |

**Conclusion:** no SR model improved synchronisation or recovered words, and the expensive ones would have cost hundreds of GPU-hours. The gain was not worth it, so we removed the 7.2 h below 100 px and left the rest of the data unchanged.

#### Manual verification (Label Studio)

| Sample | Size | Result |
|---|---|---|
| Words | 1,443 | 96.2% correct |
| Sentences | 668 | 85.2% correct |
| Spotting occurrences | 3,600 | Target word present in 89.6% |
| Agreement on 144 words | 144 | Raw 0.944, Cohen's κ 0.537, Gwet's AC1 0.942 |

κ is low because 93.8% of the labels are "correct". The second annotator was a language model (Claude), so this is human-machine agreement, and the first annotator's labels partly started from machine pre-labels. Of the spotting occurrences, 427 were checked by a human and 3,173 are machine labels.

#### Steps 5–6 – Prepared, not run

The five models (3D-CNN + BiGRU, ResNet-18 + MS-TCN, SwinLip, AVKT, AV-HuBERT + LoRA), the sliding-window spotting engine, the metrics (AP, ROC-AUC, precision/recall at IoU 0.25/0.50/0.75) and the ablations are implemented with resumable training, and tested on synthetic data.

### 4. Is the project in line with the plan?

**Schedule: ahead.** Step 4 was planned for months 4–7 and is finished in month 1. The main reason is that much of the data work (steps 1–3) was already done when the proposal was submitted.

**Targets: only partly.**

| Target | Planned | Achieved | Status |
|---|---|---|---|
| Video | 100+ h | 190.7 h | Met |
| Word clips | 150,000+ | 1,074,541 | Met |
| Word classes | 500+ | 479 lemma / 334 surface | Not met |
| Split | 80/10/10, speaker and channel independent | 81.5/8.7/9.8, independence holds | Met |
| Manual verification | 5% sample | 0.2% of words, 2% of sentences | Not met |
| Test ground truth | Corrected by hand | A sample, mostly machine-labelled | Not met |

**Reasons.**

- **Classes:** Turkish is agglutinative, so one root spreads over many surface forms. The quality filters, number and filler tokens, and the speaker rules also remove examples. Five extra presenters did not close the gap, and downloading is slow (a long newscast takes about six hours to download and process).
- **Verification:** 5% is roughly 57,000 words and 8,700 sentences, which three people cannot label in this period. We used a small sample and a language model as second annotator. This is weaker evidence than we promised.

## Continuous Learning (25 points)

### What we learned

- **Silent errors are the dangerous part.** A broadcast without cuts returned no scenes and produced no clips; one face check every 30 s let split screens pass as "single presenter"; artwork behind a reference photo could be taken for the presenter. None of these raised an error. We now audit outputs instead of trusting that a run finished.
- **ASR labels are good but not exact.** Whisper splits suffixes after apostrophes, sometimes starts a sentence after its first word, and its word times run about 0.15 s early. This is tolerable for classification but matters for spotting, which is scored by time overlap.
- **A clip-level sync score does not prove that the visible person speaks.** About half of the test clips with another person's audio in their second half passed the clip threshold, so a per-word threshold was needed.
- **Super-resolution is not a free quality gain.** Sharper-looking images did not help synchronisation; most models made it worse. Measuring the effect on the pipeline, not the look of the image, avoided hundreds of wasted GPU-hours.
- **Split rules shape the dataset more than raw hours.** Speaker independence and a minimum number of speakers per class decide which words can be classes, and counting with or without test speakers changes the numbers a lot.
- **Agreement measures can mislead.** With very unbalanced labels κ can be moderate while raw agreement is very high, so we report AC1 as well.

### Did this change our perspective?

Yes. We first saw the project mainly as model training with an automatic data pipeline in front. We now see it also as a measurement problem: the value of the benchmark depends on how well we know the errors in its labels and boundaries. We are more careful with claims ("automatically labelled" is not "verified"), and we learned that lip crops with speaker names are not anonymous, so names were removed from the release.

### What we still need to learn

- Training video models at this scale on one 16 GB GPU.
- Fine-tuning a large pretrained model (AV-HuBERT) with LoRA.
- Keeping audio-visual models from ignoring the lips, and measuring the visual contribution.
- Spotting evaluation: threshold calibration, non-maximum suppression, confidence intervals.
- Turkish visual homophones and their effect on errors.
- Forced alignment to correct word boundaries.
- Data protection (KVKK) and dataset licensing for a public release.

## Risk Assessment and Management (20 points)

"At start" means the risk was listed in the proposal or the project plan.

| # | Risk | At start? | Impact | Proposed solution |
|---|---|---|---|---|
| R1 | Training has never run on real data; loading, memory or numerical problems may appear late | No, recent | High | Run the staged checks (loader speed, overfit test, throughput, pilot) before any full run |
| R2 | GPU time: about 121 GPU-hours estimated on one RTX A4000 | Yes | High | Resumable training; models in order of cost; drop AV-HuBERT first |
| R3 | Disk space: about 65 GB free, training outputs need tens of GB | No, recent | Medium | Delete data that can be regenerated; use a second disk |
| R4 | Our AV-HuBERT port or the pretrained weights do not work as expected | No, recent | Medium | Compare with reference outputs; report four models if it fails |
| R5 | Audio-visual models ignore the lips, since labels come from audio | Partly | High | Modality dropout; report visual-only results as the headline |
| R6 | Visual-only accuracy is very low (homophones, short words) | Partly | Medium | Compare with chance-level baselines; report Top-5 and per-class AP |
| R7 | Whisper errors and early word times in the spotting ground truth | Yes (Whisper errors) | High | Report automatic and verified ground truth separately; correct the offset or use forced alignment |
| R8 | Weak verification: small sample, machine second annotator | No, recent | High | State it clearly; a second human labels the shared words and a test subset |
| R9 | One presenter dominates the data | Yes | Low now | 15% cap per speaker in training (largest is 12.9%); report per speaker |
| R10 | Only one validation and two test speakers, all with large faces | No, recent | High | Bootstrap confidence intervals; state the limited generalisation |
| R11 | Off-screen speech passes the SyncNet filter | Yes | Low now | Checked by hand; threshold 2.5 kept |
| R12 | Legal and privacy: real faces, YouTube terms, names still in the code repository and some transcripts | No, recent | High | Mouth crops only, anonymous ids, gated access, remove names from the public repository, ask about ethics approval |
| R13 | Data loss or videos removed from YouTube | No, recent | Medium | Back up crops, manifests and the private id map |
| R14 | Fewer than 500 classes | Yes (happened) | Medium | Accept 479 lemma classes (see Revisions) |

### Risks that could change the project significantly

- **R2/R4:** fewer models and ablations. The benchmark and main comparison remain, but the upper-bound model could be missing.
- **R7/R8:** the claim changes from "hand-corrected ground truth" to "automatic ground truth with a partly verified subset", and spotting scores at IoU 0.75 become less reliable.
- **R12:** the public download could become access on request, or code and metadata only. This must be settled before step 7.

## Revisions (15 points)

### Changes to outcomes

| Item | Proposal | Revision | Reason |
|---|---|---|---|
| Vocabulary | 500+ classes | 479 lemma classes (primary), 334 surface classes (ablation) | Target not reached |
| Face size | Not used as a filter | Faces under 100 px removed (7.2 h, 3.8%) | SR could not recover them |
| Manual verification | 5% sample, Cohen's κ | 0.2% of words, 2% of sentences; κ and AC1; machine second annotator declared | Labelling capacity |
| Spotting ground truth | Hand-corrected | Partly human-checked sample (427 human, 3,173 machine); results on both automatic and verified ground truth | Labelling capacity |
| Release | Normalised crops; speaker_id and channel | 8-bit crops with normalisation statistics; anonymous speaker, channel and clip ids | File size, privacy |
| Models | Five | Committed: 3D-CNN + BiGRU, ResNet-18 + MS-TCN, SwinLip, AVKT. AV-HuBERT + LoRA if compute and the port allow | R2, R4 |
| Ablations | Five | Priority: surface vs. lemma, visual vs. audio-visual, context window; training-set size and SyncNet threshold if time allows | R2 |

The SyncNet ablation can only test thresholds stricter than the current ones.

### Timeline (Gantt chart: 12 months of 4 weeks each)

| Step | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M8 | M9 | M10 | M11 | M12 | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Weeks | 1–4 | 5–8 | 9–12 | 13–16 | 17–20 | 21–24 | 25–28 | 29–32 | 33–36 | 37–40 | 41–44 | 45–48 | |
| 1 Collection + filtering | 🟩 | 🟩 | 🟩 |  |  |  |  |  |  |  |  |  | Done |
| 2 ASR labelling | 🟩 | 🟩 | 🟩 |  |  |  |  |  |  |  |  |  | Done |
| 3 Mouth crops + SyncNet |  | 🟩 | 🟩 | 🟩 | 🟩 |  |  |  |  |  |  |  | Done |
| 4 Dataset + benchmark |  |  |  | 🟩 | 🟩 | 🟩 | 🟩 |  |  |  |  |  | Done |
| 5 Word classifiers |  |  |  |  | 🟩 | 🟩 | 🟩 | 🟩 | 🟩 | 🟩 |  |  | In progress |
| 6 Spotting + ablations |  |  |  |  |  |  |  | 🟦 | 🟦 | 🟦 | 🟦 |  | Planned |
| 7 Analysis + release |  |  |  |  |  |  |  |  |  | 🟦 | 🟦 | 🟦 | Planned |
| Key milestones |  |  | ◆ |  |  |  | ◆ |  |  | ◆ |  | ◆ |  |

🟩 completed or in progress · 🟦 planned · ◆ M3 clips generated, M7 dataset finalized, M10 baselines + ablations, M12 public release

**Monthly milestones:** M1 video collection + ASR pipeline setup. M2 ASR outputs + face detection kickoff. M3 clip generation (word + sentence). M4 dataset compilation + frequency analysis. M5 manual verification + benchmark design. M6 3D-CNN baseline training begins. M7 dataset finalized + spotting ground truth. M8 ResNet + MS-TCN training. M9 sliding-window spotting model. M10 AV-HuBERT fine-tuning + ablations. M11 error analysis + paper writing. M12 revision + public release + presentation.

### Workload

The work packages of the proposal stay the same. Since the data packages (WP-A to WP-C) are finished, all three members work on model training, evaluation, error analysis and writing.
