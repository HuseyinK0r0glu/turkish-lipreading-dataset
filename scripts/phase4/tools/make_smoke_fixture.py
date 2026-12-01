"""Build the synthetic smoke-test fixture: a miniature repo tree with Phase 2/3 outputs.

Plan §7.2. Everything Phase 4 reads exists, in the real schemas, at its real relative
path, under a throw-away root that LIPSPOT_ROOT points at:

  data/lip_crops/<speaker>/<stem>.npz          88x88 uint8 frames, good, sync_conf, fps
  data/<speaker>_solo_clips/<stem>.mp4         audio only (AAC), so extract_fbank runs for
                                               real (without ffmpeg: --audio none)
  data/phase2/word_clips.csv sentence_clips.csv
  data/phase3/word_{train,val,test}.csv  sentence_{val,test}.csv  vocab_{surface,lemma}.csv
              surface_to_lemma.csv  splits.json  spotting_gt/{queries,negatives,classes,
              test_gt_verified}.csv

8 speakers (train 5 / val 1 / test 2, the test speakers on their own two channels),
16 surface forms -> 12 lemma classes (Turkish letters on purpose), plus out-of-vocabulary
words. Each surface form has a planted visual pattern on its core frames (stripes or a
checkerboard at one of six periods) and a planted pair of tones in its audio, so a
working model reaches Top-1 > 0.9 within a few hundred steps and a broken one does not.
Word rows go through the same frame math as Phase 2 (lipspot.contract, itself checked
against segments.py), including words at clip edges, negative and positive SyncNet
offsets, and track gaps between sentences.

    uv run python scripts/phase4/tools/make_smoke_fixture.py --out C:/tmp/lipspot_smoke
    uv run python scripts/phase4/tools/make_smoke_fixture.py --out /tmp/fx --audio none
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipspot import contract as K  # noqa: E402
from lipspot.utils.atomic import sha256_file, write_csv, write_json  # noqa: E402

# surface_form, label_surface, label_lemma
WORDS = [
    ("için", "için", "için"), ("bir", "bir", "bir"), ("İstanbul", "istanbul", "istanbul"),
    ("İstanbul'da,", "istanbul'da", "istanbul"), ("şey", "şey", "şey"), ("ılık", "ılık", "ılık"),
    ("değil", "değil", "değil"), ("çok", "çok", "çok"), ("göre", "göre", "göre"),
    ("ülke", "ülke", "ülke"), ("ülkede", "ülkede", "ülke"), ("yaptı", "yaptı", "yapmak"),
    ("yapıyor", "yapıyor", "yapmak"), ("Türkiye", "türkiye", "türkiye"),
    ("Türkiye'nin", "türkiye'nin", "türkiye"), ("ağır", "ağır", "ağır"),
]
OOV = [("xyzzy", "", ""), ("blorp", "", "")]
SPEAKERS = {  # speaker -> (split, channel)
    "spk_a": ("train", "Kanal A"), "spk_b": ("train", "Kanal A"), "spk_c": ("train", "Kanal B"),
    "spk_d": ("train", "Kanal C"), "spk_e": ("train", "Kanal Ç"),
    "spk_val": ("val", "Kanal V"), "spk_t1": ("test", "Test Bir"), "spk_t2": ("test", "Test İki"),
}
SEED = 2026
FAMILIES = ("h", "v", "c", "rings", "grid", "chevron")   # all unchanged by a horizontal flip
PERIODS = (6, 12, 24)


def pattern(k: int) -> np.ndarray:
    """Planted 88x88 pattern of word index k, values in [-1, 1]: 6 families x 3 periods,
    every one mirror-symmetric (the horizontal-flip augmentation cannot confuse them)."""
    fam, per = FAMILIES[k % len(FAMILIES)], PERIODS[(k // len(FAMILIES)) % len(PERIODS)]
    c = (K.CROP - 1) / 2
    y, x = np.mgrid[0:K.CROP, 0:K.CROP].astype(np.float32)
    sq = lambda t: np.sign(np.sin(2 * np.pi * t / per) + 1e-9)  # noqa: E731
    out = {"h": sq(y), "v": sq(np.abs(x - c)), "c": sq(y) * sq(np.abs(x - c)),
           "rings": sq(np.hypot(y - c, x - c)),
           "grid": np.where((y % per < 2) | (np.abs(x - c) % per < 2), 1.0, -1.0),
           "chevron": sq(np.abs(x - c) + y)}
    return out[fam].astype(np.float32)


def tones(k: int):
    base = [180, 260, 370, 520, 700, 950, 1250, 1600, 2000, 2500, 3100, 3800, 4600, 5500,
            6500, 7400, 300, 4200]
    return base[k % len(base)], base[(k * 7 + 3) % len(base)]


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def write_audio(path: Path, wave: np.ndarray, exe: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(wave, -1, 1) * 32000).astype(np.int16).tobytes()
    cmd = [exe, "-v", "error", "-y", "-f", "s16le", "-ar", str(K.AUDIO_RATE), "-ac", "1",
           "-i", "-", "-c:a", "aac", "-b:a", "96k", str(path)]
    p = subprocess.run(cmd, input=pcm, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode("utf-8", "replace")[-300:])


def make_clip(rng, speaker, clip_no, vocab_k):
    """One source clip: 1-2 'Whisper segments' of 3-5 words separated by pauses."""
    offset = int(rng.choice([-3, -2, -1, 0, 1, 2, 3]))
    n_seg = int(rng.integers(1, 3))
    t = 0.04 if clip_no % 3 == 0 else round(float(rng.uniform(0.3, 0.8)) / 0.02) * 0.02
    segments, gaps = [], []
    for s in range(n_seg):
        words = []
        for _ in range(int(rng.integers(3, 6))):
            k = int(rng.integers(len(vocab_k))) if rng.random() > 0.1 else \
                len(WORDS) + int(rng.integers(len(OOV)))
            lo, hi = (0.28, 0.56) if rng.random() > 0.08 else (0.72, 1.0)   # some > W=19
            dur = round(float(rng.uniform(lo, hi)) / 0.02) * 0.02
            words.append({"k": k, "start_sec": round(t, 2), "end_sec": round(t + dur, 2)})
            t += dur + round(float(rng.uniform(0.36, 0.5)) / 0.02) * 0.02
        segments.append(words)
        if s < n_seg - 1:
            gaps.append(t - 0.3)          # a track gap in the pause between segments
            t += 0.4
    last_end = segments[-1][-1]["end_sec"]
    tail = clip_no % 4 == 1               # every 4th clip ends exactly on its last word
    n = K.frame_of(last_end) + offset if tail else K.frame_of(last_end + 0.5) + offset
    n = max(n, 30)
    return offset, segments, gaps, n


def render(rng, n, offset, segments, gaps, brightness, noise):
    frames = rng.normal(brightness, noise, size=(n, K.CROP, K.CROP))
    good = np.ones(n, bool)
    for words in segments:
        for w in words:
            span = K.span_frames(n, offset, w["start_sec"], w["end_sec"])
            if span:
                frames[span[0]:span[1]] += 55 * pattern(w["k"])
    for g in gaps:
        f = K.frame_of(g) + offset
        good[max(0, f):max(0, f + 2)] = False
    return np.clip(frames, 0, 255).astype(np.uint8), good


def audio_wave(rng, n_samples, segments):
    wave = rng.normal(0, 0.01, n_samples)
    for words in segments:
        for w in words:
            a, b = int(w["start_sec"] * K.AUDIO_RATE), int(w["end_sec"] * K.AUDIO_RATE)
            b = min(b, n_samples)
            tt = np.arange(b - a) / K.AUDIO_RATE
            f1, f2 = tones(w["k"])
            wave[a:b] += 0.3 * np.sin(2 * np.pi * f1 * tt) + 0.2 * np.sin(2 * np.pi * f2 * tt)
    return wave


def build(out: Path, clips_per_speaker: int = 8, audio: str = "auto", neg_per_class: int = 6,
          min_positives: int = 2, seed: int = SEED) -> dict:
    out = Path(out)
    data = out / "data"
    rng = np.random.default_rng(seed)
    exe = ffmpeg() if audio in ("auto", "mp4") else None
    if audio == "mp4" and not exe:
        raise SystemExit("--audio mp4 needs ffmpeg on PATH (or imageio-ffmpeg)")
    vocab_k = list(range(len(WORDS)))
    word_rows, sent_rows = [], []
    for spk_i, (speaker, (split, channel)) in enumerate(SPEAKERS.items()):
        n_clips = clips_per_speaker * {"train": 3, "val": 4, "test": 4}[split] // 2
        brightness, noise = 105 + 6 * spk_i, 6 + spk_i % 3
        for c in range(n_clips):
            offset, segments, gaps, n = make_clip(rng, speaker, c, vocab_k)
            stem = f"{speaker}_Haber_Bülteni_{c:03d}_scene_{c:04d}_{c * 10:.2f}-{c * 10 + 7:.2f}"
            npz_rel = f"data/lip_crops/{speaker}/{speaker}_Haber_{c:03d}_{K.hashed_name(stem, 10)}.npz"
            mp4_rel = f"data/{speaker}_solo_clips/{stem}.mp4"
            frames, good = render(rng, n, offset, segments, gaps, brightness, noise)
            npz = out / npz_rel
            npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(npz, frames=frames, good=good,
                                sync_conf=np.full(n, 5.0, np.float32), fps=np.int16(K.FPS))
            if exe:
                n_samples = int(round((n - offset) / K.FPS * K.AUDIO_RATE)) + K.AUDIO_RATE // 5
                write_audio(out / mp4_rel, audio_wave(rng, max(n_samples, 1), segments), exe)
            spine = {"npz_path": npz_rel, "speaker_id": speaker, "channel": channel,
                     "source_clip": mp4_rel, "source_video": f"{speaker}_{c}.mp4",
                     "face_height_px": str(120 + 10 * spk_i), "fps": "25",
                     "syncnet_score": "5.1", "syncnet_offset": str(offset),
                     "lip_motion": "0.03", "mean_yaw": "0.1", "mean_pitch": "-2.0"}
            widx = 0
            for s_idx, words in enumerate(segments):
                for w in words:
                    wid = f"{stem}_w{widx:04d}"
                    widx += 1
                    span = K.span_frames(n, offset, w["start_sec"], w["end_sec"])
                    if span is None or not good[span[0]:span[1]].all():
                        continue
                    a, b, full = K.padded_window(good, *span)
                    surface, lab_s, lab_l = (WORDS + OOV)[w["k"]]
                    conf = float(rng.uniform(0.55, 1.0))
                    word_rows.append({**spine, "clip_id": wid, "frame_start": a, "frame_end": b,
                                      "clip_start_sec": round(a / K.FPS, 3),
                                      "clip_end_sec": round(b / K.FPS, 3), "n_frames": b - a,
                                      "mouth_width_px": "30.0", "surface_form": surface,
                                      "lemma": lab_l or surface,   # OOV: already lower
                                      "word_start_sec": w["start_sec"],
                                      "word_end_sec": w["end_sec"],
                                      "confidence": round(conf, 4),
                                      "manual_review": int(conf < 0.6),
                                      "word_sync_conf": round(float(rng.uniform(2.5, 9.0)), 4),
                                      "track_ok": int(full),
                                      "_k": w["k"], "_split": split, "_ls": lab_s, "_ll": lab_l})
                start, end = words[0]["start_sec"], words[-1]["end_sec"]
                span = K.span_frames(n, offset, start, end)
                if span is None or not good[span[0]:span[1]].all():
                    continue
                a, b = span
                spans = [{"surface_form": (WORDS + OOV)[w["k"]][0],
                          "lemma": (WORDS + OOV)[w["k"]][2] or (WORDS + OOV)[w["k"]][0],
                          "start_sec": round(w["start_sec"] + offset / K.FPS - a / K.FPS, 3),
                          "end_sec": round(w["end_sec"] + offset / K.FPS - a / K.FPS, 3),
                          "_k": w["k"]} for w in words]
                sent_rows.append({**spine, "clip_id": f"{stem}_s{s_idx:03d}",
                                  "frame_start": a, "frame_end": b, "n_frames": b - a,
                                  "clip_start_sec": round(a / K.FPS, 3),
                                  "clip_end_sec": round(b / K.FPS, 3), "mouth_width_px": "30.0",
                                  "text": " ".join(x["surface_form"] for x in spans),
                                  "sentence_start_sec": start, "sentence_end_sec": end,
                                  "split_index": "", "n_words": len(words),
                                  "sentence_sync_conf": "5.0",
                                  "_spans": spans, "_split": split})
    words = pd.DataFrame(word_rows)
    sents = pd.DataFrame(sent_rows)
    return _write_phase23(out, words, sents, neg_per_class, min_positives, seed)


def _write_phase23(out, words, sents, neg_per_class, min_positives, seed):
    p2, p3 = out / "data" / "phase2", out / "data" / "phase3"
    word_fields = ["clip_id", "npz_path", "frame_start", "frame_end", "speaker_id", "channel",
                   "source_clip", "source_video", "face_height_px", "mouth_width_px",
                   "clip_start_sec", "clip_end_sec", "n_frames", "fps", "syncnet_score",
                   "syncnet_offset", "lip_motion", "mean_yaw", "mean_pitch", "surface_form",
                   "lemma", "word_start_sec", "word_end_sec", "confidence", "manual_review",
                   "word_sync_conf", "track_ok"]
    sent_fields = word_fields[:19] + ["text", "sentence_start_sec", "sentence_end_sec",
                                      "split_index", "n_words", "sentence_sync_conf",
                                      "word_spans"]
    sents["word_spans"] = [json.dumps([{k: v for k, v in s.items() if k != "_k"} for s in sp],
                                      ensure_ascii=False) for sp in sents["_spans"]]
    write_csv(words[word_fields], p2 / "word_clips.csv")
    write_csv(sents[sent_fields], p2 / "sentence_clips.csv")

    # ---- Phase 3: filter like build_splits.py, labels, splits ----
    keep = (words.track_ok == 1) & (words.n_frames >= 9) & \
           ((words.word_end_sec - words.word_start_sec) >= 0.04)
    keep &= ~((words.manual_review == 1) & words._split.isin(["val", "test"]))
    w = words[keep].copy()
    w["label_surface"], w["label_lemma"] = w._ls, w._ll
    w["split"] = w._split
    w["in_vocab_surface"] = (w._ls != "").astype(int)
    w["in_vocab_lemma"] = (w._ll != "").astype(int)
    cols = word_fields + ["label_surface", "label_lemma", "split", "in_vocab_surface",
                          "in_vocab_lemma"]
    for split in K.SPLITS:
        write_csv(w.loc[w.split == split, cols], p3 / f"word_{split}.csv")
    vocab = {}
    for lab, col in [("surface", "label_surface"), ("lemma", "label_lemma")]:
        iv = w[w[col] != ""]
        n = pd.crosstab(iv[col], iv.split).reindex(columns=list(K.SPLITS), fill_value=0)
        tr = iv[iv.split == "train"]
        v = pd.DataFrame({"train_n": n["train"], "val_n": n["val"], "test_n": n["test"],
                          "n_speakers": tr.groupby(col).speaker_id.nunique(),
                          "n_channels": tr.groupby(col).channel.nunique()}).fillna(0).astype(int)
        v = v.sort_values(["train_n", "val_n"], ascending=False)   # NOT alphabetical
        v.index.name = "class"
        write_csv(v.reset_index(), p3 / f"vocab_{lab}.csv")
        vocab[lab] = list(v.index)
    s2l = (w[(w.in_vocab_surface == 1)].groupby(["label_surface", "label_lemma"]).size()
           .reset_index(name="n").rename(columns={"label_surface": "surface",
                                                  "label_lemma": "lemma"}))
    s2l["in_vocab_surface"], s2l["in_vocab_lemma"] = 1, 1
    write_csv(s2l, p3 / "surface_to_lemma.csv")

    sents["split"] = sents._split
    for split in ["val", "test"]:
        write_csv(sents.loc[sents.split == split, sent_fields + ["split"]],
                  p3 / f"sentence_{split}.csv")

    # ---- spotting GT, as build_spotting_set.py builds it ----
    q_rows = []
    held = sents[sents.split.isin(["val", "test"])]
    for _, r in held.iterrows():
        length = r.n_frames / K.FPS
        for sp in r._spans:
            surface, lab_s, lab_l = (WORDS + OOV)[sp["_k"]]
            s, e = min(max(sp["start_sec"], 0.0), length), min(max(sp["end_sec"], 0.0), length)
            f0 = min(int(round(s * K.FPS)), r.n_frames - 1)
            f1 = min(max(f0 + 1, int(round(e * K.FPS))), r.n_frames)
            for lab, cls in [("surface", lab_s), ("lemma", lab_l)]:
                if cls and cls in vocab[lab]:
                    q_rows.append((cls, lab, r.split, r.clip_id, round(s, 3), round(e, 3),
                                   f0, f1, surface))
    q = pd.DataFrame(q_rows, columns=list(K.QUERY_COLUMNS)).sort_values(
        ["labeling", "class", "split", "clip_id", "start_sec"])
    gt = p3 / "spotting_gt"
    write_csv(q, gt / "queries.csv")
    pool = {s: held.loc[held.split == s, "clip_id"].to_numpy() for s in ["val", "test"]}
    containing = q.groupby(["labeling", "class", "split"]).clip_id.agg(set).to_dict()
    rows, negs = [], []
    for lab in K.LABELINGS:
        for cls in sorted(vocab[lab]):
            row = {"class": cls, "labeling": lab}
            for s in ["val", "test"]:
                has = containing.get((lab, cls, s), set())
                row[f"{s}_occurrences"] = int(((q.labeling == lab) & (q["class"] == cls)
                                               & (q.split == s)).sum())
                row[f"{s}_pos_sentences"] = len(has)
                row[f"{s}_neg_sentences"] = len(pool[s]) - len(has)
            row["evaluable"] = int(row["test_pos_sentences"] >= min_positives)
            rows.append(row)
            if not row["evaluable"]:
                continue
            for s in ["val", "test"]:
                has = containing.get((lab, cls, s), set())
                r2 = np.random.default_rng([seed, len(cls), len(s), K.LABELINGS.index(lab)])
                cand = [c for c in r2.permutation(pool[s]) if c not in has][:neg_per_class]
                negs += [(cls, lab, s, c) for c in cand]
    classes = pd.DataFrame(rows)
    write_csv(classes, gt / "classes.csv")
    write_csv(pd.DataFrame(negs, columns=list(K.NEGATIVE_COLUMNS)), gt / "negatives.csv")

    # ---- a hand-"verified" test GT, as score_kappa.py would write it ----
    rv = np.random.default_rng(seed + 1)
    tq = q[q.split == "test"].copy()
    picked = tq.sample(frac=0.6, random_state=seed)
    ver = []
    for _, r in picked.iterrows():
        u = rv.random()
        if u < 0.15:
            continue                                   # 'unsure': absent from the file
        present = int(u >= 0.3)
        shift = round(float(rv.uniform(-0.08, 0.08)), 3)
        s, e = (round(r.start_sec + shift, 3), round(r.end_sec + shift, 3)) if present else \
               (None, None)
        ver.append({"class": r["class"], "labeling": r.labeling, "clip_id": r.clip_id,
                    "start_sec": s, "end_sec": e,
                    "start_frame": None if s is None else int(round(s * K.FPS)),
                    "end_frame": None if e is None else int(round(e * K.FPS)),
                    "present": present, "auto_start_sec": str(r.start_sec),
                    "auto_end_sec": str(r.end_sec), "surface_form": r.surface_form})
    vdf = pd.DataFrame(ver, columns=["class", "labeling", "clip_id", "start_sec", "end_sec",
                                     "start_frame", "end_frame", "present", "auto_start_sec",
                                     "auto_end_sec", "surface_form"])
    vdf["start_frame"] = vdf["start_frame"].astype("Int64")
    vdf["end_frame"] = vdf["end_frame"].astype("Int64")
    write_csv(vdf, gt / "test_gt_verified.csv")

    split_of = {s: v[0] for s, v in SPEAKERS.items()}
    info = {
        "created": "fixture",
        "input": {"path": "data/phase2/word_clips.csv", "rows": int(len(words)),
                  "sha256": sha256_file(p2 / "word_clips.csv")},
        "speakers": {s: sorted(k for k, v in split_of.items() if v == s) for s in K.SPLITS},
        "channels": {s: sorted({SPEAKERS[k][1] for k, v in split_of.items() if v == s})
                     for s in K.SPLITS},
        "parameters": {"seed": seed, "require_track_ok": True, "min_frames": 9,
                       "min_word_sec": 0.04, "eval_drop_manual_review": True},
        "rows": {s: int((w.split == s).sum()) for s in K.SPLITS},
        "achieved": {lab: {"classes": len(vocab[lab])} for lab in K.LABELINGS},
        "spotting": {"min_positives": min_positives, "neg_per_class": neg_per_class},
    }
    write_json(p3 / "splits.json", info)
    return {"root": out.as_posix(), "word_rows": int(len(words)), "kept": int(len(w)),
            "sentences": int(len(sents)), "classes": {k: len(v) for k, v in vocab.items()},
            "audio": bool((out / sents.source_clip.iloc[0]).exists())}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clips-per-speaker", type=int, default=8)
    ap.add_argument("--audio", choices=["auto", "mp4", "none"], default="auto")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    info = build(args.out, args.clips_per_speaker, args.audio, seed=args.seed)
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
