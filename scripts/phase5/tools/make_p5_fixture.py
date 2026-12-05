"""Build the Phase 5 smoke fixture: Phase 4's synthetic tree, run, plus what Phase 5 reads.

Phase 5 needs more than the Phase 4 smoke fixture has, so this builds on it without
changing any Phase 4 or Phase 3 code (they are only RUN, on a throw-away root):

  1. scripts/phase4/tools/make_smoke_fixture.build(root)        (Phase 4's own fixture)
  2. varied covariates: the Phase 4 fixture has one yaw / pitch / face size for every row;
     here each word and sentence row gets its own mean_yaw, mean_pitch (a per-speaker
     camera offset + head motion), face_height_px, mouth_width_px, lip_motion and clip
     syncnet_score, written identically into data/phase2 and data/phase3; splits.json gets
     the new word_clips.csv hash and the fields scripts/phase3/make_release.py expects
  3. Phase 4's smoke pipeline over it: run_pipeline.py --smoke-test --smoke-dir <root>
     (CPU, ~15 min: every model, both labelings, auto + verified GT)
  4. Phase 3 outputs Phase 5 reads that the Phase 4 fixture lacks: speaker_table.csv,
     verification/verified.csv + kappa.txt (synthetic verdicts), then Phase 3's own
     dataset_stats.py and make_release.py --norm-sample 0 on the fixture, and
     release/norm_stats.json equal to the stats Phase 4 trained with (cache/norm.json)

    uv run python scripts/phase5/tools/make_p5_fixture.py --out C:/tmp/p5_fixture
    uv run python scripts/phase5/tools/make_p5_fixture.py --out /tmp/p5 --skip-phase4
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P5 = HERE.parent
REPO = P5.parents[1]
P4 = REPO / "scripts" / "phase4"
for _p in (P5, P4, P4 / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import make_smoke_fixture  # noqa: E402
from lipspot.utils.atomic import sha256_file, write_csv, write_json  # noqa: E402

SPEAKER_PITCH = {"spk_a": -6.0, "spk_b": 3.0, "spk_c": -2.0, "spk_d": 5.0, "spk_e": -9.0,
                 "spk_val": 1.0, "spk_t1": -4.0, "spk_t2": 6.0}
SPEAKER_FACE = {"spk_a": 130, "spk_b": 145, "spk_c": 300, "spk_d": 420, "spk_e": 126,
                "spk_val": 380, "spk_t1": 520, "spk_t2": 470}


def _rng(key: str, seed: int):
    h = int(hashlib.sha1(f"{seed}:{key}".encode("utf-8")).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def covariates(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    df = df.copy()
    yaw, pitch, face, mouth, lip = [], [], [], [], []
    clip_sync = {}
    for cid, spk, npz in zip(df.clip_id, df.speaker_id, df.npz_path):
        r = _rng(cid, seed)
        yaw.append(round(float(np.clip(r.normal(0, 6), -22, 22)), 2))
        pitch.append(round(SPEAKER_PITCH.get(spk, 0) + float(r.normal(0, 4)), 2))
        f = SPEAKER_FACE.get(spk, 200) * float(r.uniform(0.9, 1.1))
        face.append(round(f))
        mouth.append(round(f * float(r.uniform(0.28, 0.34)), 1))
        lip.append(round(float(r.uniform(0.005, 0.09)), 4))
        if npz not in clip_sync:
            clip_sync[npz] = round(float(_rng(npz, seed).uniform(3.1, 10.5)), 3)
    df["mean_yaw"], df["mean_pitch"] = yaw, pitch
    df["face_height_px"], df["mouth_width_px"], df["lip_motion"] = face, mouth, lip
    df["syncnet_score"] = df.npz_path.map(clip_sync)
    return df


def patch_covariates(root: Path, seed: int):
    data = root / "data"
    files = [data / "phase2" / "word_clips.csv", data / "phase2" / "sentence_clips.csv"] + \
        sorted((data / "phase3").glob("word_*.csv")) + \
        sorted((data / "phase3").glob("sentence_*.csv"))
    for f in files:
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        cols = list(df.columns)
        df = covariates(df, seed)
        write_csv(df[cols], f)


def patch_splits(root: Path):
    p3 = root / "data" / "phase3"
    info = json.loads((p3 / "splits.json").read_text("utf-8"))
    info["input"]["sha256"] = sha256_file(root / "data" / "phase2" / "word_clips.csv")
    info["parameters"].update(min_train=1, min_speakers=1, cap_share=0.15,
                              keep_digits=False, stoplist=[])
    w = pd.concat([pd.read_csv(p3 / f"word_{s}.csv", dtype=str, keep_default_na=False)
                   for s in ("train", "val", "test")])
    for lab in ("surface", "lemma"):
        v = pd.read_csv(p3 / f"vocab_{lab}.csv")
        info["achieved"][lab].update(
            word_clips_in_vocab=int((w[f"in_vocab_{lab}"] == "1").sum()),
            train_clips_in_vocab=int(v.train_n.sum()), val_clips_in_vocab=int(v.val_n.sum()),
            test_clips_in_vocab=int(v.test_n.sum()), min_train_per_class=int(v.train_n.min()))
    write_json(p3 / "splits.json", info)


def speaker_table(root: Path):
    p3 = root / "data" / "phase3"
    w = pd.concat([pd.read_csv(p3 / f"word_{s}.csv", dtype=str, keep_default_na=False)
                   for s in ("train", "val", "test")])
    rows = []
    for spk, g in w.groupby("speaker_id"):
        rows.append({"speaker_id": spk, "words_phase2": len(g),
                     "channels": " | ".join(sorted(set(g.channel))),
                     "source_clips": g.npz_path.nunique(), "words_kept": len(g),
                     "words_in_vocab_surface": int((g.in_vocab_surface == "1").sum()),
                     "words_in_vocab_lemma": int((g.in_vocab_lemma == "1").sum()),
                     "split": g.split.iloc[0]})
    write_csv(pd.DataFrame(rows), p3 / "speaker_table.csv")


def verification(root: Path, seed: int):
    p3 = root / "data" / "phase3"
    rng = np.random.default_rng(seed)
    rows = []
    verdicts = ["correct", "wrong_word", "offscreen", "bad_crop", "unsure"]
    probs = [0.8, 0.08, 0.05, 0.04, 0.03]
    for split in ("train", "val", "test"):
        w = pd.read_csv(p3 / f"word_{split}.csv", dtype=str, keep_default_na=False)
        w = w[(w.in_vocab_surface == "1") | (w.in_vocab_lemma == "1")]
        pick = w.sample(frac=0.3, random_state=seed)
        for r in pick.itertuples(index=False):
            v = verdicts[rng.choice(len(verdicts), p=probs)]
            rows.append({"clip_id": r.clip_id, "kind": "word", "split": split,
                         "speaker_id": r.speaker_id, "n_annotators": 1 + int(rng.random() < 0.1),
                         "verdicts": v, "verified": int(v == "correct"),
                         "label_fix": "bir" if v == "wrong_word" else ""})
    for split in ("val", "test"):
        s = pd.read_csv(p3 / f"sentence_{split}.csv", dtype=str, keep_default_na=False)
        for r in s.sample(frac=0.2, random_state=seed).itertuples(index=False):
            rows.append({"clip_id": r.clip_id, "kind": "sentence", "split": split,
                         "speaker_id": r.speaker_id, "n_annotators": 1, "verdicts": "correct",
                         "verified": 1, "label_fix": ""})
    ver = p3 / "verification"
    write_csv(pd.DataFrame(rows), ver / "verified.csv")
    (ver / "kappa.txt").write_text("synthetic fixture: kappa not measured\n", encoding="utf-8")


def run_py(args, env=None):
    p = subprocess.run([sys.executable] + [str(a) for a in args], cwd=REPO, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise SystemExit(f"failed: {' '.join(map(str, args))}\n{p.stdout[-2000:]}\n"
                         f"{p.stderr[-2000:]}")
    return p.stdout


def build(out: Path, seed: int = 2026, skip_phase4: bool = False, log=print) -> dict:
    out = Path(out).resolve()
    if not (out / "data").exists():
        info = make_smoke_fixture.build(out)
        log(f"  Phase 4 fixture: {info}")
        patch_covariates(out, seed)
        patch_splits(out)
    p4_art = out / "artifacts" / "phase4"
    if not skip_phase4 and not (p4_art / "pipeline_state.json").exists():
        log("  running Phase 4 smoke pipeline on it (CPU, ~15 min) ...")
        stdout = run_py([P4 / "run_pipeline.py", "--smoke-test", "--smoke-dir", out])
        log("  " + stdout.strip().splitlines()[-1])
    p3 = out / "data" / "phase3"
    speaker_table(out)
    verification(out, seed)
    run_py([REPO / "scripts" / "phase3" / "dataset_stats.py", "--phase3", p3])
    run_py([REPO / "scripts" / "phase3" / "make_release.py", "--phase3", p3,
            "--norm-sample", "0"])
    cache = p4_art / "cache" / "norm.json"
    norm = json.loads(cache.read_text("utf-8")) if cache.exists() else \
        {"mean": 0.45, "std": 0.15, "npz_files_sampled": 0, "seed": seed}
    norm.update(scale="pixel / 255", source="train source clips, all frames (fixture: "
                "copied from Phase 4 cache/norm.json)")
    write_json(p3 / "release" / "norm_stats.json", norm)
    return {"root": out.as_posix(), "phase4": (p4_art / "pipeline_state.json").exists()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-phase4", action="store_true")
    args = ap.parse_args()
    os.environ.pop("LIPSPOT_ROOT", None)
    os.environ.pop("LIPSPOT_ARTIFACTS", None)
    print(json.dumps(build(args.out, args.seed, args.skip_phase4), indent=1), flush=True)


if __name__ == "__main__":
    main()
