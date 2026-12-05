"""Phase 5 (plan §4.8): check a staged release package before anything is uploaded.

Runs on the package folder alone (plus the private maps, to know which real names must
NOT appear). Exit 0 = every check passed; 1 = at least one FAIL. Warnings do not fail.

  files       required files present; only .csv .json .md .txt .py .tar .sha256; no loose
              media (.mp4 .wav .png .jpg .npz ...)
  crops       every tar member is <source_key>.npz holding only frames / good / sync_conf /
              fps; frames (T, 88, 88) float16 and normalised (mean near 0); no audio
              array (all shards with --full, else the first and last of each split)
  names       no real speaker slug or channel name, no episode-title clip id
              ("_scene_"), no local or absolute path in any identifier column or JSON /
              Markdown file; transcripts that mention a presenter's name are COUNTED
              (warning: the text is kept as spoken)
  splits      speaker-disjoint splits, no channel_id shared by train and test, `split`
              column equal to the file's split; row counts equal Phase 3's release
              (unless the package is a --speakers subset)
  index       every source_key of a word / sentence row is in crops_index.csv and its
              frame_end fits the clip
  checksums   every file listed and matching (--no-hash-tars skips the big tars)
  license     README states a license (WARNING while none is chosen: do not upload)
  smoke       load_example.py runs; benchmark_eval.py scores a perfect submission 1.0

    uv run python scripts/phase5/check_release.py
    uv run python scripts/phase5/check_release.py --package artifacts/phase5/release/v1.0 --full
"""
import argparse
import io
import subprocess
import sys
import tarfile
import tempfile
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import common as C

ALLOWED = {".csv", ".json", ".md", ".txt", ".py", ".tar", ".sha256"}
REQUIRED = ["README.md", "words_train.csv", "words_val.csv", "words_test.csv",
            "sentences_val.csv", "sentences_test.csv", "vocab_surface.csv", "vocab_lemma.csv",
            "surface_to_lemma.csv", "splits.json", "speaker_table.csv", "norm_stats.json",
            "benchmark_eval.py", "load_example.py", "checksums.sha256",
            "spotting_gt/resolved/auto_lemma.csv", "spotting_gt/resolved/auto_surface.csv"]
ARRAYS = {"frames", "good", "sync_conf", "fps"}
TRANSCRIPT_COLS = {"text", "word_spans", "surface_form", "lemma", "label_surface",
                   "label_lemma", "class", "label_fix", "surface", "a", "b"}
FORBIDDEN_SUBSTR = ["_scene_", "lip_crops/", "data/phase", "/home/", "C:\\", "C:/",
                    "\\Users\\", "/Users/", "completed_by", "solo_clips"]


class Checks:
    def __init__(self, rep):
        self.rep, self.fails, self.warns = rep, [], []

    def ok(self, cond, msg, warn=False):
        if cond:
            self.rep(f"  ok    {msg}")
        elif warn:
            self.warns.append(msg)
            self.rep(f"  WARN  {msg}")
        else:
            self.fails.append(msg)
            self.rep(f"  FAIL  {msg}")
        return cond


def fold(text: str) -> str:
    t = C.turkish_lower(str(text)).replace("ı", "i")
    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))


def private_names():
    pd_ = C.p5() / "release" / "private"
    spk, ch = {}, {}
    if (pd_ / "speaker_map.csv").exists():
        t = pd.read_csv(pd_ / "speaker_map.csv", keep_default_na=False, dtype=str)
        spk = dict(zip(t.real, t.pseudonym))
    if (pd_ / "channel_map.csv").exists():
        t = pd.read_csv(pd_ / "channel_map.csv", keep_default_na=False, dtype=str)
        ch = dict(zip(t.real, t.pseudonym))
    return spk, ch


def check_files(pkg, ck):
    missing = [f for f in REQUIRED if not (pkg / f).exists()]
    ck.ok(not missing, f"required files present{': missing ' + str(missing) if missing else ''}")
    bad = [p.relative_to(pkg).as_posix() for p in pkg.rglob("*")
           if p.is_file() and p.suffix.lower() not in ALLOWED]
    ck.ok(not bad, f"only allowed file types{': ' + str(bad[:5]) if bad else ''}")


def check_crops(pkg, ck, full):
    idx_p = pkg / "crops_index.csv"
    if not idx_p.exists():
        ck.ok(False, "crops_index.csv present (metadata-only package?)", warn=True)
        return None
    idx = pd.read_csv(idx_p, keep_default_na=False)
    shards = sorted(idx.shard.unique())
    ck.ok(all((pkg / s).exists() for s in shards), f"{len(shards)} shards listed and present")
    pick = shards
    if not full:
        pick = []
        for split in sorted(idx.split.unique()):
            ss = sorted(idx[idx.split == split].shard.unique())
            pick += [ss[0]] + ([ss[-1]] if len(ss) > 1 else [])
    problems, n_mem, means, stds = [], 0, [], []
    for s in pick:
        with tarfile.open(pkg / s) as tar:
            names = tar.getnames()
            want = set(idx[idx.shard == s].member)
            if set(names) != want:
                problems.append(f"{s}: members differ from crops_index.csv")
            for m in tar.getmembers():
                n_mem += 1
                if not m.name.endswith(".npz") or "/" in m.name:
                    problems.append(f"{s}: member {m.name}")
                    continue
                z = np.load(io.BytesIO(tar.extractfile(m).read()))
                extra = set(z.files) - ARRAYS
                if extra:
                    problems.append(f"{s}/{m.name}: unexpected arrays {sorted(extra)}")
                fr = z["frames"]
                if fr.dtype != np.float16 or fr.ndim != 3 or fr.shape[1:] != (88, 88):
                    problems.append(f"{s}/{m.name}: frames {fr.dtype} {fr.shape}")
                    continue
                if len(means) < 200:
                    f32 = fr.astype(np.float32)
                    means.append(float(f32.mean()))
                    stds.append(float(f32.std()))
    ck.ok(not problems, f"crop arrays in {len(pick)} shard(s), {n_mem:,} members"
          + (f": {problems[:3]}" if problems else ""))
    if means:
        m, s = float(np.mean(means)), float(np.mean(stds))
        ck.ok(abs(m) < 1.0 and 0.3 < s < 3.0,
              f"crops look normalised (mean {m:.3f}, std {s:.3f} over {len(means)} clips)")
    return idx


def csv_files(pkg):
    return [p for p in pkg.rglob("*.csv")]


def check_names(pkg, ck):
    spk, ch = private_names()
    real = set(spk) | set(ch)
    if not real:
        ck.ok(False, "private speaker/channel maps found (cannot check names)", warn=True)
    hits = []
    for p in csv_files(pkg):
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        for col in df.columns:
            if col in TRANSCRIPT_COLS:
                continue
            vals = set(df[col].unique())
            bad = vals & real
            if bad:
                hits.append(f"{p.relative_to(pkg).as_posix()}:{col} has {sorted(bad)[:2]}")
            for sub in FORBIDDEN_SUBSTR:
                if any(sub in v for v in list(vals)[:200000]):
                    hits.append(f"{p.relative_to(pkg).as_posix()}:{col} contains '{sub}'")
                    break
    for p in list(pkg.rglob("*.json")) + list(pkg.rglob("*.md")) + list(pkg.rglob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="replace")
        for name in real:
            if f'"{name}"' in text or (len(name) > 6 and name in text and "_" in name):
                hits.append(f"{p.relative_to(pkg).as_posix()} mentions {name}")
        for sub in FORBIDDEN_SUBSTR:
            if sub in text:
                hits.append(f"{p.relative_to(pkg).as_posix()} contains '{sub}'")
    ck.ok(not hits, "no real speaker / channel name, title id or local path in identifiers"
          + (f": {hits[:4]}" if hits else ""))
    # spoken names in transcripts: counted, not removed
    tokens = {}
    for slug in spk:
        parts = [x for x in slug.split("_") if len(x) > 2]
        if len(parts) >= 2:
            tokens[slug] = " ".join(parts)
    n = 0
    for p in pkg.glob("sentences_*.csv"):
        t = pd.read_csv(p, usecols=["text"], dtype=str, keep_default_na=False).text.map(fold)
        for full in tokens.values():
            n += int(t.str.contains(full, regex=False).sum())
    ck.ok(n == 0, f"sentences whose transcript says a presenter's full name: {n}", warn=True)
    return spk


def check_splits(pkg, ck, subset):
    words = {s: pd.read_csv(pkg / f"words_{s}.csv", dtype=str, keep_default_na=False)
             for s in C.SPLITS}
    spk = {s: set(w.speaker_id) for s, w in words.items()}
    ck.ok(not (spk["train"] & spk["val"]) and not (spk["train"] & spk["test"])
          and not (spk["val"] & spk["test"]), "speaker-disjoint splits")
    chs = {s: set(w.channel_id) for s, w in words.items()}
    ck.ok(not (chs["train"] & chs["test"]), "no channel_id shared by train and test")
    ck.ok(all((w.split == s).all() for s, w in words.items()), "`split` column matches files")
    rel = C.phase3() / "release"
    if not subset and (rel / "words_train.csv").exists():
        for s in C.SPLITS:
            with open(rel / f"words_{s}.csv", "rb") as f:
                n3 = sum(1 for _ in f) - 1
            ck.ok(n3 == len(words[s]), f"words_{s}: {len(words[s]):,} rows = Phase 3 release "
                                       f"{n3:,}")
    return words


def check_index(pkg, ck, words, idx):
    if idx is None:
        return
    nf = dict(zip(idx.source_key, idx.n_frames.astype(int)))
    rows = [w[["source_key", "frame_end"]] for w in words.values()]
    for s in ("val", "test"):
        rows.append(pd.read_csv(pkg / f"sentences_{s}.csv", usecols=["source_key", "frame_end"],
                                dtype=str, keep_default_na=False))
    r = pd.concat(rows)
    missing = set(r.source_key) - set(nf)
    ck.ok(not missing, f"every row's source_key has crops ({len(nf):,} source clips)"
          + (f": {len(missing)} missing" if missing else ""))
    over = (r.frame_end.astype(int) > r.source_key.map(nf).fillna(0)).sum()
    ck.ok(over == 0, f"every frame range fits its clip ({over} over)")


def check_checksums(pkg, ck, hash_tars):
    lines = (pkg / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    listed = {}
    for ln in lines:
        h, _, name = ln.partition("  ")
        listed[name] = h
    files = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*")
             if p.is_file() and p.name != "checksums.sha256"}
    ck.ok(files == set(listed), f"checksums list every file ({len(files)})"
          + (f": unlisted {sorted(files - set(listed))[:3]}, missing "
             f"{sorted(set(listed) - files)[:3]}" if files != set(listed) else ""))
    bad = [n for n, h in listed.items() if (pkg / n).exists()
           and (hash_tars or not n.endswith(".tar")) and C.sha256_file(pkg / n) != h]
    ck.ok(not bad, "checksums match" + (f": {bad[:3]}" if bad else "")
          + ("" if hash_tars else " (tars skipped)"))


def check_license(pkg, ck):
    text = (pkg / "README.md").read_text(encoding="utf-8")
    head = text.split("---", 2)[1] if text.startswith("---") else ""
    has = "license:" in head and "not chosen" not in text.lower()
    ck.ok(has, "a license is stated (none chosen yet: do NOT upload until the owner sets one)",
          warn=True)


def smoke(pkg, ck, idx):
    py = sys.executable
    if idx is not None:
        p = subprocess.run([py, "-I", str(pkg / "load_example.py")], cwd=pkg,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        ck.ok(p.returncode == 0, "load_example.py runs" + (f": {p.stderr[-300:]}" if p.returncode
                                                         else f" -> {p.stdout.strip()[:120]}"))
    sys.path.insert(0, str(pkg))
    try:
        import importlib
        be = importlib.import_module("benchmark_eval")
        importlib.reload(be)
    finally:
        sys.path.pop(0)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        w = pd.read_csv(pkg / "words_test.csv", dtype=str, keep_default_na=False)
        w = w[w.in_vocab_lemma == "1"]
        pd.DataFrame({"clip_id": w.clip_id, "pred_1": w.label_lemma}).to_csv(td / "p.csv",
                                                                            index=False)
        r = be.score_words(pkg, td / "p.csv", "lemma")
        ck.ok(len(w) == 0 or abs(r["top1"] - 1.0) < 1e-9,
              f"scorer: perfect word predictions -> Top-1 {r['top1']}")
        g = pd.read_csv(pkg / "spotting_gt" / "resolved" / "auto_lemma.csv", dtype=str,
                        keep_default_na=False)
        pos = g[g.kind == "pos"]
        det = pd.DataFrame({"class": pos["class"], "clip_id": pos.clip_id,
                            "start_frame": pos.start_frame, "end_frame": pos.end_frame,
                            "score": 1.0, "positive": 1})
        det.to_csv(td / "d.csv", index=False)
        r = be.score_spotting(pkg, td / "d.csv", "lemma", "auto")
        m = r["localisation"]["0.5"]["map"]
        ap = r["sentence"]["macro_ap"]
        ck.ok(len(pos) == 0 or (abs(m - 1) < 1e-9 and abs(ap - 1) < 1e-9),
              f"scorer: perfect detections -> mAP@0.5 {m}, macro AP {ap}")


def run(package=None, full=False, hash_tars=True, subset=None, rep=None) -> dict:
    rep = rep or C.Report()
    pkg = Path(package) if package else C.p5() / "release" / "v1.0"
    rep(f"Phase 5 check_release {C.show(pkg)}")
    ck = Checks(rep)
    if not pkg.exists():
        ck.ok(False, f"{pkg} exists")
        return {"passed": False, "fails": ck.fails, "warnings": ck.warns}
    info = C.read_json(pkg / "splits.json", {}) or {}
    if subset is None:
        rel = C.read_json(C.phase3() / "release" / "splits.json", {}) or {}
        n_spk = sum(len(v) for v in (rel.get("speakers") or {}).values())
        have = sum(len(set(pd.read_csv(pkg / f"words_{s}.csv", usecols=["speaker_id"],
                                       dtype=str).speaker_id)) for s in C.SPLITS
                   if (pkg / f"words_{s}.csv").exists())
        subset = bool(n_spk) and have < n_spk
    check_files(pkg, ck)
    idx = check_crops(pkg, ck, full)
    check_names(pkg, ck)
    words = check_splits(pkg, ck, subset)
    check_index(pkg, ck, words, idx)
    check_checksums(pkg, ck, hash_tars)
    check_license(pkg, ck)
    smoke(pkg, ck, idx)
    passed = not ck.fails
    rep(f"\ncheck_release: {'PASSED' if passed else 'FAILED'} ({len(ck.fails)} failed, "
        f"{len(ck.warns)} warnings){' [subset package]' if subset else ''}")
    rep.save(C.p5() / "release" / "check_report.txt")
    return {"passed": passed, "fails": ck.fails, "warnings": ck.warns,
            "speakers_pseudonymous": bool(info.get("speakers_pseudonymous"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--package", type=Path, default=None)
    ap.add_argument("--full", action="store_true", help="open every shard")
    ap.add_argument("--no-hash-tars", action="store_true")
    args = ap.parse_args()
    C.utf8_stdout()
    res = run(args.package, args.full, not args.no_hash_tars)
    raise SystemExit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
