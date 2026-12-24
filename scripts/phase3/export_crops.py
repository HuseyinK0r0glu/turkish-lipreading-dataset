"""Lay out the lip crops under the release ids: data/phase3/lip_crops/, next to release/.

make_release.py hides speaker names, so the release's npz_path values
(lip_crops/spk07/spk07_000123.npz) exist nowhere until this has run. Only the crops the
release refers to are exported, as hard links (no extra disk space; --copy for real
copies, needed when the output is on another drive). The crops themselves hold no names.

    uv run python scripts/phase3/export_crops.py            # after make_release.py
"""
import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import common as C


def n_frames(path):
    """Length of `frames` from the npy header, without decompressing the pixels."""
    with zipfile.ZipFile(path) as z, z.open("frames.npy") as f:
        version = np.lib.format.read_magic(f)
        read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                else np.lib.format.read_array_header_2_0)
        return read(f)[0][0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--phase3", type=C.Path, default=C.PHASE3)
    ap.add_argument("--out", type=C.Path, help="default: <phase3>/lip_crops")
    ap.add_argument("--copy", action="store_true", help="copy instead of hard-linking")
    args = ap.parse_args()
    C.utf8_stdout()
    rep = C.Report()
    rel = args.phase3 / "release"
    out = args.out or args.phase3 / "lip_crops"
    ids = json.loads(C.require(args.phase3 / "release_private" / "id_map.json",
                               "make_release.py").read_text("utf-8"))
    real = {anon: stem for stem, anon in ids["sources"].items()}
    speaker = {anon: slug for slug, anon in ids["speakers"].items()}

    need = {}   # release npz_path -> the last frame any item reads
    for path in sorted(rel.glob("words_*.csv")) + sorted(rel.glob("sentences_*.csv")):
        d = pd.read_csv(path, usecols=["npz_path", "frame_end"])
        for npz, end in d.groupby("npz_path").frame_end.max().items():
            need[npz] = max(end, need.get(npz, 0))
    if not need:
        raise SystemExit(f"no clips in {rel.as_posix()} - run make_release.py first")

    wanted, short = set(), []
    for npz, end in need.items():
        stem = Path(npz).stem
        src = C.ROOT / "data" / "lip_crops" / speaker[stem.split("_")[0]] / f"{real[stem]}.npz"
        dst = out / Path(npz).relative_to("lip_crops")
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()   # Phase 2 may have rewritten the source since the last export
        if args.copy:
            shutil.copy2(src, dst)
        else:
            os.link(src, dst)
        wanted.add(dst)
        if n_frames(dst) < end:
            short.append(npz)

    stale = [p for p in out.rglob("*.npz") if p not in wanted]
    for p in stale:
        p.unlink()
    assert not short, f"{len(short)} crops shorter than the frame_end that reads them: {short[:3]}"
    size = sum(p.stat().st_size for p in wanted)
    rep("Phase 3 export_crops")
    rep(f"  {len(wanted):,} npz files ({size / 1e9:.1f} GB, "
        f"{'copied' if args.copy else 'hard-linked'}) in {out.name}/; "
        f"{len(stale):,} stale removed")
    rep("  every npz_path in the release resolves and covers its frame range")
    rep.save(args.phase3 / "stats" / "export_report.txt")


if __name__ == "__main__":
    main()
