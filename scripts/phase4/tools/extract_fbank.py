"""Audio features for the AV models -> artifacts/phase4/cache/fbank/ (plan §1.3).

Every source clip referenced by word_{train,val,test}.csv or sentence_{val,test}.csv:
mp4 (`source_clip`) -> mono 16 kHz -> logfbank(26) stacked x4 -> (T_a, 104) float16, one
row per 25 fps frame of AUDIO time. Resumable (existing files are kept, a truncated one
is redone), parallel (spawn processes), atomic per file. Writes cache/clip_index.csv
(npz_path, speaker, T_frames, fbank_file, T_audio, has_audio, error). Clips without an
mp4 or without audio drop out of AV runs; the count is printed and in the index.
The runner calls it only when an AV model or arm is selected (~3.6 GB for the corpus).

    uv run python scripts/phase4/tools/extract_fbank.py
    uv run python scripts/phase4/tools/extract_fbank.py --workers 12 --limit 200
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lipspot import paths  # noqa: E402
from lipspot.datasets import fbank as FB, manifest as M  # noqa: E402
from lipspot.utils import hardware  # noqa: E402
from lipspot.utils.atomic import write_csv  # noqa: E402
from lipspot.utils.logging import Report, utf8_stdout  # noqa: E402


def clips() -> pd.DataFrame:
    p3 = paths.phase3()
    cols = ["npz_path", "speaker_id", "source_clip"]
    parts = [M.read_csv(p3 / f"word_{s}.csv", usecols=cols) for s in ("train", "val", "test")]
    parts += [M.read_csv(p3 / f"sentence_{s}.csv", usecols=cols) for s in ("val", "test")]
    return pd.concat(parts).drop_duplicates("npz_path").sort_values("npz_path")


def run(workers=None, limit=None, rep=None) -> dict:
    rep = rep or Report()
    cache = paths.cache()
    df = clips()
    if limit:
        df = df.head(limit)
    jobs = [(str(cache), r.npz_path, r.speaker_id, str(paths.resolve(r.source_clip)),
             str(paths.resolve(r.npz_path))) for r in df.itertuples(index=False)]
    workers = hardware.default_workers() if workers is None else workers
    rep(f"extract_fbank: {len(jobs):,} source clips, {workers} workers -> "
        f"{paths.show(cache / 'fbank')}")
    t0, rows = time.time(), []
    if workers > 0:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            for i, row in enumerate(ex.map(FB.extract_one, jobs, chunksize=8)):
                rows.append(row)
                if (i + 1) % 2000 == 0:
                    rep(f"  {i + 1:,}/{len(jobs):,} ({time.time() - t0:.0f} s)")
    else:
        rows = [FB.extract_one(j) for j in jobs]
    out = pd.DataFrame(rows, columns=["npz_path", "speaker", "T_frames", "fbank_file",
                                      "T_audio", "has_audio", "error"])
    write_csv(out, cache / "clip_index.csv")
    n_audio = int(out.has_audio.sum())
    rep(f"  {n_audio:,} with audio, {len(out) - n_audio:,} without "
        f"({out.error.value_counts().to_dict() if (out.error != '').any() else 'no errors'}); "
        f"{time.time() - t0:.0f} s")
    return {"clips": len(out), "with_audio": n_audio, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N clips (a quick check)")
    args = ap.parse_args()
    utf8_stdout()
    run(args.workers, args.limit)


if __name__ == "__main__":
    main()
