"""Download and verify model weights into --weights-dir (setup step, run once).

    python scripts/phase2/highres_enhance/test/download_weights.py --include realesrgan basicvsrpp phase2
    python scripts/phase2/highres_enhance/test/download_weights.py --include seedvr2 flashvsr

Writes ONLY under --weights-dir (default ~/sr_pilot/weights), which must be outside the
repo and the data folder. Existing files are verified, never re-downloaded or replaced;
a file that fails verification is reported and left alone for you to inspect.
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402
from highres_enhance.weights import WEIGHTS, verify_file, weight_path  # noqa: E402

GROUPS = {
    "realesrgan": ["realesrgan_x4plus", "realesrgan_x2plus", "realesr_general_x4v3"],
    "basicvsrpp": ["basicvsrpp"],
    "seedvr2": ["seedvr2"],
    "flashvsr": ["flashvsr"],
    "phase2": ["phase2"],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--weights-dir", type=Path, default=C.DEFAULT_WEIGHTS_DIR)
    p.add_argument("--data-dir", type=Path, default=C.DEFAULT_DATA_DIR,
                   help="only used to make sure --weights-dir is not inside it")
    p.add_argument("--include", nargs="+", default=["realesrgan", "basicvsrpp", "phase2"],
                   choices=sorted(GROUPS), help="weight groups to fetch")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def download(url: str, dst: Path, log) -> None:
    def once():
        with C.atomic_output(dst) as tmp:
            req = urllib.request.Request(url, headers={"User-Agent": "sr-pilot-downloader"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, t0, last = 0, time.time(), 0.0
                for block in iter(lambda: r.read(1 << 20), b""):
                    f.write(block)
                    done += len(block)
                    if time.time() - last > 10:
                        last = time.time()
                        pct = f"{100 * done / total:.0f}%" if total else f"{done / 2**20:.0f} MB"
                        log.info(f"  {dst.name}: {pct} ({done / 2**20 / max(time.time() - t0, 1e-6):.1f} MB/s)")
                if total and done != total:
                    raise OSError(f"incomplete download: {done} of {total} bytes")
    C.with_retries(once, f"download {url}", logger=log)


def main() -> int:
    args = parse_args()
    wdir = Path(args.weights_dir).expanduser()
    if C.is_within(wdir, args.data_dir) or C.is_within(wdir, C.REPO):
        raise C.UnsafeWriteError(f"--weights-dir {wdir} must be outside the repo and the data folder")
    # The guard's root is the weights folder for this script only.
    C._GUARD = None
    g = C.WriteGuard.__new__(C.WriteGuard)
    g.out_root, g.data_dir, g.roots = Path(C.norm(wdir)), Path(C.norm(args.data_dir)), [Path(C.norm(wdir))]
    C._GUARD = g
    log = C.setup_logging("download_weights", None, True)
    bad = 0
    for group in args.include:
        for model in GROUPS[group]:
            for wf in WEIGHTS[model]:
                dst = weight_path(wdir, wf)
                if dst.exists():
                    problem = verify_file(dst, wf)
                    log.info(f"[{model}] {wf.rel}: present, {'OK' if not problem else 'PROBLEM: ' + problem}")
                    bad += bool(problem)
                    continue
                if args.dry_run:
                    log.info(f"[{model}] would download {wf.url} -> {dst}")
                    continue
                log.info(f"[{model}] downloading {wf.url}")
                try:
                    download(wf.url, dst, log)
                except Exception as exc:  # noqa: BLE001
                    log.error(f"[{model}] download failed: {exc!r}")
                    bad += 1
                    continue
                problem = verify_file(dst, wf)
                digest = C.sha256_file(dst)
                log.info(f"[{model}] {wf.rel}: sha256 {digest} -> {'OK' if not problem else 'PROBLEM: ' + problem}")
                bad += bool(problem)
    if bad:
        log.error(f"{bad} weight file(s) missing or failed verification (see above)")
        return C.EXIT_PARTIAL
    log.info(f"weights ready in {wdir}")
    return C.EXIT_OK


if __name__ == "__main__":
    C.main_wrapper(main)
