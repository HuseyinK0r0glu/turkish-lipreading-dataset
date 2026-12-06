"""Prove the pilot changed nothing in the data folder: snapshot before, compare after.

    python integrity_check.py snapshot --out-root ~/sr_pilot/phase2_sr_test      # before step 01
    python integrity_check.py compare  --out-root ~/sr_pilot/phase2_sr_test      # after step 05

`snapshot` records size, mtime and sha256 of <data-dir>/reporter_clips.csv and every
<data-dir>/phase2/*.csv, plus the listing of <data-dir>'s top level, in
<out-root>/report/integrity_start.json (written once, never replaced).
`compare` takes a new snapshot -- also re-hashing the sampled source clips and
transcripts against the hashes step 02 recorded -- writes
report/integrity_end_<time>.json and exits 1 if anything differs.
--quick skips the sha256 (size + mtime only) for slow mounts.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # scripts/phase2

from highres_enhance import common as C  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("action", choices=["snapshot", "compare"])
    C.add_common_args(p)
    p.add_argument("--quick", action="store_true", help="size + mtime only, no sha256 (slow mounts)")
    p.add_argument("--hash-max-mb", type=float, default=None,
                   help="hash only files up to this size; larger ones get size + mtime")
    return p.parse_args()


def sample_checks(layout, data_dir, log):
    """Re-hash each sampled source clip / transcript and compare with step 02's record."""
    rows = C.read_csv(layout.samples_csv)
    out = []
    for r in rows:
        for rel, key in ((r["clip_file"], "source_sha256"), (r["transcript_json"], "transcript_sha256")):
            p = C.data_path(data_dir, rel)
            now = C.with_retries(lambda: C.sha256_file(p), f"hash {rel}", logger=log) if p.exists() else None
            out.append({"file": rel, "recorded": r.get(key, ""), "now": now, "ok": now == r.get(key)})
    return out


def compare(layout, args, log) -> dict:
    start_path = layout.report / "integrity_start.json"
    if not start_path.exists():
        raise FileNotFoundError(f"{start_path} missing: run `integrity_check.py snapshot` before step 01")
    start = C.read_json(start_path)
    end = C.integrity_snapshot(args.data_dir, list(start["files"]), full_hash=start["full_hash"] and not args.quick,
                               logger=log, hash_max_mb=start.get("hash_max_mb"))
    res = C.integrity_compare(start, end)
    res["samples"] = sample_checks(layout, args.data_dir, log) if layout.samples_csv.exists() else []
    res["samples_ok"] = all(s["ok"] for s in res["samples"])
    res["ok"] = res["ok"] and res["samples_ok"]
    res["start_taken_at"], res["end_taken_at"] = start["taken_at"], end["taken_at"]
    res["full_hash"] = end["full_hash"]
    if not args.dry_run:
        C.atomic_write_json(layout.report / f"integrity_end_{time.strftime('%Y%m%d-%H%M%S')}.json",
                            {"snapshot": end, "comparison": res})
    return res


def main() -> int:
    args = parse_args()
    layout, log = C.resolve_common(args, f"integrity_{args.action}")
    if args.action == "snapshot":
        path = layout.report / "integrity_start.json"
        if path.exists():
            log.info(f"start snapshot already taken: {path} ({C.read_json(path)['taken_at']}); keeping it")
            return C.EXIT_OK
        rels = C.integrity_targets(args.data_dir)
        if args.dry_run:
            log.info(f"dry run: would snapshot {rels} in {args.data_dir}")
            return C.EXIT_OK
        snap = C.integrity_snapshot(args.data_dir, rels, full_hash=not args.quick, logger=log,
                                    hash_max_mb=args.hash_max_mb)
        C.atomic_write_json(path, snap)
        log.info(f"wrote {path} ({len(rels)} files, full_hash={snap['full_hash']})")
        return C.EXIT_OK
    res = compare(layout, args, log)
    if res["ok"]:
        log.info(f"INTEGRITY OK: {res['checked_files']} manifest files and {len(res['samples'])} sampled "
                 f"source files unchanged since {res['start_taken_at']} (sha256={res['full_hash']}); "
                 f"top-level entries added: {res['top_level_added']}")
        return C.EXIT_OK
    log.error(f"INTEGRITY FAILED: {res}")
    return 1


if __name__ == "__main__":
    C.main_wrapper(main)
