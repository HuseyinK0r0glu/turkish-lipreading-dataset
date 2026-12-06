"""Console + file logging in the repo's style: print(..., flush=True), UTF-8 everywhere."""
import json
import sys
from pathlib import Path

from .atomic import write_text


def utf8_stdout():
    """Turkish labels on a Windows console (cp1254/cp437) must not crash a run."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


class Report:
    """print() that keeps the lines, so a script can leave its report on disk."""

    def __init__(self, log_file=None):
        self.lines = []
        self.log_file = Path(log_file) if log_file else None
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, text=""):
        text = str(text)
        print(text, flush=True)
        self.lines.append(text)
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(text + "\n")

    def save(self, path):
        write_text(path, "\n".join(self.lines) + "\n")


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def read_jsonl(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:      # a line cut off by a crash
            continue
    return out


def truncate_jsonl(path, keep):
    """Keep only records for which keep(record) is true (resume after a crash)."""
    path = Path(path)
    if not path.exists():
        return
    recs = [r for r in read_jsonl(path) if keep(r)]
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
