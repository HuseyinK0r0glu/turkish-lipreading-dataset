"""Phase 5 shared helpers: paths, run discovery, label features, statistics.

Phase 5 READS data/phase2/, data/phase3/ and artifacts/phase4/ and WRITES only
artifacts/phase5/ (plans/PHASE5_PLAN.md §2). It imports Phase 4's `lipspot` package
read-only (its paths honour LIPSPOT_ROOT / LIPSPOT_ARTIFACTS, which is how the smoke
test points everything at a synthetic tree) and never imports scripts/phase3/common.py:
that module edits sys.path and pulls zeyrek in. The two helpers copied from it
(`syllables`, the vowel set) are checked against their source by
tests/test_phase5.py::TestCopiedHelpers.

  ROOT        repo root, or $LIPSPOT_ROOT
  P4          artifacts/phase4, or $LIPSPOT_ARTIFACTS
  P5          artifacts/phase5, or $PHASE5_ARTIFACTS
"""
import gzip
import io
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PHASE4_DIR = HERE.parent / "phase4"
for _p in (HERE, PHASE4_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from lipspot import contract as K  # noqa: E402
from lipspot import paths as P4PATHS  # noqa: E402
from lipspot.datasets.manifest import read_csv  # noqa: E402,F401  (re-exported)
from lipspot.utils.atomic import (read_json, sha256_file, sha256_text,  # noqa: E402,F401
                                  write_bytes, write_csv, write_json, write_text)
from lipspot.utils.logging import Report, utf8_stdout  # noqa: E402,F401

SPLITS = K.SPLITS
LABELINGS = K.LABELINGS
FPS = K.FPS
EVAL_SPLITS = ("val", "test")
MIN_BIN = 200            # bins with fewer items are flagged `thin` (plan §3.9)
BOOT = 1000              # bootstrap resamples (plan §3.9)
DEFAULT_SEED = 2026

# copied from scripts/phase3/common.py (VOWELS, syllables) and scripts/lemmatize.py
# (turkish_lower, _strip_punct); tests/test_phase5.py checks they still match
VOWELS = set("aeıioöuüâîû")


def syllables(word: str) -> int:
    """Turkish syllable count = vowel count."""
    return sum(1 for c in word if c in VOWELS)


def turkish_lower(text: str) -> str:
    """str.lower() maps "I" to "i" and "İ" to "i̇" (two code points); Turkish needs ı / i."""
    return text.replace("İ", "i").replace("I", "ı").lower()


def strip_punct(token: str) -> str:
    start, end = 0, len(token)
    while start < end and not token[start].isalnum():
        start += 1
    while end > start and not token[end - 1].isalnum():
        end -= 1
    return token[start:end]


def surface_class(surface_form: str) -> str:
    """The surface class of a Whisper token, as Phase 3 builds label_surface."""
    return turkish_lower(strip_punct(str(surface_form)))


# ------------------------------------------------------------------------ paths ----
def root() -> Path:
    return P4PATHS.root()


def data() -> Path:
    return P4PATHS.data()


def phase2() -> Path:
    return P4PATHS.phase2()


def phase3() -> Path:
    return P4PATHS.phase3()


def p4() -> Path:
    return P4PATHS.artifacts()


def p5() -> Path:
    env = os.environ.get("PHASE5_ARTIFACTS")
    return Path(env).resolve() if env else root() / "artifacts" / "phase5"


def resolve(rel_posix: str) -> Path:
    return P4PATHS.resolve(rel_posix)


def show(path) -> str:
    return P4PATHS.show(path)


def require(path: Path, made_by: str) -> Path:
    if not Path(path).exists():
        raise SystemExit(f"missing {show(path)} - run {made_by} first")
    return Path(path)


# ------------------------------------------------------------------ small I/O ----
def write_csv_gz(df: pd.DataFrame, path: Path):
    """Atomic gzip CSV (mtime 0: identical input -> identical bytes)."""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(df.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    write_bytes(path, buf.getvalue())


def read_table(path: Path, **kw) -> pd.DataFrame:
    """CSV or CSV.gz written by Phase 5 (typed: pandas infers numbers)."""
    return pd.read_csv(path, keep_default_na=True, **kw)


def seed_from_splits() -> int:
    info = read_json(phase3() / "splits.json", {}) or {}
    return int(info.get("parameters", {}).get("seed", DEFAULT_SEED))


def fnum(x, nd=4):
    """Rounded float for tables; NaN stays NaN."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return round(x, nd) if math.isfinite(x) else float("nan")


# ------------------------------------------------------------- run discovery ----
class RunInfo:
    """One Phase 4 run directory, read from its done.json and config.resolved.json
    only (no torch import): what Phase 5 needs to find its persisted artifacts."""

    def __init__(self, run_dir: Path, base: Path):
        self.dir = Path(run_dir)
        self.rel = self.dir.relative_to(base).as_posix()
        self.done = read_json(self.dir / "done.json", {}) or {}
        self.cfg = read_json(self.dir / "config.resolved.json", {}) or {}
        key = self.done.get("key", {})
        self.model = key.get("model") or self.cfg.get("model", {}).get("name", "?")
        self.labeling = key.get("labeling") or self.cfg.get("run", {}).get("labeling", "?")
        self.kind = key.get("kind", "ablation" if self.rel.startswith("ablations/") else "main")
        self.meta = read_json(self.dir / "embeddings" / "meta.json", {}) or {}

    @property
    def mods(self):
        return list(self.cfg.get("eval", {}).get("inference_modalities", ["v"]))

    @property
    def trained_modality(self) -> str:
        return self.cfg.get("data", {}).get("modalities", "v")

    @property
    def headline(self) -> str:
        return "v" if "v" in self.mods else self.mods[0]

    def sfx(self, mod) -> str:
        return "" if self.mods == ["v"] else f"_{mod}"

    @property
    def window(self) -> int:
        return int(self.cfg.get("data", {}).get("window", 29))

    @property
    def name(self) -> str:
        return f"{self.model}_{self.labeling}"

    def eval_tags(self):
        return sorted(s.split(":", 1)[1] for s, e in self.done.get("stages", {}).items()
                      if s.startswith("eval:") and e.get("status") == "done")

    def has_embeddings(self) -> bool:
        return all((self.dir / "embeddings" / f"{s}_index.csv").exists() for s in EVAL_SPLITS)

    def __repr__(self):
        return self.rel


def discover_runs(base: Path = None, kind: str = "main"):
    """Run directories under artifacts/phase4 (done.json), `kind` main | ablation | all."""
    base = Path(base or p4())
    if not base.exists():
        return []
    out = []
    for done in sorted(base.rglob("done.json")):
        rel = done.parent.relative_to(base).parts
        if "_superseded" in rel or "cv" in rel[:1]:
            continue
        r = RunInfo(done.parent, base)
        if kind in ("all", r.kind):
            out.append(r)
    return out


def manifest_sha256() -> str:
    """The hash Phase 4 records in embeddings/meta.json (lipspot Ctx.manifest_sha256)."""
    p3 = phase3()
    files = [p3 / f"word_{s}.csv" for s in SPLITS] + [
        p3 / "vocab_surface.csv", p3 / "vocab_lemma.csv", p3 / "splits.json"]
    return sha256_text("|".join(sha256_file(f) for f in files))


# ------------------------------------------------------------ label features ----
APOS = "'’"


def letters(word: str) -> str:
    return "".join(c for c in str(word) if c not in APOS)


def verb_stem(lemma: str) -> str:
    """zeyrek verb lemmas end in -mak/-mek; the surface carries the stem."""
    lemma = str(lemma)
    return lemma[:-3] if len(lemma) > 4 and lemma[-3:] in ("mak", "mek") else lemma


def suffix_len(surface: str, lemma: str):
    """Letters a surface form adds to its stem ("ülkede"/"ülke" -> 2); None when the
    surface does not start with the stem (irregular, or a lemma mismatch)."""
    s, stem = letters(surface), letters(verb_stem(lemma))
    if not stem or not s.startswith(stem):
        return None
    return len(s) - len(stem)


CHAR_BINS = ((1, 2, "1-2"), (3, 4, "3-4"), (5, 6, "5-6"), (7, 8, "7-8"), (9, 10**6, "9+"))
SYL_BINS = ((0, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 10**6, "4+"))
SUFFIX_BINS = ((0, 0, "0"), (1, 2, "1-2"), (3, 4, "3-4"), (5, 10**6, "5+"))


def bin_label(value, bins):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    for lo, hi, name in bins:
        if lo <= value <= hi:
            return name
    return "n/a"


def bin_order(bins):
    return [b[2] for b in bins]


def length_bin(core_len: int) -> str:
    return K.length_bin(int(core_len))


# ------------------------------------------------------------------ statistics ----
def cluster_bootstrap_mean(values, clusters, B=BOOT, seed=DEFAULT_SEED, chunk=100):
    """95% CI of the mean of `values` resampling CLUSTERS with replacement (plan §3.9:
    items cut from one source clip share face, studio and minute). -> (lo, hi)."""
    v = np.asarray(values, np.float64)
    ok = np.isfinite(v)
    v = v[ok]
    if len(v) < 2:
        return float("nan"), float("nan")
    codes, _ = pd.factorize(pd.Series(np.asarray(clusters)[ok]))
    C = codes.max() + 1
    S = np.bincount(codes, weights=v, minlength=C)
    N = np.bincount(codes, minlength=C).astype(np.float64)
    rng = np.random.default_rng(seed)
    stats = []
    for start in range(0, B, chunk):
        b = min(chunk, B - start)
        idx = rng.integers(0, C, size=(b, C), dtype=np.int64)
        stats.append(S[idx].sum(1) / np.maximum(N[idx].sum(1), 1e-12))
    st = np.concatenate(stats)
    return float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def rate_table(df, by, value="hit", cluster="npz_path", seed=DEFAULT_SEED, B=BOOT,
               extra=None, order=None):
    """Per group: n, mean(value) with a clustered 95% CI, mean of `extra` columns,
    `thin` flag (< MIN_BIN). `by` is a column name or list."""
    by = [by] if isinstance(by, str) else list(by)
    rows = []
    for key, g in df.groupby(by, sort=False, observed=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        lo, hi = cluster_bootstrap_mean(g[value].to_numpy(np.float64), g[cluster].to_numpy(),
                                        B=B, seed=seed)
        rec = dict(zip(by, key))
        rec.update(n=len(g), **{value: fnum(g[value].mean()), "ci_lo": fnum(lo),
                                "ci_hi": fnum(hi), "thin": int(len(g) < MIN_BIN)})
        for c in extra or []:
            rec[f"mean_{c}"] = fnum(pd.to_numeric(g[c], errors="coerce").mean())
        if "label" in g.columns:
            rec["classes"] = int(g["label"].nunique())
        rows.append(rec)
    out = pd.DataFrame(rows)
    if order and len(out) and by[-1] in out.columns:
        pos = {b: i for i, b in enumerate(order)}
        out["_o"] = out[by[-1]].map(lambda b: pos.get(b, len(pos)))
        out = out.sort_values(by[:-1] + ["_o"]).drop(columns="_o")
    return out.reset_index(drop=True)


def quantile_edges(values, q=5):
    """Quantile bin edges (unique), outer edges at +-inf so every value lands."""
    v = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce").dropna(), np.float64)
    if not len(v):
        return np.array([-np.inf, np.inf])
    inner = np.unique(np.quantile(v, np.linspace(0, 1, q + 1)[1:-1]))
    return np.r_[-np.inf, inner, np.inf]


def fixed_edges(values, width, min_n=MIN_BIN, start=0.0):
    """Fixed-width edges from `start`; the tail is merged until every bin has min_n."""
    v = np.asarray(pd.to_numeric(pd.Series(values), errors="coerce").dropna(), np.float64)
    if not len(v):
        return np.array([start, np.inf])
    top = max(start + width, float(np.ceil(v.max() / width) * width))
    edges = list(np.arange(start, top + width / 2, width))
    while len(edges) > 2:
        last = ((v >= edges[-2]) & (v <= edges[-1])).sum() if len(edges) > 1 else 0
        if last >= min_n:
            break
        edges.pop(-2)
    edges[-1] = np.inf
    return np.asarray(edges, np.float64)


def cut(values, edges, fmt="{:.1f}"):
    """Labels "[a, b)" for numeric values cut at edges; NaN -> 'n/a'."""
    v = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(np.float64)
    idx = np.searchsorted(edges, v, side="right") - 1
    idx = np.clip(idx, 0, len(edges) - 2)
    names = []
    for i in range(len(edges) - 1):
        a, b = edges[i], edges[i + 1]
        if not np.isfinite(a) and not np.isfinite(b):
            names.append("all")
        elif not np.isfinite(a):
            names.append(f"< {fmt.format(b)}")
        elif not np.isfinite(b):
            names.append(f">= {fmt.format(a)}")
        else:
            names.append(f"[{fmt.format(a)}, {fmt.format(b)})")
    out = np.array([names[i] for i in idx], dtype=object)
    out[~np.isfinite(v)] = "n/a"
    return out, names


def spearman(x, y):
    from scipy.stats import spearmanr
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return float("nan"), float("nan"), int(ok.sum())
    r = spearmanr(x[ok], y[ok])
    return fnum(r.statistic), fnum(r.pvalue, 6), int(ok.sum())


def logistic_cluster_robust(X: np.ndarray, y: np.ndarray, clusters, names):
    """Unpenalised logistic regression with cluster-robust (sandwich) standard errors.

    Bootstrapping a 100k-row fit 1000 times is too slow for every run; the sandwich
    estimator gives the same kind of CI (clustered by source clip) in one fit."""
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, np.float64)
    y = np.asarray(y, np.float64)
    if len(np.unique(y)) < 2 or len(y) < X.shape[1] + 10:
        return pd.DataFrame(columns=["term", "coef", "se", "ci_lo", "ci_hi", "n"])
    m = LogisticRegression(C=np.inf, max_iter=2000, tol=1e-8)       # unpenalised
    m.fit(X, y)
    Xc = np.c_[np.ones(len(X)), X]
    beta = np.r_[m.intercept_, m.coef_.ravel()]
    p = 1 / (1 + np.exp(-Xc @ beta))
    H = (Xc * (p * (1 - p))[:, None]).T @ Xc
    try:
        Hinv = np.linalg.pinv(H)
    except np.linalg.LinAlgError:
        Hinv = np.full_like(H, np.nan)
    codes, _ = pd.factorize(pd.Series(np.asarray(clusters)))
    score = Xc * (y - p)[:, None]
    G = np.zeros((codes.max() + 1, Xc.shape[1]))
    np.add.at(G, codes, score)
    meat = G.T @ G
    V = Hinv @ meat @ Hinv
    g = codes.max() + 1
    if g > 1:
        V *= g / (g - 1)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    terms = ["intercept"] + list(names)
    return pd.DataFrame({"term": terms, "coef": np.round(beta, 5), "se": np.round(se, 5),
                         "ci_lo": np.round(beta - 1.96 * se, 5),
                         "ci_hi": np.round(beta + 1.96 * se, 5), "n": len(y)})
