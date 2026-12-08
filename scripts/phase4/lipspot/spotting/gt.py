"""Spotting ground truth: auto | verified | verified-only (plan §5.2).

  auto           positives = queries.csv rows of the split; negatives = negatives.csv
  verified       auto, overlaid with spotting_gt/test_gt_verified.csv (score_kappa.py):
                 matched present=0 rows are removed, matched present=1 rows take the
                 corrected boundaries (verified=1), unmatched auto rows (not sampled, or
                 'unsure' -- absent from the file) stay positive (verified=0); a sentence
                 verified absent joins the negatives only if no other positive of that
                 class remains in it
  verified-only  positives = verified-present rows only; negatives as `verified`;
                 restricted to classes with verified rows; unverified auto occurrences
                 become IGNORE regions (a detection on one is neither TP nor FP), and a
                 sentence whose only positives are unverified leaves that class's pool

A sentence positive for a class in the active GT is never one of its negatives. Join of
verified rows to auto rows: (class, labeling, clip_id, auto_start_sec, auto_end_sec),
times compared at 3 decimals. Frames = round(t * 25) clamped to the clip, as
build_spotting_set.py. Val GT is always auto; only test is verified. Every metrics file
records `gt_tag` and the GT files' sha256; auto-GT numbers are provisional.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .. import contract as K
from .. import paths
from ..datasets.manifest import read_csv
from ..utils.atomic import sha256_file, sha256_text

KINDS = ("auto", "verified", "verified-only")


class GTError(SystemExit):
    pass


@dataclass
class GroundTruth:
    tag: str
    split: str
    labeling: str
    # class -> clip_id -> [(f0, f1, verified)]
    positives: dict = field(default_factory=dict)
    negatives: dict = field(default_factory=dict)     # class -> set(clip_id)
    ignore: dict = field(default_factory=dict)        # class -> clip_id -> [(f0, f1)]
    excluded: dict = field(default_factory=dict)      # class -> set(clip_id) out of the pool
    classes: list = field(default_factory=list)       # classes this GT can score
    sha256: str = ""
    provisional: bool = True
    notes: list = field(default_factory=list)

    def pool(self, cls):
        """(positive clip_ids, negative clip_ids) of a class."""
        pos = set(self.positives.get(cls, {}))
        neg = self.negatives.get(cls, set()) - pos - self.excluded.get(cls, set())
        return sorted(pos), sorted(neg)


def frames(start_sec, end_sec, n):
    """build_spotting_set.occurrences: clamp to the clip, f1 >= f0 + 1."""
    s = min(max(float(start_sec), 0.0), n / K.FPS)
    e = min(max(float(end_sec), 0.0), n / K.FPS)
    f0 = min(int(round(s * K.FPS)), n - 1)
    f1 = min(max(f0 + 1, int(round(e * K.FPS))), n)
    return f0, f1


def _require_columns(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise GTError(f"{name}: missing column(s) {', '.join(missing)} "
                      f"(needs {', '.join(cols)})")


def _k3(x) -> str:
    return f"{float(x):.3f}"


def load(kind: str, split: str, labeling: str, n_frames: dict, gt_file=None) -> GroundTruth:
    """n_frames: clip_id -> sentence length in frames (to clamp corrected spans)."""
    if kind not in KINDS:
        raise GTError(f"--gt must be one of {KINDS}")
    if split != "test" and kind != "auto":
        kind = "auto"                                  # val GT is always auto
    gdir = paths.spotting_gt()
    qp, npth = gdir / "queries.csv", gdir / "negatives.csv"
    for p in (qp, npth):
        if not p.exists():
            raise GTError(f"missing {paths.show(p)} - run scripts/phase3/build_spotting_set.py")
    q = read_csv(qp)
    _require_columns(q, list(K.QUERY_COLUMNS), "queries.csv")
    q = q[(q.split == split) & (q.labeling == labeling)].rename(columns={"class": "cls"})
    neg = read_csv(npth)
    _require_columns(neg, list(K.NEGATIVE_COLUMNS), "negatives.csv")
    neg = neg[(neg.split == split) & (neg.labeling == labeling)].rename(columns={"class": "cls"})
    shas = [sha256_file(qp), sha256_file(npth)]

    gt = GroundTruth(tag=kind, split=split, labeling=labeling)
    auto = defaultdict(lambda: defaultdict(list))      # class -> clip -> [(f0,f1,key)]
    for r in q.itertuples(index=False):
        if r.clip_id not in n_frames:
            continue
        key = (r.cls, r.clip_id, _k3(r.start_sec), _k3(r.end_sec))
        auto[r.cls][r.clip_id].append((int(r.start_frame), int(r.end_frame), key))
    negatives = defaultdict(set)
    for r in neg.itertuples(index=False):
        if r.clip_id in n_frames:
            negatives[r.cls].add(r.clip_id)

    if kind == "auto":
        gt.positives = {c: {clip: [(a, b, 0) for a, b, _ in occ] for clip, occ in d.items()}
                        for c, d in auto.items()}
        gt.negatives = dict(negatives)
        gt.classes = sorted(set(auto) | set(negatives))
        gt.sha256 = sha256_text("|".join(shas))
        return _finalise(gt)

    vp = Path(gt_file) if gt_file else gdir / "test_gt_verified.csv"
    if not vp.exists():
        raise GTError(f"--gt {kind}: {vp.as_posix()} does not exist (score_kappa.py writes "
                      f"it after the Label Studio pass; --gt-file points at a moved copy)")
    v = read_csv(vp)
    _require_columns(v, list(K.VERIFIED_COLUMNS), vp.name)
    v = v[v.labeling == labeling].rename(columns={"class": "cls"})
    shas.append(sha256_file(vp))
    verdict = {}
    for r in v.itertuples(index=False):
        key = (r.cls, r.clip_id, _k3(r.auto_start_sec), _k3(r.auto_end_sec))
        verdict[key] = r
    matched, unmatched_ver = set(), 0
    pos = defaultdict(lambda: defaultdict(list))
    ign = defaultdict(lambda: defaultdict(list))
    absent = defaultdict(set)
    for c, d in auto.items():
        for clip, occ in d.items():
            for a, b, key in occ:
                r = verdict.get(key)
                if r is None:                          # not sampled, or 'unsure'
                    if kind == "verified":
                        pos[c][clip].append((a, b, 0))
                    else:
                        ign[c][clip].append((a, b))
                    continue
                matched.add(key)
                if str(r.present) == "1":
                    f0, f1 = frames(r.start_sec, r.end_sec, n_frames[clip])
                    pos[c][clip].append((f0, f1, 1))
                else:
                    absent[c].add(clip)
    unmatched_ver = len(set(verdict) - matched)
    if unmatched_ver:
        gt.notes.append(f"{unmatched_ver} verified rows match no auto occurrence "
                        f"(ignored)")
    gt.positives = {c: dict(d) for c, d in pos.items()}
    gt.ignore = {c: dict(d) for c, d in ign.items()}
    for c in set(negatives) | set(absent):
        still_pos = set(gt.positives.get(c, {}))
        gt.negatives[c] = set(negatives.get(c, set())) | (absent.get(c, set()) - still_pos)
    if kind == "verified-only":
        verified_classes = {k[0] for k in matched}
        gt.classes = sorted(verified_classes)
        for c in list(gt.positives):
            if c not in verified_classes:
                del gt.positives[c]
        gt.negatives = {c: s for c, s in gt.negatives.items() if c in verified_classes}
        # a sentence with only unverified occurrences is neither positive nor negative
        gt.excluded = {c: set(gt.ignore.get(c, {})) - set(gt.positives.get(c, {}))
                       for c in verified_classes}
    else:
        gt.classes = sorted(set(auto) | set(negatives))
    gt.sha256 = sha256_text("|".join(shas))
    gt.provisional = False
    gt.notes.append(f"{len(matched)} auto occurrences matched to verified rows")
    return _finalise(gt)


def _finalise(gt: GroundTruth) -> GroundTruth:
    for c in list(gt.negatives):
        gt.negatives[c] = set(gt.negatives[c]) - set(gt.positives.get(c, {}))
    return gt


def evaluable_classes(labeling: str) -> list:
    """classes.csv `evaluable` == 1, by name (alphabetical file; never by position)."""
    cl = read_csv(paths.spotting_gt() / "classes.csv")
    _require_columns(cl, ["class", "labeling", "evaluable"], "classes.csv")
    return sorted(cl.loc[(cl.labeling == labeling) & (cl.evaluable == "1"), "class"])


def negative_weights(labeling: str, split: str) -> dict:
    """Pool reweighting: each sampled negative stands for test_neg / n_sampled sentences."""
    cl = read_csv(paths.spotting_gt() / "classes.csv").rename(columns={"class": "cls"})
    neg = read_csv(paths.spotting_gt() / "negatives.csv")
    neg = neg[(neg.labeling == labeling) & (neg.split == split)]
    n_sampled = neg.groupby("class").size()
    col = f"{split}_neg_sentences"
    out = {}
    for r in cl[cl.labeling == labeling].itertuples(index=False):
        ns = int(n_sampled.get(r.cls, 0))
        total = int(getattr(r, col)) if hasattr(r, col) else ns
        out[r.cls] = (total / ns) if ns else 1.0
    return out
