"""Phase 5 step 4 (plan §3.4): the most confused word pairs and Turkish visual homophones.

Phase 4 keeps only the top-100 confusion pairs per run; here the full confusion counts
come from the persisted logits (per-item tables). For each run, modality and the test
split:

  pair rate   c(a,b) = (n(a->b) + n(b->a)) / (n_a + n_b)   (symmetric)
  category    morph (surface labeling: same lemma) | identical viseme strings | viseme
              edit distance 1 | other  (visemes.py, frozen map; coarse and fine variants
              as sensitivity columns)

Writes artifacts/phase5/analysis/confusions/:
  top_pairs.csv            top 50 pairs per run/modality with counts, rate, categories
  category_shares.csv      share of each category among the top 50 / top 100 pairs vs the
                           share expected from frequency-weighted random pairs, and a
                           permutation p-value (class -> viseme string / lemma shuffled,
                           1000 times, fixed seed): are confused pairs more look-alike
                           than chance?
  dataset_homophones.csv   pairs in the top 100 of >= 3 of the 5 models (same labeling,
                           headline modality): look-alikes of the data, not of one model
  montage_pairs.csv        example clip_ids for the crop montages of the top 10 pairs

    uv run python scripts/phase5/analyze_confusions.py
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd

import analyze_pose as AP
import common as C
import visemes as V

OUT = "confusions"
KEY = ["model", "labeling", "modality"]
TOP = (50, 100)
VARIANTS = ("main", "coarse", "fine")


def lemma_of_surface():
    p = C.phase3() / "surface_to_lemma.csv"
    if not p.exists():
        return {}
    s = C.read_csv(p)
    s["n"] = pd.to_numeric(s["n"], errors="coerce").fillna(0)
    best = s.sort_values(["surface", "n"], ascending=[True, False]).drop_duplicates("surface")
    return dict(zip(best["surface"], best["lemma"]))


def pair_table(g: pd.DataFrame) -> pd.DataFrame:
    n_cls = g.label.value_counts()
    err = g[g.hit == 0]
    if not len(err):
        return pd.DataFrame(columns=["a", "b", "n_ab", "n_ba", "n_a", "n_b", "rate"])
    cnt = err.groupby(["label", "pred"]).size()
    pairs = {}
    for (t, p), n in cnt.items():
        a, b = sorted((t, p))
        rec = pairs.setdefault((a, b), [0, 0])
        rec[0 if t == a else 1] += int(n)
    rows = []
    for (a, b), (nab, nba) in pairs.items():
        na, nb = int(n_cls.get(a, 0)), int(n_cls.get(b, 0))
        rows.append((a, b, nab, nba, na, nb, (nab + nba) / max(na + nb, 1)))
    t = pd.DataFrame(rows, columns=["a", "b", "n_ab", "n_ba", "n_a", "n_b", "rate"])
    return t.sort_values(["rate", "n_ab"], ascending=False).reset_index(drop=True)


def add_categories(t, labeling, lemma_of):
    for v in VARIANTS:
        t[f"cat_{v}"] = [V.category(a, b, labeling, lemma_of, v) for a, b in zip(t.a, t.b)]
    t["viseme_a"] = t.a.map(V.viseme_string)
    t["viseme_b"] = t.b.map(V.viseme_string)
    return t


def expected_shares(classes, freq, labeling, lemma_of, variant="main"):
    """Category shares over ALL class pairs, weighted by n_a * n_b."""
    w = Counter()
    cl = sorted(classes)
    f = np.array([freq.get(c, 0) for c in cl], np.float64)
    for i, a in enumerate(cl):
        for j in range(i + 1, len(cl)):
            wt = f[i] * f[j]
            if wt > 0:
                w[V.category(a, cl[j], labeling, lemma_of, variant)] += wt
    tot = sum(w.values()) or 1.0
    return {c: w.get(c, 0.0) / tot for c in V.CATEGORIES}


def permutation_p(top, labeling, lemma_of, classes, seed, B=1000, variant="main"):
    """P(share of look-alike pairs among the top pairs >= observed) when each class is
    given a random other class's viseme string (and lemma)."""
    cl = sorted(classes)
    vis = {c: V.viseme_string(c, variant) for c in cl}
    lem = {c: (lemma_of.get(c) if lemma_of else None) for c in cl}

    pairs = [(a, b) for a, b in zip(top.a, top.b) if a in vis and b in vis]

    def shares(vmap, lmap):
        k = Counter()
        for a, b in pairs:
            if labeling == "surface" and lmap.get(a) and lmap.get(a) == lmap.get(b):
                k["morph"] += 1
            elif vmap[a] == vmap[b]:
                k["identical"] += 1
            elif V.edit_distance(vmap[a], vmap[b], cap=1) == 1:
                k["ed1"] += 1
            else:
                k["other"] += 1
        n = max(len(pairs), 1)
        return {c: k[c] / n for c in V.CATEGORIES}

    rng = np.random.default_rng(seed)
    obs = shares(vis, lem)
    ge = Counter()
    keys = np.array(cl, dtype=object)
    for _ in range(B):
        perm = rng.permutation(len(cl))
        vmap = {c: vis[keys[p]] for c, p in zip(cl, perm)}
        lmap = {c: lem[keys[p]] for c, p in zip(cl, perm)}
        sh = shares(vmap, lmap)
        for c in V.CATEGORIES:
            ge[c] += sh[c] >= obs[c]
    return {c: (ge[c] + 1) / (B + 1) for c in V.CATEGORIES}, obs


def montage_examples(g, top, k=4):
    rows = []
    for rank, r in enumerate(top.head(10).itertuples(index=False), 1):
        for true, pred in ((r.a, r.b), (r.b, r.a)):
            ex = g[(g.label == true) & (g.pred == pred)].head(k)
            for e in ex.itertuples(index=False):
                rows.append({"rank": rank, "a": r.a, "b": r.b, "true": true, "pred": pred,
                             "clip_id": e.clip_id})
    return rows


def run(runs=None, rep=None, seed=None, permutations=1000):
    rep = rep or C.Report()
    rep("Phase 5 analyze_confusions")
    runs = [r for r in (runs or C.discover_runs()) if r.has_embeddings()]
    df = AP.load_all(runs, splits=("test",))
    if not len(df):
        rep("  no per-item tables - run join_items.py first")
        return {}
    seed = C.seed_from_splits() if seed is None else seed
    lemma_of = lemma_of_surface()
    d = C.p5() / "analysis" / OUT
    tops, shares, montage = [], [], []
    expected = {}
    for key, g in df.groupby(KEY, sort=False):
        model, labeling, mod = key
        t = pair_table(g)
        if not len(t):
            continue
        t = add_categories(t, labeling, lemma_of)
        top = t.head(max(TOP))
        for k, v in zip(KEY, key):
            top.insert(0, k, v)
        tops.append(top.head(50).assign(rank=np.arange(1, min(50, len(top)) + 1)))
        if labeling not in expected:
            names = sorted(C.read_csv(C.phase3() / f"vocab_{labeling}.csv",
                                      usecols=["class"])["class"])
            freq = g.label.value_counts().to_dict()
            expected[labeling] = (names, expected_shares(names, freq, labeling, lemma_of))
        names, exp = expected[labeling]
        for n in TOP:
            sub = t.head(n)
            p, obs = permutation_p(sub, labeling, lemma_of, names, seed, permutations)
            for c in V.CATEGORIES:
                if labeling == "lemma" and c == "morph":
                    continue
                shares.append(dict(zip(KEY, key), top_n=n, pairs=len(sub), category=c,
                                   observed_share=C.fnum(obs[c]),
                                   expected_share=C.fnum(exp[c]), permutation_p=C.fnum(p[c])))
        montage += [dict(zip(KEY, key), **m) for m in montage_examples(g, t)]
        r0 = t.iloc[0]
        rep(f"  {model}_{labeling} {mod}: {len(t):,} confused pairs; top: {r0.a} ~ {r0.b} "
            f"(rate {r0.rate:.3f}, {r0.cat_main})")
    if not tops:
        rep("  no errors to analyse")
        return {}
    top_all = pd.concat(tops, ignore_index=True)
    C.write_csv(top_all, d / "top_pairs.csv")
    C.write_csv(pd.DataFrame(shares), d / "category_shares.csv")
    C.write_csv(pd.DataFrame(montage), d / "montage_pairs.csv")
    # pairs shared by >= 3 models in their top 100 (headline modality per model)
    rows = []
    head = {r.name: r.headline for r in runs}
    full = []
    for key, g in df.groupby(KEY, sort=False):
        model, labeling, mod = key
        if head.get(f"{model}_{labeling}") != mod:
            continue
        t = pair_table(g).head(100)
        full.append(t.assign(model=model, labeling=labeling))
    if full:
        allp = pd.concat(full, ignore_index=True)
        for (lab, a, b), g in allp.groupby(["labeling", "a", "b"]):
            if g.model.nunique() >= 3:
                rows.append({"labeling": lab, "a": a, "b": b, "models": g.model.nunique(),
                             "model_list": ",".join(sorted(g.model)),
                             "mean_rate": C.fnum(g.rate.mean()),
                             "category": V.category(a, b, lab, lemma_of),
                             "viseme_a": V.viseme_string(a), "viseme_b": V.viseme_string(b)})
    hom = pd.DataFrame(rows, columns=["labeling", "a", "b", "models", "model_list",
                                      "mean_rate", "category", "viseme_a", "viseme_b"])
    C.write_csv(hom.sort_values(["labeling", "models", "mean_rate"], ascending=[True, False,
                                                                               False]),
                d / "dataset_homophones.csv")
    rep(f"  dataset-level homophones (>= 3 models): {len(hom)}")
    return {"pairs": len(top_all), "homophones": len(hom)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--permutations", type=int, default=1000)
    args = ap.parse_args()
    C.utf8_stdout()
    run(permutations=args.permutations)


if __name__ == "__main__":
    main()
