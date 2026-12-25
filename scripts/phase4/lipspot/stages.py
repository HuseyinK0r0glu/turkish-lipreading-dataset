"""Pipeline stages for one run directory (used by run_pipeline.py; plan §3, §5, §7).

  train  Stage A training (trainers.trainer)                      -> checkpoints/, metrics/
  embed  EMA checkpoint -> word embeddings + logits (train/val/test) and sliding-window
         embeddings + logits of the val/test sentences; AVKT also its native outputs
                                                                  -> embeddings/, spotting/
  spot   prototypes, val calibration (score type, NMS radius, z-neg stats, threshold);
         window scores are recomputed from emb_/logits_ when needed -> spotting/
  eval   Stage A word metrics + spotting metrics on TEST for one GT kind, with null
         baselines and bootstrap CIs; ZERO model calls             -> metrics/, spotting/
Each stage records its inputs hash in done.json and is skipped when it is unchanged.
A file name carries `_<modality>` only for runs with several inference modalities (AV).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import contract as K
from . import models, paths
from .datasets import crops, fbank as FB, manifest as M
from .datasets.gpu_augment import GpuAugment
from .evaluation import classify
from .evaluation.spotting_metrics import evaluate as spot_evaluate
from .spotting import avkt_native as NAT, calibrate as CAL, engine as E, gt as G
from .spotting.embed import infer_sentences, infer_words, save_fp16
from .spotting.prototypes import prototypes
from .spotting.scoring import SCORE_TYPES, scores
from .trainers import checkpoint as CK
from .trainers.trainer import Trainer, load_for_eval, normaliser
from .utils import hardware, state
from .utils.atomic import ShaCache, sha256_file, sha256_text, write_csv, write_json
from .utils.config import config_hash

SPLITS = ("train", "val", "test")


class Ctx:
    """Pipeline-wide caches: hashes, class indexes, tables, fbank store."""

    def __init__(self, budget="full", force=False, log=print, cli=None, gt="auto",
                 gt_file=None):
        self.budget, self.force, self.log, self.cli = budget, force, log, cli or {}
        self.gt, self.gt_file = gt, gt_file
        self._ci, self._words, self._sents, self._fbank = {}, {}, {}, None
        self.sha = ShaCache(paths.cache() / "sha_cache.json")
        self._manifest = None

    def manifest_sha256(self) -> str:
        if self._manifest is None:
            files = M.manifest_inputs()
            self._manifest = sha256_text("|".join(self.sha.get(f) for f in files))
        return self._manifest

    def ci(self, labeling):
        if labeling not in self._ci:
            self._ci[labeling] = M.class_index(labeling)
        return self._ci[labeling]

    def words(self, split, labeling):
        key = (split, labeling)
        if key not in self._words:
            self._words[key] = M.load_words(split, self.ci(labeling))
        return self._words[key]

    def sentences(self, split):
        if split not in self._sents:
            self._sents[split] = M.load_sentences(split)
        return self._sents[split]

    def fbank(self):
        if self._fbank is None:
            self._fbank = FB.FbankStore.from_cache(paths.cache())
        return self._fbank


class Run:
    def __init__(self, model, labeling, cfg, rel, key):
        self.model, self.labeling, self.cfg = model, labeling, cfg
        self.rel = rel
        self.key = key

    @property
    def dir(self) -> Path:
        return paths.artifacts() / self.rel

    @property
    def mods(self):
        return list(self.cfg["eval"].get("inference_modalities", ["v"]))

    @property
    def needs_audio(self) -> bool:
        return "a" in self.cfg["data"].get("modalities", "v") or any("a" in m for m in self.mods)

    def sfx(self, mod) -> str:
        return "" if self.mods == ["v"] else f"_{mod}"

    def __repr__(self):
        return self.rel


def _h(*parts) -> str:
    return sha256_text("|".join(str(p) for p in parts))[:20]


def _prev(run, stage):
    e = state.stage_entry(run.dir, stage)
    return e.get("inputs_hash") if e and e.get("status") == "done" else None


def train_hash(ctx, run):
    return _h("train", config_hash(run.cfg), ctx.manifest_sha256(), ctx.ci(run.labeling).sha256)


def _audio_rows(ctx, run, table):
    if not run.needs_audio:
        return np.arange(len(table)), 0
    fb = ctx.fbank()
    has = np.array([fb.has(p) for p in table.npz_paths])[table.npz_id]
    return np.flatnonzero(has), int((~has).sum())


# ------------------------------------------------------------------- train ----
def stage_train(ctx, run) -> dict:
    h = train_hash(ctx, run)
    if not ctx.force and state.stage_done(run.dir, "train", h):
        return {"skipped": True}
    run.dir.mkdir(parents=True, exist_ok=True)
    from .utils.atomic import read_json
    from .utils.config import diff
    old = read_json(run.dir / "config.resolved.json")
    if old and config_hash(old) != config_hash(run.cfg) and \
            (run.dir / "checkpoints" / CK.LAST).exists():
        lines = [d for d in diff(old, run.cfg) if not d.startswith("runtime.")]
        msg = (f"{run.rel}: the config changed since this run started:\n    "
               + "\n    ".join(lines))
        if not ctx.force:
            raise CK.ResumeRefused(msg + "\n  re-run with --force to archive the run and "
                                         "start over")
        ctx.log("  --force: " + msg)
    write_json(run.dir / "config.resolved.json", run.cfg)
    state.mark_running(run.dir, "train", h, key=run.key)
    ci = ctx.ci(run.labeling)
    hashes = {"manifest_sha256": ctx.manifest_sha256(), "class_sha256": ci.sha256}
    tr = Trainer(run.cfg, run.dir, ci, ctx.words("train", run.labeling),
                 ctx.words("val", run.labeling), hashes=hashes,
                 fbank=ctx.fbank() if run.needs_audio else None, log=ctx.log, force=ctx.force)
    out = tr.fit()
    state.mark_done(run.dir, "train", h, key=run.key, metrics=out,
                    artifacts=[run.dir / "checkpoints" / CK.BEST])
    return out


# ------------------------------------------------------------------- embed ----
def embed_hash(ctx, run):
    best = run.dir / "checkpoints" / CK.BEST
    return _h("embed", _prev(run, "train") or train_hash(ctx, run), sha256_file(best),
              run.cfg["data"]["window"], run.cfg["spot"]["stride"], ",".join(run.mods))


def _workers(cfg):
    """runtime.eval_workers; -1 = runtime.num_workers; -1 there = cores - 2 (max 12)."""
    rt = cfg["runtime"]
    w = int(rt.get("eval_workers", -1))
    if w < 0:
        w = int(rt.get("num_workers", -1))
    return hardware.default_workers() if w < 0 else w


def stage_embed(ctx, run) -> dict:
    if not (run.dir / "checkpoints" / CK.BEST).exists():
        raise SystemExit(f"{run.rel}: no best_val_top1.pt - run the train stage first")
    h = embed_hash(ctx, run)
    if not ctx.force and state.stage_done(run.dir, "embed", h):
        return {"skipped": True}
    state.mark_running(run.dir, "embed", h, key=run.key)
    cfg, ci = run.cfg, ctx.ci(run.labeling)
    device = hardware.pick_device(cfg["runtime"].get("device", "auto"))
    model, ckpt_path = load_for_eval(cfg, ci, run.dir, device)
    ckpt_sha = sha256_file(ckpt_path)
    norm = normaliser(cfg)
    aug = GpuAugment(cfg["augment"], norm["mean"], norm["std"])
    W, stride = int(cfg["data"]["window"]), int(cfg["spot"]["stride"])
    kw = dict(batch=int(cfg["runtime"]["eval_batch"]), workers=_workers(cfg),
              precision=cfg["train"]["precision"])
    fb = ctx.fbank() if run.needs_audio else None
    emb_dir, spot_dir = run.dir / "embeddings", run.dir / "spotting"
    info = {"checkpoint_sha256": ckpt_sha, "manifest_sha256": ctx.manifest_sha256(),
            "W": W, "stride": stride, "modalities": run.mods, "rows_without_audio": {}}
    for split in SPLITS:
        table = ctx.words(split, run.labeling)
        rows, n_missing = _audio_rows(ctx, run, table)
        info["rows_without_audio"][split] = n_missing
        idx = pd.DataFrame({"clip_id": table.clip_id[rows], "label": table.label[rows],
                            "speaker": [table.speakers[s] for s in table.speaker[rows]],
                            "core_len": (table.core1 - table.core0)[rows], "row": rows})
        idx["manifest_sha256"] = ctx.manifest_sha256()
        idx["checkpoint_sha256"] = ckpt_sha
        write_csv(idx, emb_dir / f"{split}_index.csv")
        for mod in run.mods:
            r = infer_words(model, table, W, aug, device, fbank=fb, modality=mod, rows=rows,
                            keep_logits=split != "train", **kw)
            save_fp16(emb_dir / f"{split}_emb{run.sfx(mod)}.npy", r["embedding"])
            if split != "train":
                save_fp16(emb_dir / f"{split}_logits{run.sfx(mod)}.npy", r["logits"])
            ctx.log(f"    embed {run.rel} {split} {mod}: {len(rows):,} words")
    if device.type == "cuda":           # ~176 distinct sentence lengths: no autotuning
        import torch
        torch.backends.cudnn.benchmark = False
    for split in ("val", "test"):
        sent = ctx.sentences(split)
        win = E.WIN.load_or_build(split, sent, W, stride)
        cbr = E.WIN.centres_by_row(win)
        for mod in run.mods:
            chunks_l, chunks_e = [], []
            infer_sentences(model, sent, cbr, W, aug, device, fbank=fb, modality=mod,
                            sink=lambda lg, em: (chunks_l.append(lg.astype(np.float16)),
                                                 chunks_e.append(em.astype(np.float16))), **kw)
            lg, em = np.concatenate(chunks_l), np.concatenate(chunks_e)
            assert len(lg) == len(win), (len(lg), len(win))
            save_fp16(spot_dir / f"logits_{split}_W{W}{run.sfx(mod)}.npy", lg)
            save_fp16(spot_dir / f"emb_{split}_W{W}{run.sfx(mod)}.npy", em)
            ctx.log(f"    embed {run.rel} {split} sentences {mod}: {len(win):,} windows")
            if run.model == "avkt":
                cols = _eval_cols(ctx, run)
                nat = NAT.infer_native(model, sent, cols, aug, device, fbank=fb, modality=mod,
                                       precision=cfg["train"]["precision"], workers=kw["workers"])
                _save_npz(spot_dir / f"native_{split}{run.sfx(mod)}.npz",
                          logits=nat["logits"].astype(np.float16), start=nat["start"],
                          end=nat["end"])
    write_json(emb_dir / "meta.json", info)
    del model
    state.mark_done(run.dir, "embed", h, key=run.key, metrics=info)
    return info


def _save_npz(path, **arrays):
    import io
    from .utils.atomic import write_bytes
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    write_bytes(path, buf.getvalue())


# -------------------------------------------------------------------- spot ----
def _eval_names(ctx, run):
    names = G.evaluable_classes(run.labeling)
    ci = ctx.ci(run.labeling)
    missing = [n for n in names if n not in ci.index]
    if missing:
        raise SystemExit(f"classes.csv names not in vocab_{run.labeling}.csv: {missing[:5]}")
    return names


def _eval_cols(ctx, run):
    ci = ctx.ci(run.labeling)
    return np.array([ci.index[n] for n in _eval_names(ctx, run)], np.int64)


def _load(path):
    return np.load(path).astype(np.float32)


def _pools(ctx, run, split, gt, verified_shift=0.0):
    names = _eval_names(ctx, run)
    sent = ctx.sentences(split)
    inp = E.SpotInputs.make(split, sent, int(run.cfg["data"]["window"]),
                            int(run.cfg["spot"]["stride"]))
    widths = E.class_widths(ctx.words("train", run.labeling), ctx.ci(run.labeling))
    pools = E.build_pools(gt, names, inp, widths, G.negative_weights(run.labeling, split),
                          verified_shift)
    return inp, pools


def _nframes(ctx, split):
    s = ctx.sentences(split)
    return dict(zip(s.clip_id, s.n_frames.astype(int)))


class LazyScores:
    """Score matrices by type, computed on access and not kept (600k windows x 494
    classes is 1.2 GB per type in float32); `keep` is cached."""

    def __init__(self, emb, logits, cols, protos, keep=None):
        self.emb, self.logits, self.cols, self.protos = emb, logits, cols, protos
        self.keep, self._cache = keep, {}

    def __getitem__(self, st):
        if st in self._cache:
            return self._cache[st]
        S = scores(st, self.cols, emb=self.emb, logits=self.logits, protos=self.protos)
        if st == self.keep:
            self._cache[st] = S
        return S

    def __contains__(self, st):
        return st in SCORE_TYPES

    def keys(self):
        return list(SCORE_TYPES)

    def items(self):
        for st in SCORE_TYPES:
            yield st, self[st]


def _score_mats(run, split, mod, cols, protos, keep=None):
    W = int(run.cfg["data"]["window"])
    sd = run.dir / "spotting"
    emb = _load(sd / f"emb_{split}_W{W}{run.sfx(mod)}.npy")
    lg = _load(sd / f"logits_{split}_W{W}{run.sfx(mod)}.npy")
    return LazyScores(emb, lg, cols, protos, keep), emb


def spot_hash(ctx, run):
    gdir = paths.spotting_gt()
    return _h("spot", _prev(run, "embed") or "?", ctx.sha.get(gdir / "queries.csv"),
              ctx.sha.get(gdir / "negatives.csv"), ctx.sha.get(gdir / "classes.csv"),
              json.dumps(run.cfg["spot"], sort_keys=True))


def stage_spot(ctx, run) -> dict:
    h = spot_hash(ctx, run)
    if not ctx.force and state.stage_done(run.dir, "spot", h):
        return {"skipped": True}
    state.mark_running(run.dir, "spot", h, key=run.key)
    ci, cols = ctx.ci(run.labeling), _eval_cols(ctx, run)
    W = int(run.cfg["data"]["window"])
    gt_val = G.load("auto", "val", run.labeling, _nframes(ctx, "val"))
    inp_val, pools_val = _pools(ctx, run, "val", gt_val)
    tr_idx = pd.read_csv(run.dir / "embeddings" / "train_index.csv", usecols=["label"])
    out = {}
    for mod in run.mods:
        sfx = run.sfx(mod)
        emb_tr = _load(run.dir / "embeddings" / f"train_emb{sfx}.npy")
        P, counts = prototypes(emb_tr, tr_idx.label.to_numpy(), len(ci))
        save_fp16(run.dir / "embeddings" / f"prototypes{sfx}.npy", P)
        write_json(run.dir / "embeddings" / f"prototypes_meta{sfx}.json",
                   {"classes": ci.names, "train_counts": counts.tolist(),
                    "class_sha256": ci.sha256})
        S_val, _ = _score_mats(run, "val", mod, cols, P)
        thr = E.calibrate_val(S_val, inp_val, pools_val, run.cfg["spot"], W)
        thr.update(modality=mod, eval_classes=len(cols), W=W)
        write_json(run.dir / "spotting" / f"thresholds{sfx}.json", thr)
        out[mod] = {k: thr[k] for k in ("score_type", "nms_radius", "threshold")}
        if run.model == "avkt":
            nat = np.load(run.dir / "spotting" / f"native_val{sfx}.npz")
            Mv = NAT.sigmoid(nat["logits"].astype(np.float32)[:, cols])
            CAL.zneg_stats(pools_val, E.smax_from(Mv), run.cfg["spot"].get("score_norm", "zneg"))
            th, f1 = CAL.best_threshold(pools_val, E.smax_from(Mv),
                                        int(run.cfg["spot"].get("threshold_grid", 400)))
            write_json(run.dir / "spotting" / f"thresholds_native{sfx}.json",
                       {"threshold": th, "val_macro_f1": f1,
                        "stats": {p.cls: (p.mu, p.sd) for p in pools_val}})
        ctx.log(f"    spot {run.rel} {mod}: {out[mod]}")
    state.mark_done(run.dir, "spot", h, key=run.key, metrics=out)
    return out


# -------------------------------------------------------------------- eval ----
def stage_eval(ctx, run, gt_kind="auto", gt_file=None) -> dict:
    before = models.BUILD_CALLS
    gt = G.load(gt_kind, "test", run.labeling, _nframes(ctx, "test"), gt_file)
    tag = gt_kind
    h = _h("eval", _prev(run, "spot") or "?", gt.sha256)
    stage = f"eval:{tag}"
    if not ctx.force and state.stage_done(run.dir, stage, h):
        return {"skipped": True}
    state.mark_running(run.dir, stage, h, key=run.key)
    ci, cols = ctx.ci(run.labeling), _eval_cols(ctx, run)
    W = int(run.cfg["data"]["window"])
    spot_cfg = run.cfg["spot"]
    seed = int(spot_cfg.get("seed", 2026))
    mdir, sdir, edir = run.dir / "metrics", run.dir / "spotting", run.dir / "embeddings"
    result = {"gt_tag": tag, "gt_sha256": gt.sha256, "provisional": gt.provisional,
              "gt_notes": gt.notes, "run": run.key, "word": {}, "modalities": {},
              "headline_modality": "v" if "v" in run.mods else run.mods[0]}
    # ---- Stage A (word classification) ----
    for split in ("val", "test"):
        idx = pd.read_csv(edir / f"{split}_index.csv", keep_default_na=False,
                          dtype={"clip_id": str, "speaker": str})
        for mod in run.mods:
            lg = _load(edir / f"{split}_logits{run.sfx(mod)}.npy")
            m, pc, conf = classify.word_metrics(lg, idx.label.to_numpy(), idx.speaker.to_numpy(),
                                                idx.core_len.to_numpy(), ci.names)
            result["word"].setdefault(mod, {})[split] = m
            write_json(mdir / f"word_{split}{run.sfx(mod)}.json", m)
            if split == "test":
                write_csv(pc, mdir / f"per_class{run.sfx(mod)}.csv")
                write_csv(conf, mdir / f"confusions{run.sfx(mod)}.csv")
    # ---- Stage B (spotting on test) ----
    inp_test, pools_test = _pools(ctx, run, "test", gt)
    lead = float(spot_cfg.get("whisper_lead_frames", 0.0)) if tag != "auto" else 0.0
    pools_lead = _pools(ctx, run, "test", gt, lead)[1] if lead else None
    gt_val = G.load("auto", "val", run.labeling, _nframes(ctx, "val"))
    inp_val, pools_val = _pools(ctx, run, "val", gt_val)
    for mod in run.mods:
        sfx = run.sfx(mod)
        thr = json.loads((sdir / f"thresholds{sfx}.json").read_text("utf-8"))
        P = _load(edir / f"prototypes{sfx}.npy")
        S_test, emb_test = _score_mats(run, "test", mod, cols, P, keep=thr["score_type"])
        val_emb = _load(sdir / f"emb_val_W{W}{sfx}.npy")

        def null_inputs(kind, s, P=P, val_emb=val_emb, emb_test=emb_test):
            return E.calibrate_null(kind, s, cols,
                                    {"emb": val_emb, "protos": P, "n": len(val_emb),
                                     "inp": inp_val},
                                    {"emb": emb_test, "protos": P, "n": len(emb_test)},
                                    pools_val, spot_cfg, W, thr["nms_radius"])

        out, det, M = E.evaluate_test(S_test, thr, inp_test, pools_test, spot_cfg, W,
                                      null_inputs=null_inputs, seed=seed)
        if pools_lead is not None:         # same detections, verified spans on Whisper time
            CAL.apply_stats(pools_lead, thr["stats"])
            out["whisper_time"] = spot_evaluate(
                pools_lead, E.smax_from(M), det, thr["threshold"],
                tuple(spot_cfg.get("taus", (0.25, 0.5, 0.75))),
                tuple(spot_cfg.get("hit_radii", (4, 8))), sentence_speaker=inp_test.speaker)
            out["whisper_time"]["lead_frames"] = lead
        CAL.apply_stats(pools_test, thr["stats"])
        write_csv(E.det_table(det, pools_test, inp_test, thr["threshold"]),
                  sdir / f"detections_{tag}{sfx}.csv")
        pc = pd.DataFrame(out["decode"]["class_median"].pop("per_class", []))
        write_csv(pc, mdir / f"per_class_spotting_{tag}{sfx}.csv")
        if run.model == "avkt" and (sdir / f"native_test{sfx}.npz").exists():
            nat = np.load(sdir / f"native_test{sfx}.npz")
            nthr = json.loads((sdir / f"thresholds_native{sfx}.json").read_text("utf-8"))
            CAL.apply_stats(pools_test, nthr["stats"])
            Mt = NAT.sigmoid(nat["logits"].astype(np.float32)[:, cols])
            ndet = NAT.native_detections(pools_test, Mt, nat["start"], nat["end"])
            out["native"] = spot_evaluate(pools_test, E.smax_from(Mt), ndet, nthr["threshold"],
                                          tuple(spot_cfg.get("taus", (0.25, 0.5, 0.75))),
                                          tuple(spot_cfg.get("hit_radii", (4, 8))),
                                          sentence_speaker=inp_test.speaker)
        result["modalities"][mod] = out
        ctx.log(f"    eval {run.rel} {mod} [{tag}]: word test top1 "
                f"{result['word'][mod]['test']['top1']:.4f}; spotting macro AP "
                f"{out['decode']['class_median']['sentence']['macro_ap']:.4f}, mAP@0.5 "
                f"{out['decode']['class_median']['localisation']['0.5']['map']:.4f}")
    result["model_calls"] = models.BUILD_CALLS - before
    write_json(sdir / f"metrics_{tag}.json", result)
    summary = summarise(result)
    state.mark_done(run.dir, stage, h, key=run.key, metrics=summary,
                    artifacts=[sdir / f"metrics_{tag}.json"])
    return summary


def summarise(result) -> dict:
    mod = result["headline_modality"]
    w = result["word"][mod]["test"]
    s = result["modalities"][mod]
    main = s["decode"]["class_median"]
    out = {"modality": mod, "gt_tag": result["gt_tag"], "provisional": result["provisional"],
           "word_test_top1": w["top1"], "word_test_top5": w["top5"],
           "word_test_macro_top1": w["macro_top1"],
           "macro_ap": main["sentence"]["macro_ap"],
           "macro_ap_reweighted": main["sentence"]["macro_ap_reweighted"],
           "macro_auc": main["sentence"]["macro_auc"],
           "map@0.5": main["localisation"]["0.5"]["map"],
           "f1@0.5": main["localisation"]["0.5"]["f1_micro"],
           "macro_ap_vs_random_null": s.get("macro_ap_vs_random_null")}
    if "null" in s:
        out["null_random_macro_ap"] = s["null"]["random_scores"]["sentence"]["macro_ap"]
        out["null_shuffled_macro_ap"] = s["null"]["shuffled_prototypes"]["sentence"]["macro_ap"]
    if "bootstrap" in s:
        out["macro_ap_ci95"] = s["bootstrap"]["macro_ap_ci95"]
        out["map@0.5_ci95"] = s["bootstrap"]["map@0.5_ci95"]
    return out


# -------------------------------------------------------------------- prep ----
def stage_prep(ctx, runs, log) -> dict:
    """norm.json, class indexes, sync quantiles, fbank cache (only if an AV run needs it)."""
    out = {}
    rel = paths.phase3() / "release" / "norm_stats.json"
    norm_p = paths.cache() / "norm.json"
    for lab in K.LABELINGS:
        ctx.ci(lab)
    if rel.exists():
        out["norm"] = f"release/norm_stats.json ({json.loads(rel.read_text('utf-8'))})"
    elif not norm_p.exists():
        tr = ctx.words("train", "lemma")
        n = int(next(iter(runs)).cfg["norm"].get("sample_npz", 2000)) if runs else 2000
        stats = crops.crop_stats(tr.npz_paths, n, int(M.splits_info()["parameters"]["seed"]),
                                 paths.resolve)
        write_json(norm_p, stats)
        out["norm"] = stats
        log(f"  cache/norm.json: mean {stats['mean']}, std {stats['std']} "
            f"({stats['npz_files_sampled']} train npz)")
    from .ablations.arms import write_sync_quantiles
    if not (paths.cache() / "sync_quantiles.json").exists():
        write_sync_quantiles(ctx.words("train", "lemma"))
    if any(r.needs_audio for r in runs):
        import extract_fbank      # tools/ on sys.path (run_pipeline.py)
        workers = None
        for r in runs:
            w = int(r.cfg["runtime"].get("num_workers", -1))
            workers = None if w < 0 else w
            break
        out["fbank"] = extract_fbank.run(workers, rep=log)
        ctx._fbank = None
    return out
