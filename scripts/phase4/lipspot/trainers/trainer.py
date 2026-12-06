"""Stage A training loop with exact resumption (plan §3.2, §4.1).

Budget in samples: total_steps = samples // (batch * accum) optimiser steps, grouped in
epochs of epoch_samples // (batch * accum) steps (the last one may be short). Epoch e's
sample stream is EpochStream.epoch(e) = f(seed, e); the augmentation of micro-batch k of
epoch e comes from step_generator(seed, e, k); global RNG states (dropout) are saved and
restored after the DataLoader iterator exists. So a resumed run sees the same samples
with the same augmentation as an uninterrupted one; on a GPU the weights still differ
slightly (cudnn autotune, atomics, bf16): not bit-exact, and not claimed to be.

Per optimiser step: AdamW, warm-up -> cosine, label smoothing, grad clip, bf16 autocast on
CUDA (fp16 uses a GradScaler; CPU runs fp32), EMA. Every epoch: EMA weights on the
(seeded subset of) val words -> val_log.jsonl, best_val_top1.pt on improvement, last.pt.
Mid-epoch snapshots every `snapshot_every_min`; Ctrl+C snapshots and raises Interrupted.
"""
import itertools
import math
import time
from pathlib import Path

import numpy as np
import torch

from .. import models
from ..datasets import crops
from ..datasets.gpu_augment import GpuAugment, modality_mask
from ..datasets.sampler import BatchList, EpochStream, nested_fraction_mask, sync_quantile_mask
from ..datasets.windows import WordWindows, make_loader
from ..spotting.embed import autocast, infer_words, modality_tensors
from ..utils import hardware
from ..utils.atomic import write_json
from ..utils.config import config_hash
from ..utils.logging import append_jsonl, truncate_jsonl
from ..utils.seed import rng_state, seed_all, set_rng_state, step_generator
from . import checkpoint as C
from .ema import EMA
from .schedules import WarmupCosine
from .signals import Interrupted, StopFlag


def normaliser(cfg) -> dict:
    n = cfg.get("norm", {})
    if n.get("use_model_norm"):
        return {"mean": float(n["mean"]), "std": float(n["std"]), "source": "model"}
    return crops.norm_stats(n)


def topk(logits: np.ndarray, labels: np.ndarray, k: int) -> float:
    if not len(labels):
        return float("nan")
    k = min(k, logits.shape[1])
    top = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    return float((top == labels[:, None]).any(1).mean())


def train_rows(cfg, table, fbank=None):
    """Eligible train rows: data scaling + sync subsets; AV runs need audio."""
    d = cfg["data"]
    mask = nested_fraction_mask(table.speaker, table.label, float(d.get("train_fraction", 1)),
                                int(cfg["train"]["seed"]))
    mask &= sync_quantile_mask(table.speaker, table.word_sync_conf,
                               float(d.get("sync_quantile", 0)))
    if "a" in d.get("modalities", "v") and fbank is not None:
        mask &= np.array([fbank.has(p) for p in table.npz_paths])[table.npz_id]
    return np.flatnonzero(mask)


def param_groups(model, cfg):
    t = cfg["train"]
    head = {id(p) for p in model.head_parameters()}
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head and t.get("head_lr", 0) > 0
        decay = p.ndim > 1 and "norm" not in name and "bn" not in name   # module names are ASCII
        key = (is_head, decay)
        g = groups.setdefault(key, {"params": [], "lr": t["head_lr"] if is_head else t["lr"],
                                    "weight_decay": t["weight_decay"] if decay else 0.0,
                                    "name": ("head" if is_head else "body")
                                            + ("" if decay else "_nodecay")})
        g["params"].append(p)
    return list(groups.values())


LOADER_RETRIES = 3


def worker_died(err: Exception) -> bool:
    """A DataLoader worker process died (killed, OOM, or torch's own start-up assert
    'getCount is non-monotonic' seen on the dev box). The sample stream is a function of
    the position, so the loader is rebuilt at the same step and sees the same batches."""
    msg = str(err)
    return "DataLoader worker" in msg and ("exited unexpectedly" in msg or "killed" in msg)


class Trainer:
    def __init__(self, cfg, run_dir, ci, train_table, val_table, *, hashes: dict,
                 fbank=None, log=print, force=False):
        self.cfg, self.run_dir, self.ci = cfg, Path(run_dir), ci
        self.train_table, self.val_table, self.fbank = train_table, val_table, fbank
        self.log, self.force = log, force
        self.hashes = dict(hashes, config_hash=config_hash(cfg))
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.metrics_dir = self.run_dir / "metrics"
        t, rt = cfg["train"], cfg["runtime"]
        self.seed = int(t["seed"])
        self.batch, self.accum = int(t["batch"]), int(t.get("accum", 1))
        per_step = self.batch * self.accum
        self.total_steps = max(1, int(t["samples"]) // per_step)
        self.steps_per_epoch = max(1, min(int(t["epoch_samples"]) // per_step, self.total_steps))
        self.n_epochs = math.ceil(self.total_steps / self.steps_per_epoch)
        self.modalities = cfg["data"].get("modalities", "v")
        self.device = hardware.pick_device(rt.get("device", "auto"))
        w = int(rt.get("num_workers", -1))
        self.workers = hardware.default_workers() if w < 0 else w
        ew = int(rt.get("eval_workers", -1))
        self.eval_workers = self.workers if ew < 0 else ew

    # ------------------------------------------------------------ helpers ----
    def steps_in_epoch(self, e):
        return min(self.steps_per_epoch, self.total_steps - e * self.steps_per_epoch)

    def _state(self, epoch, step_in_epoch):
        return {"model": C.model_state(self.model), "optimizer": self.opt.state_dict(),
                "scheduler": self.sched.state_dict(),
                "scaler": self.scaler.state_dict() if self.scaler else None,
                "ema": self.ema.state_dict(), "rng": rng_state(), "epoch": epoch,
                "step_in_epoch": step_in_epoch, "global_step": self.global_step,
                "samples_seen": self.global_step * self.batch * self.accum,
                "best_val_top1": self.best, "git_sha": hardware.git_sha(), **self.hashes}

    def snapshot(self, epoch, step_in_epoch, reason):
        C.save_last(self.ckpt_dir, self._state(epoch, step_in_epoch))
        self.last_snapshot = time.monotonic()
        self.log(f"    checkpoint ({reason}): epoch {epoch} step {step_in_epoch} "
                 f"global {self.global_step}")

    def _evaluate(self, rows):
        norm = self.aug
        with self.ema.swapped(self.model):
            r = infer_words(self.model, self.val_table, self.cfg["data"]["window"], norm,
                            self.device, batch=int(self.cfg["runtime"]["eval_batch"]),
                            workers=self.eval_workers, fbank=self.fbank,
                            modality=self.modalities,
                            rows=rows,
                            precision=self.cfg["train"]["precision"])
        self.model.train()
        return {"top1": topk(r["logits"], r["label"], 1), "top5": topk(r["logits"], r["label"], 5),
                "n": int(len(r["label"]))}

    # --------------------------------------------------------------- main ----
    def fit(self, stop_after_steps=None, crash_after_steps=None) -> dict:
        cfg, t, rt = self.cfg, self.cfg["train"], self.cfg["runtime"]
        seed_all(self.seed)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = bool(rt.get("cudnn_benchmark", True))
            torch.backends.cuda.matmul.allow_tf32 = bool(rt.get("tf32", True))
            torch.backends.cudnn.allow_tf32 = bool(rt.get("tf32", True))
        self.model = models.build(cfg["model"]["name"], cfg, len(self.ci)).to(self.device)
        if hasattr(self.model, "base_sha256"):           # AV-HuBERT: tie to the base weights
            self.hashes["base_sha256"] = self.model.base_sha256
        self.opt = torch.optim.AdamW(param_groups(self.model, cfg), lr=t["lr"],
                                     weight_decay=t["weight_decay"])
        self.sched = WarmupCosine(self.opt, self.total_steps, t["warmup_frac"], t["min_lr"])
        fp16 = self.device.type == "cuda" and t["precision"] == "fp16"
        self.scaler = torch.amp.GradScaler("cuda") if fp16 else None
        self.ema = EMA(self.model, t["ema_decay"])
        self.norm = normaliser(cfg)
        self.aug = GpuAugment(cfg["augment"], self.norm["mean"], self.norm["std"])
        rows = train_rows(cfg, self.train_table, self.fbank)
        if not len(rows):
            raise SystemExit("no eligible train rows (subset/sync/audio filters removed all)")
        stream = EpochStream(self.train_table.label, len(self.ci), self.seed,
                             self.steps_per_epoch, self.batch, self.accum,
                             t["class_alpha"], int(cfg["data"]["jitter"]), rows=rows)
        val_rows = np.arange(len(self.val_table))
        vmax = int(t.get("val_max_samples", 0))
        if vmax and vmax < len(val_rows):
            val_rows = np.sort(np.random.default_rng([self.seed, 99]).choice(
                len(val_rows), vmax, replace=False))
        need_audio = "a" in self.modalities
        ds = WordWindows(self.train_table, cfg["data"]["window"],
                         fbank=self.fbank if need_audio else None,
                         with_video="v" in self.modalities)

        self.global_step, self.best, start_epoch, start_step, resume_rng = 0, -1.0, 0, 0, None
        ckpt, path = C.load_latest(self.ckpt_dir, self.log)
        if ckpt is not None:
            C.check_compatible(ckpt, {k: self.hashes[k] for k in self.hashes}, self.force,
                               self.log)
            C.load_model_state(self.model, ckpt["model"])
            self.opt.load_state_dict(ckpt["optimizer"])
            self.sched.load_state_dict(ckpt["scheduler"])
            if self.scaler and ckpt.get("scaler"):
                self.scaler.load_state_dict(ckpt["scaler"])
            self.ema.load_state_dict(ckpt["ema"], self.device)
            self.global_step, self.best = ckpt["global_step"], ckpt["best_val_top1"]
            start_epoch, start_step = ckpt["epoch"], ckpt["step_in_epoch"]
            resume_rng = ckpt["rng"]
            truncate_jsonl(self.metrics_dir / "train_log.jsonl",
                           lambda r: r.get("global_step", 0) <= self.global_step)
            truncate_jsonl(self.metrics_dir / "val_log.jsonl",
                           lambda r: r.get("epoch", 0) <= start_epoch)
            self.log(f"  resumed from {path.name}: epoch {start_epoch} step {start_step} "
                     f"(global {self.global_step}, best val top1 {self.best:.4f})")
        else:
            write_json(self.run_dir / "meta.json", {
                **self.hashes, "git_sha": hardware.git_sha(), "env": hardware.env_info(),
                "params": models.count_parameters(self.model), "norm": self.norm,
                "train_rows": int(len(rows)), "train_rows_all": int(len(self.train_table)),
                "val_rows_per_epoch": int(len(val_rows)), "total_steps": self.total_steps,
                "steps_per_epoch": self.steps_per_epoch, "epochs": self.n_epochs,
                "workers": self.workers, "device": str(self.device)})
        self.log(f"  {cfg['model']['name']}/{cfg['run']['labeling']}: {len(rows):,} train rows, "
                 f"{len(self.ci)} classes, {self.total_steps:,} steps "
                 f"({self.n_epochs} epochs x {self.steps_per_epoch}), batch {self.batch}"
                 f"x{self.accum}, {self.device}, {self.workers} workers, "
                 f"params {models.count_parameters(self.model)}")

        self.model.train()
        self.last_snapshot = time.monotonic()
        snap_s = float(rt.get("snapshot_every_min", 10)) * 60
        log_every = int(rt.get("log_every", 50))
        clip = float(t["grad_clip"])
        smoothing, bw = float(t["label_smoothing"]), float(t.get("branch_loss_weight", 0.5))
        pa, pv = float(t.get("modality_drop_audio", 0)), float(t.get("modality_drop_video", 0))
        t_run, done_now = time.time(), 0
        with StopFlag() as stop:
            for e in range(start_epoch, self.n_epochs):
                steps_e = self.steps_in_epoch(e)
                pos = start_step if e == start_epoch else 0     # optimiser steps done in e
                retries = 0
                while True:
                    s0 = pos
                    mbs = list(itertools.islice(stream.batches(e, s0),
                                                (steps_e - s0) * self.accum))
                    dl = make_loader(ds, batch_sampler=BatchList(mbs), workers=self.workers,
                                     prefetch=int(rt.get("prefetch_factor", 4)),
                                     pin=self.device.type == "cuda", seed=(self.seed, e, retries))
                    it = iter(dl)
                    if resume_rng is not None:      # AFTER the iterator: its creation draws
                        set_rng_state(resume_rng)
                        resume_rng = None
                    loss_acc, n_acc, correct, t_log = 0.0, 0, 0, time.time()
                    try:
                        for k, b in enumerate(it):
                            micro = s0 * self.accum + k
                            step = micro // self.accum
                            gen = step_generator(self.seed, e, micro)
                            B = b[-1].shape[0]
                            mask = modality_mask(B, self.modalities, pa, pv, gen, train=True)
                            v, a, meta = modality_tensors(b, self.aug, self.device, self.modalities,
                                                          train=True, gen=gen)
                            v = v if bool(mask[0, 0]) else None
                            a = a if bool(mask[0, 1]) else None
                            labels = meta[:, 0].long().to(self.device)
                            with autocast(self.device, t["precision"]):
                                out = self.model(v, a, mask.to(self.device))
                                loss, _parts = self.model.loss(out, labels, mask.to(self.device),
                                                               smoothing, bw)
                            (self.scaler.scale(loss / self.accum) if self.scaler
                             else loss / self.accum).backward()
                            loss_acc += float(loss.detach())
                            n_acc += 1
                            correct += int((out.logits.argmax(1) == labels).sum())
                            if (micro + 1) % self.accum:
                                continue
                            if self.scaler:
                                self.scaler.unscale_(self.opt)
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip)
                            if self.scaler:
                                self.scaler.step(self.opt)
                                self.scaler.update()
                            else:
                                self.opt.step()
                            self.opt.zero_grad(set_to_none=True)
                            self.sched.step()
                            self.ema.update(self.model)
                            self.global_step += 1
                            done_now += 1
                            step_in_epoch = step + 1
                            pos = step_in_epoch
                            if self.global_step % log_every == 0 or step_in_epoch == steps_e:
                                dt = max(time.time() - t_log, 1e-9)
                                rec = {"epoch": e, "step": step_in_epoch, "global_step": self.global_step,
                                       "samples": self.global_step * self.batch * self.accum,
                                       "loss": round(loss_acc / max(n_acc, 1), 5),
                                       "train_acc": round(correct / max(n_acc * B, 1), 4),
                                       "lr": self.opt.param_groups[0]["lr"],
                                       "clips_per_s": round(n_acc * B / dt, 1)}
                                append_jsonl(self.metrics_dir / "train_log.jsonl", rec)
                                self.log(f"    e{e} s{step_in_epoch}/{steps_e} loss {rec['loss']:.4f} "
                                         f"acc {rec['train_acc']:.3f} lr {rec['lr']:.2e} "
                                         f"{rec['clips_per_s']:.0f} clips/s")
                                loss_acc, n_acc, correct, t_log = 0.0, 0, 0, time.time()
                            if crash_after_steps is not None and done_now >= crash_after_steps:
                                raise RuntimeError("simulated crash (test hook)")
                            if stop.requested or (stop_after_steps is not None
                                                  and done_now >= stop_after_steps):
                                self.snapshot(e, step_in_epoch, "stop requested")
                                raise Interrupted(f"stopped at epoch {e} step {step_in_epoch}")
                            if time.monotonic() - self.last_snapshot >= snap_s:
                                self.snapshot(e, step_in_epoch, "timer")
                            if rt.get("step_ckpt_every") and \
                                    self.global_step % int(rt["step_ckpt_every"]) == 0:
                                C.save_step(self.ckpt_dir, self._state(e, step_in_epoch),
                                            self.global_step, int(rt.get("keep_step_ckpts", 2)))
                        break                         # epoch complete
                    except RuntimeError as err:
                        if not worker_died(err) or retries >= LOADER_RETRIES:
                            raise
                        retries += 1
                        self.opt.zero_grad(set_to_none=True)   # drop a partial accumulation
                        self.log(f"    DataLoader worker died ({str(err)[:120]}); restarting "
                                 f"the loader at epoch {e} step {pos} "
                                 f"(retry {retries}/{LOADER_RETRIES})")
                        del it, dl
                del it, dl
                # ---- end of epoch: EMA eval, best, last ----
                res = self._evaluate(val_rows)
                rec = {"epoch": e + 1, "global_step": self.global_step, **res}
                append_jsonl(self.metrics_dir / "val_log.jsonl", rec)
                improved = res["top1"] > self.best
                self.log(f"  epoch {e + 1}/{self.n_epochs}: val top1 {res['top1']:.4f} "
                         f"top5 {res['top5']:.4f} (n={res['n']})" + ("  * best" if improved else ""))
                if improved:
                    self.best = res["top1"]
                    with self.ema.swapped(self.model):
                        ema_state = C.model_state(self.model)
                    C.save_atomic(self.ckpt_dir / C.BEST, {
                        "model": C.model_state(self.model), "model_ema": ema_state,
                        "epoch": e + 1, "global_step": self.global_step,
                        "val_top1": self.best, **self.hashes})
                self.snapshot(e + 1, 0, "epoch end")
        return {"best_val_top1": self.best, "epochs": self.n_epochs,
                "global_step": self.global_step,
                "samples_seen": self.global_step * self.batch * self.accum,
                "train_rows": int(len(rows)), "seconds_this_session": round(time.time() - t_run, 1),
                "best_checkpoint": (self.ckpt_dir / C.BEST).as_posix()}


def load_for_eval(cfg, ci, run_dir, device):
    """Build the model and load the EMA weights of best_val_top1.pt."""
    model = models.build(cfg["model"]["name"], cfg, len(ci))
    path = Path(run_dir) / "checkpoints" / C.BEST
    ck = C.load(path)
    C.load_model_state(model, ck["model_ema"])
    return model.to(device).eval(), path
