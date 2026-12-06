"""Seeds and RNG state (plan §3.2).

Two kinds of randomness:
  * the sample stream and augmentation: pure functions of (seed, epoch, step), so a
    resumed run draws exactly what the uninterrupted one would have drawn;
  * everything else (dropout, layer drop): the global RNGs, saved in each checkpoint and
    restored AFTER the DataLoader iterator exists (creating it consumes global draws).
"""
import hashlib
import random

import numpy as np
import torch


def mix(*parts) -> int:
    """A 63-bit seed from integers/strings, stable across processes and platforms."""
    h = hashlib.sha256("/".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def step_generator(seed: int, epoch: int, step: int) -> torch.Generator:
    """CPU generator for one optimiser step's augmentation draws."""
    g = torch.Generator()
    g.manual_seed(mix("aug", seed, epoch, step))
    return g


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(),
          "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict):
    if not st:
        return
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except RuntimeError:   # different GPU count than when saved
            pass
