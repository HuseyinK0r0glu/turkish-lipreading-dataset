"""Linear warm-up, then cosine to min_lr (plan §4.1). Stateless: lr = f(global_step)."""
import math


class WarmupCosine:
    def __init__(self, optimizer, total_steps: int, warmup_frac: float, min_lr: float):
        self.opt = optimizer
        self.total = max(1, int(total_steps))
        self.warm = max(1, int(round(warmup_frac * self.total))) if warmup_frac > 0 else 0
        self.min_lr = float(min_lr)
        self.base = [g.get("base_lr", g["lr"]) for g in optimizer.param_groups]
        for g, b in zip(optimizer.param_groups, self.base):
            g["base_lr"] = b
        self.step_n = 0
        self._apply()

    def factor_lr(self, base: float, step: int) -> float:
        if self.warm and step < self.warm:
            return base * (step + 1) / self.warm
        t = min(1.0, (step - self.warm) / max(1, self.total - self.warm))
        lo = min(self.min_lr, base)
        return lo + (base - lo) * 0.5 * (1 + math.cos(math.pi * t))

    def _apply(self):
        for g, b in zip(self.opt.param_groups, self.base):
            g["lr"] = self.factor_lr(b, self.step_n)

    def step(self):
        self.step_n += 1
        self._apply()

    def set_step(self, n: int):
        self.step_n = int(n)
        self._apply()

    def state_dict(self):
        return {"step_n": self.step_n}

    def load_state_dict(self, d):
        self.set_step(d["step_n"])
