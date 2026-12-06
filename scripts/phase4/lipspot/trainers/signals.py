"""Graceful stop (plan §3.2): SIGINT (+ SIGBREAK on Windows) only set a flag; the
trainer snapshots at the next step boundary and the runner exits 130. A second Ctrl+C
falls through to the default handler (immediate KeyboardInterrupt). Hard kills lose at
most `snapshot_every_min` minutes."""
import signal


class Interrupted(Exception):
    """Raised by the trainer after its snapshot; the runner turns it into exit 130."""


class StopFlag:
    def __init__(self):
        self.requested = False
        self._old = {}

    def _handler(self, signum, frame):
        if self.requested:                       # second press: give up gracefully
            raise KeyboardInterrupt
        self.requested = True
        print(f"\n  signal {signum}: finishing this step, writing a checkpoint, then "
              f"stopping (press again to abort at once)", flush=True)

    def __enter__(self):
        for name in ("SIGINT", "SIGBREAK"):
            sig = getattr(signal, name, None)
            if sig is not None:
                try:
                    self._old[sig] = signal.signal(sig, self._handler)
                except ValueError:               # not the main thread
                    pass
        return self

    def __exit__(self, *exc):
        for sig, old in self._old.items():
            signal.signal(sig, old)
        return False
