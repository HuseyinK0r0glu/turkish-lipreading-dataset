"""ffprobe/ffmpeg helpers: probe, frame-exact decode, encode with the audio copied,
and the conservation check (same frame count, frame rate, duration and audio).

Frames are decoded at the clip's NATIVE rate with `-fps_mode passthrough`, so no frame
is duplicated or dropped (Phase 2 resamples to 25 fps itself when it decodes). All
commands are argument lists -- no shell -- and ffmpeg/ffprobe come from PATH.
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np

from .common import find_tool, guard, parse_fraction, run_cmd


class ConservationError(RuntimeError):
    """An SR clip does not preserve the original's frames / rate / duration / audio."""


# MP4 edit lists use the movie timescale (1000/s by default), so stream start times are
# rounded to ~1 ms when a file is re-muxed; 1.5 ms is far below one 40 ms Phase 2 frame.
START_TOL = 1.5e-3


@dataclass
class VideoInfo:
    width: int
    height: int
    fps_str: str            # r_frame_rate as a rational string, e.g. "30/1", "30000/1001"
    n_frames: int           # counted packets of the first video stream
    duration: float         # video stream duration (s)
    v_start: float
    pix_fmt: str
    has_audio: bool
    a_codec: str = ""
    a_start: float = 0.0
    a_duration: float = 0.0
    a_rate: int = 0

    @property
    def fps(self) -> float:
        return float(parse_fraction(self.fps_str))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fps"] = round(self.fps, 6)
        return d


def probe(path: Path, count: bool = True) -> VideoInfo:
    cmd = [find_tool("ffprobe"), "-v", "error", "-show_entries",
           "stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,start_time,"
           "duration,nb_frames,nb_read_packets,pix_fmt,sample_rate",
           "-of", "json", str(path)]
    if count:
        cmd.insert(3, "-count_packets")
    data = json.loads(run_cmd(cmd, timeout=600).stdout or "{}")
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v is None:
        raise RuntimeError(f"{path}: no video stream")

    def f(x, default=0.0):
        try:
            return float(x)
        except (TypeError, ValueError):
            return default

    n = int(v.get("nb_read_packets") or v.get("nb_frames") or 0)
    return VideoInfo(
        width=int(v["width"]), height=int(v["height"]), fps_str=v.get("r_frame_rate", "0/1"),
        n_frames=n, duration=f(v.get("duration")), v_start=f(v.get("start_time")),
        pix_fmt=v.get("pix_fmt", ""), has_audio=a is not None,
        a_codec=(a or {}).get("codec_name", ""), a_start=f((a or {}).get("start_time")),
        a_duration=f((a or {}).get("duration")), a_rate=int(f((a or {}).get("sample_rate"))))


def iter_frames(path: Path, width: int, height: int,
                crop: Optional[Tuple[int, int, int, int]] = None) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames (H, W, 3) at the native rate. `crop` = (x, y, w, h) in pixels."""
    vf = []
    out_w, out_h = width, height
    if crop is not None:
        x, y, w, h = crop
        vf.append(f"crop={w}:{h}:{x}:{y}")
        out_w, out_h = w, h
    cmd = [find_tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-an", "-sn",
           "-fps_mode", "passthrough"]
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    size = out_w * out_h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(out_h, out_w, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


class VideoEncoder:
    """Write RGB frames to an mp4 (libx264) at an exact rational frame rate.

    With `audio_src`, the source's first audio stream is muxed in with `-c:a copy`
    (bit-identical packets) and `-copyts` keeps its timestamps; `video_start` (the
    source's video start_time) offsets the new video the same way, so the A/V relation
    of the original is kept exactly -- stream-copied clips can start at e.g. 0.033 s
    (video) / 0.012 s (audio). The output path must be allowed by the write guard; use
    it inside common.atomic_output so a failure leaves no file under the final name.
    """

    def __init__(self, out_path: Path, width: int, height: int, fps_str: str,
                 audio_src: Optional[Path] = None, crf: int = 12, preset: str = "fast",
                 pix_fmt: str = "yuv420p", codec: str = "libx264", video_start: float = 0.0):
        guard().check(out_path)
        if width % 2 or height % 2:
            raise ValueError(f"encoder needs even dimensions, got {width}x{height}")
        self.width, self.height = width, height
        cmd = [find_tool("ffmpeg"), "-v", "error", "-nostdin", "-y"]
        if audio_src is not None or video_start:
            cmd += ["-copyts", "-itsoffset", f"{video_start:.6f}"]
        cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                "-framerate", fps_str, "-i", "-"]
        if audio_src is not None:
            cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy"]
        if codec == "libx264":
            cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", pix_fmt]
        elif codec == "ffv1":
            cmd += ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]
        else:
            raise ValueError(f"unsupported codec {codec}")
        cmd += ["-fps_mode", "passthrough", str(out_path)]
        self.n = 0
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError(f"frame {frame.shape}/{frame.dtype} != ({self.height},{self.width},3)/uint8")
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(f"ffmpeg encoder died: {self._stderr()}") from exc
        self.n += 1

    def _stderr(self) -> str:
        try:
            return (self._proc.stderr.read() or b"").decode("utf-8", "replace")[-2000:]
        except Exception:  # noqa: BLE001
            return ""

    def close(self) -> None:
        if self._proc.stdin and not self._proc.stdin.closed:
            self._proc.stdin.close()
        rc = self._proc.wait()
        err = self._stderr() if rc != 0 else ""
        self._proc.stderr.close()
        if rc != 0:
            raise RuntimeError(f"ffmpeg encoder exited with {rc}: {err}")

    def abort(self) -> None:
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        finally:
            self._proc.kill()
            self._proc.wait()
            self._proc.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *rest):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


def packet_pts(path: Path) -> list:
    """Sorted presentation times (s) of the first video stream's packets."""
    res = run_cmd([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                   "packet=pts_time", "-of", "csv=p=0", str(path)], timeout=600)
    out = []
    for line in res.stdout.split():
        line = line.strip().strip(",")
        if line and line != "N/A":
            out.append(float(line))
    return sorted(out)


def audio_md5(path: Path) -> str:
    """MD5 of the first audio stream's PACKETS (stream copy): equal => bit-identical audio."""
    res = run_cmd([find_tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
                   "-c", "copy", "-f", "md5", "-"], timeout=600, check=False)
    out = (res.stdout or "").strip()
    return out.split("=", 1)[1] if out.startswith("MD5=") else ""


def check_conservation(orig: Path, new: Path, scale: int) -> dict:
    """Compare an SR clip with its original. Raises ConservationError on any mismatch."""
    a, b = probe(orig), probe(new)
    fails = []
    if b.n_frames != a.n_frames:
        fails.append(f"frame count {b.n_frames} != original {a.n_frames}")
    if parse_fraction(b.fps_str) != parse_fraction(a.fps_str):
        fails.append(f"frame rate {b.fps_str} != original {a.fps_str}")
    tol = 1.0 / max(a.fps, 1.0) + 1e-3
    if abs(b.duration - a.duration) > tol:
        fails.append(f"duration {b.duration:.4f}s != original {a.duration:.4f}s")
    if abs(b.v_start - a.v_start) > START_TOL:
        fails.append(f"video start {b.v_start} != original {a.v_start}")
    if b.n_frames == a.n_frames:
        pa, pb = packet_pts(orig), packet_pts(new)
        worst = max((abs(x - y) for x, y in zip(pa, pb)), default=0.0)
        if len(pa) != len(pb) or worst > START_TOL:
            fails.append(f"frame timestamps differ from the original (worst {worst * 1000:.1f} ms) -- the "
                         f"original is not constant-frame-rate; Phase 2's 25 fps resampling would not line up")
    if (b.width, b.height) != (a.width * scale, a.height * scale):
        fails.append(f"size {b.width}x{b.height} != original x{scale} ({a.width * scale}x{a.height * scale})")
    md5_a = md5_b = ""
    if a.has_audio != b.has_audio:
        fails.append(f"audio present {b.has_audio} != original {a.has_audio}")
    elif a.has_audio:
        md5_a, md5_b = audio_md5(orig), audio_md5(new)
        if not md5_a or md5_a != md5_b:
            fails.append("audio packets differ from the original (not a bit-identical copy)")
        if abs(b.a_start - a.a_start) > START_TOL:
            fails.append(f"audio start {b.a_start} != original {a.a_start}")
    result = {"ok": not fails, "failures": fails, "orig": a.to_dict(), "new": b.to_dict(),
              "audio_md5": md5_a, "scale": scale}
    if fails:
        raise ConservationError("; ".join(fails))
    return result


def fps_fraction(info: VideoInfo) -> Fraction:
    return parse_fraction(info.fps_str)
