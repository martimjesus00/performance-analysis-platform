"""A clip of the match video presented as a small video of its own, read on request (D-020).

GPT-6.3 Astra watches video through the Responses API `video_read` tool. With client execution
nothing is uploaded: the model asks for the video's metadata, then for frames of an interval (a
rate, a size and optionally a crop), and this module cuts those frames from the match video on disk
with ffmpeg.

The clip is shown to the model as a video of its own: time 0 is the clip's first instant, its
duration is the clip's, and its picture is the source scaled down to at most `max_width` pixels
wide, so that no frame costs more than a frame of that size. Each clip has a frame budget and a
rate cap: a read that would pass them gets a short explanation instead of frames (the API lets a
client answer a read it cannot fulfil with text), and the model then asks for less.

Only the standard library is needed (ffmpeg comes from the PATH or from the imageio-ffmpeg wheel).
"""

from __future__ import annotations

import base64
import math
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

JPEG_START, JPEG_END = b"\xff\xd8", b"\xff\xd9"
EPS = 1e-6  # seconds: a frame time this close to the end of an interval is outside it


def ffmpeg_exe() -> str:
    """ffmpeg on the PATH, else the binary shipped with the imageio-ffmpeg wheel."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("ffmpeg not found: install it (brew install ffmpeg) or pip install imageio-ffmpeg") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(video: Path, timeout_s: float) -> Tuple[int, int, float]:
    """(width, height, frame rate) of the first video stream, read from ffmpeg's own report."""
    done = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(video)],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    for line in done.stderr.splitlines():
        if "Video:" in line:
            size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line)
            rate = re.search(r"([\d.]+) (?:fps|tbr)\b", line)
            if size and rate:
                return int(size.group(1)), int(size.group(2)), float(rate.group(1))
    raise RuntimeError(f"no video stream found in {Path(video).name}")


def still(video: Path, file_s: float, width: Optional[int], quality: int, timeout_s: float) -> bytes:
    """One JPEG frame of `video` at `file_s` seconds of the file, scaled to `width` (None: as it is)."""
    scale = ["-vf", f"scale={int(width)}:-2"] if width else []
    cmd = [ffmpeg_exe(), "-hide_banner", "-nostdin", "-loglevel", "error", "-ss", f"{max(0.0, file_s):.3f}"]
    cmd += ["-i", str(video), "-frames:v", "1", "-an", *scale, "-f", "image2pipe", "-c:v", "mjpeg"]
    cmd += ["-q:v", str(quality), "-"]
    done = subprocess.run(cmd, capture_output=True, timeout=timeout_s)
    frames = split_jpegs(done.stdout) if done.returncode == 0 else []
    if not frames:
        raise RuntimeError(
            f"ffmpeg could not read a frame at {file_s:.2f} s: {done.stderr.decode(errors='replace')[-200:]}"
        )
    return frames[0]


def split_jpegs(data: bytes) -> List[bytes]:
    """The JPEG images of an MJPEG stream (ffmpeg's image2pipe), in order."""
    out, i = [], 0
    while True:
        start = data.find(JPEG_START, i)
        if start < 0:
            return out
        end = data.find(JPEG_END, start + 2)
        if end < 0:
            return out
        out.append(data[start : end + 2])
        i = end + 2


def _even(x: float) -> int:
    return max(2, int(round(x / 2.0)) * 2)


@dataclass
class ClipVideo:
    """The window [start_file_s, end_file_s) of `video` as a video of its own (see the module notes)."""

    video: Path
    start_file_s: float
    end_file_s: float
    source_size: Tuple[int, int]
    source_fps: float
    max_width: int
    max_frames: int
    max_fps: float
    jpeg_quality: int
    timeout_s: float
    frames_read: int = 0
    reads: List[Dict] = field(default_factory=list)

    def __post_init__(self):
        if not self.end_file_s > self.start_file_s:
            raise ValueError("a clip must end after it starts")
        w, h = self.source_size
        scale = min(1.0, self.max_width / float(w))
        self.width, self.height = _even(w * scale), _even(h * scale)

    @property
    def duration(self) -> float:
        return round(self.end_file_s - self.start_file_s, 3)

    @property
    def frames_left(self) -> int:
        return max(0, self.max_frames - self.frames_read)

    def metadata(self) -> Dict:
        """What a metadata call returns: the clip as a silent video of display size width x height."""
        return {
            "duration_seconds": self.duration,
            "has_audio": False,
            "width": self.width,
            "height": self.height,
            "source_fps": round(float(self.source_fps), 3),
        }

    def times(self, start_s: float, end_s: float, fps: float) -> List[float]:
        """Frame times of a read at `fps` over [start_s, end_s) (clip seconds)."""
        n = max(0, math.ceil((end_s - start_s) * fps - EPS))
        return [
            start_s + k / fps for k in range(n) if start_s + k / fps < end_s - EPS
        ]  # unrounded: inside the interval

    def read(
        self,
        start_s: float,
        end_s: float,
        fps: float,
        size: Optional[Dict] = None,
        crop: Optional[Dict] = None,
        modalities: Sequence[str] = ("frames",),
    ) -> Union[Dict, str]:
        """Frames for a read call (a dict for `video_read_call_output.output`), or a short reason
        why the read cannot be served (the model then asks again within the limits)."""
        if "frames" not in modalities:
            return "This clip has no audio track: ask for frames."
        end_s = min(float(end_s), self.duration)
        start_s = float(start_s)
        if start_s < 0 or start_s >= end_s:
            return f"The interval must lie inside the clip, from 0 to {self.duration:g} s."
        fps = float(fps or 0)
        if not 0 < fps <= self.max_fps:
            return f"Ask for a frame rate above 0 and at most {self.max_fps:g} frames per second."
        times = self.times(start_s, end_s, fps)
        if not times:
            return "The interval is too short for one frame at that rate."
        if len(times) > self.frames_left:
            return (
                f"That read needs {len(times)} frames but only {self.frames_left} of this clip's "
                f"{self.max_frames} frames are left: ask for a lower rate or a shorter interval."
            )
        box = self._crop(crop)
        if isinstance(box, str):
            return box
        out_w, out_h = self._size(size, box)
        images = self._cut(times, fps, box, (out_w, out_h))
        times = times[: len(images)]
        if not images:
            return "No frames could be read in that interval."
        self.frames_read += len(images)
        self.reads.append(
            {"start_s": start_s, "end_s": end_s, "fps": fps, "frames": len(images), "size": [out_w, out_h]}
        )
        return {
            "frames": [
                {"timestamp_seconds": t, "image_url": "data:image/jpeg;base64," + base64.b64encode(img).decode("ascii")}
                for t, img in zip(times, images)
            ]
        }

    def _crop(self, crop: Optional[Dict]):
        """The crop as (x, y, w, h) in display pixels, the whole picture when none, or a reason."""
        if not crop:
            return (0, 0, self.width, self.height)
        try:
            x, y, w, h = (int(round(float(crop[k]))) for k in ("x", "y", "width", "height"))
        except (KeyError, TypeError, ValueError):
            return "A crop needs x, y, width and height in pixels."
        if w < 2 or h < 2 or x < 0 or y < 0 or x + w > self.width or y + h > self.height:
            return f"A crop must lie inside the {self.width}x{self.height} picture."
        return (x, y, w, h)

    def _size(self, size: Optional[Dict], box) -> Tuple[int, int]:
        """Output size: the requested one, never larger than the cropped region at display size."""
        w, h = box[2], box[3]
        if size:
            try:
                w = min(w, int(size["width"]))
                h = min(h, int(size["height"]))
            except (KeyError, TypeError, ValueError):
                pass
        return _even(w), _even(h)

    def _cut(self, times: List[float], fps: float, box, out_size) -> List[bytes]:
        """JPEG frames at `times` (clip seconds), cropped (display pixels) and resized, in one ffmpeg run."""
        sx = self.source_size[0] / float(self.width)
        sy = self.source_size[1] / float(self.height)
        x, y, w, h = box
        crop = f"crop={_even(w * sx)}:{_even(h * sy)}:{int(x * sx)}:{int(y * sy)}"
        span = times[-1] - times[0] + 1.0 / fps
        cmd = [
            ffmpeg_exe(),
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            f"{self.start_file_s + times[0]:.3f}",
            "-i",
            str(self.video),
            "-t",
            f"{span:.3f}",
            "-an",
            "-vf",
            f"fps={fps:g},{crop},scale={out_size[0]}:{out_size[1]}",
            "-frames:v",
            str(len(times)),
            "-f",
            "image2pipe",
            "-c:v",
            "mjpeg",
            "-q:v",
            str(self.jpeg_quality),
            "-",
        ]
        done = subprocess.run(cmd, capture_output=True, timeout=self.timeout_s)
        if done.returncode != 0:
            raise RuntimeError(f"ffmpeg could not read the clip: {done.stderr.decode(errors='replace')[-300:]}")
        return split_jpegs(done.stdout)
