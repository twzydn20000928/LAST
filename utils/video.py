"""Read RGB frames and publish completed H.264 videos."""
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def export_mp4(frames, path, crf=18, fps=8, *, demo_codec_threads=False):
    import imageio_ffmpeg

    path = Path(path)
    shape = np.asarray(frames[0]).shape
    height, width = shape[:2]
    with TemporaryDirectory(dir=path.parent) as staging:
        encoded = Path(staging) / "encoded.mp4"
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
        ]
        if demo_codec_threads:
            command.extend(["-threads", "16", "-x264-params", "lookahead_threads=2"])
        command.extend(["-crf", str(crf), "-pix_fmt", "yuv420p", str(encoded)])
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                with process.stdin as stream:
                    for frame in frames:
                        pixels = np.asarray(frame, dtype=np.uint8)
                        if pixels.shape != shape:
                            raise ValueError("Inconsistent frame shape")
                        stream.write(pixels.tobytes())
            except BaseException:
                process.kill()
                raise
            if process.wait() != 0:
                raise RuntimeError("FFmpeg export failed")
        # Publish only the complete MP4; a concurrent writer keeps its own output.
        os.link(encoded, path)
    return command


def load_mp4(path):
    import cv2
    from PIL import Image

    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"No decodable frames: {path}")
    return frames
