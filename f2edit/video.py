"""Read, pad and write videos. No resizing, cropping or temporal resampling."""
import json
import subprocess
from fractions import Fraction

import numpy as np

CHUNK_FRAMES = 17                            # video frames per chunk of five latent frames


def probe(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate,color_space", "-of", "json", str(path)]
    s = json.loads(subprocess.check_output(cmd, text=True))["streams"][0]
    return dict(width=int(s["width"]), height=int(s["height"]), fps=Fraction(s["avg_frame_rate"]), matrix="bt709" if s.get("color_space") == "bt709" else "bt601")


def read(path, limit=None):
    """All frames (or the first `limit`) as uint8 RGB [F, H, W, 3], and the frame rate."""
    m = probe(path)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0"] + (["-frames:v", str(limit)] if limit else []) + [
        "-fps_mode", "passthrough", "-vf", f"scale=flags=accurate_rnd+full_chroma_int+bitexact:in_color_matrix={m['matrix']}:in_range=tv,format=rgb24",
        "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, m["height"], m["width"], 3)
    if not len(frames):
        raise ValueError(f"no frames in {path}")
    return frames, m["fps"]


def padded_length(frames):
    """Video frames and latent frames that the VAE needs to cover `frames`."""
    chunks = max(1, (frames - 5 + 16) // CHUNK_FRAMES)
    return chunks * CHUNK_FRAMES + 5, chunks * 5 + 2


def pad(frames):
    """Repeat the border up to multiples of 32 pixels, and the last frame up to a length the VAE accepts.

    Returns the padded frames and the (top, left) offset of the original image."""
    n, H, W, _ = frames.shape
    h, w = -H % 32, -W % 32
    top, left = h // 2, w // 2
    tail = padded_length(n)[0] - n
    return np.pad(frames, ((0, tail), (top, h - top), (left, w - left), (0, 0)), mode="edge"), (top, left)


def latent_of_frame(frame, latents):
    """Latent frame that covers a video frame: 17 frames map to 5 latents, the first frame of a chunk to one of its own."""
    k = frame % CHUNK_FRAMES
    return min(5 * (frame // CHUNK_FRAMES) + (k + 3) // 4, latents - 1)


def write(path, frames, fps, crf=8):
    n, H, W, _ = frames.shape
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-framerate", str(fps), "-i", "-",
           "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)
