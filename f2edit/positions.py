"""Position ids (time, height, width) of H3 for one source video and one target video of the same shape."""
import math

import numpy as np
import torch

from .attention import SOURCE, TARGET, TEXT

_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)       # video frames covered by the five latent frames of a chunk
_TIME_SCALE = 5.0 / 3.0
_SPACE_SCALE = 32


def _axis(size, root_area):
    ratio = size / root_area
    left = (1.0 - ratio) / 2.0
    return torch.from_numpy(np.linspace(left, left + ratio, size // 2, endpoint=False) * _SPACE_SCALE).to(torch.float64)


def position_ids(text_len, T, H, W, device):
    """Returns {TEXT: [L, 3], SOURCE: [T, S, 3], TARGET: [T, S, 3]}. The target follows the source on the time axis."""
    spans = [_TIME_SCALE * _FRAMES_PER_LATENT[k % 5] for k in range(T)]
    starts = torch.cat([torch.zeros(1, dtype=torch.float64), torch.tensor(spans, dtype=torch.float64)[:-1].cumsum(0)])
    root = math.sqrt(H * W)
    hh, ww = torch.meshgrid(_axis(H, root), _axis(W, root), indexing="ij")
    space = torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1)

    def video(origin):
        p = torch.empty(T, space.shape[0], 3, dtype=torch.float64)
        p[:, :, 0] = (origin + starts)[:, None]
        p[:, :, 1:] = space[None]
        return p.to(device)
    text = torch.zeros(text_len, 3, dtype=torch.float64)
    text[:, 0] = torch.arange(text_len, dtype=torch.float64)
    return {TEXT: text.to(device), SOURCE: video(float(text_len)), TARGET: video(float(text_len) + sum(spans))}
