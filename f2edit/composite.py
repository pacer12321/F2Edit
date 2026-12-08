"""Blend the decoded video with the source, so that pixels outside a local edit stay those of the source.

mask = blur(dilate(max(edit-region head, cleaned pixel difference))). The footprints are the ellipses of OpenCV.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

PIXEL_DIFFERENCE = 30 / 255


def _morph(m, size, op):
    """Dilation ('max') or erosion ('min') of [F, H, W] with an elliptic footprint, as max-pooling over its rows."""
    sign = 1.0 if op == "max" else -1.0
    r = size // 2
    x = F.pad(m * sign, (r, r, r, r), value=0.0 if op == "max" else -1.0)
    H, W = m.shape[1:]
    out = None
    for dy, row in enumerate(cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))):
        xs = np.nonzero(row)[0]
        if not len(xs):
            continue
        a, b = int(xs.min()), int(xs.max())
        seg = F.max_pool1d(x[:, dy:dy + H, :].reshape(-1, 1, x.shape[-1]), b - a + 1, stride=1).reshape(x.shape[0], H, -1)[:, :, a:a + W]
        out = seg if out is None else torch.maximum(out, seg)
    return out * sign


def _blur(m, size=13, sigma=3.0):
    k = torch.tensor(cv2.getGaussianKernel(size, sigma)[:, 0], dtype=m.dtype, device=m.device)
    x = F.conv2d(F.pad(m[:, None], (size // 2, size // 2, 0, 0), mode="reflect"), k.view(1, 1, 1, size))
    return F.conv2d(F.pad(x, (0, 0, size // 2, size // 2), mode="reflect"), k.view(1, 1, size, 1))[:, 0]


def edit_mask(head, edited, source):
    """head: probabilities [F, h, w] on the latent grid, one per video frame. edited, source: [F, H, W, 3] in [0, 1]."""
    region = F.interpolate(((head - 0.3) / 0.4).clamp(0, 1)[:, None], size=edited.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
    diff = ((edited - source).abs().amax(-1) > PIXEL_DIFFERENCE).float()
    diff = _morph(_morph(diff, 5, "min"), 5, "max")
    diff = _morph(_morph(diff, 5, "max"), 5, "min")
    return _blur(_morph(torch.maximum(region, diff), 25, "max"))


def composite(head, edited, source):
    m = edit_mask(head, edited, source)[..., None]
    return source * (1 - m) + edited * m
