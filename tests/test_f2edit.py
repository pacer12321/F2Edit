"""CPU tests that need neither weights nor OpenVDN: python -m pytest tests"""
import numpy as np
import torch

from f2edit import video
from f2edit.attention import CHUNK, SOURCE, TARGET, TEXT, attend, plan_blocks
from f2edit.composite import composite
from f2edit.edit_region import select_rows


def _rows(S, chunk, rows=None):
    """Current target rows of `chunk` and the keys in the window: instruction, frame 0, previous and current chunk."""
    frames = sorted({0, *range(max(0, (chunk - 1) * CHUNK), (chunk + 1) * CHUNK)})
    f = torch.tensor(frames).repeat_interleave(S)
    kind = torch.cat([torch.full((7,), TEXT), torch.full_like(f, SOURCE), torch.full_like(f, TARGET)])
    frame = torch.cat([torch.full((7,), -1), f, f])
    qf = torch.arange(chunk * CHUNK, (chunk + 1) * CHUNK).repeat_interleave(S)
    return (qf if rows is None else qf[rows]), kind, frame


def test_blocks_equal_one_masked_softmax():
    S, H, d = 6, 2, 16
    for rows in (None, torch.tensor([0, 1, 5, 6, 13, 29])):                # complete chunk, and active rows only
        qf, kk, kf = _rows(S, 2, rows)
        qk = torch.full_like(qf, TARGET)
        q, K, V = torch.randn(len(qf), H, d), torch.randn(len(kk), H, d), torch.randn(len(kk), H, d)
        mask = (kk == TEXT) | (kk == TARGET) | ((kk == SOURCE) & (kf == qf[:, None]))
        score = torch.einsum("qhd,khd->hqk", q, K) / d ** 0.5
        ref = torch.einsum("hqk,khd->qhd", score.masked_fill(~mask, -torch.inf).softmax(-1), V)
        assert torch.allclose(attend(q, K, V, plan_blocks(qk, qf, kk, kf, S), S), ref, atol=1e-5)


def test_rows_outside_the_window_are_rejected():
    qf, kk, kf = _rows(6, 3)
    kf = torch.where(kf == 10, 7, kf)                                     # a frame of chunk 1 in the cache of chunk 3
    try:
        plan_blocks(torch.full_like(qf, TARGET), qf, kk, kf, 6)
    except ValueError:
        return
    raise AssertionError("the window was not checked")


def test_edit_region_covers_the_change():
    h, w, n = 12, 20, 5
    source = torch.randn(n * h * w, 96) * 0.05
    x0 = source.clone().view(n, h, w, 96)
    x0[:, 3:6, 4:9] += torch.randn(96) * 2
    active, _, full = select_rows(torch.zeros(n * h * w, 4), x0.view(-1, 96), source, n, (h, w))
    m = active.view(n, h, w)
    assert not full and m[:, 3:6, 4:9].all() and m.float().mean() < 0.2


def test_padding_and_frame_map():
    frames = np.random.randint(0, 255, (93, 72, 128, 3), np.uint8)
    p, (top, left) = video.pad(frames)
    assert p.shape[1] % 32 == p.shape[2] % 32 == 0 and np.array_equal(p[:93, top:top + 72, left:left + 128], frames)
    total, latents = video.padded_length(93)
    assert len(p) == total and [video.latent_of_frame(f, latents) for f in (0, 1, 4, 5, 16, 17, 18, 34)] == [0, 1, 1, 2, 4, 5, 6, 10]


def test_composite_keeps_the_source_outside_the_edit():
    source = torch.rand(2, 96, 160, 3)
    edited = source.clone()
    edited[:, 40:56, 60:90] = 1 - source[:, 40:56, 60:90].round()
    out = composite(torch.zeros(2, 6, 10), edited, source)
    assert torch.equal(out[:, :, 130:], source[:, :, 130:]) and torch.allclose(out[:, 46:50, 70:80], edited[:, 46:50, 70:80], atol=1e-5)
