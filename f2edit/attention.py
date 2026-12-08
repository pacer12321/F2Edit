"""Sparse attention of the streaming editor, as a few dense attention calls instead of one masked call.

The K/V cache only holds rows inside the window (instruction, first frame, previous chunk, current chunk), so the allowed
keys of each query are exactly these blocks:

    target row of frame f : instruction + all cached and current target rows, and the source rows of frame f
    source row            : instruction + all cached and current source rows
    instruction row       : instruction

The two blocks of a target row are computed separately and merged with their log-sum-exp, which gives the same result as
one softmax over their union.
"""
import math

import torch

CHUNK = 5                                  # latent frames per chunk (17 video frames)
TEXT, SOURCE, TARGET = 0, 1, 2             # row kinds


def _dense(q, k, v):
    """[B, L, H, d] -> output [B, L, H, d] and the log of the summed exponentiated scores [B, L, H]."""
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if q.is_cuda:
        r = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
        out, lse = r[0], r[1]
    else:                                  # reference path, used by the tests
        score = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        out, lse = (score.softmax(-1) @ v.float()).to(q.dtype), score.logsumexp(-1)
    return out.transpose(1, 2), lse.transpose(1, 2)


def _merge(o1, l1, o2, l2):
    total = torch.logaddexp(l1, l2)
    return (o1.float() * torch.exp(l1 - total)[..., None] + o2.float() * torch.exp(l2 - total)[..., None]).to(o1.dtype)


def plan_blocks(q_kind, q_frame, k_kind, k_frame, rows_per_frame):
    """Index plan of one forward pass. Raises if the cache holds a row outside the attention window."""
    idx = lambda m: m.nonzero().squeeze(1)
    p = dict(q_target=idx(q_kind == TARGET), q_source=idx(q_kind == SOURCE), q_text=idx(q_kind == TEXT), k_text=idx(k_kind == TEXT),
             k_target=idx((k_kind == TEXT) | (k_kind == TARGET)), k_source=idx((k_kind == TEXT) | (k_kind == SOURCE)))
    video = q_frame[q_kind != TEXT]
    if video.numel():
        chunk = torch.div(video, CHUNK, rounding_mode="floor")
        c = int(chunk.max())
        if int(chunk.min()) != c:
            raise ValueError("the current rows span more than one chunk")
        kf = k_frame[k_kind != TEXT]
        kc = torch.div(kf, CHUNK, rounding_mode="floor")
        if not bool((((kc >= c - 1) & (kc <= c)) | (kf == 0)).all()):
            raise ValueError("the cache holds rows outside the attention window")
    if p["q_target"].numel():
        fq = q_frame.index_select(0, p["q_target"])
        rows, keys = [], []
        for f in torch.unique(fq).tolist():
            rows.append(idx(fq == f))
            keys.append(idx((k_kind == SOURCE) & (k_frame == f)))
            if keys[-1].numel() != rows_per_frame:
                raise ValueError(f"source frame {f} is not cached")
        p["frame_rows"], p["frame_keys"] = rows, keys
        # every frame complete and in order: the per-frame source blocks run as one batch
        p["batched"] = all(r.numel() == rows_per_frame for r in rows) and bool(
            (torch.cat(rows) == torch.arange(fq.numel(), device=fq.device)).all())
        p["keys_cat"] = torch.cat(keys) if p["batched"] else None
        p["only_target"] = p["q_target"].numel() == q_kind.numel()
    return p


def attend(q, K, V, p, rows_per_frame):
    """q [N, H, d], K/V [M, H, d] -> [N, H, d]."""
    H, d = q.shape[1:]
    S = rows_per_frame

    def one(query, rows):
        o, l = _dense(query[None], K.index_select(0, rows)[None], V.index_select(0, rows)[None])
        return o[0], l[0]

    only_target = p.get("only_target", False)
    out = None if only_target else torch.empty_like(q)
    if p["q_text"].numel():
        out[p["q_text"]] = one(q.index_select(0, p["q_text"]), p["k_text"])[0]
    if p["q_source"].numel():
        out[p["q_source"]] = one(q.index_select(0, p["q_source"]), p["k_source"])[0]
    if p["q_target"].numel():
        qt = q if only_target else q.index_select(0, p["q_target"])
        o1, l1 = one(qt, p["k_target"])
        if p["batched"]:
            n = len(p["frame_rows"])
            o2, l2 = _dense(qt.view(n, S, H, d), K.index_select(0, p["keys_cat"]).view(n, S, H, d),
                            V.index_select(0, p["keys_cat"]).view(n, S, H, d))
            o2, l2 = o2.reshape(-1, H, d), l2.reshape(-1, H)
        else:
            o2 = torch.empty_like(qt)
            l2 = torch.empty(qt.shape[:2], device=qt.device, dtype=torch.float32)
            for rows, keys in zip(p["frame_rows"], p["frame_keys"]):
                o2[rows], l2[rows] = one(qt.index_select(0, rows), keys)
        merged = _merge(o1, l1, o2, l2)
        if only_target:
            return merged
        out[p["q_target"]] = merged
    return out
