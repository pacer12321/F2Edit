"""Tensor parallelism inside one process: attention heads and FFN channels of every block are split over the GPUs.

Query, key, value and the softmax gate are column shards. The attention output and the FFN output are row shards, whose
partial results are summed over the GPUs. The edit LoRA and the streaming adapter stay separate from the base weights and
are sliced the same way.
"""
import copy
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


def _linear(mod):
    return getattr(mod, "base_layer", mod)               # PEFT wraps the projections it adapts


def _param(t):
    return nn.Parameter(t.contiguous().clone(), requires_grad=False)


def _columns(mod, idx):
    lin = _linear(mod)
    lin.weight = _param(lin.weight.data[idx])
    lin.out_features = lin.weight.shape[0]
    if lin.bias is not None:
        lin.bias = _param(lin.bias.data[idx])
    for lora in getattr(mod, "lora_B", {}).values():
        lora.weight = _param(lora.weight.data[idx])
        lora.out_features = lin.out_features


def _rows(mod, idx, keep_bias):
    lin = _linear(mod)
    lin.weight = _param(lin.weight.data[:, idx])
    lin.in_features = lin.weight.shape[1]
    if not keep_bias:                                    # the partial sums must contain the bias once
        lin.bias = None
    for lora in getattr(mod, "lora_A", {}).values():
        lora.weight = _param(lora.weight.data[:, idx])
        lora.in_features = lin.in_features


class Split:
    """Index ranges of shard g of n."""

    def __init__(self, heads, head_dim, ff, g, n):
        assert heads % n == 0 and ff % n == 0
        h, f = heads // n, ff // n
        self.num_heads = h
        self.heads = slice(g * h, (g + 1) * h)
        self.width = slice(g * h * head_dim, (g + 1) * h * head_dim)
        self.ff_in = torch.cat([torch.arange(g * f, (g + 1) * f), ff + torch.arange(g * f, (g + 1) * f)])   # both SwiGLU halves
        self.ff_out = slice(g * f, (g + 1) * f)


def block_sizes(block):
    return block.attn.num_heads, block.attn.head_dim, _linear(block.ff.net[2]).in_features


def shard_block(block, g, n, device):
    s = Split(*block_sizes(block), g, n)
    a = copy.deepcopy(block.attn)
    width = a.num_heads * a.head_dim
    for name in ("to_q", "to_k", "to_v"):
        _columns(getattr(a.orig, name), s.width)
    _rows(a.orig.to_out[0], s.width, keep_bias=g == 0)
    for name in ("norm_q", "norm_k"):
        norm = getattr(a.orig, name, None)
        if norm is not None and getattr(norm, "weight", None) is not None and norm.weight.numel() == width:
            norm.weight = _param(norm.weight.data[s.width])
    a.orig.heads = a.num_heads = s.num_heads
    if a.enable_softmax_gate:
        _columns(a.softmax_gate.up, s.heads)
        a.softmax_gate.num_heads = s.num_heads
    f = copy.deepcopy(block.ff)
    _columns(f.net[0].proj, s.ff_in.to(_linear(f.net[0].proj).weight.device))
    _rows(f.net[2], s.ff_out, keep_bias=g == 0)
    return dict(attn=a.to(device), ff=f.to(device), norm1=copy.deepcopy(block.norm1).to(device), norm2=copy.deepcopy(block.norm2).to(device))


# ---------------------------------------------------------------------------- RAVEN streaming adapter
def raven_targets(layers, heads, head_dim, ff):
    """RAVEN module name (original H3 layout) -> (Diffusers module name, row order of lora_B or None)."""
    r = torch.arange(heads * head_dim)
    qkv = {k: (r // head_dim) * (3 * head_dim) + o * head_dim + (r % head_dim) for o, k in enumerate(("to_q", "to_k", "to_v"))}
    swiglu = torch.cat([torch.arange(ff, 2 * ff), torch.arange(ff)])
    out = []

    def transformer_block(src, dst, attn):
        out.extend((src + "attn.qkv_proj", dst + attn + k, qkv[k]) for k in qkv)
        out.extend([(src + "attn.out_proj", dst + attn + "to_out.0", None), (src + "mlp.fc1", dst + "ff.net.0.proj", swiglu),
                    (src + "mlp.fc2", dst + "ff.net.2", None)])
    for i in range(layers):
        transformer_block(f"blocks.{i}.", f"transformer_blocks.{i}.", "attn.orig.")
        out.append((f"blocks.{i}.adaln_proj.linear", f"transformer_blocks.{i}.adaln_proj.linear", None))
    for i in range(2):
        transformer_block(f"token_refiner.blocks.{i}.", f"token_refiner.refiner_blocks.{i}.", "attn.")
    out.extend((a, b, None) for a, b in (
        ("final_layer.adaln_proj.linear", "norm_out.linear"), ("final_layer.video_out", "proj_out"), ("final_layer.audio_out", "audio_proj_out"),
        ("video_patch_proj", "proj_in"), ("audio_patch_proj", "audio_proj_in"), ("condition_proj", "context_embedder"),
        ("time_embedder.proj_in", "time_embedder.linear_1"), ("time_embedder.proj_out", "time_embedder.linear_2")))
    return out


_BLOCK = re.compile(r"transformer_blocks\.(\d+)\.(?:attn\.orig\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.proj|2))$")


def attach_raven(model, shards, sizes, path):
    """Add the LoRA to the outputs of its modules; block projections get it on their shards."""
    modules = dict(model.named_modules())
    n = len(shards[0])

    def add(mod, A, B):
        lin = _linear(mod)
        assert A.shape[1] == lin.in_features and B.shape[0] == lin.out_features, (A.shape, B.shape, lin)
        A, B = A.to(lin.weight.device, lin.weight.dtype), B.to(lin.weight.device, lin.weight.dtype)
        mod.register_forward_hook(lambda module, inp, out, A=A, B=B: out + F.linear(F.linear(inp[0].to(A.dtype), A), B).to(out.dtype))

    with safe_open(path, "pt") as f:
        for src, dst, order in raven_targets(len(shards), *sizes):
            A = f.get_tensor(f"base_model.model.dit.{src}.lora_A.weight")
            B = f.get_tensor(f"base_model.model.dit.{src}.lora_B.weight")
            if order is not None:
                B = B[order]
            m = _BLOCK.match(dst)
            if m is None:
                add(modules[dst], A, B)
                continue
            layer, proj, ff = int(m.group(1)), m.group(2), m.group(3)
            for g in range(n):
                s, sh = Split(*sizes, g, n), shards[layer][g]
                if proj == "to_out.0":
                    add(sh["attn"].orig.to_out[0], A[:, s.width], B)
                elif proj:
                    add(getattr(sh["attn"].orig, proj), A, B[s.width])
                elif ff == "0.proj":
                    add(sh["ff"].net[0].proj, A, B[s.ff_in])
                else:
                    add(sh["ff"].net[2], A[:, s.ff_out], B)
