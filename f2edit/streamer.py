"""Chunk-by-chunk editing with the sparse attention layout.

A chunk is five latent frames (17 video frames). Target frame f of chunk c reads the instruction, source frame f, the target
frames of chunks c-1 and c, and target frame 0. Source and instruction rows never read the target, so the keys and values of
the instruction are computed once per stream and those of a source chunk once, in its first denoising step. A finished chunk
is passed through the network once more to record its keys and values. Rows that leave the window are dropped.
"""
import math

import torch
from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

from src.models.softmax_attention import apply_softmax_gate              # OpenVDN

from .attention import CHUNK, SOURCE, TARGET, TEXT, attend, plan_blocks
from .edit_region import FULL_CHUNK, changed_region, select_rows
from .positions import position_ids
from .sharding import attach_raven, block_sizes, shard_block

SOURCE_T = 0.999                                                         # flow time: 0 is noise, 1 is clean
TEXT_T = 0.0
SIGMAS = [12 * s / (1 + 11 * s) for s in (1.0, 0.75, 0.5, 0.25)]          # four steps of the streaming adapter


class Noise:
    """Independent noise per role, frame or chunk, and step, so that a result does not depend on the order of calls."""

    def __init__(self, seed, device):
        self.seed, self.device = seed, device

    def __call__(self, role, shape, a=0, b=0):
        seed = (self.seed * 1000003 + role * 7919 + a * 104729 + b * 1299709) % (2 ** 62)
        return torch.randn(shape, generator=torch.Generator(device=self.device).manual_seed(seed), device=self.device, dtype=torch.float32)


def _to(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    return [_to(v, device) for v in x] if isinstance(x, list) else x


class StreamEditor:
    """`model` is the assembled transformer of f2edit.model.load_transformer; its blocks are split over `devices`."""

    def __init__(self, model, devices, raven=None):
        self.model, self.devices = model, [torch.device(d) for d in devices]
        self.main = self.devices[0]
        self.blocks = list(model.transformer_blocks)
        sizes = block_sizes(self.blocks[0])
        self.shards = []
        for block in self.blocks:
            self.shards.append([shard_block(block, g, len(devices), d) for g, d in enumerate(self.devices)])
            del block.attn, block.ff
        if raven:
            attach_raven(model, self.shards, sizes, raven)
        self._modulation = {}

    # ------------------------------------------------------------------ stream state
    def start(self, prompt_embeds, text_tags, num_latent_frames, latent_hw, seed=0, channels=24, sparse=True):
        """Begin a stream. The position ids of the target depend on the clip length, so the number of latent frames is needed
        here. `sparse=False` computes all rows in every step."""
        m = self.model
        H, W = latent_hw
        self.grid, self.channels, self.T, self.sparse = (H // 2, W // 2), channels, num_latent_frames, sparse
        self.S = self.grid[0] * self.grid[1]                             # rows per latent frame
        self.tags = text_tags.to(self.main, torch.long)
        self.pos = position_ids(int(self.tags.numel()), num_latent_frames, H, W, self.main)
        emb = m.context_embedder(prompt_embeds.to(self.main)[None].to(next(m.context_embedder.parameters()).dtype))
        self.text = m.token_refiner(emb)[0]
        self.noise = Noise(seed, self.main)
        none = torch.zeros(0, dtype=torch.long, device=self.main)
        self.cache = [[None] * len(self.devices) for _ in self.blocks]    # (K, V) per layer and shard
        self.kind, self.frame = none, none                               # kind and latent frame of every cached row
        self.chunk = 0
        self.previous_mask = self.carry = None
        self.dense_from_now_on = False
        self.active_share = []
        self._forward([dict(kind=TEXT, h=self.text, t=TEXT_T)], store=TEXT)

    def _evict(self, first_frame):
        keep = ((self.kind == TEXT) | (self.frame == 0) | (self.frame >= first_frame)).nonzero().squeeze(1)
        for g, dev in enumerate(self.devices):
            idx = keep.to(dev)
            for layer in self.cache:
                layer[g] = tuple(t.index_select(0, idx) for t in layer[g])
        self.kind, self.frame = self.kind[keep], self.frame[keep]

    # ------------------------------------------------------------------ network
    def _embed(self, rows):
        m = self.model
        return m.proj_in(rows.to(next(m.proj_in.parameters()).dtype)).to(self.text.dtype)

    def _time(self, values):
        m = self.model
        e = m.time_proj(torch.tensor(values, dtype=torch.float32, device=self.main))
        return m.time_embedder(e.to(next(m.time_embedder.parameters()).dtype))

    def _adaln(self, times):
        """AdaLN parameters of all layers. Only six sets of timesteps occur, so each is computed once."""
        if times not in self._modulation:
            temb = self._time(list(times))
            layers = []
            for block in self.blocks:
                mods = block.adaln_proj(temb.to(next(block.adaln_proj.parameters()).device))
                layers.append([[t.to(d) for t in mods] for d in self.devices])
            self._modulation[times] = temb, layers
        return self._modulation[times]

    def _sum(self, parts):
        total = parts[0]
        for p in parts[1:]:
            total = total + p.to(self.main)
        return [total.to(d) for d in self.devices]

    @torch.no_grad()
    def _forward(self, groups, store=None, extra=None, record=None):
        """One pass over `groups` (dicts with kind, h, t, and for video rows the latent frames and optionally the selected rows).

        store: kind whose keys and values are appended to the cache. extra: keys and values of the stable rows of the current
        chunk. record: mask over the target rows whose keys and values are returned for later steps.
        Returns velocity and edit-region probabilities of the target rows, and the recorded keys and values.
        """
        m, S, G = self.model, self.S, range(len(self.devices))
        kinds, frames, tags, pos, times = [], [], [], [], []
        for g in groups:
            n = g["h"].shape[0]
            kinds.append(torch.full((n,), g["kind"], dtype=torch.long, device=self.main))
            times.append(torch.full((n,), float(g["t"]), device=self.main))
            if g["kind"] == TEXT:
                frames.append(torch.full((n,), -1, dtype=torch.long, device=self.main))
                tags.append(self.tags)
                pos.append(self.pos[TEXT])
            else:
                f = torch.tensor(g["frames"], device=self.main).repeat_interleave(S)
                p = self.pos[g["kind"]][g["frames"]].reshape(-1, 3)
                if g.get("rows") is not None:
                    f, p = f[g["rows"]], p[g["rows"]]
                frames.append(f)
                tags.append(torch.zeros(n, dtype=torch.long, device=self.main))
                pos.append(p)
        kind, frame = torch.cat(kinds), torch.cat(frames)
        uniq, t_idx = torch.unique(torch.cat(times), sorted=True, return_inverse=True)
        temb, modulation = self._adaln(tuple(uniq.tolist()))
        key_kind, key_frame = [self.kind], [self.frame]
        if extra is not None:
            key_kind.append(extra["kind"])
            key_frame.append(extra["frame"])
        plan = plan_blocks(kind, frame, torch.cat(key_kind + [kind]), torch.cat(key_frame + [frame]), S)
        target = (kind == TARGET).nonzero().squeeze(1)
        stored = (kind == store).nonzero().squeeze(1) if store is not None else None
        recorded = target[record] if record is not None else None
        ada, rope, h0 = t_idx * 3 + torch.cat(tags), m.rope(torch.cat(pos)), torch.cat([g["h"] for g in groups])

        # everything the layers index with is prepared once, so that the layers run without host synchronization
        ctx = [dict(plan={k: _to(v, d) for k, v in plan.items()}, ada=ada.to(d), rope=tuple(r.to(d) for r in rope),
                    stored=_to(stored, d), recorded=_to(recorded, d)) for d in self.devices]
        h = [h0.to(d) for d in self.devices]
        kv_recorded = []
        for l in range(len(self.blocks)):
            parts, rec = [], []
            for g in G:
                c, sh = ctx[g], self.shards[l][g]
                shift, scale = modulation[l][g][:2]
                x = sh["norm1"](h[g]) * (1.0 + scale.index_select(0, c["ada"])) + shift.index_select(0, c["ada"])
                attn = sh["attn"]
                q, k, v, _ = attn._qkv(x, c["rope"])
                context = [kv for kv in (self.cache[l][g], extra["kv"][l][g] if extra is not None else None) if kv is not None]
                K = torch.cat([kv[0] for kv in context] + [k]) if context else k
                V = torch.cat([kv[1] for kv in context] + [v]) if context else v
                o = attend(q, K, V, c["plan"], S)
                o = apply_softmax_gate(o, attn.softmax_gate(x), inference=False) if attn.enable_softmax_gate else o.reshape(o.shape[0], -1)
                parts.append(attn.orig.to_out[1](attn.orig.to_out[0](o.type_as(x))))
                if recorded is not None:
                    rec.append((k.index_select(0, c["recorded"]), v.index_select(0, c["recorded"])))
                if stored is not None:
                    new = k.index_select(0, c["stored"]), v.index_select(0, c["stored"])
                    old = self.cache[l][g]
                    self.cache[l][g] = new if old is None else (torch.cat([old[0], new[0]]), torch.cat([old[1], new[1]]))
            kv_recorded.append(rec)
            attn_out, parts = self._sum(parts), []
            for g in G:
                c, sh = ctx[g], self.shards[l][g]
                _, _, gate, shift, scale, _ = modulation[l][g]
                h[g] = h[g] + gate.index_select(0, c["ada"]) * attn_out[g]
                parts.append(sh["ff"](sh["norm2"](h[g]) * (1.0 + scale.index_select(0, c["ada"])) + shift.index_select(0, c["ada"])))
            ff_out = self._sum(parts)
            for g in G:
                h[g] = h[g] + modulation[l][g][5].index_select(0, ctx[g]["ada"]) * ff_out[g]
        if stored is not None:
            self.kind, self.frame = torch.cat([self.kind, kind[stored]]), torch.cat([self.frame, frame[stored]])
        if not target.numel():
            return None, None, None
        features = m.norm_out(h[0].index_select(0, target)[None], temb, t_idx.index_select(0, target)).to(next(m.proj_out.parameters()).dtype)
        head = m.cc_alpha_head
        prob = torch.sigmoid(head(features.to(head.weight.dtype)).float()[0])
        return m.proj_out(features)[0].float(), prob, kv_recorded

    # ------------------------------------------------------------------ one chunk
    @torch.no_grad()
    def edit_chunk(self, source):
        """source: normalized VAE latents [C, n, H, W] of the next chunk (n = 5, or fewer at the end of the clip).

        Returns the edited latents [C, n, H, W] and the edit-region probabilities [n, H, W]."""
        c, n, S = self.chunk, source.shape[1], self.S
        frames = list(range(c * CHUNK, c * CHUNK + n))
        N, noise = n * S, self.noise
        clean = patchify_video_latents(source.to(self.main, torch.float32)[None], (1, 2, 2)).view(N, -1)

        def renoise(rows, role):
            eps = torch.cat([noise(role, (S, rows.shape[1]), f) for f in frames])
            return SOURCE_T * rows + (1 - SOURCE_T) * eps

        x = noise(2, (N, clean.shape[1]), c)
        active = extra = None
        for j, sigma in enumerate(SIGMAS):
            t = 1.0 - sigma
            if j < 2:                                                    # steps 1 and 2 compute all rows
                group = [dict(kind=TARGET, frames=frames, h=self._embed(x), t=t)]
                if j == 0:
                    group.insert(0, dict(kind=SOURCE, frames=frames, h=self._embed(renoise(clean, 1)), t=SOURCE_T))
                v, prob, kv = self._forward(group, store=SOURCE if j == 0 else None, record=None if j == 0 else ~active)
                x0 = x + (1.0 - t) * v
                if j == 0:
                    active = self._active_rows(prob, x0, clean, n)
                else:
                    x0 = torch.where(active[:, None], x0, clean)         # stable rows keep the source
                    stable = ~active
                    extra = dict(kv=kv, kind=torch.full((int(stable.sum()),), TARGET, dtype=torch.long, device=self.main),
                                 frame=torch.tensor(frames, device=self.main).repeat_interleave(S)[stable])
            elif not bool(active.any()):
                x0, prob = clean.clone(), torch.zeros_like(prob)
            else:                                                        # steps 3 and 4 compute the active rows
                rows = active.nonzero().squeeze(1)
                xa = x.index_select(0, rows)
                v, p, _ = self._forward([dict(kind=TARGET, frames=frames, rows=rows, h=self._embed(xa), t=t)], extra=extra)
                x0, prob = clean.clone(), torch.zeros(N, p.shape[-1], device=p.device)
                x0[rows], prob[rows] = xa + (1.0 - t) * v, p
            if j + 1 < len(SIGMAS):
                x = (1.0 - SIGMAS[j + 1]) * x0 + SIGMAS[j + 1] * noise(3, x0.shape, c, j)

        self.carry = changed_region(x0, clean, n, self.grid)
        self._forward([dict(kind=TARGET, frames=frames, h=self._embed(renoise(x0, 4)), t=SOURCE_T)], store=TARGET)
        self._evict(c * CHUNK)
        self.chunk += 1
        h, w = self.grid
        latents = torch.einsum("thwcpq->cthpwq", x0.reshape(n, h, w, self.channels, 2, 2)).reshape(self.channels, n, 2 * h, 2 * w)
        return latents, prob.view(n, h, w, 2, 2).permute(0, 1, 3, 2, 4).reshape(n, 2 * h, 2 * w)

    def _active_rows(self, prob, x0, clean, n):
        active, self.previous_mask, full = select_rows(prob, x0, clean, n, self.grid, self.previous_mask)
        self.dense_from_now_on |= full
        if self.carry is not None and not bool(active.all()):
            active = active | self.carry[None].expand(n, *self.grid).reshape(-1)
            self.dense_from_now_on |= float(active.float().mean()) >= FULL_CHUNK
        if not self.sparse or self.chunk == 0 or self.dense_from_now_on:  # the first chunk computes all rows
            active = torch.ones_like(active)
        self.active_share.append(round(float(active.float().mean()), 4))
        return active

    def edit(self, source, prompt_embeds, text_tags, seed=0, sparse=True):
        """Edit a whole clip of latents [C, T, H, W] and yield the result chunk by chunk."""
        C, T, H, W = source.shape
        self.start(prompt_embeds, text_tags, T, (H, W), seed, C, sparse)
        for c in range(math.ceil(T / CHUNK)):
            yield self.edit_chunk(source[:, c * CHUNK:(c + 1) * CHUNK])
