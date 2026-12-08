"""Assemble the transformer: H3 Ref2VA base + OpenVDN eight-step weights + F²Edit weights."""
import json
from pathlib import Path

import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file

from src.checkpoints import load_checkpoint                              # OpenVDN
from src.inference.utils.lora import merge_lora_state
from src.models.factory import build_model, load_model_weights


def add_edit_modules(model, rank=64):
    """LoRA on the attention projections of every block, and the edit-region head on the final features.

    The adapter and head names are the ones stored in the weights file."""
    targets = r"transformer_blocks\.\d+\.attn\.(orig\.(to_q|to_k|to_v|to_out\.0)|to_out_linear)"
    model = inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none", target_modules=targets), model,
                                    adapter_name="savie")
    model.cc_alpha_head = torch.nn.Linear(model.proj_out.in_features, 4)
    return model


def drop_linear_branch(model):
    """Streaming uses the softmax window only, so the linear-attention branch of the backbone is not needed."""
    for block in model.transformer_blocks:
        del block.attn.linear_attention, block.attn.to_out_linear


def cast_weights(model, dtype=torch.bfloat16):
    """Weights only. The buffers (rotary and time frequencies) keep their precision."""
    for p in model.parameters():
        p.data = p.data.to(dtype)


def load_transformer(base, openvdn, weights, devices):
    """base: Diffusers folder of MiniMax-H3 Ref2VA. openvdn: the eight-step stage of OpenVDN/vdn-minimax-h3.
    weights: F²Edit checkpoint. The blocks are spread over `devices`; StreamEditor then shards them."""
    openvdn = Path(openvdn)
    model = build_model(json.loads((openvdn / "model_spec.json").read_text("utf-8")), device="cpu", base_source=str(base))
    branch = load_file(openvdn / "linear_branch" / "model.safetensors", device="cpu")
    if load_model_weights(model, branch) != len(branch):
        raise RuntimeError("some OpenVDN tensors did not match the model")
    for name in ("default", "turbo"):
        merge_lora_state(model, load_file(openvdn / "adapters" / name / "adapter_model.safetensors", device="cpu"), scale=1.0)
    model = add_edit_modules(model)
    edit = load_checkpoint(str(weights)).weights
    if load_model_weights(model, edit, strict=False) != len(edit):
        raise RuntimeError("some F²Edit tensors did not match the model")
    model.requires_grad_(False).eval()
    drop_linear_branch(model)
    cast_weights(model)
    model.to(devices[0])
    n = len(model.transformer_blocks)
    for i, block in enumerate(model.transformer_blocks):
        block.to(devices[i * len(devices) // n])
    return model
