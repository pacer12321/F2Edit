"""Qwen3-VL condition of H3 Ref2VA: the source video (first chunk only, so that no future frame enters) and the prompt."""
import numpy as np
import torch
from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

TEXT_TAG, VIDEO_TAG = 1, 0
SAMPLE_EVERY = 12                             # H3 samples the reference at 2 frames per second of a 24 fps grid


def build_tokens(tokenizer, prompt, tokens_per_block, blocks):
    """Token ids and modality tags: '<Video 1>: ', then for every pair of sampled frames a timestamp and its vision block, then the prompt."""
    ids, tags = [], []

    def add(new, tag):
        ids.extend(new)
        tags.extend([tag] * len(new))

    def text(s):
        add(tokenizer(s, add_special_tokens=False)["input_ids"], TEXT_TAG)
    start, pad, end = (tokenizer.convert_tokens_to_ids(t) for t in ("<|vision_start|>", "<|video_pad|>", "<|vision_end|>"))
    text("<Video 1>: ")
    for t in blocks:
        text(f"<{t:.1f} seconds>")
        add([start] + [pad] * tokens_per_block + [end], VIDEO_TAG)
    text(prompt)
    return ids, torch.tensor(tags, dtype=torch.long)


def block_times(sampled):
    """Mean time of every pair of sampled frames; an odd last frame is repeated."""
    t = [i / 2.0 for i in range(sampled)]
    t += t[-1:] * (len(t) % 2)
    return [(t[i] + t[i + 1]) / 2 for i in range(0, len(t), 2)]


@torch.inference_mode()
def encode(model_dir, frames, prompt, device_map="auto"):
    """frames: uint8 RGB of the first chunk. Returns the prompt embeddings [L, 5120] and the modality tags [L]."""
    processor = Qwen3VLProcessor.from_pretrained(model_dir, subfolder="processor")
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(model_dir, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map=device_map).eval()
    sampled = frames[::SAMPLE_EVERY]
    vision = processor.video_processor(videos=[np.stack(sampled)], do_sample_frames=False, return_tensors="pt")
    grid = vision["video_grid_thw"]
    tokens = int(grid[0, 1]) * int(grid[0, 2]) // int(processor.video_processor.merge_size) ** 2
    times = block_times(len(sampled))
    if int(grid[0, 0]) != len(times):
        raise RuntimeError("the processor grouped the sampled frames differently than expected")
    ids, tags = build_tokens(processor.tokenizer, prompt, tokens, times)
    emb = get_qwen3vl_prompt_embeds(encoder, processor, ids, dict(pixel_values_videos=vision["pixel_values_videos"], video_grid_thw=grid),
                                    device=encoder.get_input_embeddings().weight.device, dtype=torch.bfloat16)
    return emb[0].cpu(), tags
