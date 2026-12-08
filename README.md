# F²Edit

**Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3**

Zhonghao Dai, Yunfeng Wu, Songhua Liu

[Project page](https://pacer12321.github.io/F2Edit/) · [Weights](https://huggingface.co/pacer12321/F2Edit)

F²Edit edits a video while it arrives. Each target frame reads the instruction, its own source frame, the previous and current chunk, and the first frame. Nothing reads the future, so an editor trained offline runs on a stream without causal training, at a constant cost per chunk of 17 frames. An edit-region head then limits the later denoising steps to the rows that change.

## Status

This repository contains the streaming inference code.

| Part | State |
|---|---|
| Streaming editor, compositing, prompt writer | included |
| F²Edit weights | on [Hugging Face](https://huggingface.co/pacer12321/F2Edit) |
| Training code | not included |
| Offline editing and the eight-GPU timing code | not included |

The code is a cleaned-up version of the scripts behind the paper. We compared both on the CPU with a small randomly initialized model. Split into two shards, as in the paper, the output latents are identical. With one or four shards the relative difference is about 1e-7. **The cleaned-up version has not been run with the full weights on GPUs yet.**

Two things differ from the paper's scripts. The condition encoder uses Transformers instead of a tensor-parallel reimplementation, and it reads the decoded frames of the first chunk directly, without an intermediate re-encoding. Small numerical differences in the condition are therefore expected.

## Setup

The editor was developed for two A100 GPUs with 80 GB each. `ffmpeg` and `ffprobe` must be installed.

```bash
git clone --depth 1 --single-branch https://github.com/pacer12321/F2Edit.git
cd F2Edit

# OpenVDN provides the backbone definition and the patched Diffusers. Follow its README for PyTorch and the other packages.
git clone https://github.com/OpenVDN/vdn-minimax-h3.git
cd vdn-minimax-h3
git checkout 1dc52dd
bash scripts/setup_diffusers.sh
cd ..

pip install -r requirements.txt
export PYTHONPATH=$PWD:$PWD/vdn-minimax-h3
python -m pytest tests          # CPU only, no weights needed
```

## Weights

Read the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3) first. It limits where and how the model and its derivatives may be used.

```bash
hf download MiniMaxAI/MiniMax-H3 --include "Ref2VA/*" --local-dir ckpts/MiniMax-H3
hf download OpenVDN/vdn-minimax-h3 --include "stage-dmd-step-250/*" --local-dir ckpts/vdn
hf download mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA --local-dir ckpts/raven
hf download pacer12321/F2Edit f2edit.pt --local-dir ckpts

# the Ref2VA transformer in Diffusers layout
python vdn-minimax-h3/diffusers/scripts/convert_minimax_h3_to_diffusers.py \
    --checkpoint_path ckpts/MiniMax-H3/Ref2VA --output_path ckpts/h3-ref2va-diffusers
```

`edit.py` reads the F²Edit weights from `ckpts/f2edit.pt`. They are derived from MiniMax H3 and released under its license.

## Edit a video

```bash
python edit.py --video input.mp4 --out edited.mp4 \
    --instruction "Close the laptop lid so the screen is no longer visible."
```

The command runs five stages, each in its own process: it rewrites the instruction into an H3 prompt (this needs vLLM), encodes the condition, encodes the source, edits chunk by chunk, then decodes and composites. Intermediate results are kept in `edited.mp4.work/`.

Useful options:

- `--prompt prompt.txt` uses a finished H3 Ref2VA prompt and skips the prompt writer.
- `--kind move|replace|add|delete|style` sets the edit type for the prompt checks. The default `move` covers pose, shape and expression.
- `--no-composite` keeps the generated frames as they are. Use it for style and other global edits.
- `--dense` computes all rows in every step.

`edit.py` encodes and decodes the video as a whole. Only the editor runs chunk by chunk. To feed chunks as they arrive, call `StreamEditor.start` once and `StreamEditor.edit_chunk` for every five latent frames. The number of latent frames must be known at the start, because the position ids of the target depend on it.

## Files

| File | Content |
|---|---|
| `f2edit/streamer.py` | chunk loop, K/V cache, four-step denoising, edit-focused computation |
| `f2edit/attention.py` | sparse attention layout as dense blocks |
| `f2edit/edit_region.py` | selection of the active rows |
| `f2edit/sharding.py` | tensor parallelism and the RAVEN adapter |
| `f2edit/model.py` | assembly of the transformer |
| `f2edit/condition.py`, `prompt.py` | Qwen3-VL condition, prompt writer |
| `f2edit/vae.py`, `video.py`, `composite.py` | VAE, video files, blending with the source |

## Citation

```bibtex
@article{dai2026sparsity,
  title={Sparsity for Streaming: Towards Real-Time Video Editing on {Minimax-H3}},
  author={Dai, Zhonghao and Wu, Yunfeng and Liu, Songhua},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements

The code builds on [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [OpenVDN](https://github.com/OpenVDN/vdn-minimax-h3), [RAVEN](https://huggingface.co/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA) and [Diffusers](https://github.com/huggingface/diffusers). The code is released under the Apache License 2.0. The model weights it uses have their own licenses.

Edited videos can misrepresent people. Please label them as edited.
