<p align="center"><a href="https://pacer12321.github.io/F2Edit/"><img src="assets/banner.webp" width="100%" alt="F²Edit. Sparsity for Streaming: Towards Real-Time Video Editing on MiniMax-H3"></a></p>

<h1 align="center">Sparsity for Streaming<br>Towards Real-Time Video Editing on MiniMax-H3</h1>

<p align="center">
  <b>Zhonghao Dai</b><sup>1,2</sup> &nbsp;&nbsp;&nbsp; <b>Yunfeng Wu</b><sup>1,3</sup> &nbsp;&nbsp;&nbsp; <b>Songhua Liu</b><sup>1,†</sup>
</p>

<p align="center"><img src="assets/affiliations.png" width="88%" alt="Shanghai Jiao Tong University, Soochow University, The University of Hong Kong"></p>

<p align="center">
  <sup>1</sup> School of Artificial Intelligence, Shanghai Jiao Tong University<br>
  <sup>2</sup> Soochow University &nbsp;·&nbsp; <sup>3</sup> The University of Hong Kong<br>
  <sub><sup>†</sup> Corresponding author (<a href="mailto:liusonghua@sjtu.edu.cn">liusonghua@sjtu.edu.cn</a>)</sub>
</p>

<p align="center">
  <a href="https://pacer12321.github.io/F2Edit/"><img src="https://img.shields.io/badge/Project_Page-ff9763?style=for-the-badge&logo=googlechrome&logoColor=161a1c" alt="Project page"></a>
  <a href="https://pacer12321.github.io/F2Edit/paper.pdf"><img src="https://img.shields.io/badge/Paper-161a1c?style=for-the-badge&logo=readthedocs&logoColor=ff9763" alt="Paper"></a>
  <a href="https://huggingface.co/pacer12321/F2Edit"><img src="https://img.shields.io/badge/Weights-161a1c?style=for-the-badge&logo=huggingface&logoColor=ffd21e" alt="Weights on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code-Apache_2.0-3b4346?style=for-the-badge&labelColor=161a1c" alt="Code license: Apache 2.0"></a>
  <a href="https://github.com/pacer12321/F2Edit/stargazers"><img src="https://img.shields.io/github/stars/pacer12321/F2Edit?style=for-the-badge&logo=github&logoColor=f3f3ec&label=Stars&labelColor=161a1c&color=ff9763" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#introduction">Introduction</a> &nbsp;·&nbsp; <a href="#edits">Edits</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#results">Results</a> &nbsp;·&nbsp; <a href="#quick-start">Quick start</a> &nbsp;·&nbsp; <a href="#citation">Citation</a>
</p>

## Introduction

**F²Edit edits a video while it arrives.** Give it a clip and one sentence, and it changes pose, shape or expression chunk by chunk, without reading future chunks and without causal training. The editor is a LoRA and a small edit-region head on MiniMax-H3. It is trained offline on whole clips and refined with preference optimization on its own samples. For streaming it only changes which tokens attend to each other, and a public four-step adapter is stacked on top.

<table>
<tr>
<td width="33%" valign="top"><h4>🌊 Streams without retraining</h4>Each target frame reads the instruction, its own source frame and a bounded window of past chunks. An editor trained offline then runs on a stream, at a bounded cost per 17-frame chunk.</td>
<td width="33%" valign="top"><h4>🧍 Structural edits</h4>Pose, shape and object-state changes, not only appearance: target frames read whole source frames instead of position-wise source features.</td>
<td width="33%" valign="top"><h4>⚡ Focus on the edit</h4>An edit-region head finds the rows that change. The later denoising steps compute only those, and the rest keeps the source.</td>
</tr>
</table>

## Edits

<table>
<tr>
<td width="50%"><img src="assets/0105.webp" width="100%" alt="Skateboarder, source and edit"><br><sub>“Change their posture from a low crouch to standing fully upright on the skateboard.”</sub></td>
<td width="50%"><img src="assets/0007.webp" width="100%" alt="Laptop, source and edit"><br><sub>“Close the laptop lid so the screen is no longer visible.”</sub></td>
</tr>
<tr>
<td><img src="assets/0013.webp" width="100%" alt="Man at a desk, source and edit"><br><sub>“Turn his head to look directly at the camera instead of the monitor.”</sub></td>
<td><img src="assets/0072.webp" width="100%" alt="Gorilla, source and edit"><br><sub>“Turn the gorilla’s head to face directly forward toward the viewer.”</sub></td>
</tr>
<tr>
<td><img src="assets/0116.webp" width="100%" alt="Mug, source and edit"><br><sub>“Change the mug’s shape to be significantly wider and flatter, like a shallow bowl.”</sub></td>
<td><img src="assets/0139.webp" width="100%" alt="Person in a chair, source and edit"><br><sub>“Sit them up straight in the chair instead of reclining.”</sub></td>
</tr>
</table>

<p align="center"><a href="https://pacer12321.github.io/F2Edit/"><b>More edits and a frame-by-frame player on the project page →</b></a></p>

## How it works

<p align="center"><img src="assets/pipeline.webp" width="100%" alt="Streaming pipeline of F²Edit"></p>

- **Sparse attention with a memory.** A target frame attends to the instruction, its own source frame, the previous and current chunk, and the first frame. The window never grows.
- **Reuse.** Source and instruction features do not depend on the target, so their keys and values are computed once per chunk and reused in every step.
- **Edit-focused steps.** On sparse chunks, steps 1 and 2 process every target row, and steps 3 and 4 update only the active ones. The first chunk always uses all rows.

## Results

Streaming editors on the 204 structural edits of STI-204. A judge model (Qwen3.8-27B) scores every output from 1 to 5, and an edit counts as completed at 3 or more. Every method runs at its own resolution.

| Method | Streaming training | Judge score | Completed edits |
|:--|:-:|:-:|:-:|
| JoyAI-Video-Edit | yes | 2.29 | 67 |
| SANA-Streaming | yes | 1.21 | 3 |
| LiveEdit | yes | 1.42 | 13 |
| StreamDiffusionV2 | yes | 1.24 | 2 |
| StreamV2V | none | 1.26 | 4 |
| **F²Edit** | **none** | **2.47** | **87** |

## Quick start

The editor was developed for **two A100 GPUs with 80 GB each**. `ffmpeg` and `ffprobe` must be installed.

**1. Install**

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

**2. Download the weights**

Read the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3) first. It limits where and how the model and its derivatives, including our weights, may be used.

```bash
hf download MiniMaxAI/MiniMax-H3 --include "Ref2VA/*" --local-dir ckpts/MiniMax-H3
hf download OpenVDN/vdn-minimax-h3 --include "stage-dmd-step-250/*" --local-dir ckpts/vdn
hf download mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA --local-dir ckpts/raven
hf download pacer12321/F2Edit f2edit.pt --local-dir ckpts

# the Ref2VA transformer in Diffusers layout
python vdn-minimax-h3/diffusers/scripts/convert_minimax_h3_to_diffusers.py \
    --checkpoint_path ckpts/MiniMax-H3/Ref2VA --output_path ckpts/h3-ref2va-diffusers
```

**3. Edit a video**

```bash
python edit.py --video input.mp4 --out edited.mp4 \
    --instruction "Close the laptop lid so the screen is no longer visible."
```

The command runs five stages, each in its own process: it rewrites the instruction into an H3 prompt (this needs vLLM), encodes the condition, encodes the source, edits chunk by chunk, then decodes and composites. Intermediate results are kept in `edited.mp4.work/`.

<details>
<summary><b>Options</b></summary>

| Option | Effect |
|:--|:--|
| `--prompt prompt.txt` | use a finished H3 Ref2VA prompt and skip the prompt writer |
| `--kind move\|replace\|add\|delete\|style` | edit type for the prompt checks; the default `move` covers pose, shape and expression |
| `--no-composite` | keep the generated frames as they are, for style and other global edits |
| `--dense` | compute all rows in every step |

`edit.py` encodes and decodes the video as a whole. Only the editor runs chunk by chunk. To feed chunks as they arrive, call `StreamEditor.start` once and `StreamEditor.edit_chunk` for every five latent frames. The number of latent frames must be known at the start, because the position ids of the target depend on it.

</details>

<details>
<summary><b>Files</b></summary>

| File | Content |
|:--|:--|
| `f2edit/streamer.py` | chunk loop, K/V cache, four-step denoising, edit-focused computation |
| `f2edit/attention.py` | sparse attention layout as dense blocks |
| `f2edit/edit_region.py` | selection of the active rows |
| `f2edit/sharding.py` | tensor parallelism and the RAVEN adapter |
| `f2edit/model.py` | assembly of the transformer |
| `f2edit/condition.py`, `prompt.py` | Qwen3-VL condition, prompt writer |
| `f2edit/vae.py`, `video.py`, `composite.py` | VAE, video files, blending with the source |

</details>

## Status

- [x] Streaming inference code
- [x] [Weights](https://huggingface.co/pacer12321/F2Edit)

Training code, offline editing and the eight-GPU timing code are not included.

> [!NOTE]
> The code is a cleaned-up version of the scripts behind the paper. We compared both on the CPU with a small randomly initialized model. Split into two shards, as in the paper, the output latents are identical. With one or four shards the relative difference is about 1e-7. **The cleaned-up version has not been run with the full weights on GPUs yet.**
>
> Two things differ from the paper's scripts. The condition encoder uses Transformers instead of a tensor-parallel reimplementation, and it reads the decoded frames of the first chunk directly, without an intermediate re-encoding. Small numerical differences in the condition are therefore expected.

## Citation

```bibtex
@article{dai2026sparsity,
  title={Sparsity for Streaming: Towards Real-Time Video Editing on {Minimax-H3}},
  author={Dai, Zhonghao and Wu, Yunfeng and Liu, Songhua},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements and license

Built on [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [OpenVDN](https://github.com/OpenVDN/vdn-minimax-h3), [RAVEN](https://huggingface.co/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA) and [Diffusers](https://github.com/huggingface/diffusers). Source clips: [IVE-Bench](https://ryanchenyn.github.io/projects/IVEBench/).

The code is released under the Apache License 2.0. The weights are derived from MiniMax H3 and follow the [MiniMax H3 Community License](https://huggingface.co/pacer12321/F2Edit/blob/main/LICENSE). Edited videos can misrepresent people. Please label them as edited.
