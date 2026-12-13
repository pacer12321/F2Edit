<p align="center"><a href="https://pacer12321.github.io/F2Edit/"><img src="assets/banner-aurora.webp" width="100%" alt="F²Edit. Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3"></a></p>

<h1 align="center">Sparsity for Streaming<br>Towards Real-Time Video Editing on Minimax-H3</h1>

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
  <a href="https://pacer12321.github.io/F2Edit/"><img src="https://img.shields.io/badge/Project%20Page-ff9763" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.13358"><img src="https://img.shields.io/badge/arXiv-2612.13358-b31b1b?logo=arxiv&amp;logoColor=white" alt="arXiv paper 2612.13358"></a>
  <a href="https://huggingface.co/pacer12321/F2Edit"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-ffd21e?logo=huggingface" alt="F²Edit weights on Hugging Face"></a>
  <a href="https://modelscope.cn/models/kane331/F2Edit"><img src="https://img.shields.io/badge/ModelScope-Weights-624aff" alt="F²Edit weights on ModelScope"></a>
  <a href="https://github.com/pacer12321/F2Edit/stargazers"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fapi.github.com%2Frepos%2Fpacer12321%2FF2Edit&amp;query=%24.stargazers_count&amp;label=Stars&amp;logo=github&amp;color=blue&amp;style=flat&amp;cacheSeconds=60" alt="GitHub stars"></a>
</p>

<p align="center"><a href="https://pacer12321.github.io/F2Edit/"><img src="assets/teaser-mosaic.webp" width="100%" alt="Sixteen streaming edits by F²Edit: posture, head turns, shapes, arms, mouths, eyes, a replacement and a recoloring"></a></p>

<p align="center"><sub>Sixteen edits by F²Edit, each streamed in chunks of 17 frames: fourteen structural edits, plus a replacement and a recoloring from IVE-Bench. In every tile, the orange line sweeps from the source to the edit. Side-by-side clips are in <a href="#edits">Edits</a> below.</sub></p>

## Introduction

**F²Edit edits a video while it arrives.** Give it a clip and one sentence, and it changes pose, shape or expression chunk by chunk, without reading future chunks and without causal training. The editor is a LoRA and a small edit-region head on MiniMax-H3. It is trained offline on whole clips and refined with preference optimization on its own samples. For streaming it only changes which tokens attend to each other, and a public four-step adapter is stacked on top.

At 1280 × 736 in chunks of 17 frames, the denoiser runs at $\textcolor{orange}{\mathbf{30.6\ FPS}}$ on eight B200 GPUs, and the full pipeline at an estimated $\textcolor{orange}{\mathbf{24.0\ FPS}}$.\
On two A100 GPUs, the full pipeline runs at $\textcolor{orange}{\mathbf{2.4\ FPS}}$.

<table>
<tr>
<td width="33%" valign="top"><h4>🌊 Streams without retraining</h4>Each target frame reads the instruction, its own source frame and a bounded window of past chunks. An editor trained offline then runs on a stream, at a bounded cost per 17-frame chunk.</td>
<td width="33%" valign="top"><h4>🧍 Structural edits</h4>Pose, shape and object-state changes, not only appearance: target frames read whole source frames instead of position-wise source features.</td>
<td width="33%" valign="top"><h4>⚡ Focus on the edit</h4>An edit-region head finds the rows that change. The later denoising steps compute only those, and the rest keeps the source.</td>
</tr>
</table>

## Edits

Source on the left, F²Edit on the right. Every clip is edited as a stream, in chunks of 17 frames.

<p align="center"><b>“Change their posture from a low crouch to standing fully upright on the skateboard.”</b><br><img src="assets/0105.webp" width="100%" alt="Skateboarder, source and edit"></p>

<p align="center"><b>“Close the laptop lid so the screen is no longer visible.”</b><br><img src="assets/0007.webp" width="100%" alt="Laptop, source and edit"></p>

<p align="center"><b>“Turn his head to look directly at the camera instead of the monitor.”</b><br><img src="assets/0013.webp" width="100%" alt="Man at a desk, source and edit"></p>

<p align="center"><b>“Turn the gorilla’s head to face directly forward toward the viewer.”</b><br><img src="assets/0072.webp" width="100%" alt="Gorilla, source and edit"></p>

<p align="center"><b>“Change the mug’s shape to be significantly wider and flatter, like a shallow bowl.”</b><br><img src="assets/0116.webp" width="100%" alt="Mug, source and edit"></p>

<p align="center"><b>“Sit them up straight in the chair instead of reclining.”</b><br><img src="assets/0139.webp" width="100%" alt="Person in a chair, source and edit"></p>

<p align="center"><b>“Change his facial expression to a wide, toothy smile.”</b><br><img src="assets/0004.webp" width="100%" alt="Smiling man, source and edit"></p>

<p align="center"><b>“Change his pose so that he is looking straight ahead with a neutral expression instead of smiling.”</b><br><img src="assets/0273.webp" width="100%" alt="Man in a theater, source and edit"></p>

Appearance edits run the same way. Two examples from IVE-Bench:

<p align="center"><b>“Replace the storage boxes with antique trunks”</b><br><img src="assets/i0323.webp" width="100%" alt="Storage boxes replaced by antique trunks, source and edit"></p>

<p align="center"><b>“Change the red lava to green”</b><br><img src="assets/i0253.webp" width="100%" alt="Red lava turned green, source and edit"></p>

<p align="center"><a href="https://pacer12321.github.io/F2Edit/"><b>Step through the frames in the player on the project page →</b></a></p>

## Method

<p align="center"><a href="assets/method.webp"><img src="assets/method.webp" width="100%" alt="Streaming pipeline of F²Edit: source chunk and instruction enter a four-step denoiser with sparse attention, a memory of earlier chunks and an edit-region head"></a></p>

**Sparse attention with a memory.** A target frame attends to the instruction, its own source frame, the previous and current chunk, and the first frame. The window never grows, so the cost per chunk stays bounded however long the stream runs.

**Exact reuse.** Source and instruction features do not depend on the target. Their keys and values are computed once per chunk and reused in every denoising step.

**Edit-focused steps.** After the first step, an edit-region head and the predicted change select the rows to edit. On sparse chunks, steps 1 and 2 process every target row, and steps 3 and 4 update only the active ones. The first chunk always uses all rows.

<table>
<tr><th width="50%">From offline to streaming</th><th width="50%">Memory keeps chunks continuous</th></tr>
<tr>
<td><a href="assets/attention.webp"><img src="assets/attention.webp" width="100%" alt="Attention between target frames, offline and streaming"></a></td>
<td><a href="assets/memory.webp"><img src="assets/memory.webp" width="100%" alt="Frames on both sides of a chunk boundary with and without memory"></a></td>
</tr>
<tr>
<td valign="top">Streaming drops the next chunk and the last frame, so nothing reads the future. The editor is not retrained for it.</td>
<td valign="top">“Close the open wooden door on the left side of the hallway.” Without memory, the door starts to close again in the next chunk.</td>
</tr>
</table>

**Why whole source frames?** Many editors add source features to the target position by position, which ties the result to the layout of the source. F²Edit reads the whole source frame through attention, so things can move and change shape.

<p align="center"><a href="assets/structure.webp"><img src="assets/structure.webp" width="80%" alt="Tying the strings into a bow: source, Kiwi-Edit and F²Edit"></a></p>

## Comparison

The same frame from F²Edit and five streaming editors:

<p align="center"><a href="assets/comparison.webp"><img src="assets/comparison.webp" width="100%" alt="Street lamp, skateboarder and laptop edited by F²Edit and five streaming editors"></a></p>

Results on the 204 structural edits of STI-204. A judge model (Qwen3.8-27B) scores every output from 1 to 5, and an edit counts as completed at 3 or more. Every method runs at its own resolution.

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

| Component | Repository | Role |
|:--|:--|:--|
| MiniMax-H3 Ref2VA | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | backbone |
| Eight-step weights | [OpenVDN/vdn-minimax-h3](https://huggingface.co/OpenVDN/vdn-minimax-h3) | distilled backbone |
| RAVEN streaming LoRA | [mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA](https://huggingface.co/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA) | public four-step adapter |
| **F²Edit** | [pacer12321/F2Edit](https://huggingface.co/pacer12321/F2Edit) · [ModelScope](https://modelscope.cn/models/kane331/F2Edit) | LoRA and edit-region head |

Read the [MiniMax H3 license](https://huggingface.co/MiniMaxAI/MiniMax-H3) first. It limits where and how the model and its derivatives, including our weights, may be used.

```bash
hf download MiniMaxAI/MiniMax-H3 --include "Ref2VA/*" --local-dir ckpts/MiniMax-H3
hf download OpenVDN/vdn-minimax-h3 --include "stage-dmd-step-250/*" --local-dir ckpts/vdn
hf download mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA --local-dir ckpts/raven
hf download pacer12321/F2Edit f2edit.pt config.json --local-dir ckpts
# or from ModelScope: modelscope download kane331/F2Edit f2edit.pt --local-dir ckpts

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
- [x] Weights on [Hugging Face](https://huggingface.co/pacer12321/F2Edit) and [ModelScope](https://modelscope.cn/models/kane331/F2Edit)

Training code, offline editing and the eight-GPU timing code are not included.

## Citation

```bibtex
@misc{dai2026sparsity,
  title         = {{Sparsity for Streaming: Towards Real-Time Video Editing on Minimax-H3}},
  author        = {Zhonghao Dai and Yunfeng Wu and Songhua Liu},
  year          = {2026},
  eprint        = {2612.13358},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.13358}
}
```

## Acknowledgements

Built on [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3), [OpenVDN](https://github.com/OpenVDN/vdn-minimax-h3), [RAVEN](https://huggingface.co/mvp-lab/MiniMax-H3-RAVEN-Streaming-LoRA) and [Diffusers](https://github.com/huggingface/diffusers). Source clips: [IVE-Bench](https://ryanchenyn.github.io/projects/IVEBench/).

The weights are derived from MiniMax H3 and follow the [MiniMax H3 Community License](https://huggingface.co/pacer12321/F2Edit/blob/main/LICENSE). Edited videos can misrepresent people. Please label them as edited.
