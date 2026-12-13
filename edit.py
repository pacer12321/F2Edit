"""Edit a video with F²Edit in streaming mode.

    python edit.py --video input.mp4 --instruction "Close the laptop lid so the screen is no longer visible." --out edited.mp4

The prompt writer, the condition encoder and the editor do not fit on the GPUs together, so each stage runs in its own process
and leaves its result in the work directory. A stage whose result exists is skipped, so use a new work directory for a new edit.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

STAGES = ("prompt", "condition", "latents", "stream", "decode")


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--instruction", help="the edit; not needed with --prompt")
    p.add_argument("--prompt", help="text file with a finished H3 Ref2VA prompt; skips the prompt writer")
    p.add_argument("--kind", default="move", choices=("move", "replace", "add", "delete", "style"), help="edit type, used to check the prompt; move covers pose, shape and expression")
    p.add_argument("--style", default="", help="style name for --kind style")
    p.add_argument("--out", required=True)
    p.add_argument("--work", help="directory for intermediate results (default: <out>.work)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpus", type=int, default=2, help="GPUs for the editor; must divide the 56 attention heads")
    p.add_argument("--dense", action="store_true", help="compute all rows in every step")
    p.add_argument("--no-composite", action="store_true", help="keep the generated frames as they are; use this for style and other global edits")
    p.add_argument("--h3", default="ckpts/MiniMax-H3/Ref2VA", help="original Ref2VA folder: text encoder, processor and video VAE")
    p.add_argument("--base", default="ckpts/h3-ref2va-diffusers", help="Ref2VA transformer in Diffusers layout")
    p.add_argument("--openvdn", default="ckpts/vdn/stage-dmd-step-250")
    p.add_argument("--raven", default="ckpts/raven/minimax_h3_raven_streaming_lora_4nfe_preview.safetensors")
    p.add_argument("--weights", default="ckpts/f2edit.pt")
    p.add_argument("--stage", choices=STAGES, help=argparse.SUPPRESS)
    a = p.parse_args()
    if not (a.instruction or a.prompt):
        p.error("give --instruction or --prompt")
    a.work = Path(a.work or a.out + ".work")
    return a


def result(a, stage):
    return Path(a.out) if stage == "decode" else a.work / {"prompt": "prompt.txt", "condition": "condition.pt", "latents": "source.pt", "stream": "edited.pt"}[stage]


def prompt(a):
    from f2edit import prompt as P, video
    if a.prompt:
        text = Path(a.prompt).read_text("utf-8")
    else:
        text, problems = P.write_prompt(f"{a.h3}/text_encoder", video.read(a.video, video.CHUNK_FRAMES)[0], a.instruction, a.kind, a.style, gpus=a.gpus)
        if problems:
            print("The prompt still has these problems:", *problems, sep="\n  ")
    result(a, "prompt").write_text(text, "utf-8")


def condition(a):
    import torch
    from f2edit import condition as C, video
    emb, tags = C.encode(a.h3, video.read(a.video, video.CHUNK_FRAMES)[0], result(a, "prompt").read_text("utf-8"))
    torch.save(dict(prompt_embeds=emb, text_tags=tags), result(a, "condition"))


def latents(a):
    import torch
    from f2edit import video
    from f2edit.vae import VideoVAE
    torch.save(VideoVAE(f"{a.h3}/video_vae", "cuda:0").encode(video.pad(video.read(a.video)[0])[0]), result(a, "latents"))


def stream(a):
    import torch
    from f2edit.model import load_transformer
    from f2edit.streamer import StreamEditor
    devices = [f"cuda:{i}" for i in range(a.gpus)]
    editor = StreamEditor(load_transformer(a.base, a.openvdn, a.weights, devices), devices, raven=a.raven)
    cond = torch.load(result(a, "condition"), weights_only=True)
    source = torch.load(result(a, "latents"), weights_only=True)
    parts, seconds, t = [], [], time.perf_counter()
    for out, head in editor.edit(source, cond["prompt_embeds"], cond["text_tags"], a.seed, sparse=not a.dense):
        parts.append((out.cpu(), head.cpu()))                             # .cpu() waits for the GPU
        seconds.append(round(time.perf_counter() - t, 2))
        t = time.perf_counter()
        print(json.dumps(dict(chunk=len(parts), seconds=seconds[-1], active_rows=editor.active_share[-1])), flush=True)
    torch.save(dict(latents=torch.cat([p[0] for p in parts], 1), head=torch.cat([p[1] for p in parts])), result(a, "stream"))


def decode(a):
    import torch
    from f2edit import video
    from f2edit.composite import composite
    from f2edit.vae import VideoVAE
    r = torch.load(result(a, "stream"), weights_only=True)
    src, fps = video.read(a.video)
    padded, (top, left) = video.pad(src)
    n, H, W, _ = src.shape
    frames = VideoVAE(f"{a.h3}/video_vae", "cuda:0").decode(r["latents"])[:n]
    if not a.no_composite:
        head = r["head"][[video.latent_of_frame(f, len(r["head"])) for f in range(n)]].to(frames.device)
        source = torch.from_numpy(padded[:n].copy()).to(frames.device).float() / 255
        frames = composite(head, frames, source)
    frames = (frames[:, top:top + H, left:left + W] * 255).round().clamp(0, 255).byte().cpu().numpy()
    video.write(a.out, frames, fps)


def fetch_weights(path, repo="pacer12321/F2Edit"):
    """Download f2edit.pt and its config.json from Hugging Face if the weights file is missing."""
    path = Path(path)
    if path.exists():
        return
    if path.name != "f2edit.pt":
        sys.exit(f"{path} not found")
    from huggingface_hub import hf_hub_download
    print(f"{path} not found, downloading it from {repo}", flush=True)
    for name in ("config.json", "f2edit.pt"):
        hf_hub_download(repo, name, local_dir=path.parent)


def main():
    a = parse()
    if a.stage:
        return globals()[a.stage](a)
    a.work.mkdir(parents=True, exist_ok=True)
    if not result(a, "stream").exists():
        fetch_weights(a.weights)
    for s in STAGES:
        if s == "decode" or not result(a, s).exists():
            print(f"== {s}", flush=True)
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--stage", s], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
