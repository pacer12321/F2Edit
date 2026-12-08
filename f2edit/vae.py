"""H3 video VAE, loaded with the Python code that ships in the checkpoint folder (MiniMax-H3/Ref2VA/video_vae)."""
import json
from pathlib import Path

import torch
from transformers.dynamic_module_utils import get_class_from_dynamic_module

ENCODE_SEED = 42


class VideoVAE:
    def __init__(self, path, device):
        config = json.loads((Path(path) / "config.json").read_text("utf-8"))
        cls = get_class_from_dynamic_module(config["auto_map"]["AutoModel"], str(path))
        self.model = cls.from_pretrained(str(path)).eval().requires_grad_(False).to(device=device, dtype=torch.float32).model
        self.device = torch.device(device)
        self.mean = torch.tensor(config["latents_mean"]).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(config["latents_std"]).view(1, -1, 1, 1, 1)

    @torch.inference_mode()
    def encode(self, frames):
        """uint8 RGB [F, H, W, 3] -> normalized latents [C, T, H/16, W/16]."""
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.manual_seed(ENCODE_SEED)
            z = self.model.encode_videos(frames, use_fp16_latent=True)[0].float().cpu()
        z = z[None] if z.ndim == 4 else z
        return ((z - self.mean) / self.std)[0].to(torch.bfloat16).float()      # training stores the latents in bfloat16

    @torch.inference_mode()
    def decode(self, latents):
        """Normalized latents [C, T, h, w] -> float RGB [F, H, W, 3] in [0, 1] on the VAE device."""
        z = latents[None].to(self.device, torch.float32)
        with torch.autocast(self.device.type, dtype=torch.float16):
            x = self.model.processor.revert_tensor(self.model.decode_base(z * self.std.to(z) + self.mean.to(z)))
        x = x if x.ndim == 4 else x[0].transpose(0, 1)                         # [F, C, H, W]
        return x.float().clamp(0, 1).permute(0, 2, 3, 1)
