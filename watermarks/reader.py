"""Blindly recover message evidence from four-frame candidate windows."""
import sys

import torch

from utils.temporal import segments, windows
from .ccta import align
from .elmc import feature


@torch.inference_mode()
def extract(frames, vae, processor, family, codes, *, progress=False):
    nodes = list(windows(segments(frames)))
    features = []
    for index, node in enumerate(nodes, start=1):
        if progress:
            print(f"Reading window {index}/{len(nodes)}", file=sys.stderr, flush=True)
        # The causal VAE expects a prefix before the four candidate frames.
        indices = node["indices"]
        clip = [frames[indices[0]]] + [frames[i] for i in indices]
        pixels = processor.preprocess_video([clip]).to(vae.device, torch.float32)
        latent = vae.encode(pixels).latent_dist.mode()
        if family == "hunyuan":
            latent = latent * vae.config.scaling_factor
        elif family == "wan22":
            mean = torch.as_tensor(vae.config.latents_mean, device=latent.device).view(1, 16, 1, 1, 1)
            std = torch.as_tensor(vae.config.latents_std, device=latent.device).view(1, 16, 1, 1, 1)
            latent = (latent - mean) / std
        else:
            raise ValueError(f"Unknown backbone: {family}")
        features.append(feature(latent).cpu())

    values = torch.stack(features) if features else torch.empty(0, codes.shape[-1])
    scores, alignment = align(values, nodes, codes)
    alignment["candidate_windows"] = len(nodes)
    return scores, alignment
