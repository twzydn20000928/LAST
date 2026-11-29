"""Write a 512-bit message into a normalized Hunyuan or Wan diffusion endpoint."""
import numpy as np
import torch

from .carriers import codebook
from .coding import BCH512
from .elmc import embed


@torch.inference_mode()
def mark_endpoint(endpoint: torch.Tensor, key: bytes, message: bytes) -> torch.Tensor:
    """Return a normalized marked endpoint for the original pipeline's VAE decoding path."""
    bits = np.unpackbits(np.frombuffer(message, dtype=np.uint8), bitorder="big")
    signs = BCH512().encode(bits).astype(np.float32) * 2 - 1
    codes = torch.from_numpy(codebook(key))
    # A caller may keep autocast enabled for the diffusion pipeline. The DCT
    # and code projections use the paper's float32 arithmetic on both devices.
    with torch.autocast(device_type=endpoint.device.type, enabled=False):
        return embed(endpoint, codes, signs, mu=0.5)
