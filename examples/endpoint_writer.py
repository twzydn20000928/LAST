"""Write a 512-bit message into a normalized Hunyuan or Wan diffusion endpoint."""
import numpy as np
import torch

from last.carriers import codebook
from last.coding import BCH512
from last.elmc import embed


@torch.inference_mode()
def mark_endpoint(endpoint: torch.Tensor, key: bytes, message: bytes) -> torch.Tensor:
    """Return a normalized marked endpoint for the original pipeline's VAE decoding path."""
    bits = np.unpackbits(np.frombuffer(message, dtype=np.uint8), bitorder="big")
    signs = BCH512().encode(bits).astype(np.float32) * 2 - 1
    codes = torch.from_numpy(codebook(key))
    return embed(endpoint, codes, signs, mu=0.5)
