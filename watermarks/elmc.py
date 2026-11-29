"""Orthonormal DCT-II selection and minimum signed-margin projection."""
import math
import torch

def dct_matrix(n, device, dtype=torch.float32):
    k = torch.arange(n, device=device, dtype=dtype)[:, None]
    x = torch.arange(n, device=device, dtype=dtype)[None, :]
    m = torch.cos(math.pi / n * (x + .5) * k) * math.sqrt(2 / n)
    m[0] /= math.sqrt(2)
    return m

def transform(z, inverse=False):
    h, w = z.shape[-2:]
    a, b = dct_matrix(h, z.device, z.dtype), dct_matrix(w, z.device, z.dtype)
    return a.T @ z @ b if inverse else a @ z @ b.T

def selected(spectrum):
    # Keep 111 coefficients per channel: omit the first entry in the 8 x 14 band.
    block = spectrum[..., 8:16, 8:22]
    if block.shape[-3:] != (16, 8, 14):
        raise ValueError("Expected [...,16 channels,>=16,>=22] spectrum")
    return block.flatten(-2)[..., 1:].flatten(-2)

def scatter(v, height=64, width=64):
    block = torch.zeros(*v.shape[:-1], 16, 112, device=v.device, dtype=v.dtype)
    block[..., 1:] = v.reshape(*v.shape[:-1], 16, 111)
    full = torch.zeros(*v.shape[:-1], 16, height, width, device=v.device, dtype=v.dtype)
    full[..., 8:16, 8:22] = block.reshape(*v.shape[:-1],16,8,14)
    return full

def margin_profile(mu=.5, groups=16, device="cpu"):
    """Use a zero signed margin in group 0 and twice the base margin in group 3."""
    margins = torch.full((groups,), float(mu), device=device)
    margins[0] = 0
    if groups >= 4:
        margins[3] = 2 * mu
    return margins


def embed(latents, codes, signs, mu=.5):
    """Enforce one signed correlation margin per group and BCH codeword bit."""
    if latents.shape != (1, 16, 17, 64, 64):
        raise ValueError("Expected normalized latents for a 65-frame, 512 x 512 video")
    endpoint = latents.float()
    codes = codes.to(device=endpoint.device, dtype=torch.float32)
    if codes.shape != (16, 592, 1776):
        raise ValueError("Expected 16 group codebooks with 592 directions of length 1776")
    signs = torch.as_tensor(signs, device=endpoint.device, dtype=torch.float32)
    if signs.shape != (592,) or not bool(torch.all((signs == 1) | (signs == -1))):
        raise ValueError("Expected 592 codeword signs, each +1 or -1")

    # Latent frame 0 is the causal prefix. Each later latent frame encodes one group.
    groups = endpoint[0, :, 1:].permute(1, 0, 2, 3)
    frequencies = selected(transform(groups))
    correlations = torch.einsum("gmd,gd->gm", codes, frequencies)
    margins = margin_profile(mu, device=endpoint.device)
    # For a sign b and current projection r, add b * max(0, margin - b*r).
    # A zero margin still corrects a projection pointing in the wrong direction.
    correction = signs * torch.relu(margins[:, None] - correlations * signs)
    band_update = torch.einsum("gmd,gm->gd", codes, correction)
    latent_update = transform(scatter(band_update), inverse=True)
    marked = endpoint.clone()
    marked[0, :, 1:] += latent_update.permute(1, 0, 2, 3)
    return marked


def feature(normalized_five_frame_latents):
    """Read the same frequency band from the latent group following the prefix."""
    frequencies = selected(transform(normalized_five_frame_latents[0, :, 1].float()))
    return frequencies / (frequencies.square().mean().sqrt() + 1e-8)
