"""HunyuanVideo and Wan 2.2 adapters for the 512-bit LAST configuration."""
import torch
from diffusers import AutoencoderKLHunyuanVideo, AutoencoderKLWan
from diffusers.video_processor import VideoProcessor
from PIL import Image

from utils.video import export_mp4, load_mp4
from watermarks.carriers import codebook
from watermarks.coding import BCH512
from watermarks.reader import extract
from watermarks.writer import mark_endpoint


def load_vae(model, family):
    cls = AutoencoderKLHunyuanVideo if family == "hunyuan" else AutoencoderKLWan
    declared = cls.load_config(model, subfolder="vae", local_files_only=True).get("_class_name")
    if declared != cls.__name__:
        raise ValueError(f"The vae/ directory declares {declared!r}; "
                         f"--family {family} requires {cls.__name__}.")
    vae = cls.from_pretrained(model, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    vae.enable_tiling()
    return vae


@torch.inference_mode()
def generate(model, family, prompt, image, seed, key, payload, output):
    from diffusers import (FlowMatchEulerDiscreteScheduler, HunyuanVideoImageToVideoPipeline,
                           HunyuanVideoPipeline, UniPCMultistepScheduler, WanImageToVideoPipeline, WanPipeline)
    if family == "hunyuan":
        cls = HunyuanVideoImageToVideoPipeline if image else HunyuanVideoPipeline
    else:
        cls = WanImageToVideoPipeline if image else WanPipeline
    declared = cls.load_config(model, local_files_only=True).get("_class_name")
    if declared != cls.__name__:
        raise ValueError(f"Checkpoint declares {declared!r}; expected {cls.__name__}. "
                         "Check --family, --model and whether --image is supplied.")
    vae = load_vae(model, family)
    pipe = cls.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    if family == "hunyuan":
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config, shift=7)
    else:
        pipe.scheduler = UniPCMultistepScheduler.from_config(
            pipe.scheduler.config, flow_shift=5, use_flow_sigmas=True, prediction_type="flow_prediction")
    pipe.enable_sequential_cpu_offload(device="cuda:0")
    kwargs = {}
    if image:
        with Image.open(image) as source:
            kwargs["image"] = source.convert("RGB").resize((512, 512))
    torch.manual_seed(seed)
    noise = torch.randn(1, 16, 17, 64, 64, generator=torch.Generator().manual_seed(seed), dtype=torch.bfloat16)
    endpoint = pipe(prompt=[prompt], height=512, width=512, num_frames=65, num_inference_steps=50,
                    guidance_scale=6 if family == "hunyuan" else 5, latents=noise.cuda(),
                    output_type="latent", return_dict=False, **kwargs)[0].float()
    pipe.remove_all_hooks()
    for name in ("transformer", "transformer_2", "text_encoder", "text_encoder_2", "image_encoder"):
        component = getattr(pipe, name, None)
        if component is not None:
            component.to("cpu")
            setattr(pipe, name, None)
    vae.to(device="cuda", dtype=torch.float32)
    torch.cuda.empty_cache()
    latent = mark_endpoint(endpoint, key, payload)
    if family == "hunyuan":
        latent = latent / vae.config.scaling_factor
    else:
        mean = torch.as_tensor(vae.config.latents_mean, device=latent.device).view(1, 16, 1, 1, 1)
        std = torch.as_tensor(vae.config.latents_std, device=latent.device).view(1, 16, 1, 1, 1)
        latent = latent * std + mean
    pixels = vae.decode(latent.float(), return_dict=False)[0]
    frames = pipe.video_processor.postprocess_video(pixels, output_type="pil")[0]
    export_mp4(frames, output, crf=18, fps=8)


def recover(model, family, video, key, device):
    import numpy as np
    from pathlib import Path
    if not Path(video).is_file():
        raise FileNotFoundError(video)
    vae = load_vae(model, family).to(device)
    frames = load_mp4(video)
    if not frames or any(frame.size != (512, 512) for frame in frames):
        raise ValueError("Expected a nonempty 512 x 512 video")
    scores, _ = extract(frames, vae, VideoProcessor(vae_scale_factor=8), family,
                        torch.from_numpy(codebook(key)), progress=True)
    bits, status = BCH512().decode(scores.numpy())
    if status["bch_success"]:
        print(f"BCH parity check passed ({status['corrected_bits']} corrected codeword bits).")
    else:
        print("BCH decoding failed. Returning the 512 uncorrected information bits.")
    return np.packbits(bits, bitorder="big").tobytes()
