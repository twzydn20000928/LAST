# LAST: Training-Free and Inversion-Free Watermarking for Video Diffusion with Cross-Group Temporal Alignment

Use LAST to generate a watermarked video with HunyuanVideo or Wan 2.2, recover its 512-bit message, and test recovery after spatial or temporal edits.

- **Endpoint Latent-Frequency Margin Coding (ELMC)** writes the message into the final video latent before the VAE decodes it into frames.
- **Cross-Group Consistency Temporal Alignment (CCTA)** compares candidate frame windows across time groups. The reader encodes the received video with a frozen VAE and uses the secret key to recover the message without diffusion inversion.

## Install

Use Linux, Python 3.10 and a CUDA GPU for generation. Extraction also supports CPU.

```bash
pip install -r requirements.txt
```

Download the Diffusers checkpoint for your backbone and generation mode. The model IDs and revisions are in [configs/models.json](configs/models.json). For extraction, only its `vae/` directory is needed. For example, to read the bundled Hunyuan T2V sample:

```bash
huggingface-cli download hunyuanvideo-community/HunyuanVideo \
  --revision e8c2aaa66fe3742a32c11a6766aecbf07c56e773 --include 'vae/*' --local-dir checkpoints/hunyuan
```

## Extract from a video

The example contains 65 frames at 512 × 512. From the repository root:

```bash
python examples/prepare_demo.py
python main.py extract --family hunyuan --model checkpoints/hunyuan \
  --video examples/sailboat.mp4 --key outputs/demo/demo.key --output outputs/demo/recovered.bin
python examples/score.py outputs/demo/expected.bin outputs/demo/recovered.bin
```

Add `--device cpu` for CPU extraction. The reader needs the secret key and the matching VAE. It reports the BCH parity-check result and writes a 64-byte prediction even when error correction fails. To check exact recovery, compare that file with the expected message using the scoring script.

## Generate with your own watermark

Download the complete T2V checkpoint into the same directory, then generate a marked video:

```bash
huggingface-cli download hunyuanvideo-community/HunyuanVideo \
  --revision e8c2aaa66fe3742a32c11a6766aecbf07c56e773 --local-dir checkpoints/hunyuan
python main.py generate --family hunyuan --model checkpoints/hunyuan \
  --prompt "A small boat sails across a lake" --seed 42 --output outputs/boat
```

The new directory contains `marked.mp4`, `secret.key` and `message.bin`. To supply your own, use `--key` (32 bytes) and `--message` (64 bytes). Keep your key private. For image-to-video, add `--image path/to/image.png` and choose its I2V checkpoint. For Wan 2.2, select `--family wan22` and the corresponding T2V or I2V model. Both use 50 sampling steps, 65 frames, 512 × 512 and 8 fps.

Hunyuan uses flow-matching Euler sampling with shift 7 and guidance scale 6. Wan uses UniPC with flow sigmas, shift 5 and guidance scale 5. Both adapters load the diffusion model in bfloat16 and decode the marked latent with a float32 VAE.

## Test robustness

Apply one attack, then run the same blind extraction on the edited MP4:

```bash
python apply_disturbances.py --video examples/sailboat.mp4 --attack drop \
  --video-id sailboat-demo-v1 --output outputs/demo/drop.mp4
python main.py extract --family hunyuan --model checkpoints/hunyuan \
  --key outputs/demo/demo.key --video outputs/demo/drop.mp4 --output outputs/demo/drop.bin
python examples/score.py outputs/demo/expected.bin outputs/demo/drop.bin
```

| Attack | Setting |
|---|---|
| noise, compression, blur | Gaussian noise (σ = 0.05), H.264 CRF 28, Gaussian blur (5 × 5, σ = 1) |
| drop, insert, clip | Randomly delete 30 frames, insert 30 noise frames, or delete 30 consecutive frames |
| drop10, drop20, drop30, drop45 | Randomly delete the indicated number of frames |
| duplicate30, interpolate30, natural30 | Duplicate, interpolate or insert 30 natural frames. For natural insertion add `--donor unmarked.mp4` |
| drop30_crf28 | Randomly delete 30 frames and encode at CRF 28 |

Use the same video ID and map seed (`--seed 0` through `4`) to compare temporal edits.

For reference, the research implementation recovered all 512 bits from the bundled sailboat on both CPU and NVIDIA L40. With the `drop` command above and its default seed 0, 35 frames remained. From that same edited MP4 it recovered 472/512 bits on CPU and 471/512 on the L40. Both runs recovered part of the message; only the clean runs recovered it exactly.
