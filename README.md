# LAST

LAST: Training-Free and Inversion-Free Watermarking for Video Diffusion with Cross-Group Temporal Alignment

Use LAST to generate a watermarked video with HunyuanVideo or Wan 2.2, recover its 512-bit message, and test recovery after spatial or temporal edits.

- **Endpoint Latent-Frequency Margin Coding (ELMC)** writes the message into the final video latent before the VAE decodes it into frames.
- **Cross-Group Consistency Temporal Alignment (CCTA)** compares candidate frame windows across time groups. The reader encodes the received video with a frozen VAE and uses the secret key to recover the message without diffusion inversion.

## 1. Environment preparation

### 1.1 Basic requirements

Use Linux, Python 3.10 and a CUDA GPU for generation. Extraction also supports CPU.

```bash
pip install -r requirements.txt
```

### 1.2 Video generation foundation models

Download the Diffusers checkpoint for your backbone and generation mode. The model IDs and revisions are in [configs/models.json](configs/models.json). For extraction, only its `vae/` directory is needed. For example, to read the bundled Hunyuan T2V sample:

```bash
huggingface-cli download hunyuanvideo-community/HunyuanVideo \
  --revision e8c2aaa66fe3742a32c11a6766aecbf07c56e773 --include 'vae/*' --local-dir checkpoints/hunyuan
```

## 2. Video generation datasets

The paper uses the VBench-2.0 prompt suites and the SIGMark evaluation subset of 88 prompts and 400 videos. For a single text-to-video run, pass a prompt with `--prompt`. For image-to-video, supply the corresponding conditioning image with `--image`. Section 3.3 uses a bundled video and needs no dataset download. [Evaluation prompts and image sources](https://github.com/JeremyZhao1998/SIGMark-release#2-video-generation-datasets)

## 3. Watermark generation and extraction

### 3.1 Basic Usage

Download the complete T2V checkpoint into the same directory, then generate a marked video:

```bash
huggingface-cli download hunyuanvideo-community/HunyuanVideo \
  --revision e8c2aaa66fe3742a32c11a6766aecbf07c56e773 --local-dir checkpoints/hunyuan
python main.py generate --family hunyuan --model checkpoints/hunyuan \
  --prompt "A small boat sails across a lake" --seed 42 --output outputs/boat
```

The new directory contains `marked.mp4`, `secret.key` and `message.bin`. To supply your own, use `--key` (32 bytes) and `--message` (64 bytes). Keep your key private.

Extract the message from the generated video and compare it with the original:
```bash
python main.py extract --family hunyuan --model checkpoints/hunyuan \
  --video outputs/boat/marked.mp4 --key outputs/boat/secret.key --output outputs/boat/recovered.bin
python examples/score.py outputs/boat/message.bin outputs/boat/recovered.bin
```

### 3.2 Scripts on different settings

For image-to-video, add `--image path/to/image.png` and choose its I2V checkpoint. For Wan 2.2, select `--family wan22` and the corresponding T2V or I2V model. Both use 50 sampling steps, 65 frames, 512 脳 512 and 8 fps.

Hunyuan uses flow-matching Euler sampling with shift 7 and guidance scale 6. Wan uses UniPC with flow sigmas, shift 5 and guidance scale 5. Both adapters load the diffusion model in bfloat16 and decode the marked latent with a float32 VAE.

| Attack | Setting |
|---|---|
| noise, compression, blur | Gaussian noise (蟽 = 0.05), H.264 CRF 28, Gaussian blur (5 脳 5, 蟽 = 1) |
| drop, insert, clip | Randomly delete 30 frames, insert 30 noise frames, or delete 30 consecutive frames |
| drop10, drop20, drop30, drop45 | Randomly delete the indicated number of frames |
| duplicate30, interpolate30, natural30 | Duplicate, interpolate or insert 30 natural frames. For natural insertion add `--donor unmarked.mp4` |
| drop30_crf28 | Randomly delete 30 frames and encode at CRF 28 |

Use the same video ID and map seed (`--seed 0` through `4`) to compare temporal edits.

### 3.3 Small scale testing

The example contains 65 frames at 512 脳 512. From the repository root:

```bash
python examples/prepare_demo.py
python main.py extract --family hunyuan --model checkpoints/hunyuan \
  --video examples/sailboat.mp4 --key outputs/demo/demo.key --output outputs/demo/recovered.bin
python examples/score.py outputs/demo/expected.bin outputs/demo/recovered.bin
```

Add `--device cpu` for CPU extraction. The reader needs the secret key and the matching VAE. It reports the BCH parity-check result and writes a 64-byte prediction even when error correction fails. To check exact recovery, compare that file with the expected message using the scoring script.

Apply one attack, then run the same blind extraction on the edited MP4:

```bash
python apply_disturbances.py --video examples/sailboat.mp4 --attack drop \
  --video-id sailboat-demo-v1 --output outputs/demo/drop.mp4
python main.py extract --family hunyuan --model checkpoints/hunyuan \
  --key outputs/demo/demo.key --video outputs/demo/drop.mp4 --output outputs/demo/drop.bin
python examples/score.py outputs/demo/expected.bin outputs/demo/drop.bin
```

For reference, the research implementation recovered all 512 bits from the bundled sailboat on both CPU and NVIDIA L40. With the `drop` command above and its default seed 0, 35 frames remained. From that same edited MP4 it recovered 472/512 bits on CPU and 471/512 on the L40. Both runs recovered part of the message; only the clean runs recovered it exactly.

### 3.4 Analyzing time and space cost during extraction

After preparing the example in Section 3.3, run the reader with GNU time on Linux:
```bash
/usr/bin/time -v python main.py extract --family hunyuan --model checkpoints/hunyuan \
  --video examples/sailboat.mp4 --key outputs/demo/demo.key --output outputs/demo/timed.bin
```
Use a new output filename for each repetition. Elapsed time includes model loading, video decoding, alignment and message recovery. Maximum resident set size measures host memory. For warmed-reader timing, model loading and one-time key setup must be measured separately.

## Citation

*LAST: Training-Free and Inversion-Free Watermarking for Video Diffusion with Cross-Group Temporal Alignment*. Anonymous manuscript.
