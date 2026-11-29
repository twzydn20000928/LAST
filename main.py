"""Generate a LAST-marked video or read its 512-bit payload."""
import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    gen = commands.add_parser("generate", help="Generate one marked MP4 on CUDA")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--image", type=Path, help="Conditioning image for I2V")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--message", type=Path, help="64-byte payload; defaults to a fresh random payload")
    gen.add_argument("--key", type=Path, help="32-byte key; defaults to a fresh private key")
    read = commands.add_parser("extract", help="Recover a payload from an MP4")
    read.add_argument("--video", type=Path, required=True)
    read.add_argument("--key", type=Path, required=True)
    read.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    for command in (gen, read):
        command.add_argument("--family", choices=["wan22", "hunyuan"], required=True)
        command.add_argument("--model", type=Path, required=True, help="Local model directory")
        command.add_argument("--output", type=Path, required=True, help="New directory for generation or new binary file for extraction")
    args = parser.parse_args()
    key = args.key.read_bytes() if args.key else os.urandom(32)
    if len(key) != 32:
        parser.error("The key must contain 32 bytes")
    if os.path.lexists(args.output):
        parser.error("Please choose a new output path")
    os.umask(0o077)
    import torch
    torch.set_num_threads(4)
    from models.pipelines import generate, recover
    if args.mode == "generate":
        payload = args.message.read_bytes() if args.message else os.urandom(64)
        if len(payload) != 64:
            parser.error("The message must contain 64 bytes")
        if not (args.model / "model_index.json").is_file():
            parser.error("Generation requires a full Diffusers checkpoint with model_index.json")
        if not torch.cuda.is_available():
            parser.error("Generation requires a CUDA GPU")
        from tempfile import TemporaryDirectory
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output.parent) as staging:
            bundle = Path(staging) / "bundle"
            bundle.mkdir()
            generate(args.model, args.family, args.prompt, args.image, args.seed, key, payload, bundle / "marked.mp4")
            (bundle / "secret.key").write_bytes(key)
            (bundle / "message.bin").write_bytes(payload)
            if os.path.lexists(args.output):
                parser.error("The output path was created during generation")
            bundle.rename(args.output)
    else:
        payload = recover(args.model, args.family, args.video, key, args.device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(payload)


if __name__ == "__main__":
    main()
