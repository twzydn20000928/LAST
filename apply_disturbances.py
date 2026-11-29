"""Apply one of the paper's spatial or temporal attacks to a 65-frame MP4."""
import argparse
from pathlib import Path

from utils.stress_conditions import STRESS_CONDITIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--attack", required=True, choices=("noise", "compression", "blur", "drop", "insert", "clip", *STRESS_CONDITIONS))
    parser.add_argument("--video-id", default="example")
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--donor", type=Path, help="Unmarked 512 x 512 MP4 for natural30")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a new output file")
    if (args.attack == "natural30") != bool(args.donor):
        parser.error("Use --donor with natural30")
    from utils.attacks import attacked
    from utils.stress import edit
    from utils.video import export_mp4, load_mp4
    frames = load_mp4(args.video)
    if len(frames) != 65 or any(frame.size != (512, 512) for frame in frames):
        parser.error("Expected a 65-frame 512 x 512 input video")
    if args.attack in STRESS_CONDITIONS:
        donor = load_mp4(args.donor) if args.donor else None
        frames, _ = edit(frames, args.attack, args.video_id, args.seed, donor)
    else:
        seed = args.seed if args.attack in ("drop", "insert", "clip") else 0
        frames, _ = attacked(frames, args.attack, args.video_id, seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_mp4(frames, args.output, crf=28 if args.attack in ("compression", "drop30_crf28") else 18,
               demo_codec_threads=args.video_id == "sailboat-demo-v1")
    print(f"{args.attack}: {len(frames)} frames saved to {args.output}")


if __name__ == "__main__":
    main()
