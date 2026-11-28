"""Apply one primary attack to a standalone 65-frame marked MP4 on CPU."""
import argparse
import json
import os
import tempfile
from pathlib import Path

from .attacks import attacked
from .models import file_hash
from .report import CONDITIONS
from .video import export_mp4, load_mp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition", choices=[c for c in CONDITIONS if c != "clean"], required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--map-seed", type=int, choices=range(5), default=0)
    parser.add_argument("--record-edit", action="store_true",
                        help="Save the applied frame correspondence beside the MP4 as .attack.json")
    parser.add_argument("--demo-codec-threads", action="store_true",
                        help="Use the public demo encoder settings (16 x264 threads, 2 lookahead threads)")
    args = parser.parse_args()
    if os.path.lexists(args.output):
        parser.error(f"Choose a new output file: {args.output}")
    receipt = args.output.with_suffix(".attack.json")
    if args.record_edit and (receipt == args.output or os.path.lexists(receipt)):
        parser.error(f"Choose a new attack record path: {receipt}")
    frames = load_mp4(args.video)
    if len(frames) != 65 or any(frame.size != (512, 512) for frame in frames):
        parser.error("The primary attack protocol expects 65 frames at 512 x 512")
    seed = args.map_seed if args.condition in ("drop", "insert", "clip") else 0
    edited, mapping = attacked(frames, args.condition, args.video_id, seed=seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        encoded = Path(tmp) / "edited.mp4"
        export_mp4(edited, encoded, crf=28 if args.condition == "compression" else 18,
                   demo_codec_threads=args.demo_codec_threads)
        os.link(encoded, args.output)
        if args.record_edit:
            indices = mapping if mapping is not None else list(range(len(frames)))
            record = dict(video_id=args.video_id, condition=args.condition, seed=seed,
                          received_sha256=file_hash(encoded), received_to_source=indices,
                          removed_source_indices=sorted(set(range(len(frames))) - set(indices)))
            temp_record = Path(tmp) / "record.json"
            temp_record.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            os.link(temp_record, receipt)
    print(f"{args.condition}: {len(frames)} -> {len(edited)} frames, saved to {args.output}")


if __name__ == "__main__":
    main()
