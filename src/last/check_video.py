"""Evaluate primary and supplementary attacks on a standalone marked MP4 without a generation run."""
import argparse
import hashlib
import hmac
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .models import file_hash
from .report import CONDITIONS
from .stress_conditions import STRESS_CONDITIONS


def run_module(module, *args, capture=False):
    return subprocess.run(
        [sys.executable, "-m", "last." + module, *map(str, args)],
        check=True, text=True, stdout=subprocess.PIPE if capture else None,
    )


def render_attack_table(summary):
    lines = [
        "| Condition | Status | Received frames | Correct bits | Bit accuracy | Exact message | BCH decoding | Files | Elapsed (s) |",
        "|---|---|---:|---:|---:|---|---|---|---:|",
    ]
    if "method" in summary:
        lines[:0] = [f"Watermark reader: {summary['method'].upper()}", ""]
    for condition in summary["requested"]:
        row = summary["results"].get(condition, {})
        status = row.get("status", "pending")
        bits = accuracy = exact = "—"
        if status == "failed":
            status = f"failed ({row['stage']}, exit {row['exit_code']})"
        elif status == "completed" and "correct_bits" in row:
            bits = f"{row['correct_bits']}/{row['total_bits']}"
            accuracy = f"{row['bit_accuracy']:.2%}"
            exact = "yes" if row["exact_message"] else "no"
        elif status == "completed":
            status = "extracted, unscored"
        decoding = {True: "succeeded", False: "failed"}.get(row.get("bch_success"), "—")
        files = []
        if row.get("received_video"):
            files.append(f"[MP4]({row['received_video']})")
        elif condition == "clean" and row.get("prediction"):
            files.append("input MP4")
        if row.get("prediction"):
            files.append(f"[prediction]({row['prediction']})")
        if row.get("attack_record"):
            files.append(f"[edit record]({row['attack_record']})")
        elapsed = f"{row['elapsed_seconds']:.2f}" if "elapsed_seconds" in row else "—"
        lines.append(f"| {condition} | {status} | {row.get('frames', '—')} | {bits} | {accuracy} | {exact} | {decoding} | {', '.join(files) or '—'} | {elapsed} |")
    raw_scores = [(name, summary["results"].get(name, {})) for name in summary["requested"]]
    raw_scores = [(name, row) for name, row in raw_scores if "raw_information_correct" in row]
    if raw_scores:
        lines.extend(["", "| Condition | Correct before BCH | Correct after BCH | Changed information bits |",
                      "|---|---:|---:|---:|"])
        for name, row in raw_scores:
            lines.append(f"| {name} | {row['raw_information_correct']}/{row['total_bits']} | "
                         f"{row['correct_bits']}/{row['total_bits']} | {row['changed_information_bits']} |")
    return "\n".join(lines) + "\n"


def save_progress(output, summary):
    for name, content in (("summary.json", json.dumps(summary, indent=2) + "\n"),
                          ("summary.md", render_attack_table(summary))):
        target = output / name
        temporary = target.with_suffix(".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--message", type=Path, help="Optional original 64 bytes for scoring after blind extraction")
    parser.add_argument("--method", choices=["last", "lfg"],
                        help="Watermark reader (default LAST, or the previous reader on retry)")
    parser.add_argument("--family", choices=["hunyuan", "wan22"], required=True)
    parser.add_argument("--progress", action="store_true", help="Report candidate windows on stderr")
    parser.add_argument("--include-pre-bch", action="store_true", help="Save the information-bit decisions before error correction")
    parser.add_argument("--device", choices=["cuda", "cpu"], help="Extraction device (defaults to the previous device on retry, otherwise cuda)")
    parser.add_argument("--memory-fraction", type=float,
                        help="PyTorch CUDA allocator limit as a fraction of total GPU memory (default 0.20)")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--map-seed", type=int, choices=range(5))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--retry-from", type=Path, help="Run unfinished conditions from a previous summary in a new directory")
    selection.add_argument("--table15", action="store_true",
                           help="Run all eight supplementary attacks at one map seed; requires --donor-reference")
    selection.add_argument("--condition", choices=[*CONDITIONS, *STRESS_CONDITIONS], action="append",
                        help="Repeat to select edits; defaults to the seven primary conditions")
    parser.add_argument("--output", type=Path, required=True, help="New private output directory")
    parser.add_argument("--demo-codec-threads", action="store_true",
                        help="Use the public demo encoder settings (16 x264 threads, 2 lookahead threads)")
    parser.add_argument("--donor-reference", type=Path, help="Unmarked same-resolution video for natural30")
    args = parser.parse_args()
    key = args.key.read_bytes()
    if len(key) != 32:
        parser.error("Expected a 32-byte key")
    if args.message is not None and args.message.stat().st_size != 64:
        parser.error("Expected a 64-byte message for scoring")
    source_hash = file_hash(args.video)
    retry_tag = hmac.digest(key, b"LAST single-video retry v1" + bytes.fromhex(source_hash), "sha256").hex()
    scoring_tag = None
    if args.message is not None:
        scoring_tag = hmac.digest(key, b"LAST scoring payload v1" + bytes.fromhex(source_hash)
                                  + args.message.read_bytes(), "sha256").hex()
    conditions = list(STRESS_CONDITIONS) if args.table15 else list(dict.fromkeys(args.condition or CONDITIONS))
    if args.retry_from:
        parent_bytes = args.retry_from.read_bytes()
        previous = json.loads(parent_bytes)
        args.include_pre_bch = args.include_pre_bch or previous.get("include_pre_bch", False)
        if (previous["source_sha256"], previous["video_id"], previous["family"]) != (
                source_hash, args.video_id, args.family):
            parser.error("Retry requires the same source MP4, video ID and model family")
        if "retry_key_tag" in previous and not hmac.compare_digest(previous["retry_key_tag"], retry_tag):
            parser.error("Retry key differs from the original extraction key")
        if "scoring_payload_tag" in previous and previous["scoring_payload_tag"] != scoring_tag:
            parser.error("Retry requires the same scoring message or the same unscored mode")
        if args.map_seed is not None and args.map_seed != previous["map_seed"]:
            parser.error("Retry must use the previous map seed")
        previous_method = previous.get("method", "last")
        if args.method is not None and args.method != previous_method:
            parser.error("Retry requires the original watermark reader")
        args.method = previous_method
        if args.device is None:
            args.device = previous.get("device")
        if args.memory_fraction is None:
            args.memory_fraction = previous.get("memory_fraction")
        args.map_seed = previous["map_seed"]
        prior_threads = previous.get("demo_codec_threads")
        if prior_threads is False and args.demo_codec_threads:
            parser.error("Retry must use the previous codec settings")
        if prior_threads is not None:
            args.demo_codec_threads = prior_threads
        conditions = [c for c in previous["requested"]
                      if previous["results"].get(c, {}).get("status") != "completed"]
        if not conditions:
            parser.error("All requested conditions already completed")
        if any(c not in (*CONDITIONS, *STRESS_CONDITIONS) for c in conditions):
            parser.error("Unknown condition in retry summary")
        if "natural30" in previous["requested"] and "natural30" not in conditions:
            # The completed insertion stays in the original directory.
            args.donor_reference = None
    if args.method is None:
        args.method = "last"
    if args.device is None:
        args.device = "cuda"
    if args.map_seed is None:
        args.map_seed = 0
    if ("natural30" in conditions) != (args.donor_reference is not None):
        parser.error("Select natural30 together with --donor-reference")
    donor_hash = file_hash(args.donor_reference) if args.donor_reference else None
    if donor_hash == source_hash:
        parser.error("natural30 requires a separate unmarked donor; source and donor MP4s are identical")
    if donor_hash and args.retry_from and previous.get("donor_sha256", donor_hash) != donor_hash:
        parser.error("Retry donor differs from the original natural30 donor")
    if args.memory_fraction is None:
        args.memory_fraction = 0.20
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be greater than 0 and at most 1")
    os.umask(0o077)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(video_id=args.video_id, method=args.method, family=args.family, device=args.device, memory_fraction=args.memory_fraction,
                   demo_codec_threads=args.demo_codec_threads, map_seed=args.map_seed,
                   source_sha256=source_hash, retry_key_tag=retry_tag, scoring_payload_tag=scoring_tag,
                   requested=conditions, results={})
    if donor_hash:
        summary["donor_sha256"] = donor_hash
    if args.include_pre_bch:
        summary["include_pre_bch"] = True
    if args.retry_from:
        summary["parent_summary_sha256"] = hashlib.sha256(parent_bytes).hexdigest()
    save_progress(args.output, summary)
    for condition in conditions:
        row = summary["results"][condition] = {}
        started = time.perf_counter()
        try:
            received = args.video
            if condition in STRESS_CONDITIONS:
                directory = args.output / condition
                run_module("stress", "--video", args.video, "--video-id", args.video_id,
                           "--attack", condition, "--seed", args.map_seed, "--output", directory,
                           *(["--donor-reference", args.donor_reference] if condition == "natural30" else []),
                           *(["--demo-codec-threads"] if args.demo_codec_threads else []))
                received = directory / "received.mp4"
                row["attack_record"] = (directory / "attack.json").relative_to(args.output).as_posix()
            elif condition != "clean":
                received = args.output / (condition + ".mp4")
                run_module("attack_video", "--video", args.video, "--video-id", args.video_id,
                           "--condition", condition, "--map-seed", args.map_seed, "--output", received, "--record-edit",
                           *(["--demo-codec-threads"] if args.demo_codec_threads else []))
                row["attack_record"] = received.with_suffix(".attack.json").name
            if condition != "clean":
                row["received_video"] = received.relative_to(args.output).as_posix()
            prediction = args.output / (condition + "-prediction.json")
            run_module("extract", "--method", args.method, "--video", received, "--key", args.key, "--family", args.family,
                       "--model-dir", args.model_dir, "--device", args.device, "--output", prediction,
                       "--memory-fraction", args.memory_fraction, *(["--progress"] if args.progress else []),
                       *(["--include-pre-bch"] if args.include_pre_bch else []))
            raw_prediction = prediction.read_bytes()
            receipt = json.loads(raw_prediction)
            row.update(frames=receipt["frames"], received_sha256=receipt["video_sha256"],
                       prediction=prediction.name, prediction_sha256=hashlib.sha256(raw_prediction).hexdigest())
            if "bch_success" in receipt:
                row["bch_success"] = receipt["bch_success"]
            if args.message is not None:
                score = run_module("score_message", "--message", args.message,
                                   "--prediction", prediction, capture=True)
                row.update(json.loads(score.stdout))
            row["status"] = "completed"
        except subprocess.CalledProcessError as exc:
            row.update(status="failed", stage=exc.cmd[2], exit_code=exc.returncode)
        row["elapsed_seconds"] = time.perf_counter() - started
        save_progress(args.output, summary)
        print(condition, json.dumps(row), flush=True)
    if any(row["status"] == "failed" for row in summary["results"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
