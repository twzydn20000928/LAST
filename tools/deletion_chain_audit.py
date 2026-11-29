"""Compare blind-selected groups with original frame identities after extraction."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from last.models import file_hash
from last.temporal import attack_map


def window_support(name, mapping, chains, selected_groups):
    histogram = Counter()
    classified = Counter()
    for c in chains:
        start, group, length = c["start"], c["first_group"], c["length"]
        if length < 2 or start < 0 or start+4*length > len(mapping) or group < 0 or group+length > 16:
            raise ValueError(f"Invalid chain coordinates for {name}")
        for i in range(length):
            original = mapping[start+4*i:start+4*i+4]
            first = 1+4*(group+i)
            histogram[sum(first <= frame < first+4 for frame in original)] += 1
            if -1 in original:
                kind = "contains_inserted_frame"
            elif 0 in original:
                kind = "contains_initial_frame"
            else:
                groups = {(frame-1)//4 for frame in original}
                if len(groups) > 1:
                    kind = "spans_source_groups"
                elif group+i in groups:
                    kind = "intact_correct_identity"
                else:
                    kind = "intact_wrong_identity"
            classified[kind] += 1
    if sum(histogram.values()) != selected_groups:
        raise ValueError(f"Selected length disagrees for {name}")
    return histogram, classified


def collect(root, report, condition="drop"):
    routes = {}
    support = Counter()
    window_types = Counter()
    videos = []
    if "audited_observations" in report:
        matched = [s for s in report["audited_observations"]
                   if (s["family"], s["mode"], s["method"], s["condition"])
                   == ("hunyuan", "i2v", "last", condition)]
        samples = {condition: matched}
    else:
        samples = report["observations"]
    if isinstance(samples, dict):
        samples = samples[condition]
        ids = [s["video_id"] for s in samples]
        if sorted(ids) != sorted(report["sample_ids"]) or len(set(ids)) != len(ids):
            raise ValueError("Observations differ from the declared cohort")
    elif condition != "drop":
        raise ValueError("This report only contains deletion observations")
    for sample in samples:
        name = sample["video_id"]
        raw = (root / "hunyuan" / "i2v" / "last" / name / "attacks" / (condition+".json")).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sample["receipt_sha256"]:
            raise ValueError(f"Changed attack receipt for {name}")
        row = json.loads(raw)
        mapping = attack_map(name, condition)
        if (row["condition"] != condition or row["video_id"] != name or row["attack_map"] != mapping
                or row["correct_bits"] != sample["correct_bits"]):
            raise ValueError(f"Primary attack record differs for {name}")
        route = row["route"]
        arm = routes.setdefault(route, dict(videos=0, exact=0))
        arm["videos"] += 1
        arm["exact"] += int(row["correct_bits"] == 512)
        if route != "ccta":
            continue
        histogram, classified = window_support(name, mapping, row["chains"], row["groups"])
        support.update(histogram)
        if classified["intact_correct_identity"] != histogram[4]:
            raise ValueError(f"Window classification disagrees with frame support for {name}")
        window_types.update(classified)
        videos.append(dict(video_id=name, correct_bits=row["correct_bits"], support_histogram=histogram,
                           window_types=classified))
    return dict(routes=routes, selected_windows=sum(support.values()), support_histogram=support,
                window_types=window_types, videos=videos)


def single_video(summary_path, condition):
    summary = json.loads(summary_path.read_bytes())
    row = summary["results"].get(condition, {})
    if row.get("status") != "completed":
        raise ValueError(f"No completed {condition} extraction in this summary")
    directory = summary_path.parent
    received_hash = file_hash(directory / row["received_video"])
    prediction_bytes = (directory / row["prediction"]).read_bytes()
    if "prediction_sha256" in row and hashlib.sha256(prediction_bytes).hexdigest() != row["prediction_sha256"]:
        raise ValueError("Saved prediction differs from the completed extraction")
    prediction = json.loads(prediction_bytes)
    mapping = attack_map(summary["video_id"], condition, summary["map_seed"])
    if "attack_record" in row:
        record = json.loads((directory / row["attack_record"]).read_bytes())
        if (record["received_sha256"] != received_hash
                or record["condition"] != condition or record["video_id"] != summary["video_id"]
                or record["seed"] != summary["map_seed"] or record["received_to_source"] != mapping
                or record["removed_source_indices"] != sorted(set(range(65)) - set(mapping))):
            raise ValueError("Saved edit record differs from the received MP4 or requested frame map")
    if (received_hash != row["received_sha256"] or received_hash != prediction["video_sha256"]
            or row["frames"] != len(mapping) or prediction["frames"] != len(mapping)):
        raise ValueError("Received MP4, prediction and edit summary disagree")
    windows = {tuple(mapping[i:i + 4]) for i in range(len(mapping) - 3)}
    intact = sum(tuple(range(start, start + 4)) in windows for start in range(1, 65, 4))
    result = dict(video_id=summary["video_id"], condition=condition, map_seed=summary["map_seed"],
                  received_frames=len(mapping), intact_original_groups=intact,
                  total_original_groups=16, route=prediction["route"], received_sha256=received_hash)
    if prediction["route"] == "ccta":
        support, types = window_support(summary["video_id"], mapping, prediction["chains"], prediction["groups"])
        result.update(selected_windows=prediction["groups"], intact_correct_windows=support[4], window_types=types)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--summary", type=Path, help="One last.check_video summary with saved predictions and edited MP4s")
    inputs.add_argument("--report", type=Path)
    parser.add_argument("--root", type=Path, help="Primary run root for a cohort report")
    parser.add_argument("--condition", choices=("drop","clip","insert"), default="drop")
    args = parser.parse_args()
    if args.summary:
        if args.root:
            parser.error("--root is only used with --report")
        result = single_video(args.summary, args.condition)
    else:
        if args.root is None:
            parser.error("--report requires --root")
        report = args.report.read_bytes()
        result = collect(args.root, json.loads(report), args.condition)
        result["condition"] = args.condition
        result["report_sha256"] = hashlib.sha256(report).hexdigest()
    print(json.dumps(result, indent=2))
