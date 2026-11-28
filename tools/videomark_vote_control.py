"""Compare audited VideoMark predictions with the upstream all-abstain vote on CPU."""
import argparse
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from Levenshtein import distance


def digest(data):
    return hashlib.sha256(data).hexdigest()


def audit(report, root, retries):
    counts = {}
    checked = 0
    for video in report["sample_ids"]:
        rows = [row for row in report["audited_observations"] if row["video_id"] == video]
        if len(rows) != 7 or len({row["condition"] for row in rows}) != 7:
            raise ValueError(f"Expected seven completed conditions for {video}")
        first = rows[0]
        run = root / first["family"] / first["mode"] / "videomark" / video
        state = (run / "maintained_private.pkl").read_bytes()
        state_digest = digest(state)
        truth = (run / "message.bin").read_bytes()
        if len(truth) != 64:
            raise ValueError(f"Unexpected payload length for {video}")
        # Load only trusted native state created by your own acquisition.
        candidates = np.stack(pickle.loads(state)["watermark_messages"]).transpose(0, 2, 1, 3, 4).reshape(-1, 512)
        distances = [distance(np.ones(512, dtype=np.uint8), msg) for msg in candidates]
        neutral = np.packbits(candidates[np.argmin(distances)]).tobytes()
        for row in rows:
            condition = row["condition"]
            folder = retries.get((video, condition), run / "attacks")
            score_bytes = (folder / (condition + ".json")).read_bytes()
            score = json.loads(score_bytes)
            reader = folder / (condition + "-extract")
            receipt = (reader / "receipt.json").read_bytes()
            extraction = json.loads(receipt)
            pred = (reader / "decoded.bin").read_bytes()
            if (row["method"] != "videomark" or row["status"] != "completed"
                    or digest(score_bytes) != row["receipt_sha256"]
                    or digest(receipt) != score["extraction_receipt_sha256"]
                    or state_digest != extraction["state_sha256"] or len(pred) != 64
                    or extraction.get("decoded_sha256", digest(pred)) != digest(pred)):
                raise ValueError(f"Input differs from audited {video}/{condition}")
            correct = 512 - sum((a ^ b).bit_count() for a, b in zip(truth, pred))
            if correct != row["correct_bits"]:
                raise ValueError(f"Score mismatch for {video}/{condition}")
            tally = counts.setdefault(condition, Counter())
            tally["videos"] += 1
            tally["matching_predictions"] += int(pred == neutral)
            tally["exact_messages"] += int(pred == truth)
            checked += 1
    return dict(videos=len(report["sample_ids"]), predictions=checked, conditions=counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--root", required=True, type=Path, help="Primary run root containing your own trusted registration states")
    p.add_argument("--retry", nargs=3, action="append", default=[], metavar=("VIDEO", "CONDITION", "DIRECTORY"))
    a = p.parse_args()
    print(json.dumps(audit(json.loads(a.report.read_bytes()), a.root,
                           {(v, c): Path(d) for v, c, d in a.retry}), indent=2))
