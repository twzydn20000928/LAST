"""List fully supplied Table 1 dimensions with no full evaluator receipt."""
import argparse
import json
from pathlib import Path

from last.clean_table import scored_dimensions


def pending(inventory, scores):
    reports = {}
    for score in scores:
        key = score["family"], score["mode"], score["method"]
        if key in reports:
            raise ValueError(f"Duplicate quality report for {key}")
        reports[key] = score["dimensions"]

    rows = []
    for arm in inventory["pipelines"]:
        key = arm["family"], arm["mode"], arm["method"]
        dimensions = reports.pop(key, {})
        for name, coverage in arm["dimensions"].items():
            if coverage["available"] != coverage["expected"]:
                continue
            entry = dimensions.get(name, {})
            if entry.get("status") == "completed" and entry.get("full_dimension_inputs") is not False:
                # Diversity has three scored prompt groups across 60 input videos.
                expected_units = 3 if name == "Diversity" else coverage["expected"]
                if entry["expected_units"] == expected_units:
                    scored_dimensions({name: entry})
                    continue
            rows.append((*key, name, coverage["available"]))
    if reports:
        raise ValueError(f"Quality reports outside the input inventory: {list(reports)}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    rows = pending(json.loads(args.inventory.read_bytes()),
                   [json.loads(p.read_bytes()) for p in args.scores])
    print("| Backbone | Mode | Method | Dimension awaiting a score | Input videos |")
    print("|---|---|---|---|---:|")
    for family, mode, method, dimension, count in rows:
        print(f"| {family} | {mode} | {method} | {dimension} | {count} |")
