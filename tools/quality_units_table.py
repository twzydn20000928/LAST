"""Recount dimension and category means from exported official scoring units."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from last.data import validate
from last.quality_report import aggregate, CATEGORIES


def recount(manifest_path, paths, primary=None, fidelity=None):
    manifest = json.loads(manifest_path.read_bytes())
    validate(manifest)
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    clean = {}
    if primary is not None:
        from last.robustness_table import verify_observations
        for path in ([primary] if isinstance(primary, Path) else primary):
            report = json.loads(path.read_bytes())
            if report.get("artifact_verification") is not True or report.get("manifest_sha256") != manifest_digest:
                raise ValueError("Primary report must be audited against the same manifest")
            verify_observations(report)
            for row in report["audited_observations"]:
                if row["condition"] == "clean":
                    key = (row["family"], row["mode"], row["method"], row["video_id"])
                    if key in clean:
                        raise ValueError(f"Duplicate clean primary observation: {key}")
                    clean[key] = row["video_sha256"]
    if fidelity is not None:
        if primary is not None:
            raise ValueError("Choose one source of MP4 fingerprints")
        report = json.loads(fidelity.read_bytes())
        if report["manifest_sha256"] != manifest_digest or report["method"] != "last":
            raise ValueError("Expected a LAST fidelity report from the same manifest")
        for row in report["observations"]["last"]:
            for method, field in (("last", "marked_sha256"), ("reference", "reference_sha256")):
                key = (report["family"], report["mode"], method, row["video_id"])
                if key in clean:
                    raise ValueError(f"Duplicate fidelity observation: {key}")
                clean[key] = row[field]
    dimensions = {}
    pipeline = None
    for path in paths:
        record = json.loads(path.read_bytes())
        identity = record["family"], record["mode"], record["method"]
        if pipeline is None:
            pipeline = identity
        name = record["dimension"]
        if identity != pipeline or record["manifest_sha256"] != manifest_digest or name in dimensions:
            raise ValueError("Expected one pipeline, one manifest and distinct dimensions")
        samples = [s for s in manifest["samples"] if s["dimension"] == name]
        if not samples:
            raise ValueError(f"Unknown dimension: {name}")
        expected = {}
        for s in samples:
            unit = s["prompt"] if name == "Diversity" else s["id"]
            expected.setdefault(unit, []).append(s["id"])
        observed = [tuple(v["video_id"] for v in unit["videos"]) for unit in record["units"]]
        if sorted(observed) != sorted(tuple(ids) for ids in expected.values()):
            raise ValueError(f"Missing or incorrectly grouped observations: {name}")
        if primary is not None or fidelity is not None:
            for unit in record["units"]:
                for video in unit["videos"]:
                    key = (*identity, video["video_id"])
                    if key not in clean or clean[key] != video["mp4_sha256"]:
                        raise ValueError(f"Quality video differs from the recorded MP4: {key}")
        values = [u["score"] for u in record["units"]]
        valid = [x for x in values if 0 <= x <= 1]
        if len(valid) + values.count(-1) != len(values):
            raise ValueError(f"Invalid official score: {name}")
        value = mean(valid) if valid else None
        if (len(valid) != record["valid_units"] or len(values) != record["expected_units"]
                or values.count(-1) != record["not_applicable_units"]
                or (value is None) != (record["mean"] is None)
                or (value is not None and not math.isclose(value, record["mean"], abs_tol=1e-12))):
            raise ValueError(f"Unit recount disagrees with exported summary: {name}")
        dimensions[name] = dict(status="completed", mean=value, valid_units=len(valid),
                                expected_units=len(values), not_applicable_units=values.count(-1),
                                full_dimension_inputs=True)
    complete = set(dimensions) == {name for names in CATEGORIES.values() for name in names}
    if pipeline is None:
        raise ValueError("At least one dimension report is required")
    family, mode, method = pipeline
    return dict(pipeline=pipeline, family=family, mode=mode, method=method,
                **aggregate(dimensions, complete))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/primary_manifest.json"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fidelity", type=Path, help="Verify marked and unmarked videos against LAST fidelity records")
    source.add_argument("--primary", type=Path, action="append",
                        help="Verify scored MP4s against audited clean observations; repeat for disjoint reports")
    parser.add_argument("units", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(recount(args.manifest, args.units, args.primary, args.fidelity), indent=2, allow_nan=False))
