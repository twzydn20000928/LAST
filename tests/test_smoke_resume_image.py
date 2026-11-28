import hashlib
import json
import sys

import pytest

from last import smoke


def test_writer_only_receipt_does_not_satisfy_clean_evaluation(tmp_path, monkeypatch):
    case = tmp_path / "case.json"
    case.write_text('{"prompt":"Example"}')
    video = tmp_path / "marked.mp4"
    video.write_bytes(b"marked")
    receipt = dict(status="generated", marked_only=True, rows=[], family="hunyuan", mode="t2v",
                   case_sha256=hashlib.sha256(case.read_bytes()).hexdigest(),
                   marked_sha256=hashlib.sha256(video.read_bytes()).hexdigest())
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    args = ["last.smoke", "--case", str(case), "--output", str(tmp_path), "--family", "hunyuan",
            "--mode", "t2v", "--model-dir", str(tmp_path), "--marked-only"]
    monkeypatch.setattr(sys, "argv", args + ["--write-only"])
    smoke.main()
    assert not (tmp_path / "prediction.npy").exists()
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="no clean prediction"):
        smoke.main()


def test_completed_image_run_detects_same_path_new_contents(tmp_path, monkeypatch):
    image = tmp_path / "condition.png"
    image.write_bytes(b"original conditioning bytes")
    case = tmp_path / "case.json"
    case.write_text(json.dumps({"image": str(image)}))
    run = tmp_path / "run"
    run.mkdir()
    receipt = dict(status="completed", family="hunyuan", mode="i2v",
                   case_sha256=hashlib.sha256(case.read_bytes()).hexdigest(),
                   conditioning_image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())
    (run / "marked.mp4").write_bytes(b"marked")
    (run / "reference.mp4").write_bytes(b"reference")
    receipt["marked_sha256"] = hashlib.sha256(b"marked").hexdigest()
    (run / "receipt.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(sys, "argv", ["last.smoke", "--case", str(case), "--output", str(run),
                                      "--family", "hunyuan", "--mode", "i2v", "--model-dir", str(tmp_path)])
    smoke.main()
    image.write_bytes(b"replacement conditioning bytes")
    with pytest.raises(ValueError, match="Conditioning image differs"):
        smoke.main()

    image.write_bytes(b"original conditioning bytes")
    (run / "marked.mp4").write_bytes(b"changed")
    with pytest.raises(ValueError, match="unverified marked.mp4"):
        smoke.main()
    (run / "marked.mp4").write_bytes(b"marked")
    (run / "reference.mp4").unlink()
    with pytest.raises(ValueError, match="missing reference.mp4"):
        smoke.main()
