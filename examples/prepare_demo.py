"""Create the key and expected 64-byte payload for the bundled public demo."""
import hashlib
from pathlib import Path


if __name__ == "__main__":
    output = Path("outputs/demo")
    output.mkdir(parents=True, exist_ok=False)
    label = b"LAST public reader demonstration v1"
    (output / "demo.key").write_bytes(hashlib.sha256(label).digest())
    (output / "expected.bin").write_bytes(label.ljust(64, bytes(1)))
