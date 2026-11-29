"""Report bit accuracy and exact recovery for two 64-byte messages."""
import argparse
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected", type=Path)
    parser.add_argument("prediction", type=Path)
    args = parser.parse_args()
    original, decoded = args.expected.read_bytes(), args.prediction.read_bytes()
    if len(original) != 64 or len(decoded) != 64:
        parser.error("Both files must contain 64 bytes")
    correct = 512 - sum((x ^ y).bit_count() for x, y in zip(original, decoded))
    print(f"{correct}/512 bits ({correct / 512:.2%}); exact recovery: {decoded == original}")
