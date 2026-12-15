"""Record local trusted artifacts for release. Never regenerate on download."""

import json
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "weights"
    for folder in (root, root / "outdoor"):
        rows = {
            p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(folder.iterdir())
            if p.suffix in (".joblib", ".tar", ".pt")
        }
        (folder / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
