"""Check the complete release manifest before loading trusted model files."""

import hashlib
import json
from pathlib import Path

INDOOR = frozenset(
    ("arbiter.joblib", "encoder.pth.tar", "global_teacher.joblib", "regional_teacher.joblib")
)
OUTDOOR = frozenset(("alternate_head.pt", "encoder.pt", "selectors.joblib"))


def verify_weights(folder, *, outdoor=False):
    folder = Path(folder)
    expected = OUTDOOR if outdoor else INDOOR
    manifest = json.loads((folder / "manifest.json").read_text())
    if not isinstance(manifest, dict) or set(manifest) != expected:
        raise ValueError(f"Expected exactly these model files in the manifest: {sorted(expected)}")
    for name, entry in manifest.items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {name}. Extract the trusted weights archive at the project root."
            )
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Weight size mismatch: {name}")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(2**20), b""):
                h.update(chunk)
        if h.hexdigest() != entry["sha256"]:
            raise ValueError(f"Weight checksum mismatch: {name}")
    return manifest
