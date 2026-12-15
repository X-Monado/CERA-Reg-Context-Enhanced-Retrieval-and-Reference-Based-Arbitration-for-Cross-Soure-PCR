"""Record local trusted artifacts for release. Never regenerate on download."""

import sys
import json
import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1] / "weights"
    sys.path.insert(0, str(root.parent))
    from cera_reg.assets import INDOOR, OUTDOOR

    prepared = {}
    for folder, required in ((root, INDOOR), (root / "outdoor", OUTDOOR)):
        if not all((folder / name).is_file() for name in required):
            raise FileNotFoundError(f"Incomplete weights under {folder}. No manifests were changed.")
        rows = {
            p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(folder.iterdir())
            if p.name in required
        }
        prepared[folder / "manifest.json"] = json.dumps(rows, indent=2) + "\n"
    for path, content in prepared.items():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)


if __name__ == "__main__":
    main()
