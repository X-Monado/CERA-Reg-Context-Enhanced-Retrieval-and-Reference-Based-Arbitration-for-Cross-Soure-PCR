"""Create separate portable source and trusted model archives, without local datasets."""

from pathlib import Path
from hashlib import sha256
import json
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    dest = ROOT / "artifacts"
    dest.mkdir(exist_ok=True)
    sources = [
        ROOT / n
        for n in (
            ".gitignore",
            "README.md",
            "LICENSE",
            "RELEASE.md",
            "environment.yml",
            "requirements.txt",
            "setup.py",
            "data/DATASETS.md",
            "weights/WEIGHTS.md",
            "provenance/source_map.json",
        )
    ]
    assets = []
    for d in ("cera_reg", "geotransformer", "configs", "scripts", "results"):
        for p in (ROOT / d).rglob("*"):
            if p.is_file() and p.suffix in (".py", ".cpp", ".cu", ".h", ".hpp", ".json", ".csv", ".md", ".sh"):
                sources.append(p)
    sources.append(ROOT / "geotransformer/modules/kpconv/dispositions/k_015_center_3D.ply")
    sources.extend((ROOT / "data").rglob(".gitkeep"))
    for folder in ("weights", "weights/outdoor", "data/scorer_training"):
        p = ROOT / folder / "manifest.json"
        meta = json.loads(p.read_text())
        if folder.startswith("weights"):
            sources.append(p)
            items = [(k, v["sha256"]) for k, v in meta.items()]
        else:
            assets.append(p)
            items = [(r["file"], r["sha256"]) for r in meta["observations"]]
        for name, expected in items:
            f = p.parent / name
            if sha256(f.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {f.name}")
            assets.append(f)
    checks = []
    for kind, paths in [("source", sources), ("assets", assets)]:
        file = dest / f"CERA-Reg-v2.5.0-{kind}.tar.gz"
        with tarfile.open(file, "w:gz", compresslevel=5) as archive:
            for p in sorted(set(paths)):
                if p.is_symlink() or ROOT not in p.resolve().parents or not p.is_file():
                    raise ValueError(f"Invalid release path {p}")
                archive.add(p, arcname=str(p.relative_to(ROOT)), recursive=False)
        checks.append(f"{sha256(file.read_bytes()).hexdigest()}  {file.name}")
        print(file.name, len(set(paths)), file.stat().st_size)
    (dest / "SHA256SUMS").write_text("\n".join(checks) + "\n")


if __name__ == "__main__":
    main()
