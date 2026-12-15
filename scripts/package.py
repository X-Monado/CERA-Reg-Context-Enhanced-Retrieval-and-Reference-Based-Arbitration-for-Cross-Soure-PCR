"""Build deterministic source, inference and optional training archives from a reviewed checkout."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cera_reg import __version__
from cera_reg.assets import verify_weights

VERSION = "v" + __version__
MAP = Path("provenance/source_map.json")
KERNEL = Path("geotransformer/modules/kpconv/dispositions/k_015_center_3D.ply")
FILES = (
    ".gitignore",
    "README.md",
    "LICENSE",
    "RELEASE.md",
    "environment.yml",
    "requirements.txt",
    "setup.py",
    "data/DATASETS.md",
    "weights/WEIGHTS.md",
    "weights/manifest.json",
    "weights/outdoor/manifest.json",
)
TYPES = {
    "cera_reg": {".py"},
    "geotransformer": {".py", ".cu", ".h", ".hpp", ".cpp"},
    "scripts": {".sh", ".py"},
    "configs": {".json"},
    "results": {".csv", ".md"},
    "tests": {".py"},
}


def checked(path):
    """Never dereference links or include paths outside the checkout."""
    path = ROOT / path
    if not path.is_file() or path.resolve() != path or ROOT not in path.parents:
        raise ValueError(f"Invalid archive member {path}")
    return path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def source_files():
    files = [Path(n) for n in FILES] + [KERNEL]
    for folder, suffixes in TYPES.items():
        for f in (ROOT / folder).rglob("*"):
            rel = f.relative_to(ROOT)
            if f.suffix in suffixes and not any(
                s.startswith(".") or s == "__pycache__" for s in rel.parts
            ):
                files.append(rel)
    for d in (
        "3DCSR/kinect_lidar",
        "3DCSR/kinect_sfm",
        "Cross3DReg/metadata",
        "Cross3DReg/sequences",
        "3DMatch/data/train",
        "3DMatch/data/test",
        "3DMatch/metadata",
        "scorer_training",
    ):
        files.append(Path("data") / d / ".gitkeep")
    for rel in files:
        if checked(rel).stat().st_size > 2 * 1024**2:
            raise ValueError(f"Oversized source member {rel}")
    return sorted(files)


def weight_files():
    files = []
    for rel in (Path("weights"), Path("weights/outdoor")):
        manifest = checked(rel / "manifest.json")
        for name in json.loads(manifest.read_text()):
            if Path(name).name != name:
                raise ValueError("Invalid weight filename")
            checked(rel / name)
            files.append(rel / name)
        verify_weights(ROOT / rel, outdoor=rel.name == "outdoor")
    return sorted(files)


def training_files():
    rel = Path("data/scorer_training/manifest.json")
    doc = json.loads(checked(rel).read_text())
    if doc["dataset"] != "3DMatch" or doc["split"] != "train":
        raise ValueError("Unexpected training split")
    files = [rel]
    for i, row in enumerate(doc["observations"]):
        if row["file"] != f"{i:03d}.npz":
            raise ValueError("Unexpected training evidence name or order")
        item = rel.parent / row["file"]
        if digest(checked(item)) != row["sha256"]:
            raise ValueError(f"Training checksum mismatch for {item}")
        files.append(item)
    if len(files) != 81:
        raise ValueError("Expected exactly 80 verified training packs")
    return sorted(files)


def write_archive(path, files):
    # Normalized times, file modes and ownership make identical inputs reproducible.
    with path.open("wb") as raw, gzip.GzipFile(
        filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5
    ) as gz:
        with tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as tar:
            for rel in files:
                f = checked(rel)
                item = tarfile.TarInfo(rel.as_posix())
                item.size = f.stat().st_size
                item.mode = 0o755 if rel.suffix == ".sh" else 0o644
                with f.open("rb") as stream:
                    tar.addfile(item, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Also package the seven inference assets")
    parser.add_argument(
        "--training", action="store_true", help="Separately package the optional training data"
    )
    parser.add_argument("--dest", type=Path, default=ROOT / "artifacts" / VERSION)
    args = parser.parse_args()
    source = source_files()
    mapping = dict(
        version=__version__, files=[dict(file=p.as_posix(), sha256=digest(checked(p))) for p in source]
    )
    groups = {"source": sorted(source + [MAP])}
    if args.weights:
        groups["weights"] = weight_files()
    if args.training:
        groups["scorer-training"] = training_files()
    dest = args.dest
    dest.mkdir(exist_ok=True, parents=True)
    if (ROOT / MAP.parent).is_symlink() or (ROOT / MAP).is_symlink():
        raise ValueError("Invalid provenance location")
    (ROOT / MAP.parent).mkdir(exist_ok=True)
    (ROOT / MAP).write_text(json.dumps(mapping, indent=2) + "\n")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        sums = []
        for kind, members in groups.items():
            archive = Path(tmp) / f"CERA-Reg-{VERSION}-{kind}.tar.gz"
            write_archive(archive, members)
            sums.append(f"{digest(archive)}  {archive.name}")
            print(archive.name, len(members), archive.stat().st_size)
        (Path(tmp) / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        for p in Path(tmp).iterdir():
            p.replace(dest / p.name)


if __name__ == "__main__":
    main()
