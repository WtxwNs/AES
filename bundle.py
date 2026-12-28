import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from audit import check, load


def artifacts():
    for name in ("README.md", "README.zh-CN.md", "GUIDE.md", "GUIDE.zh-CN.md", "RESULTS.md", "LICENSE",
                 "requirements.txt", "requirements-local.txt",
                 "build.py", "audit.py", "compare.py", "study.py", "suite.py", "five.py", "studies.json", "bundle.py",
                 "confirm.py", "frequency.py", "requirements-west.txt", "local.cmd", ".gitignore"):
        yield Path(name)
    for folder in ("driftlab", "tests", "reference"):
        for path in sorted(Path(folder).iterdir()):
            if path.suffix in (".py", ".cpp"):
                yield path
    runs = load(Path("results/audit.json"))["files"]
    check(set(runs) == {p.name for p in Path("runs").iterdir() if p.is_dir()}, "请先完整核验实验结果")
    for name in runs:
        for item in ("manifest.json", "curve.jsonl", "summary.json"):
            yield Path("runs")/name/item
    for path in sorted(Path("results").rglob("*")):
        if path.suffix in (".json", ".csv", ".npz"):
            yield path


def pack(destination):
    index = {}
    with ZipFile(destination, mode="w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for path in artifacts():
            name = path.as_posix()
            data = path.read_bytes()
            check(name not in index, name)
            check(data and not path.is_symlink(), path)
            index[name] = hashlib.sha256(data).hexdigest()
            archive.writestr(name, data)
        archive.writestr("SHA256.json", json.dumps(index, ensure_ascii=False, indent=2).encode("utf-8"))


def verify(destination):
    with ZipFile(destination) as archive:
        expected = json.loads(archive.read("SHA256.json"))
        check(len(archive.namelist()) == len(expected)+1, destination)
        check(set(expected) == {p.as_posix() for p in artifacts()}, destination)
        for name, h in expected.items():
            check(hashlib.sha256(archive.read(name)).hexdigest() == h, name)
            check(hashlib.sha256(Path(name).read_bytes()).hexdigest() == h, name)
        print(destination, len(expected), "files", destination.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=Path, default=Path("AES_AUC.zip"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        pack(args.file)
    verify(args.file)
