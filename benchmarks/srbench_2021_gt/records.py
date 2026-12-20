"""Pack the run records into records.jsonl.gz, or unpack them into this folder.

The runners write one JSON file per split under runs/, and the scorers keep
caches of their symbolic checks and equation sizes beside them. The archive
holds each of those files verbatim, one JSON line per file with its path
relative to this folder, so unpacking restores them byte for byte.

Usage: python -I records.py unpack   # before scoring or resuming a run
       python -I records.py pack     # after a run, to update the archive
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "records.jsonl.gz"


def packed_files() -> list[Path]:
    files = sorted((HERE / "runs").rglob("*.json"))
    files += sorted(HERE.glob("gt2021_sym_cache.json")) + sorted(HERE.glob("size_cache_*.json"))
    return files


def pack() -> None:
    files = packed_files()
    # mtime=0 keeps the archive's bytes the same for the same records.
    with open(ARCHIVE, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as out:
        for path in files:
            line = {"path": path.relative_to(HERE).as_posix(), "text": path.read_text()}
            out.write((json.dumps(line) + "\n").encode())
    print(f"packed {len(files)} files into {ARCHIVE.name}")


def unpack() -> None:
    count = 0
    with gzip.open(ARCHIVE, "rt") as source:
        for line in source:
            record = json.loads(line)
            path = (HERE / record["path"]).resolve()
            if HERE not in path.parents:
                raise ValueError(f"refusing to write outside this folder: {record['path']}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(record["text"])
            count += 1
    print(f"unpacked {count} files from {ARCHIVE.name}")


if __name__ == "__main__":
    if sys.argv[1:] == ["pack"]:
        pack()
    elif sys.argv[1:] == ["unpack"]:
        unpack()
    else:
        sys.exit(__doc__)
