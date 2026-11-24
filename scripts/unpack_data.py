"""Unpack the released competition bundle to a new directory on a persistent disk."""

import argparse
import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path

BUNDLE_SHA256 = "5297387496f08bc3adad98091e2a8d5bcb591b76c52b8641e9ddbf7c10cfe539"


def unpack(bundle, destination):
    destination = destination.resolve()
    if destination.exists():
        raise SystemExit(
            f"Destination already exists: {destination}. Use its data/ directory or select a new location."
        )
    with bundle.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BUNDLE_SHA256:
            raise SystemExit("Archive SHA-256 differs from the supported release.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(bundle) as archive,
        tempfile.TemporaryDirectory(dir=destination.parent) as temp,
    ):
        if sum(i.file_size for i in archive.infolist()) > shutil.disk_usage(temp).free:
            raise SystemExit("Insufficient free space for the uncompressed dataset.")
        archive.extractall(temp)  # verified immutable archive
        extracted = Path(temp) / "agentic-search"
        if not (extracted / "resources/hotpotqa/documents.sqlite").is_file():
            raise SystemExit("Incomplete resource layout.")
        extracted.rename(destination)
    print(destination / "data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    unpack(args.archive, args.destination)
