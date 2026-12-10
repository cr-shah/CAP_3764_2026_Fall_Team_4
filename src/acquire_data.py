"""Import the canonical DataCo CSV from a locally obtained Kaggle ZIP archive.

No network, credentials, archive extraction, or third-party packages are used.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import stat
import tempfile
import zipfile
import zlib


RAW_FILENAME = "DataCoSupplyChainDataset.csv"
EXPECTED_SHA256 = "994b3c8d24049cc46bf20e8161fedece9a9b95376cc0dc929921d76cf6b9bc0d"
MAX_BYTES = 110_000_000  # Canonical CSV is 95,729,629 bytes; allow CRLF input.
DEFAULT_DESTINATION = Path(__file__).resolve().parents[1] / "data/raw" / RAW_FILENAME


class DataImportError(ValueError):
    """A known validation failure with a safe, actionable message."""


def import_archive(archive: Path, destination: Path = DEFAULT_DESTINATION) -> dict:
    """Validate one CSV, normalize only CRLF, then publish it atomically.

    A failed import never changes an existing destination. Other ZIP members
    are never extracted. Reject ambiguous members and unsafe archive paths.
    """
    destination = Path(destination)
    if destination.is_symlink():
        raise DataImportError("Destination must not be a symbolic link.")
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) > 1000:
            raise DataImportError("Archive contains too many members.")
        for member in members:
            name = member.filename
            path = PurePosixPath(name)
            mode = member.external_attr >> 16
            if (path.is_absolute() or ".." in path.parts or "\\" in name
                    or ":" in name or stat.S_ISLNK(mode) or member.flag_bits & 1):
                raise DataImportError("Archive contains an unsafe or encrypted member.")
        candidates = [m for m in members if PurePosixPath(m.filename).name == RAW_FILENAME]
        if len(candidates) != 1 or candidates[0].is_dir():
            raise DataImportError("Archive must contain exactly one DataCo source CSV.")
        member = candidates[0]
        if member.file_size > MAX_BYTES:
            raise DataImportError("Source CSV exceeds the import size limit.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        staged_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".dataco-",
                                             delete=False) as staged:
                staged_path = Path(staged.name)
                original_digest, normalized_digest = hashlib.sha256(), hashlib.sha256()
                pending, total = b"", 0
                with bundle.open(member) as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        total += len(chunk)
                        if total > MAX_BYTES:
                            raise DataImportError("Source CSV exceeds the import size limit.")
                        original_digest.update(chunk)
                        data = pending + chunk
                        pending = b"\r" if data.endswith(b"\r") else b""
                        if pending:
                            data = data[:-1]
                        normalized = data.replace(b"\r\n", b"\n")
                        normalized_digest.update(normalized)
                        staged.write(normalized)
                normalized_digest.update(pending)
                staged.write(pending)
                staged.flush()
                os.fsync(staged.fileno())
            if normalized_digest.hexdigest() != EXPECTED_SHA256:
                raise DataImportError("Source checksum mismatch.")
            # A valid copy is published only after EOF/CRC and checksum verification.
            if destination.is_symlink():
                raise DataImportError("Destination must not be a symbolic link.")
            os.replace(staged_path, destination)
            return {"path": str(destination), "sha256": EXPECTED_SHA256,
                    "normalized_crlf": original_digest.hexdigest() != EXPECTED_SHA256}
        finally:
            if staged_path is not None:
                staged_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    args = parser.parse_args()
    try:
        result = import_archive(args.archive, args.destination)
    except DataImportError as error:
        parser.exit(1, f"DataCo import failed: {error} Existing raw data was left intact.\n")
    except (OSError, ValueError, zipfile.BadZipFile, zlib.error, EOFError,
            RuntimeError, NotImplementedError):
        # Do not expose archive contents, credentials, or customer values.
        parser.exit(1, "DataCo import failed: invalid/unreadable ZIP, unsafe members, "
                    "size limit, or checksum mismatch. Existing raw data was left intact.\n")
    print(f"Verified DataCo CSV: {result['path']}\nSHA-256: {result['sha256']}\n"
          f"CRLF normalized in staged copy: {result['normalized_crlf']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
