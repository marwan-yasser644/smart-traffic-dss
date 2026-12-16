"""Verify the raw METR-LA file: checksum against the manifest, structure, and quality.

The dataset is opened read-only and never modified.

Usage (from anywhere, with the project venv active):
    python backend/scripts/verify_raw_data.py
    python backend/scripts/verify_raw_data.py --path D:/other/metr-la.h5

Exit codes:
    0  all critical checks passed (warnings may be present)
    1  a critical integrity check failed (checksum, structure, or values)
    2  the file or manifest could not be found
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from stcp.config import get_settings
from stcp.data.loader import DatasetFormatError, load_metr_la
from stcp.data.validation import format_report, validate_speed_frame
from stcp.logging_utils import configure_logging, get_logger

MANIFEST_NAME = "manifest.json"
logger = get_logger(__name__)


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    settings = get_settings()
    default_path = settings.paths.raw_data / settings.dataset.raw_filename
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--path", type=Path, default=default_path, help="raw HDF5 file")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=settings.paths.raw_data / MANIFEST_NAME,
        help="manifest with the reference checksum",
    )
    args = parser.parse_args()
    configure_logging(settings.logging.level)

    if not args.path.is_file():
        logger.error("Dataset file not found: %s", args.path)
        return 2
    if not args.manifest.is_file():
        logger.error("Manifest not found: %s", args.manifest)
        return 2

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    expected_sha = manifest["file"]["sha256"]
    expected_size = manifest["file"]["size_bytes"]
    actual_size = args.path.stat().st_size
    actual_sha = sha256_of(args.path)
    checksum_ok = actual_sha == expected_sha and actual_size == expected_size

    print(f"File:     {args.path}")
    print(f"Size:     {actual_size} bytes (manifest {expected_size})")
    print(f"SHA-256:  {actual_sha}")
    print(f"Checksum: {'MATCH' if checksum_ok else 'MISMATCH'} (project reference, not upstream)")
    print()

    try:
        df = load_metr_la(args.path)
    except DatasetFormatError as exc:
        logger.error("Structure check failed: %s", exc)
        return 1

    report = validate_speed_frame(
        df,
        expected_interval=f"{settings.dataset.sampling_interval_minutes}min",
        zero_sentinel=settings.dataset.missing_value_sentinel,
    )
    print(format_report(report, include_result=False))
    print()
    print(f"Checksum verification: {'PASS' if checksum_ok else 'FAIL'}")
    print(f"Data validation:       {'PASS' if report.passed else 'FAIL'}")
    passed = checksum_ok and report.passed
    print(f"RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
