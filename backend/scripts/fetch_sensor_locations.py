"""Download the official METR-LA sensor locations file and verify its SHA-256.

Source URL, commit and checksum are read from ``data/raw/manifest.json`` →
``sensor_locations``. The file is written to ``data/raw/sensor_graph/`` only if its checksum
matches; an existing file is never overwritten.

Usage:
    python backend/scripts/fetch_sensor_locations.py

Exit codes: 0 ok (downloaded or already present and valid), 1 checksum or validation failure,
2 network or manifest problem.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request

from stcp.config import get_settings
from stcp.data.loader import load_metr_la
from stcp.data.locations import LocationsError, load_sensor_locations
from stcp.logging_utils import configure_logging, get_logger
from stcp.provenance import sha256_file

logger = get_logger(__name__)


def main() -> int:
    settings = get_settings()
    configure_logging(settings.logging.level)
    raw = settings.paths.raw_data
    try:
        entry = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))["sensor_locations"]
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        logger.error("Manifest entry 'sensor_locations' not available: %s", exc)
        return 2
    target = raw / settings.dataset.locations_filename

    if target.is_file():
        if sha256_file(target) != entry["sha256"]:
            logger.error(
                "Existing %s does not match the manifest checksum; not touching it.", target
            )
            return 1
        logger.info("Already present and verified: %s", target)
    else:
        logger.info("Downloading %s", entry["source_url"])
        try:
            with urllib.request.urlopen(entry["source_url"], timeout=30) as resp:
                content = resp.read()
        except OSError as exc:
            logger.error("Download failed: %s", exc)
            return 2
        digest = hashlib.sha256(content).hexdigest()
        if digest != entry["sha256"]:
            logger.error("Checksum mismatch: got %s, expected %s", digest, entry["sha256"])
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        logger.info("Saved %s (%d bytes, SHA-256 verified)", target, len(content))

    try:
        ids = list(load_metr_la(raw / settings.dataset.raw_filename).columns)
        locs = load_sensor_locations(target, ids)
    except (FileNotFoundError, LocationsError) as exc:
        logger.error("Validation failed: %s", exc)
        return 1
    print(
        f"OK: {len(locs)} sensors; latitude {locs.latitude.min():.5f}-{locs.latitude.max():.5f},"
        f" longitude {locs.longitude.min():.5f} to {locs.longitude.max():.5f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
