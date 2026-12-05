"""Download the MIT-BIH Arrhythmia Database records used by this project."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import wfdb

from config import DATA_DIR, DS1_RECORDS, DS2_RECORDS, MITDB_DIR


def download(records=(*DS1_RECORDS, *DS2_RECORDS), destination: Path = MITDB_DIR):
    destination.mkdir(parents=True, exist_ok=True)
    log_path = DATA_DIR / "download_log.csv"
    required_suffixes = (".hea", ".dat", ".atr")
    missing = [
        record for record in records
        if not all((destination / f"{record}{suffix}").exists()
                   for suffix in required_suffixes)
    ]
    events = []
    if missing:
        try:
            wfdb.dl_database("mitdb", dl_dir=str(destination), records=missing)
        except Exception as exc:
            events.extend(
                {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                 "record": record, "status": "download_failed", "details": str(exc)}
                for record in missing
            )
            _append_log(log_path, events)
            raise RuntimeError(f"MIT-BIH record download failed: {exc}") from exc
    absent = []
    for record in records:
        complete = all((destination / f"{record}{suffix}").exists()
                       for suffix in required_suffixes)
        status = "available" if record not in missing else "downloaded"
        if not complete:
            status = "incomplete"
            absent.append(record)
        events.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "record": record,
            "status": status if record in missing else (
                "already_present" if complete else status
            ),
            "details": str(destination),
        })
    _append_log(log_path, events)
    if absent:
        raise RuntimeError(
            f"Download left required WFDB files missing for records: {', '.join(absent)}"
        )
    return destination


def _append_log(path: Path, events):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("timestamp_utc", "record", "status", "details")
        )
        if write_header:
            writer.writeheader()
        writer.writerows(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=MITDB_DIR)
    args = parser.parse_args()
    try:
        output = download(destination=args.directory)
    except Exception as exc:
        raise SystemExit(f"MIT-BIH download failed: {exc}") from exc
    print(f"MIT-BIH records downloaded to {output}")


if __name__ == "__main__":
    main()
