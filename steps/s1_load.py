"""Step 1: download the monthly trip files and record a checksum for each."""

import csv
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_FIELDS = ["file", "url", "downloaded_at_utc", "size_bytes", "sha256"]


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    """Read config.yaml."""
    return yaml.safe_load(path.read_text())


def _check_lock(month: str, allow_holdout: bool) -> None:
    """Refuse held-out months unless the caller explicitly allows them."""
    if month >= load_config()["months"]["holdout_start"] and not allow_holdout:
        raise PermissionError(f"{month} is held out. Pass allow_holdout=True only when Ahmad asks.")


def _month_range(start: str, end: str) -> list[str]:
    """Every month from start to end, both included, as 'YYYY-MM'."""
    first, last = (datetime.strptime(m, "%Y-%m") for m in (start, end))
    numbers = range(first.year * 12 + first.month - 1, last.year * 12 + last.month)
    return [f"{n // 12:04d}-{n % 12 + 1:02d}" for n in numbers]


def list_months(start: str, end: str, allow_holdout: bool = False) -> list[str]:
    """Every month from start to end, both included. Refuses held-out months by default."""
    months = _month_range(start, end)
    for month in months:
        _check_lock(month, allow_holdout)
    return months


def month_path(month: str, allow_holdout: bool = False) -> Path:
    """Where the trip file of one month is stored. Refuses held-out months by default."""
    _check_lock(month, allow_holdout)
    config = load_config()
    folder = "holdout" if month >= config["months"]["holdout_start"] else "raw"
    return ROOT / config["paths"][folder] / f"yellow_tripdata_{month}.parquet"


def sha256_of(path: Path) -> str:
    """SHA-256 checksum of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_manifest(path: Path) -> dict[str, dict]:
    """Manifest rows keyed by file path. Empty if there is no manifest yet."""
    if not path.exists():
        return {}
    with path.open(newline="") as handle:
        return {row["file"]: row for row in csv.DictReader(handle)}


def write_manifest(path: Path, rows: dict[str, dict]) -> None:
    """Write the manifest through a temporary file, sorted by file path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows[name] for name in sorted(rows))
    temporary.replace(path)


def is_current(target: Path, entry: dict | None) -> bool:
    """True if the file exists and its checksum matches the manifest."""
    return entry is not None and target.exists() and sha256_of(target) == entry["sha256"]


def download_file(url: str, target: Path, retries: int, timeout: float) -> None:
    """Download to a temporary name, check the size, then rename. Retries on failure."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            # "identity" turns off compression, so Content-Length is the real file size
            headers = {"Accept-Encoding": "identity"}
            with requests.get(url, stream=True, timeout=timeout, headers=headers) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(1 << 20):
                        handle.write(chunk)
                expected = response.headers.get("Content-Length")
            if expected is not None and temporary.stat().st_size != int(expected):
                raise OSError(f"incomplete download of {url}")
            temporary.replace(target)
            return
        except (requests.RequestException, OSError):
            temporary.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(2**attempt)


def download_all(config: dict) -> dict[str, int]:
    """Download the zone table and every history, tuning and test month.

    Files whose checksum matches the manifest are skipped. Held-out months are not downloaded.
    """
    periods = [config["months"][name] for name in ("history", "tuning", "test")]
    months = [m for period in periods for m in list_months(period["start"], period["end"])]
    jobs = {ROOT / config["paths"]["zones"]: config["urls"]["zones"]}
    jobs |= {month_path(m): config["urls"]["trips"].format(month=m) for m in months}

    manifest_path = ROOT / config["paths"]["manifest"]
    manifest = read_manifest(manifest_path)
    settings = config["download"]
    counts = {"downloaded": 0, "skipped": 0}

    def fetch(target: Path, url: str) -> dict | None:
        name = str(target.relative_to(ROOT))
        if is_current(target, manifest.get(name)):
            return None
        download_file(url, target, settings["retries"], settings["timeout_seconds"])
        return {
            "file": name,
            "url": url,
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "size_bytes": target.stat().st_size,
            "sha256": sha256_of(target),
        }

    with ThreadPoolExecutor(settings["workers"]) as pool:
        futures = [pool.submit(fetch, target, url) for target, url in jobs.items()]
        for future in as_completed(futures):
            row = future.result()
            if row is None:
                counts["skipped"] += 1
                continue
            old = manifest.get(row["file"])
            if old and old["sha256"] != row["sha256"]:
                print(f"WARNING: {row['file']} differs from the copy recorded earlier")
            # Saved after every file, so an interrupted run can continue where it stopped
            manifest[row["file"]] = row
            write_manifest(manifest_path, manifest)
            counts["downloaded"] += 1
            print(f"downloaded {row['file']} ({row['size_bytes'] / 1e6:.1f} MB)", flush=True)
    return counts


if __name__ == "__main__":
    print(download_all(load_config()))
