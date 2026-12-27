"""Load acquisition metadata from a local imaging-order table.

Reusable scripts must not hardcode a specimen-specific marker matrix.
The table is read from the gitignored local path configuration.
"""

from __future__ import annotations

import csv
from pathlib import Path

from eval_common import load_paths


REQUIRED_COLUMNS = ("channel_index", "round", "fluorophore", "marker")

MARKER_ALIASES = {
    "PANCK": {"PANCK", "PANCK", "PANCYTOKERATIN", "PANK"},
    "ACTA2": {"ACTA2", "SMA", "ASMA"},
    "HLADR": {"HLADR", "HLADRA", "HLA"},
    "VIM": {"VIM", "VIMENTIN"},
    "DAPI": {"DAPI"},
    "DAPI2": {"DAPI", "DAPI2"},
}


def imaging_order_path(paths: dict | None = None) -> Path:
    paths = paths or load_paths()
    raw = (paths.get("tables") or {}).get("imaging_order")
    if not raw:
        raise FileNotFoundError(
            "Local config is missing tables.imaging_order. "
            "Point it at the acquisition imaging-order CSV."
        )
    path = Path(raw)
    if not path.exists():
        raise FileNotFoundError(f"Imaging-order table not found: {path}")
    return path


def load_imaging_order(path: Path | None = None, paths: dict | None = None) -> list[dict]:
    path = path or imaging_order_path(paths)
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"Imaging-order table is empty: {path}")
    missing = [col for col in REQUIRED_COLUMNS if col not in rows[0]]
    if missing:
        raise ValueError(f"Imaging-order table is missing columns: {missing}")
    records = []
    for row in rows:
        records.append(
            {
                "channel_index": int(row["channel_index"]),
                "round": row["round"].strip(),
                "fluorophore": row["fluorophore"].strip(),
                "marker": row["marker"].strip(),
                "label_in_image": (row.get("label_in_image") or "").strip(),
                "notes": (row.get("notes") or "").strip(),
            }
        )
    records.sort(key=lambda rec: rec["channel_index"])
    return records


def marker_map(records: list[dict] | None = None) -> dict[str, dict]:
    records = records or load_imaging_order()
    return {rec["marker"]: rec for rec in records}


def channel_label(rec: dict) -> str:
    return f"{rec['marker']} {rec['round']} {rec['fluorophore']}"


def _compact(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalnum())


def validate_against_image_labels(records: list[dict], image_labels: list[str]) -> list[str]:
    """Return mismatches between the imaging-order table and image channel labels."""
    problems = []
    if len(records) != len(image_labels):
        problems.append(
            f"channel count mismatch: table {len(records)} vs image {len(image_labels)}"
        )
    for rec, label in zip(records, image_labels):
        compact = _compact(label)
        aliases = set(MARKER_ALIASES.get(rec["marker"], set()))
        aliases.add(rec["marker"])
        if rec["label_in_image"]:
            aliases.add(rec["label_in_image"])
        if not any(_compact(alias) and _compact(alias) in compact for alias in aliases):
            problems.append(
                f"index {rec['channel_index']}: table marker {rec['marker']} "
                f"not found in image label {label}"
            )
        if rec["marker"] not in {"DAPI", "DAPI2"}:
            fluor = _compact(rec["fluorophore"])
            if fluor and fluor not in compact and fluor.replace("AF", "") not in compact:
                # Some labels omit the fluorophore token; record only if a fluorophore is present.
                if "AF" in compact:
                    problems.append(
                        f"index {rec['channel_index']}: fluorophore {rec['fluorophore']} "
                        f"not found in image label {label}"
                    )
    return problems
