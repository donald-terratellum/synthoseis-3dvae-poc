#!/usr/bin/env python3
"""Split source volumes and freeze a deterministic validation patch/mask cohort."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nvae_data import (
    SourceRecord,
    create_validation_manifest,
    split_source_records,
    validate_source_splits,
    write_source_manifest,
    write_validation_manifest,
)


def _read_sources(path: Path) -> tuple[SourceRecord, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload.get("sources") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        raise ValueError("Source input JSON must be a list or an object with a 'sources' list.")
    records = []
    for item in items:
        records.append(
            SourceRecord(
                source_id=str(item["source_id"]),
                path=str(item["path"]),
                key=str(item["key"]),
                split=str(item.get("split", "unassigned")),
                fingerprint=str(item["fingerprint"]) if item.get("fingerprint") else None,
            )
        )
    return tuple(records)


def _inspect_zarr_shapes(sources: tuple[SourceRecord, ...]) -> dict[str, tuple[int, int, int]]:
    import zarr

    shapes = {}
    for source in sources:
        root = zarr.open(source.path, mode="r")
        array = root if hasattr(root, "shape") else root[source.key]
        shape = tuple(int(value) for value in array.shape)
        if len(shape) != 3:
            raise ValueError(f"Source {source.source_id!r} is not a 3D XYZ array: {shape}.")
        shapes[source.source_id] = shape
    return shapes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=20261127)
    parser.add_argument(
        "--preserve-splits", action="store_true",
        help="Use explicit train/validation/final_test assignments from the source inventory.",
    )
    parser.add_argument("--validation-seed", type=int, default=20261128)
    parser.add_argument("--patch-shape", type=int, nargs=3, default=(32, 32, 64))
    parser.add_argument("--patches-per-validation-source", type=int, default=3)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--final-test-fraction", type=float, default=0.1)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir
    source_manifest_path = output_dir / "source_manifest.json"
    validation_manifest_path = output_dir / "validation_manifest.json"
    conflicts = [str(path) for path in (source_manifest_path, validation_manifest_path) if path.exists()]
    if conflicts:
        raise FileExistsError(f"Refusing to overwrite existing manifest file(s): {conflicts}.")
    if len(args.patch_shape) != 3 or any(value <= 0 or value % 8 for value in args.patch_shape):
        raise ValueError("patch-shape dimensions must be positive multiples of 8.")

    raw_sources = _read_sources(args.sources_json)
    if args.preserve_splits:
        sources = raw_sources
        validate_source_splits(sources)
    else:
        sources = split_source_records(
            raw_sources,
            seed=args.split_seed,
            fractions=(
                args.train_fraction,
                args.validation_fraction,
                args.final_test_fraction,
            ),
        )
    source_shapes = _inspect_zarr_shapes(tuple(source for source in sources if source.split != "final_test"))
    patches = create_validation_manifest(
        sources,
        source_shapes,
        patch_shape=tuple(args.patch_shape),
        patches_per_source=args.patches_per_validation_source,
        seed=args.validation_seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_source_manifest(source_manifest_path, sources, split_seed=None if args.preserve_splits else args.split_seed)
    write_validation_manifest(validation_manifest_path, patches, patch_shape=args.patch_shape)
    print(
        json.dumps(
            {
                "source_manifest": str(source_manifest_path),
                "validation_manifest": str(validation_manifest_path),
                "source_count": len(sources),
                "validation_patch_count": len(patches),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
