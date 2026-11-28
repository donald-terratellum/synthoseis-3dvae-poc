#!/usr/bin/env python3
"""Freeze validation target amplitudes and corrupted inputs before training."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
from dataclasses import asdict
import hashlib
import json
from typing import Optional

import numpy as np
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_3d_nvae import _corruption_config
from scripts.train_3d_nvae import TrainingConfig, _manifest_fingerprint, validation_manifest_fingerprint
from src.nvae_data import ValidationPatchDataset, read_source_manifest, read_validation_manifest, update_validation_cohort_hash


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_json.exists():
        raise FileExistsError(f"Refusing to overwrite frozen amplitude artifact {args.output_json}.")
    sources = read_source_manifest(args.source_manifest)
    shape, samples = read_validation_manifest(args.validation_manifest)
    corruption = _corruption_config(asdict(TrainingConfig()))
    dataset = ValidationPatchDataset(sources, samples, patch_shape=shape, **corruption)
    cohort_hash = hashlib.sha256()
    targets = []
    for batch in DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0):
        inputs = batch["input"].numpy()
        target = batch["target"].numpy()
        scales = batch["scale"].numpy()
        update_validation_cohort_hash(cohort_hash, inputs, target, scales)
        targets.append(np.abs(target.astype(np.float64)).reshape(-1))
    if not targets:
        raise ValueError("Validation cohort contains no samples.")
    boundary = float(np.quantile(np.concatenate(targets), 0.25))
    if not np.isfinite(boundary):
        raise ValueError("Validation amplitude boundary is not finite.")
    artifact = {
        "schema_version": 1,
        "split": "validation",
        "source_manifest_sha256": _manifest_fingerprint(sources),
        "validation_manifest_sha256": validation_manifest_fingerprint(shape, samples),
        "cohort_sha256": cohort_hash.hexdigest(),
        "corruption": corruption,
        "bottom_quartile_target_abs_boundary": boundary,
        "sample_count": len(samples),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("x", encoding="utf-8") as stream:
        json.dump(artifact, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output_json": str(args.output_json), "sample_count": len(samples)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
