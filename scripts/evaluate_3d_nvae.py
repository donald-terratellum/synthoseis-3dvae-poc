#!/usr/bin/env python3
"""Evaluate only a frozen validation cohort for an NVAE checkpoint."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import hashlib
import json
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train_3d_nvae import (
    _manifest_fingerprint,
    _resolve_device,
    validation_manifest_fingerprint,
)
from src.nvae3d import HierarchicalNVAE3D
from src.nvae_data import ValidationPatchDataset, read_source_manifest, read_validation_manifest, update_validation_cohort_hash
from src.tokenizer.core.model_adapter import VaeLatentAdapter


SMALL_AMPLITUDE_INTERVAL_NORMALIZED = 0.05


def _corruption_config(config) -> dict:
    return {
        key: float(config[key])
        for key in ("poisson_keep_fraction", "poisson_radius_scale", "trace_seed_ratio", "cluster_probability")
    }


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class P0bMeanReconstruction(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        mean, _ = self.model.encoder(inputs)
        return self.model.decoder(mean)[0]


def _sample_metrics(prediction: np.ndarray, target: np.ndarray, scale: float) -> dict:
    if prediction.shape != target.shape or not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Reconstruction and target must have matching shapes and finite values.")
    error = prediction.astype(np.float64) - target.astype(np.float64)
    absolute = np.abs(error)
    original_absolute = absolute * float(scale)
    depth_mae = absolute.mean(axis=(0, 1))
    depth_rmse = np.sqrt(np.square(error).mean(axis=(0, 1)))
    depth = int(depth_mae.shape[0])
    boundary_width = min(8, depth // 2)
    interior = depth_mae[boundary_width : depth - boundary_width]
    return {
        "voxel_count": int(error.size),
        "normalized_absolute_error": absolute.reshape(-1),
        "target_absolute": np.abs(target.astype(np.float64)).reshape(-1),
        "prediction_values": prediction.astype(np.float64).reshape(-1),
        "target_values": target.astype(np.float64).reshape(-1),
        "normalized_mae": float(absolute.mean()),
        "normalized_rmse": float(np.sqrt(np.square(error).mean())),
        "original_mae": float(original_absolute.mean()),
        "original_rmse": float(np.sqrt(np.square(error * float(scale)).mean())),
        "first_8_depth_mae": float(depth_mae[:boundary_width].mean()),
        "last_8_depth_mae": float(depth_mae[depth - boundary_width :].mean()),
        "interior_depth_mae": float(interior.mean()) if interior.size else None,
        "near_zero_prediction_fraction": float(
            np.mean(np.abs(prediction.astype(np.float64)) <= SMALL_AMPLITUDE_INTERVAL_NORMALIZED)
        ),
        "depth_mae": depth_mae.tolist(),
        "depth_rmse": depth_rmse.tolist(),
        "signed_prediction_mean": float(prediction.mean()),
        "signed_target_mean": float(target.mean()),
    }


def _summarize_records(records: list[dict], quantile_boundary: float) -> dict:
    voxels = sum(record["voxel_count"] for record in records)
    abs_error = np.concatenate([record["normalized_absolute_error"] for record in records])
    target_abs = np.concatenate([record["target_absolute"] for record in records])
    prediction_values = np.concatenate([record["prediction_values"] for record in records])
    target_values = np.concatenate([record["target_values"] for record in records])
    bottom = target_abs <= quantile_boundary
    depth_mae = np.average(
        np.asarray([record["depth_mae"] for record in records]),
        axis=0,
        weights=[record["voxel_count"] for record in records],
    )
    return {
        "sample_count": len(records),
        "voxel_count": voxels,
        "normalized_mae": float(abs_error.mean()),
        "normalized_rmse": float(
            np.sqrt(np.average([record["normalized_rmse"] ** 2 for record in records]))
        ),
        "original_mae": float(np.average([record["original_mae"] for record in records])),
        "original_rmse": float(
            np.sqrt(np.average([record["original_rmse"] ** 2 for record in records]))
        ),
        "bottom_quartile_target_abs_boundary": float(quantile_boundary),
        "bottom_quartile_target_abs_mae": float(abs_error[bottom].mean()) if bottom.any() else None,
        "bottom_quartile_signed_prediction_mean": float(prediction_values[bottom].mean()) if bottom.any() else None,
        "bottom_quartile_signed_target_mean": float(target_values[bottom].mean()) if bottom.any() else None,
        "bottom_quartile_near_zero_prediction_fraction": float(
            np.mean(np.abs(prediction_values[bottom]) <= SMALL_AMPLITUDE_INTERVAL_NORMALIZED)
        ) if bottom.any() else None,
        "depth_mae": depth_mae.tolist(),
        "first_8_depth_mae": float(np.mean([record["first_8_depth_mae"] for record in records])),
        "last_8_depth_mae": float(np.mean([record["last_8_depth_mae"] for record in records])),
        "interior_depth_mae": (
            float(np.mean([record["interior_depth_mae"] for record in records if record["interior_depth_mae"] is not None]))
            if any(record["interior_depth_mae"] is not None for record in records)
            else None
        ),
        "near_zero_prediction_fraction": float(
            np.mean([record["near_zero_prediction_fraction"] for record in records])
        ),
        "signed_prediction_mean": float(np.mean([record["signed_prediction_mean"] for record in records])),
        "signed_target_mean": float(np.mean([record["signed_target_mean"] for record in records])),
    }


@torch.no_grad()
def evaluate_validation(
    model: HierarchicalNVAE3D,
    loader: DataLoader,
    device: torch.device,
    comparison_model: Optional[torch.nn.Module] = None,
    frozen_boundary: Optional[float] = None,
    expected_cohort_sha256: Optional[str] = None,
) -> dict:
    model.eval()
    if comparison_model is not None:
        comparison_model.eval()
    records: list[dict] = []
    grouped: dict[str, dict[str, list[dict]]] = {"source": {}, "input_mode": {}}
    comparison_records: list[dict] = []
    comparison_grouped: dict[str, dict[str, list[dict]]] = {"source": {}, "input_mode": {}}
    cohort_hash = hashlib.sha256()
    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["target"].to(device)
        predictions = model(inputs, mode="mean").reconstruction.float().cpu().numpy()
        targets_np = targets.float().cpu().numpy()
        scales = batch["scale"].cpu().numpy()
        update_validation_cohort_hash(cohort_hash, inputs.float().cpu().numpy(), targets_np, scales)
        baseline_predictions = (
            comparison_model(inputs).float().cpu().numpy() if comparison_model is not None else None
        )
        for index, prediction in enumerate(predictions):
            source_id = str(batch["source_id"][index])
            input_mode = str(batch["input_mode"][index])
            record = _sample_metrics(
                prediction[0],
                targets_np[index, 0],
                float(scales[index]),
            )
            records.append(record)
            grouped["source"].setdefault(source_id, []).append(record)
            grouped["input_mode"].setdefault(input_mode, []).append(record)
            if baseline_predictions is not None:
                baseline_record = _sample_metrics(baseline_predictions[index, 0], targets_np[index, 0], float(scales[index]))
                comparison_records.append(baseline_record)
                comparison_grouped["source"].setdefault(source_id, []).append(baseline_record)
                comparison_grouped["input_mode"].setdefault(input_mode, []).append(baseline_record)
    if not records:
        raise ValueError("Validation loader yielded no samples.")
    if expected_cohort_sha256 is not None and cohort_hash.hexdigest() != expected_cohort_sha256:
        raise ValueError("Frozen validation inputs and targets do not match the amplitude boundary artifact.")
    all_targets = np.concatenate([record["target_absolute"] for record in records])
    quantile_boundary = float(np.quantile(all_targets, 0.25)) if frozen_boundary is None else float(frozen_boundary)
    if not np.isfinite(quantile_boundary) or quantile_boundary < 0:
        raise ValueError("Frozen amplitude boundary must be finite and nonnegative.")
    result = {
        "cohort": _summarize_records(records, quantile_boundary),
        "per_source": {
            key: _summarize_records(value, quantile_boundary)
            for key, value in sorted(grouped["source"].items())
        },
        "per_input_mode": {
            key: _summarize_records(value, quantile_boundary)
            for key, value in sorted(grouped["input_mode"].items())
        },
        "small_amplitude_interval_normalized": SMALL_AMPLITUDE_INTERVAL_NORMALIZED,
        "amplitude_boundary_status": "frozen" if frozen_boundary is not None else "derived_not_frozen",
        "cohort_sha256": cohort_hash.hexdigest(),
    }
    if comparison_model is not None:
        baseline_sources = {
            key: _summarize_records(value, quantile_boundary)
            for key, value in sorted(comparison_grouped["source"].items())
        }
        result["p0b"] = {
            "cohort": _summarize_records(comparison_records, quantile_boundary),
            "per_source": baseline_sources,
            "per_input_mode": {
                key: _summarize_records(value, quantile_boundary)
                for key, value in sorted(comparison_grouped["input_mode"].items())
            },
            "paired_per_source_normalized_mae_delta": {
                key: result["per_source"][key]["normalized_mae"] - value["normalized_mae"]
                for key, value in baseline_sources.items()
            },
            "inference_mode": "encoder_mean_decoder",
        }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--p0b-checkpoint", type=Path)
    parser.add_argument("--p0b-sha256", help="Expected SHA-256 of the approved P0b checkpoint.")
    parser.add_argument("--amplitude-boundary", type=Path, help="Pre-frozen validation amplitude artifact.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.batch_size <= 0 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers nonnegative.")
    if (args.p0b_checkpoint is None) != (args.p0b_sha256 is None):
        raise ValueError("P0b comparison requires both --p0b-checkpoint and --p0b-sha256.")
    if args.p0b_checkpoint is not None and args.amplitude_boundary is None:
        raise ValueError("P0b comparison requires a frozen --amplitude-boundary artifact.")
    if args.output_json.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation report {args.output_json}.")
    sources = read_source_manifest(args.source_manifest)
    patch_shape, validation_samples = read_validation_manifest(args.validation_manifest)
    validation_manifest_sha256 = validation_manifest_fingerprint(patch_shape, validation_samples)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("source_manifest_sha256") != _manifest_fingerprint(sources):
        raise ValueError("Checkpoint source manifest does not match the evaluation manifest.")
    if checkpoint.get("validation_manifest_sha256") != validation_manifest_sha256:
        raise ValueError("Checkpoint frozen validation manifest does not match the evaluation manifest.")
    model_config = checkpoint["model_config"]
    if tuple(model_config["input_shape"]) != patch_shape:
        raise ValueError("Checkpoint patch shape does not match the validation manifest.")
    device = _resolve_device(args.device)
    model = HierarchicalNVAE3D(
        input_shape=patch_shape,
        base_width=int(model_config["encoder_widths"][0]),
        latent_channels=int(model_config["latent_channels_per_group"]),
        groups_per_scale=int(model_config["groups_per_scale"]),
        padding_mode=str(model_config.get("padding_mode", "reflect")),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    training_config = checkpoint["training_config"]
    boundary = None
    expected_cohort_sha256 = None
    if args.amplitude_boundary is not None:
        boundary_artifact = json.loads(args.amplitude_boundary.read_text(encoding="utf-8"))
        if (
            boundary_artifact.get("schema_version") != 1
            or boundary_artifact.get("source_manifest_sha256") != _manifest_fingerprint(sources)
            or boundary_artifact.get("validation_manifest_sha256") != validation_manifest_sha256
            or boundary_artifact.get("corruption") != _corruption_config(training_config)
        ):
            raise ValueError("Frozen amplitude artifact does not match the validation cohort configuration.")
        boundary = float(boundary_artifact["bottom_quartile_target_abs_boundary"])
        expected_cohort_sha256 = boundary_artifact["cohort_sha256"]
    comparison_model = None
    if args.p0b_checkpoint is not None:
        p0b_sha256 = _sha256_file(args.p0b_checkpoint)
        if p0b_sha256 != args.p0b_sha256.lower():
            raise ValueError("P0b checkpoint SHA-256 does not match the approved identity.")
        adapter = VaeLatentAdapter(args.p0b_checkpoint, device=str(device))
        if tuple(adapter.patch_shape) != patch_shape:
            raise ValueError("P0b checkpoint patch shape does not match the validation manifest.")
        comparison_model = P0bMeanReconstruction(adapter.model).to(device)
    dataset = ValidationPatchDataset(
        sources,
        validation_samples,
        patch_shape=patch_shape,
        poisson_keep_fraction=float(training_config["poisson_keep_fraction"]),
        poisson_radius_scale=float(training_config["poisson_radius_scale"]),
        trace_seed_ratio=float(training_config["trace_seed_ratio"]),
        cluster_probability=float(training_config["cluster_probability"]),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=False,
    )
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256_file(args.checkpoint),
        "checkpoint_selected_epoch": checkpoint.get("selected_epoch"),
        "source_manifest_sha256": _manifest_fingerprint(sources),
        "validation_manifest_sha256": validation_manifest_sha256,
        "inference_mode": "deterministic_conditional_mean_rollout",
        "split": "validation",
        "manifest_samples": len(validation_samples),
        "metrics": evaluate_validation(
            model, loader, device, comparison_model=comparison_model,
            frozen_boundary=boundary, expected_cohort_sha256=expected_cohort_sha256,
        ),
        "retrieval": {
            "status": "unresolved",
            "feature": "flattened coarsest posterior mean",
            "feature_dimension": int(model.architecture_summary()["latent_group_shapes"][0][0])
            * int(np.prod(model.architecture_summary()["latent_scales"][0])),
            "normalization": "none",
            "reason": "No owner-approved cross-source relevance labels or matched P0b retrieval cohort were supplied.",
        },
    }
    if args.p0b_checkpoint is not None:
        summary["p0b_checkpoint"] = {"path": str(args.p0b_checkpoint), "sha256": p0b_sha256}
        summary["comparison_contract"] = (
            "Identical corrupted inputs, target, scale and cohort; both use deterministic posterior means. "
            "This is not the historical tokenizer preprocessing or an architecture-only comparison."
        )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output_json": str(args.output_json), "samples": len(validation_samples)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
