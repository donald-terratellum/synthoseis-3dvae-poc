#!/usr/bin/env python3
"""Opt-in runner for the separate 3D NVAE reconstruction experiment."""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import random
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.nvae3d import HierarchicalNVAE3D, VALID_PADDING_MODES
from src.nvae_data import (
    INPUT_MODES,
    MODE_PROBABILITIES,
    TrainingPatchDataset,
    ValidationPatchDataset,
    read_source_manifest,
    read_validation_manifest,
    update_validation_cohort_hash,
    validate_source_splits,
)
from src.nvae_loss import SliceLPIPSLoss, compute_nvae_loss, kl_warmup_factor


@dataclass(frozen=True)
class TrainingConfig:
    input_shape: tuple[int, int, int] = (32, 32, 64)
    base_width: int = 16
    latent_channels: int = 8
    groups_per_scale: int = 2
    padding_mode: str = "reflect"
    batch_size: int = 1
    samples_per_epoch: int = 1024
    epochs: int = 100
    learning_rate: float = 2.5e-3
    lr_warmup_epochs: int = 5
    lr_warmup_start_lr: float = 1.0e-6
    grad_clip_norm: float = 1.0
    beta: float = 0.001
    kl_warmup_epochs: int = 10
    lpips_weight: float = 0.1
    mode_probabilities: tuple[float, float, float] = MODE_PROBABILITIES
    poisson_keep_fraction: float = 0.20
    poisson_radius_scale: float = 0.85
    trace_seed_ratio: float = 0.07
    cluster_probability: float = 0.8
    seed: int = 20261127
    image_every: int = 1
    validation_cohort_sha256: Optional[str] = None


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear LR warmup over ``lr_warmup_epochs`` followed by cosine decay."""
    total_epochs = max(1, int(config.epochs))
    warmup_epochs = max(0, int(config.lr_warmup_epochs))
    start_factor = (
        max(0.0, min(1.0, float(config.lr_warmup_start_lr) / float(config.learning_rate)))
        if warmup_epochs > 0
        else 1.0
    )

    def _lr_factor(epoch_idx: int) -> float:
        if warmup_epochs > 0 and epoch_idx < warmup_epochs:
            if warmup_epochs == 1:
                return start_factor
            progress = float(epoch_idx) / float(warmup_epochs - 1)
            return start_factor + (1.0 - start_factor) * progress
        if warmup_epochs == 0:
            progress = min(max(float(epoch_idx) / float(total_epochs), 0.0), 1.0)
        elif warmup_epochs == 1:
            decay_steps = max(1, total_epochs - 1)
            progress = min(max(float(epoch_idx - 1) / float(decay_steps), 0.0), 1.0)
        else:
            decay_steps = max(1, total_epochs - warmup_epochs + 1)
            progress = min(max(float(epoch_idx - (warmup_epochs - 1)) / float(decay_steps), 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_factor)


def _manifest_fingerprint(sources) -> str:
    encoded = json.dumps(
        [asdict(source) for source in sources],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validation_manifest_fingerprint(patch_shape, samples) -> str:
    payload = {
        "patch_shape": [int(value) for value in patch_shape],
        "samples": [
            {
                "source_id": sample.source_id,
                "origin": [int(value) for value in sample.origin],
                "input_mode": sample.input_mode,
                "seed": int(sample.seed),
            }
            for sample in samples
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_torch_save(payload, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def _capture_rng_state(model_generator: torch.Generator, loader_generator: torch.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "model_generator": model_generator.get_state(),
        "loader_generator": loader_generator.get_state(),
    }


def _restore_rng_state(
    state: dict,
    model_generator: torch.Generator,
    loader_generator: torch.Generator,
) -> None:
    required = {"python", "numpy", "torch_cpu", "model_generator", "loader_generator"}
    missing = required - set(state)
    if missing:
        raise ValueError(f"Checkpoint is missing RNG/sampler state: {sorted(missing)}.")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    model_generator.set_state(state["model_generator"].cpu())
    loader_generator.set_state(state["loader_generator"].cpu())


def save_training_checkpoint(
    path: str | Path,
    *,
    model: HierarchicalNVAE3D,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: TrainingConfig,
    sources,
    completed_epochs: int,
    global_step: int,
    best_validation_mae: float,
    model_generator: torch.Generator,
    loader_generator: torch.Generator,
    validation_manifest_sha256: Optional[str] = None,
) -> None:
    checkpoint = {
        "format_version": 1,
        "model_config": model.architecture_summary(),
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": None,
        "completed_epochs": int(completed_epochs),
        "global_step": int(global_step),
        "best_validation_mae": float(best_validation_mae),
        "training_config": asdict(config),
        "source_manifest_ids": sorted(source.source_id for source in sources),
        "source_manifest_sha256": _manifest_fingerprint(sources),
        "validation_manifest_sha256": validation_manifest_sha256,
        "rng_state": _capture_rng_state(model_generator, loader_generator),
        "progress_boundary": "completed_epoch",
    }
    _atomic_torch_save(checkpoint, Path(path))


def load_training_checkpoint(
    path: str | Path,
    *,
    model: HierarchicalNVAE3D,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: TrainingConfig,
    sources,
    model_generator: torch.Generator,
    loader_generator: torch.Generator,
    validation_manifest_sha256: Optional[str] = None,
) -> tuple[int, int, float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported NVAE checkpoint format.")
    if checkpoint.get("training_config") != asdict(config):
        raise ValueError("Checkpoint training configuration does not match this run.")
    if checkpoint.get("source_manifest_sha256") != _manifest_fingerprint(sources):
        raise ValueError("Checkpoint source manifest does not match this run.")
    if checkpoint.get("validation_manifest_sha256") != validation_manifest_sha256:
        raise ValueError("Checkpoint frozen validation manifest does not match this run.")
    if checkpoint.get("model_config") != model.architecture_summary():
        raise ValueError("Checkpoint model configuration does not match this run.")
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    scheduler.load_state_dict(checkpoint["scheduler_state"])
    _restore_rng_state(checkpoint["rng_state"], model_generator, loader_generator)
    return (
        int(checkpoint["completed_epochs"]),
        int(checkpoint["global_step"]),
        float(checkpoint["best_validation_mae"]),
    )


def _mean_metrics(rows: list[dict[str, float]], batch_sizes: list[int]) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot summarize an empty epoch.")
    keys = rows[0]
    return {
        key: float(
            np.average(
                [row[key] for row in rows],
                weights=batch_sizes,
            )
        )
        for key in keys
    }


def train_one_epoch(
    model: HierarchicalNVAE3D,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    model_generator: torch.Generator,
    *,
    epoch_index: int,
    config: TrainingConfig,
    lpips_fn,
) -> tuple[dict[str, float], int]:
    model.train()
    warmup = kl_warmup_factor(epoch_index, config.kl_warmup_epochs)
    rows = []
    batch_sizes = []
    global_batches = 0
    for batch in loader:
        inputs = batch["input"].to(device)
        targets = batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(inputs, mode="sample", generator=model_generator)
        breakdown = compute_nvae_loss(
            output,
            targets,
            beta=config.beta,
            warmup_factor=warmup,
            lpips_weight=config.lpips_weight,
            lpips_fn=lpips_fn,
        )
        if not torch.isfinite(breakdown.total):
            raise FloatingPointError(f"Nonfinite objective at epoch {epoch_index + 1}, batch {global_batches + 1}.")
        breakdown.total.backward()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError(
                    f"Nonfinite gradient in {name} at epoch {epoch_index + 1}, batch {global_batches + 1}."
                )
        if config.grad_clip_norm > 0.0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm))
        else:
            grad_norm = float(
                torch.linalg.vector_norm(
                    torch.stack(
                        [
                            parameter.grad.detach().float().norm()
                            for parameter in model.parameters()
                            if parameter.grad is not None
                        ]
                    )
                )
            )
        optimizer.step()
        row = {
            "total": float(breakdown.total.detach().cpu()),
            "mae": float(breakdown.mae.detach().cpu()),
            "lpips": float(breakdown.lpips.detach().cpu()),
            "raw_kl": float(breakdown.raw_kl.detach().cpu()),
            "kl_per_voxel": float(breakdown.kl_per_voxel.detach().cpu()),
            "weighted_mae": float(breakdown.weighted_mae.detach().cpu()),
            "weighted_lpips": float(breakdown.weighted_lpips.detach().cpu()),
            "weighted_kl": float(breakdown.weighted_kl.detach().cpu()),
            "grad_norm": grad_norm,
        }
        for group_index, group_kl in enumerate(breakdown.per_group_kl):
            row[f"group_{group_index}_kl"] = float(group_kl.detach().cpu())
        rows.append(row)
        batch_sizes.append(int(inputs.shape[0]))
        global_batches += 1
    return _mean_metrics(rows, batch_sizes), global_batches


@torch.no_grad()
def validation_mae(
    model: HierarchicalNVAE3D,
    loader: DataLoader,
    device: torch.device,
    expected_cohort_sha256: Optional[str] = None,
) -> float:
    model.eval()
    absolute_error_sum = 0.0
    voxel_count = 0
    cohort_hash = hashlib.sha256()
    for batch in loader:
        if expected_cohort_sha256 is not None:
            update_validation_cohort_hash(
                cohort_hash, batch["input"].numpy(), batch["target"].numpy(), batch["scale"].numpy(),
            )
        inputs = batch["input"].to(device)
        targets = batch["target"].to(device)
        predictions = model(inputs, mode="mean").reconstruction.float()
        if not torch.isfinite(predictions).all() or not torch.isfinite(targets).all():
            raise FloatingPointError("Nonfinite validation reconstruction or target.")
        absolute_error_sum += float(torch.abs(predictions - targets.float()).sum().cpu())
        voxel_count += int(targets.numel())
    if voxel_count == 0:
        raise ValueError("Validation loader yielded no voxels.")
    if expected_cohort_sha256 is not None and cohort_hash.hexdigest() != expected_cohort_sha256:
        raise ValueError("Validation inputs and targets no longer match the frozen cohort.")
    return absolute_error_sum / voxel_count


@torch.no_grad()
def _example_figure(model, sample, split, device, epoch, config, lpips_fn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    inputs = sample["input"].unsqueeze(0).to(device)
    target = sample["target"].unsqueeze(0).to(device)
    output = model(inputs, mode="mean")
    losses = compute_nvae_loss(
        output, target, beta=config.beta,
        warmup_factor=kl_warmup_factor(epoch - 1, config.kl_warmup_epochs),
        lpips_weight=config.lpips_weight, lpips_fn=lpips_fn,
    )
    metrics = {
        "mae": float(losses.mae.cpu()),
        "lpips": float(losses.lpips.cpu()),
        "kl_per_voxel": float(losses.kl_per_voxel.cpu()),
        "total": float(losses.total.cpu()),
    }
    if not all(np.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"Nonfinite {split} example losses for source {sample['source_id']}.")
    cubes = [
        inputs[0, 0].cpu().numpy(),
        output.reconstruction[0, 0].float().cpu().numpy(),
        target[0, 0].cpu().numpy(),
    ]
    limit = max(float(np.max(np.abs(cubes[0]))), float(np.max(np.abs(cubes[2]))), 1e-6)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    for column, (cube, title) in enumerate(zip(cubes, ("Input", "Prediction", "Target"))):
        x, y = cube.shape[0] // 2, cube.shape[1] // 2
        slices = (cube[x, :, :].T, cube[:, y, :].T)
        for row, image in enumerate(slices):
            im = axes[row, column].imshow(image, cmap="gray", vmin=-limit, vmax=limit, aspect="auto", origin="upper")
            axes[row, column].set_title(f"{title} - center-{'X' if row == 0 else 'Y'}")
            axes[row, column].set_xlabel("Y" if row == 0 else "X")
            axes[row, column].set_ylabel("Z (depth)")
    fig.colorbar(im, ax=axes, shrink=0.7, label="Normalized amplitude")
    fig.suptitle(
        f"{split} | epoch {epoch} | source {sample['source_id']} | origin {sample['origin']} | "
        f"mode {sample['input_mode']} | seed {sample['corruption_seed']}\n"
        f"mean rollout | scale {float(sample['scale']):.5g} | MAE {metrics['mae']:.5g} | "
        f"LPIPS {metrics['lpips']:.5g} | KL/voxel {metrics['kl_per_voxel']:.5g} | "
        f"total {metrics['total']:.5g}",
        fontsize=9,
    )
    return fig, metrics


def _log_validation_examples(writer, model, dataset, device, epoch, config, lpips_fn, output_dir):
    selected = {}
    used_sources = set()
    for mode in INPUT_MODES:
        candidates = [(index, sample) for index, sample in enumerate(dataset.patches) if sample.input_mode == mode]
        if not candidates:
            continue
        index, sample = next((item for item in candidates if item[1].source_id not in used_sources), candidates[0])
        selected[mode] = index
        used_sources.add(sample.source_id)
    plot_dir = output_dir / "representative_plots" / f"epoch_{epoch:04d}"
    plot_dir.mkdir(parents=True, exist_ok=True)
    for mode, index in sorted(selected.items()):
        fig, metrics = _example_figure(model, dataset[index], "Validation", device, epoch, config, lpips_fn)
        path = plot_dir / f"validation_{mode}.png"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite validation plot {path}.")
        fig.savefig(path, dpi=120)
        writer.add_figure(f"validation_examples/{mode}", fig, global_step=epoch)
        for name, value in metrics.items():
            writer.add_scalar(f"validation_examples/{mode}/{name}", value, epoch)


def _log_training_example(writer, model, dataset, device, epoch, config, lpips_fn, output_dir):
    fig, metrics = _example_figure(model, dataset[(epoch - 1) % len(dataset)], "Train", device, epoch, config, lpips_fn)
    path = output_dir / "representative_plots" / f"epoch_{epoch:04d}" / "train.png"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite training plot {path}.")
    fig.savefig(path, dpi=120)
    writer.add_figure("training_examples/sample", fig, global_step=epoch)
    for name, value in metrics.items():
        writer.add_scalar(f"training_examples/sample/{name}", value, epoch)


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    return device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--samples-per-epoch", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2.5e-3)
    parser.add_argument("--lr-warmup-epochs", type=int, default=5)
    parser.add_argument("--lr-warmup-start-lr", type=float, default=1.0e-6)
    parser.add_argument(
        "--grad-clip-norm",
        type=float,
        default=1.0,
        help="Clip global gradient norm to this value; set 0 to disable.",
    )
    parser.add_argument(
        "--padding-mode",
        choices=VALID_PADDING_MODES,
        default="reflect",
        help="Conv3d padding mode for spatial convolutions (default: reflect).",
    )
    parser.add_argument("--beta", type=float, default=0.001)
    parser.add_argument("--kl-warmup-epochs", type=int, default=10)
    parser.add_argument("--lpips-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--image-every", type=int, default=1, help="Log fixed validation images every N epochs.")
    parser.add_argument("--validation-cohort-sha256", help="Reject validation data that differ from this frozen cohort.")
    parser.add_argument(
        "--authorize-training",
        action="store_true",
        help="Required acknowledgement: this command performs optimizer steps.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.authorize_training:
        raise SystemExit(
            "Training is gated. Obtain separate approval for data, resource limits, and budget, "
            "then pass --authorize-training."
        )
    if args.epochs <= 0 or args.batch_size <= 0 or args.samples_per_epoch <= 0 or args.workers < 0 or args.image_every <= 0:
        raise ValueError("epochs, batch-size, samples-per-epoch and image-every must be positive and workers nonnegative.")
    if args.learning_rate <= 0 or args.beta < 0 or args.kl_warmup_epochs < 0 or args.lpips_weight < 0:
        raise ValueError("learning-rate must be positive; beta, KL warmup, and LPIPS weight must be nonnegative.")
    if args.lr_warmup_epochs < 0 or args.lr_warmup_start_lr < 0 or args.grad_clip_norm < 0:
        raise ValueError("lr-warmup-epochs, lr-warmup-start-lr, and grad-clip-norm must be nonnegative.")
    if args.lr_warmup_epochs > 0 and args.lr_warmup_start_lr > args.learning_rate:
        raise ValueError("lr-warmup-start-lr must not exceed learning-rate when LR warmup is enabled.")
    if args.validation_cohort_sha256 is not None and (
        len(args.validation_cohort_sha256) != 64
        or any(character not in "0123456789abcdef" for character in args.validation_cohort_sha256)
    ):
        raise ValueError("validation-cohort-sha256 must be a lowercase SHA-256 digest.")

    sources = read_source_manifest(args.source_manifest)
    validate_source_splits(sources)
    validation_shape, validation_samples = read_validation_manifest(args.validation_manifest)
    validation_manifest_sha256 = validation_manifest_fingerprint(validation_shape, validation_samples)
    model_config = TrainingConfig(
        input_shape=validation_shape,
        padding_mode=args.padding_mode,
        batch_size=args.batch_size,
        samples_per_epoch=args.samples_per_epoch,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_warmup_epochs=args.lr_warmup_epochs,
        lr_warmup_start_lr=args.lr_warmup_start_lr,
        grad_clip_norm=args.grad_clip_norm,
        beta=args.beta,
        kl_warmup_epochs=args.kl_warmup_epochs,
        lpips_weight=args.lpips_weight,
        seed=args.seed,
        image_every=args.image_every,
        validation_cohort_sha256=args.validation_cohort_sha256,
    )
    if model_config.input_shape != validation_shape:
        raise ValueError("Validation manifest patch shape does not match model input shape.")

    random.seed(model_config.seed)
    np.random.seed(model_config.seed)
    torch.manual_seed(model_config.seed)
    output_dir = args.output_dir
    if args.resume is None and output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory {output_dir}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    model = HierarchicalNVAE3D(
        input_shape=model_config.input_shape,
        base_width=model_config.base_width,
        latent_channels=model_config.latent_channels,
        groups_per_scale=model_config.groups_per_scale,
        padding_mode=model_config.padding_mode,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=model_config.learning_rate)
    scheduler = build_lr_scheduler(optimizer, model_config)
    model_generator = torch.Generator(device=device).manual_seed(model_config.seed)
    loader_generator = torch.Generator(device="cpu").manual_seed(model_config.seed + 1)

    train_dataset = TrainingPatchDataset(
        sources,
        patch_shape=model_config.input_shape,
        samples_per_epoch=model_config.samples_per_epoch,
        seed=model_config.seed,
        mode_probabilities=model_config.mode_probabilities,
        poisson_keep_fraction=model_config.poisson_keep_fraction,
        poisson_radius_scale=model_config.poisson_radius_scale,
        trace_seed_ratio=model_config.trace_seed_ratio,
        cluster_probability=model_config.cluster_probability,
    )
    validation_dataset = ValidationPatchDataset(
        sources,
        validation_samples,
        patch_shape=model_config.input_shape,
        poisson_keep_fraction=model_config.poisson_keep_fraction,
        poisson_radius_scale=model_config.poisson_radius_scale,
        trace_seed_ratio=model_config.trace_seed_ratio,
        cluster_probability=model_config.cluster_probability,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=model_config.batch_size,
        shuffle=True,
        num_workers=args.workers,
        generator=loader_generator,
        persistent_workers=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=model_config.batch_size,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=False,
    )
    lpips_fn = SliceLPIPSLoss().to(device) if model_config.lpips_weight else None
    completed_epochs = 0
    global_step = 0
    best_validation_mae = float("inf")
    if args.resume is not None:
        completed_epochs, global_step, best_validation_mae = load_training_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            config=model_config,
            sources=sources,
            model_generator=model_generator,
            loader_generator=loader_generator,
            validation_manifest_sha256=validation_manifest_sha256,
        )

    metrics_path = output_dir / "metrics.jsonl"
    with SummaryWriter(log_dir=str(output_dir / "tensorboard"), purge_step=completed_epochs + 1 if args.resume else None) as writer:
        for epoch_index in range(completed_epochs, model_config.epochs):
            train_dataset.set_epoch(epoch_index)
            epoch_learning_rate = float(optimizer.param_groups[0]["lr"])
            train_metrics, batch_count = train_one_epoch(
                model,
                train_loader,
                optimizer,
                device,
                model_generator,
                epoch_index=epoch_index,
                config=model_config,
                lpips_fn=lpips_fn,
            )
            global_step += batch_count
            val_mae = validation_mae(model, validation_loader, device, model_config.validation_cohort_sha256)
            scheduler.step()
            row = {
                "epoch": epoch_index + 1,
                "global_step": global_step,
                "learning_rate": epoch_learning_rate,
                "next_learning_rate": float(optimizer.param_groups[0]["lr"]),
                "kl_warmup_factor": kl_warmup_factor(epoch_index, model_config.kl_warmup_epochs),
                "validation_mae": val_mae,
                **{f"train_{key}": value for key, value in train_metrics.items()},
            }
            with metrics_path.open("a", encoding="utf-8") as metrics_file:
                metrics_file.write(json.dumps(row, sort_keys=True) + "\n")
            if val_mae < best_validation_mae:
                best_validation_mae = val_mae
                _atomic_torch_save(
                    {
                        "format_version": 1,
                        "model_config": model.architecture_summary(),
                        "model_state": model.state_dict(),
                        "validation_mae": val_mae,
                        "selected_epoch": epoch_index + 1,
                        "source_manifest_sha256": _manifest_fingerprint(sources),
                        "source_manifest_ids": sorted(source.source_id for source in sources),
                        "validation_manifest_sha256": validation_manifest_sha256,
                        "training_config": asdict(model_config),
                    },
                    output_dir / "best.pt",
                )
            save_training_checkpoint(
                output_dir / "latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=model_config,
                sources=sources,
                completed_epochs=epoch_index + 1,
                global_step=global_step,
                best_validation_mae=best_validation_mae,
                model_generator=model_generator,
                loader_generator=loader_generator,
                validation_manifest_sha256=validation_manifest_sha256,
            )
            for name, value in train_metrics.items():
                writer.add_scalar(f"train/{name}", value, epoch_index + 1)
            writer.add_scalar("validation/mae", val_mae, epoch_index + 1)
            writer.add_scalar("train/learning_rate", row["learning_rate"], epoch_index + 1)
            writer.add_scalar("train/kl_warmup_factor", row["kl_warmup_factor"], epoch_index + 1)
            if (epoch_index + 1) % model_config.image_every == 0:
                _log_validation_examples(
                    writer, model, validation_dataset, device, epoch_index + 1,
                    model_config, lpips_fn, output_dir,
                )
                _log_training_example(
                    writer, model, train_dataset, device, epoch_index + 1,
                    model_config, lpips_fn, output_dir,
                )
            writer.flush()
            print(json.dumps(row, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
