"""Source-separated patch sampling and deterministic input corruption for 3D NVAE."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from src.augmentations import create_sparse_keep_mask, create_trace_extrema_mask


INPUT_MODES = ("extrema", "poisson", "dense")
MODE_PROBABILITIES = (0.65, 0.30, 0.05)
SPLIT_NAMES = ("train", "validation", "final_test")
NORMALIZATION_FLOOR = 1e-6


def update_validation_cohort_hash(hasher, inputs: np.ndarray, targets: np.ndarray, scales: np.ndarray) -> None:
    for input_patch, target, scale in zip(inputs, targets, scales):
        hasher.update(np.ascontiguousarray(input_patch, dtype="<f4").tobytes())
        hasher.update(np.ascontiguousarray(target, dtype="<f4").tobytes())
        hasher.update(np.asarray(scale, dtype="<f8").tobytes())


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    path: str
    key: str
    split: str
    fingerprint: Optional[str] = None


@dataclass(frozen=True)
class ValidationPatch:
    source_id: str
    origin: tuple[int, int, int]
    input_mode: str
    seed: int


def split_source_records(
    sources: Sequence[SourceRecord],
    seed: int,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> tuple[SourceRecord, ...]:
    """Assign whole source volumes to disjoint train/validation/final-test splits."""
    if len(sources) < 3:
        raise ValueError("At least three independent source volumes are required for three splits.")
    if len({source.source_id for source in sources}) != len(sources):
        raise ValueError("source_id values must be unique before splitting.")
    if (
        len(fractions) != 3
        or any(not np.isfinite(value) or value <= 0.0 for value in fractions)
    ):
        raise ValueError("fractions must contain three positive values.")
    weights = np.asarray(fractions, dtype=np.float64)
    weights /= weights.sum()
    counts = np.floor(weights * len(sources)).astype(np.int64)
    for index in np.argsort(-(weights * len(sources) - counts))[: len(sources) - int(counts.sum())]:
        counts[index] += 1
    for index in np.argsort(-weights)[:3]:
        if counts[index] == 0:
            donor = int(np.argmax(counts))
            counts[donor] -= 1
            counts[index] += 1

    permutation = np.random.default_rng(int(seed)).permutation(len(sources))
    assignments: dict[int, str] = {}
    offset = 0
    for split_name, count in zip(SPLIT_NAMES, counts):
        for source_index in permutation[offset : offset + int(count)]:
            assignments[int(source_index)] = split_name
        offset += int(count)
    return tuple(
        SourceRecord(
            source_id=source.source_id,
            path=source.path,
            key=source.key,
            split=assignments[index],
            fingerprint=source.fingerprint,
        )
        for index, source in enumerate(sources)
    )


def validate_source_splits(sources: Sequence[SourceRecord]) -> None:
    if not sources:
        raise ValueError("The source manifest is empty.")
    if any(not source.source_id.strip() or not source.path.strip() or not source.key.strip() for source in sources):
        raise ValueError("Every source must have a nonempty source_id, path, and array key.")
    if len({source.source_id for source in sources}) != len(sources):
        raise ValueError("The source manifest contains duplicate source_id values.")
    invalid = sorted({source.split for source in sources} - set(SPLIT_NAMES))
    if invalid:
        raise ValueError(f"Unknown source split(s): {invalid}.")
    missing = sorted(set(SPLIT_NAMES) - {source.split for source in sources})
    if missing:
        raise ValueError(f"Source manifest must contain all three splits; missing {missing}.")
    by_fingerprint: dict[str, set[str]] = {}
    by_array: dict[tuple[Path, str], set[str]] = {}
    for source in sources:
        by_array.setdefault((Path(source.path).resolve(), source.key), set()).add(source.split)
        if source.fingerprint:
            by_fingerprint.setdefault(source.fingerprint, set()).add(source.split)
    if any(len(splits) > 1 for splits in by_array.values()):
        raise ValueError("The same source array crosses split boundaries.")
    leaked = sorted(value for value, splits in by_fingerprint.items() if len(splits) > 1)
    if leaked:
        raise ValueError(f"Identical source fingerprints cross split boundaries: {leaked}.")


def write_source_manifest(path: str | Path, sources: Sequence[SourceRecord], split_seed: Optional[int]) -> None:
    validate_source_splits(sources)
    payload = {
        "schema_version": 1,
        "split_seed": int(split_seed) if split_seed is not None else None,
        "source_split_policy": "whole_source_volume",
        "sources": [asdict(source) for source in sources],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_source_manifest(path: str | Path) -> tuple[SourceRecord, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported source manifest schema_version.")
    records = tuple(SourceRecord(**item) for item in payload.get("sources", []))
    validate_source_splits(records)
    return records


def create_validation_manifest(
    sources: Sequence[SourceRecord],
    source_shapes: Mapping[str, tuple[int, int, int]],
    patch_shape: tuple[int, int, int] = (32, 32, 64),
    patches_per_source: int = 3,
    seed: int = 20261127,
) -> tuple[ValidationPatch, ...]:
    """Freeze validation coordinates, input modes, and corruption seeds by source."""
    validation_sources = [source for source in sources if source.split == "validation"]
    if not validation_sources:
        raise ValueError("No validation sources are present in the source manifest.")
    if patches_per_source <= 0:
        raise ValueError("patches_per_source must be positive.")
    rng = np.random.default_rng(int(seed))
    patches = []
    for source in sorted(validation_sources, key=lambda item: item.source_id):
        if source.source_id not in source_shapes:
            raise KeyError(f"Missing inspected shape for validation source {source.source_id!r}.")
        shape = tuple(int(value) for value in source_shapes[source.source_id])
        if len(shape) != 3 or any(size < patch for size, patch in zip(shape, patch_shape)):
            raise ValueError(f"Source {source.source_id!r} is smaller than the requested patch shape.")
        for patch_index in range(patches_per_source):
            origin = tuple(
                int(rng.integers(0, size - patch + 1))
                for size, patch in zip(shape, patch_shape)
            )
            patches.append(
                ValidationPatch(
                    source_id=source.source_id,
                    origin=origin,
                    input_mode=INPUT_MODES[patch_index % len(INPUT_MODES)],
                    seed=int(rng.integers(0, np.iinfo(np.int32).max)),
                )
            )
    return tuple(patches)


def write_validation_manifest(path: str | Path, patches: Sequence[ValidationPatch], patch_shape) -> None:
    payload = {
        "schema_version": 1,
        "split": "validation",
        "patch_shape": [int(value) for value in patch_shape],
        "masks_frozen": True,
        "samples": [
            {
                **asdict(sample),
                "origin": list(sample.origin),
            }
            for sample in patches
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_validation_manifest(path: str | Path) -> tuple[tuple[int, int, int], tuple[ValidationPatch, ...]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("split") != "validation":
        raise ValueError("Expected a schema_version 1 validation manifest.")
    shape = tuple(int(value) for value in payload["patch_shape"])
    patches = tuple(
        ValidationPatch(
            source_id=str(sample["source_id"]),
            origin=tuple(int(value) for value in sample["origin"]),
            input_mode=str(sample["input_mode"]),
            seed=int(sample["seed"]),
        )
        for sample in payload["samples"]
    )
    if any(sample.input_mode not in INPUT_MODES for sample in patches):
        raise ValueError("Validation manifest contains an unknown input mode.")
    return shape, patches


def _cluster_dropout(
    observation_mask: np.ndarray,
    rng: np.random.Generator,
    seed_trace_ratio: float,
    cluster_probability: float,
) -> None:
    if not 0.0 <= seed_trace_ratio <= 1.0 or not 0.0 <= cluster_probability <= 1.0:
        raise ValueError("trace dropout ratio and cluster probability must be in [0, 1].")
    nx, ny, _ = observation_mask.shape
    n_seeds = int(nx * ny * seed_trace_ratio)
    if n_seeds == 0 or cluster_probability == 0.0:
        return
    seed_indices = rng.choice(nx * ny, size=n_seeds, replace=False)
    for flat_index in seed_indices:
        center_x, center_y = divmod(int(flat_index), ny)
        for x_index in range(max(0, center_x - 1), min(nx, center_x + 2)):
            for y_index in range(max(0, center_y - 1), min(ny, center_y + 2)):
                if rng.random() < cluster_probability:
                    observation_mask[x_index, y_index, :] = False


def corrupt_patch(
    clean_patch: np.ndarray,
    input_mode: str,
    rng: np.random.Generator,
    poisson_keep_fraction: float = 0.20,
    poisson_radius_scale: float = 0.85,
    trace_seed_ratio: float = 0.07,
    cluster_probability: float = 0.8,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Apply one observation mode, then whole-trace dropout and shared scaling."""
    clean = np.asarray(clean_patch, dtype=np.float32)
    if clean.ndim != 3:
        raise ValueError(f"Expected an XYZ patch, got shape {clean.shape}.")
    if not np.isfinite(clean).all():
        raise ValueError("Patch contains nonfinite seismic amplitudes.")
    if input_mode == "extrema":
        observation_mask = create_trace_extrema_mask(clean)
    elif input_mode == "poisson":
        observation_mask = create_sparse_keep_mask(
            clean.shape,
            poisson_keep_fraction,
            poisson_radius_scale=poisson_radius_scale,
            rng=rng,
        )
    elif input_mode == "dense":
        observation_mask = np.ones(clean.shape, dtype=bool)
    else:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}.")

    observed_before_dropout = int(np.count_nonzero(observation_mask))
    if input_mode == "extrema" and observed_before_dropout == 0:
        raise ValueError("Extrema input mode produced an empty event set.")
    _cluster_dropout(observation_mask, rng, trace_seed_ratio, cluster_probability)
    corrupted = np.where(observation_mask, clean, 0.0).astype(np.float32, copy=False)
    scale = max(float(np.max(np.abs(corrupted), initial=0.0)), NORMALIZATION_FLOOR)
    input_scaled = np.ascontiguousarray(corrupted / scale, dtype=np.float32)
    target_scaled = np.ascontiguousarray(clean / scale, dtype=np.float32)
    if not np.isfinite(input_scaled).all() or not np.isfinite(target_scaled).all():
        raise ValueError("Patch normalization produced nonfinite values.")
    return input_scaled, target_scaled, scale, int(np.count_nonzero(observation_mask))


class _PatchDatasetBase(Dataset):
    def __init__(
        self,
        sources: Sequence[SourceRecord],
        patch_shape: tuple[int, int, int],
        arrays: Optional[Mapping[str, np.ndarray]] = None,
        poisson_keep_fraction: float = 0.20,
        poisson_radius_scale: float = 0.85,
        trace_seed_ratio: float = 0.07,
        cluster_probability: float = 0.8,
    ):
        self.sources = {source.source_id: source for source in sources}
        self.patch_shape = tuple(int(value) for value in patch_shape)
        if len(self.patch_shape) != 3 or any(value <= 0 or value % 8 for value in self.patch_shape):
            raise ValueError("patch_shape must contain three positive dimensions divisible by 8.")
        if not 0.0 < poisson_keep_fraction <= 1.0:
            raise ValueError("poisson_keep_fraction must be in (0, 1].")
        self.poisson_keep_fraction = float(poisson_keep_fraction)
        if poisson_radius_scale <= 0.0:
            raise ValueError("poisson_radius_scale must be positive.")
        self.poisson_radius_scale = float(poisson_radius_scale)
        self.trace_seed_ratio = float(trace_seed_ratio)
        self.cluster_probability = float(cluster_probability)
        if not 0.0 <= self.trace_seed_ratio <= 1.0 or not 0.0 <= self.cluster_probability <= 1.0:
            raise ValueError("trace dropout ratio and cluster probability must be in [0, 1].")
        self.arrays = {
            source_id: np.asarray(array)
            for source_id, array in (arrays or {}).items()
        }
        self._opened: OrderedDict[str, object] = OrderedDict()

    def _array_for(self, source_id: str):
        if source_id in self.arrays:
            return self.arrays[source_id]
        if source_id in self._opened:
            self._opened.move_to_end(source_id)
            return self._opened[source_id]
        import zarr

        source = self.sources[source_id]
        root = zarr.open(source.path, mode="r")
        array = root if hasattr(root, "shape") else root[source.key]
        if len(array.shape) != 3:
            raise ValueError(
                f"Source {source_id!r} array {source.key!r} must be 3D XYZ, got {array.shape}."
            )
        self._opened[source_id] = array
        while len(self._opened) > 8:
            _, evicted = self._opened.popitem(last=False)
            close = getattr(getattr(evicted, "store", None), "close", None)
            if callable(close):
                close()
        return array

    def _make_sample(self, patch: np.ndarray, source_id: str, origin, mode: str, seed: int):
        input_np, target_np, scale, observed_count = corrupt_patch(
            patch,
            mode,
            np.random.default_rng(int(seed)),
            poisson_keep_fraction=self.poisson_keep_fraction,
            poisson_radius_scale=self.poisson_radius_scale,
            trace_seed_ratio=self.trace_seed_ratio,
            cluster_probability=self.cluster_probability,
        )
        return {
            "input": torch.from_numpy(input_np[None, ...]),
            "target": torch.from_numpy(target_np[None, ...]),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "source_id": source_id,
            "origin": tuple(int(value) for value in origin),
            "input_mode": mode,
            "corruption_seed": int(seed),
            "observed_voxels": observed_count,
        }


class TrainingPatchDataset(_PatchDatasetBase):
    """Stateless per-index patch sampler; results do not depend on worker count."""

    def __init__(
        self,
        sources: Sequence[SourceRecord],
        patch_shape: tuple[int, int, int] = (32, 32, 64),
        samples_per_epoch: int = 1024,
        seed: int = 20261127,
        arrays: Optional[Mapping[str, np.ndarray]] = None,
        mode_probabilities: tuple[float, float, float] = MODE_PROBABILITIES,
        poisson_keep_fraction: float = 0.20,
        poisson_radius_scale: float = 0.85,
        trace_seed_ratio: float = 0.07,
        cluster_probability: float = 0.8,
    ):
        train_sources = [source for source in sources if source.split == "train"]
        if not train_sources:
            raise ValueError("TrainingPatchDataset requires at least one train source.")
        if samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be positive.")
        if len(mode_probabilities) != len(INPUT_MODES) or any(value < 0 for value in mode_probabilities):
            raise ValueError("mode_probabilities must contain three nonnegative values.")
        if sum(mode_probabilities) <= 0:
            raise ValueError("At least one input mode probability must be positive.")
        super().__init__(
            train_sources,
            patch_shape,
            arrays,
            poisson_keep_fraction,
            poisson_radius_scale,
            trace_seed_ratio,
            cluster_probability,
        )
        self.train_sources = tuple(sorted(train_sources, key=lambda item: item.source_id))
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        probabilities = np.asarray(mode_probabilities, dtype=np.float64)
        self.mode_probabilities = probabilities / probabilities.sum()
        self.epoch = 0

    def __len__(self) -> int:
        return self.samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("epoch must be nonnegative.")
        self.epoch = int(epoch)

    def __getitem__(self, index: int):
        if index < 0 or index >= self.samples_per_epoch:
            raise IndexError(index)
        rng = np.random.default_rng(np.random.SeedSequence((self.seed, self.epoch, int(index))))
        source = self.train_sources[int(index) % len(self.train_sources)]
        array = self._array_for(source.source_id)
        if len(array.shape) != 3:
            raise ValueError(f"Source {source.source_id!r} must be a 3D XYZ volume.")
        if any(size < patch for size, patch in zip(array.shape, self.patch_shape)):
            raise ValueError(f"Source {source.source_id!r} is smaller than patch_shape.")
        origin = tuple(
            int(rng.integers(0, int(size) - patch + 1))
            for size, patch in zip(array.shape, self.patch_shape)
        )
        x, y, z = origin
        sx, sy, sz = self.patch_shape
        patch = np.asarray(array[x : x + sx, y : y + sy, z : z + sz], dtype=np.float32)
        if patch.shape != self.patch_shape:
            raise ValueError(f"Source {source.source_id!r} returned a truncated patch at {origin}.")
        mode = INPUT_MODES[int(rng.choice(len(INPUT_MODES), p=self.mode_probabilities))]
        corruption_seed = int(rng.integers(0, np.iinfo(np.int32).max))
        return self._make_sample(patch, source.source_id, origin, mode, corruption_seed)


class ValidationPatchDataset(_PatchDatasetBase):
    def __init__(
        self,
        sources: Sequence[SourceRecord],
        patches: Sequence[ValidationPatch],
        patch_shape: tuple[int, int, int] = (32, 32, 64),
        arrays: Optional[Mapping[str, np.ndarray]] = None,
        poisson_keep_fraction: float = 0.20,
        poisson_radius_scale: float = 0.85,
        trace_seed_ratio: float = 0.07,
        cluster_probability: float = 0.8,
    ):
        validation_sources = [source for source in sources if source.split == "validation"]
        if not validation_sources:
            raise ValueError("ValidationPatchDataset requires validation sources.")
        if not patches:
            raise ValueError("ValidationPatchDataset requires a nonempty frozen manifest.")
        if any(patch.source_id not in {source.source_id for source in validation_sources} for patch in patches):
            raise ValueError("Validation manifest references a non-validation source.")
        if any(patch.input_mode not in INPUT_MODES for patch in patches):
            raise ValueError("Validation manifest contains an unknown input mode.")
        super().__init__(
            validation_sources,
            patch_shape,
            arrays,
            poisson_keep_fraction,
            poisson_radius_scale,
            trace_seed_ratio,
            cluster_probability,
        )
        self.patches = tuple(patches)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, index: int):
        sample = self.patches[int(index)]
        array = self._array_for(sample.source_id)
        if len(array.shape) != 3:
            raise ValueError(f"Source {sample.source_id!r} must be a 3D XYZ volume.")
        if len(sample.origin) != 3 or any(
            start < 0 or start + patch > size
            for start, patch, size in zip(sample.origin, self.patch_shape, array.shape)
        ):
            raise ValueError(f"Validation origin {sample.origin} is outside source {sample.source_id!r}.")
        x, y, z = sample.origin
        sx, sy, sz = self.patch_shape
        patch = np.asarray(array[x : x + sx, y : y + sy, z : z + sz], dtype=np.float32)
        if patch.shape != self.patch_shape:
            raise ValueError(f"Validation source {sample.source_id!r} returned a truncated patch.")
        return self._make_sample(
            patch,
            sample.source_id,
            sample.origin,
            sample.input_mode,
            sample.seed,
        )
