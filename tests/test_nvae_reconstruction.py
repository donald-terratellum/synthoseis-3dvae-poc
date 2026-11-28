import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import zarr
from torch.utils.data import DataLoader
from torch import nn

from scripts.evaluate_3d_nvae import evaluate_validation
from scripts import create_3d_nvae_manifests, evaluate_3d_nvae, freeze_3d_nvae_amplitude, train_3d_nvae
from scripts.train_3d_nvae import (
    TrainingConfig,
    build_lr_scheduler,
    load_training_checkpoint,
    save_training_checkpoint,
    train_one_epoch,
)
from src.nvae3d import GaussianGroup, HierarchicalNVAE3D, NVAEOutput
from src.nvae_data import (
    INPUT_MODES,
    SourceRecord,
    TrainingPatchDataset,
    ValidationPatchDataset,
    ValidationPatch,
    corrupt_patch,
    create_validation_manifest,
    split_source_records,
    validate_source_splits,
)
from src.nvae_loss import SliceLPIPSLoss, compute_nvae_loss, gaussian_kl_per_example, kl_warmup_factor
from src.model import VAE3D


def _sources():
    return (
        SourceRecord("train-a", "unused-a.zarr", "seismic", "train", "fingerprint-a"),
        SourceRecord("validation-a", "unused-b.zarr", "seismic", "validation", "fingerprint-b"),
        SourceRecord("test-a", "unused-c.zarr", "seismic", "final_test", "fingerprint-c"),
    )


def _wave_patch(shape=(8, 8, 8)):
    z = np.resize(
        np.asarray([0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32),
        shape[-1],
    )
    return np.broadcast_to(z, shape).copy()


class NvaeDataTests(unittest.TestCase):
    def test_command_line_entry_points_start_directly(self):
        repository = Path(__file__).resolve().parents[1]
        for script in (
            "create_3d_nvae_manifests.py", "freeze_3d_nvae_amplitude.py",
            "train_3d_nvae.py", "evaluate_3d_nvae.py",
        ):
            result = subprocess.run(
                [sys.executable, str(repository / "scripts" / script), "--help"],
                cwd=repository, capture_output=True, text=True, check=True,
            )
            self.assertIn("usage:", result.stdout)

    def test_explicit_splits_are_preserved_without_opening_final_test_store(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            records = []
            for split in ("train", "validation", "final_test"):
                path = root / f"{split}.zarr"
                if split != "final_test":
                    zarr.open_group(str(path), mode="w").create_array("seismic", data=_wave_patch())
                records.append({"source_id": split, "path": str(path), "key": "seismic", "split": split})
            inventory = root / "inventory.json"
            inventory.write_text(json.dumps(records), encoding="utf-8")
            output = root / "manifests"
            self.assertEqual(create_3d_nvae_manifests.main([
                "--sources-json", str(inventory), "--output-dir", str(output),
                "--patch-shape", "8", "8", "8", "--preserve-splits",
            ]), 0)
            source_manifest = json.loads((output / "source_manifest.json").read_text())
            self.assertIsNone(source_manifest["split_seed"])
            self.assertEqual(
                {record["source_id"]: record["split"] for record in source_manifest["sources"]},
                {split: split for split in ("train", "validation", "final_test")},
            )
            samples = json.loads((output / "validation_manifest.json").read_text())["samples"]
            self.assertEqual({sample["source_id"] for sample in samples}, {"validation"})

    def test_source_split_is_reproducible_and_content_fingerprints_cannot_leak(self):
        source_records = tuple(
            SourceRecord(f"source-{index}", f"{index}.zarr", "seismic", "unassigned")
            for index in range(10)
        )
        first = split_source_records(source_records, seed=17)
        replay = split_source_records(source_records, seed=17)
        self.assertEqual(first, replay)
        self.assertEqual({source.split for source in first}, {"train", "validation", "final_test"})
        validate_source_splits(first)

        leaked = (
            SourceRecord("train", "a", "s", "train", "same"),
            SourceRecord("validation", "b", "s", "validation", "same"),
            SourceRecord("test", "c", "s", "final_test", "other"),
        )
        with self.assertRaisesRegex(ValueError, "fingerprints cross"):
            validate_source_splits(leaked)

        same_array = (
            SourceRecord("train", "data.zarr", "seismic", "train"),
            SourceRecord("validation", "./data.zarr", "seismic", "validation"),
            SourceRecord("test", "other.zarr", "seismic", "final_test"),
        )
        with self.assertRaisesRegex(ValueError, "same source array crosses"):
            validate_source_splits(same_array)

    def test_each_input_mode_and_trace_dropout_preserve_clean_target(self):
        patch = _wave_patch()
        extrema_input, extrema_target, _, extrema_count = corrupt_patch(
            patch,
            "extrema",
            np.random.default_rng(1),
            trace_seed_ratio=0.0,
            cluster_probability=0.0,
        )
        poisson_input, _, _, poisson_count = corrupt_patch(
            patch,
            "poisson",
            np.random.default_rng(2),
            trace_seed_ratio=0.0,
            cluster_probability=0.0,
        )
        dense_input, dense_target, _, dense_count = corrupt_patch(
            patch,
            "dense",
            np.random.default_rng(3),
            trace_seed_ratio=0.0,
            cluster_probability=0.0,
        )
        self.assertGreater(extrema_count, 0)
        self.assertEqual(poisson_count, round(0.20 * patch.size))
        self.assertEqual(dense_count, patch.size)
        self.assertTrue(np.isfinite(poisson_input).all())
        np.testing.assert_array_equal(extrema_target, dense_target)
        np.testing.assert_array_equal(dense_input, dense_target)
        np.testing.assert_array_equal(
            extrema_input[0, 0],
            np.asarray([0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        )
        self.assertEqual(set(INPUT_MODES), {"extrema", "poisson", "dense"})

        first = corrupt_patch(
            np.ones((8, 8, 64), dtype=np.float32),
            "dense",
            np.random.default_rng(7),
            trace_seed_ratio=0.1,
            cluster_probability=1.0,
        )
        replay = corrupt_patch(
            np.ones((8, 8, 64), dtype=np.float32),
            "dense",
            np.random.default_rng(7),
            trace_seed_ratio=0.1,
            cluster_probability=1.0,
        )
        np.testing.assert_array_equal(first[0], replay[0])
        np.testing.assert_array_equal(first[1], np.ones((8, 8, 64), dtype=np.float32))
        dropped_traces = np.all(first[0] == 0.0, axis=-1)
        self.assertGreater(int(dropped_traces.sum()), 0)
        self.assertTrue(np.all(first[0][dropped_traces] == 0.0))

    def test_trace_dropout_follows_every_mode_and_mode_mix_is_sampled(self):
        patch = _wave_patch((16, 16, 64))
        for mode in INPUT_MODES:
            baseline = corrupt_patch(
                patch,
                mode,
                np.random.default_rng(42),
                trace_seed_ratio=0.0,
                cluster_probability=0.0,
            )
            dropped = corrupt_patch(
                patch,
                mode,
                np.random.default_rng(42),
                trace_seed_ratio=0.15,
                cluster_probability=1.0,
            )
            self.assertLess(dropped[3], baseline[3], mode)
            np.testing.assert_array_equal(dropped[1], baseline[1])

        dataset = TrainingPatchDataset(
            _sources(),
            patch_shape=(8, 8, 8),
            samples_per_epoch=300,
            seed=111,
            arrays={"train-a": _wave_patch()},
            trace_seed_ratio=0.0,
            mode_probabilities=(0.65, 0.30, 0.05),
        )
        observed = {mode: 0 for mode in INPUT_MODES}
        for index in range(len(dataset)):
            observed[dataset[index]["input_mode"]] += 1
        for mode, expected in zip(INPUT_MODES, (0.65, 0.30, 0.05)):
            self.assertLess(abs(observed[mode] / len(dataset) - expected), 0.05)

    def test_normalization_handles_zero_and_low_energy_inputs(self):
        for value, expected_scale in ((0.0, 1e-6), (1e-9, 1e-6), (2e-6, 2e-6)):
            patch = np.full((8, 8, 8), value, dtype=np.float32)
            input_patch, target, scale, _ = corrupt_patch(
                patch,
                "dense",
                np.random.default_rng(3),
                trace_seed_ratio=0.0,
                cluster_probability=0.0,
            )
            self.assertAlmostEqual(scale, expected_scale, places=12)
            self.assertTrue(np.isfinite(input_patch).all())
            self.assertTrue(np.isfinite(target).all())

    def test_training_sampling_is_index_and_epoch_reproducible(self):
        records = _sources()
        arrays = {
            "train-a": np.broadcast_to(
                np.asarray([0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0], dtype=np.float32),
                (8, 8, 8),
            ).copy()
        }
        first = TrainingPatchDataset(
            records,
            patch_shape=(8, 8, 8),
            samples_per_epoch=8,
            seed=91,
            arrays=arrays,
            mode_probabilities=(1.0, 0.0, 0.0),
        )
        second = TrainingPatchDataset(
            records,
            patch_shape=(8, 8, 8),
            samples_per_epoch=8,
            seed=91,
            arrays=arrays,
            mode_probabilities=(1.0, 0.0, 0.0),
        )
        sample_a = first[3]
        sample_b = second[3]
        self.assertEqual(sample_a["input_mode"], "extrema")
        self.assertEqual(sample_a["origin"], sample_b["origin"])
        torch.testing.assert_close(sample_a["input"], sample_b["input"])
        first.set_epoch(1)
        self.assertEqual(first[3]["input_mode"], "extrema")

    def test_validation_dataset_rejects_nonvalidation_sources(self):
        records = _sources()
        samples = (ValidationPatch("test-a", (0, 0, 0), "dense", 8),)
        with self.assertRaisesRegex(ValueError, "non-validation source"):
            ValidationPatchDataset(
                records,
                samples,
                patch_shape=(8, 8, 8),
                arrays={"validation-a": _wave_patch()},
            )

    def test_validation_manifest_freezes_source_coordinates_mode_and_seed(self):
        sources = _sources()
        first = create_validation_manifest(
            sources,
            {"validation-a": (16, 16, 16)},
            patch_shape=(8, 8, 8),
            patches_per_source=3,
            seed=14,
        )
        replay = create_validation_manifest(
            sources,
            {"validation-a": (16, 16, 16)},
            patch_shape=(8, 8, 8),
            patches_per_source=3,
            seed=14,
        )
        self.assertEqual(first, replay)
        self.assertEqual(tuple(sample.input_mode for sample in first), INPUT_MODES)
        self.assertTrue(all(0 <= start <= 8 for sample in first for start in sample.origin))

    def test_validation_evaluation_reports_normalized_and_original_errors(self):
        class ZeroModel(nn.Module):
            def forward(self, inputs, mode):
                return type("Output", (), {"reconstruction": torch.zeros_like(inputs)})()

        validation_source = (_sources()[1],)
        sample = (ValidationPatch("validation-a", (0, 0, 0), "dense", 5),)
        dataset = ValidationPatchDataset(
            validation_source,
            sample,
            patch_shape=(8, 8, 8),
            arrays={"validation-a": 2.0 * _wave_patch()},
            trace_seed_ratio=0.0,
            cluster_probability=0.0,
        )
        summary = evaluate_validation(
            ZeroModel(),
            DataLoader(dataset, batch_size=1),
            torch.device("cpu"),
        )
        cohort = summary["cohort"]
        self.assertAlmostEqual(cohort["normalized_mae"], 0.5)
        self.assertAlmostEqual(cohort["original_mae"], 1.0)
        self.assertEqual(len(cohort["depth_mae"]), 8)
        self.assertEqual(summary["small_amplitude_interval_normalized"], 0.05)

    def test_paired_validation_uses_same_input_and_reports_source_delta(self):
        class ZeroModel(nn.Module):
            def forward(self, inputs, mode):
                return type("Output", (), {"reconstruction": torch.zeros_like(inputs)})()

        class ConstantBaseline(nn.Module):
            def forward(self, inputs):
                return torch.full_like(inputs, 0.25)

        dataset = ValidationPatchDataset(
            (_sources()[1],),
            (ValidationPatch("validation-a", (0, 0, 0), "dense", 5),),
            patch_shape=(8, 8, 8),
            arrays={"validation-a": 2.0 * _wave_patch()},
            trace_seed_ratio=0.0,
            cluster_probability=0.0,
        )
        summary = evaluate_validation(
            ZeroModel(), DataLoader(dataset, batch_size=1), torch.device("cpu"),
            comparison_model=ConstantBaseline(), frozen_boundary=0.0,
        )
        self.assertAlmostEqual(summary["cohort"]["normalized_mae"], 0.5)
        self.assertAlmostEqual(summary["p0b"]["cohort"]["normalized_mae"], 0.625)
        self.assertAlmostEqual(summary["p0b"]["paired_per_source_normalized_mae_delta"]["validation-a"], -0.125)
        with self.assertRaisesRegex(ValueError, "no longer match"):
            train_3d_nvae.validation_mae(
                ZeroModel(), DataLoader(dataset, batch_size=1), torch.device("cpu"), "0" * 64,
            )


class NvaeModelAndLossTests(unittest.TestCase):
    @unittest.skipUnless(
        (Path(torch.hub.get_dir()) / "checkpoints" / "alexnet-owt-7be5be79.pth").is_file(),
        "pretrained AlexNet weights are not cached locally",
    )
    def test_actual_slice_lpips_and_nvae_objective_backward_without_download(self):
        torch.set_num_threads(1)
        with mock.patch("torch.hub.download_url_to_file", side_effect=RuntimeError("network disabled")):
            lpips_loss = SliceLPIPSLoss()
        model = HierarchicalNVAE3D((8, 8, 16), 2, 2, 1)
        inputs = torch.randn(1, 1, 8, 8, 16)
        target = torch.randn_like(inputs)
        output = model(inputs, mode="mean")
        loss = compute_nvae_loss(output, target, lpips_fn=lpips_loss)
        self.assertTrue(torch.isfinite(loss.total))
        self.assertGreater(float(loss.lpips.detach()), 0.0)
        loss.total.backward()
        self.assertTrue(torch.isfinite(model.output_head.weight.grad).all())

    def test_mean_rollout_shapes_repeats_and_prior_decode(self):
        torch.manual_seed(4)
        model = HierarchicalNVAE3D()
        inputs = torch.randn(1, 1, 32, 32, 64)
        first = model(inputs, mode="mean")
        second = model(inputs, mode="mean")
        self.assertEqual(tuple(first.reconstruction.shape), tuple(inputs.shape))
        self.assertEqual(len(first.groups), 4)
        self.assertEqual(tuple(first.retrieval_feature.shape), (1, 8 * 4 * 4 * 8))
        torch.testing.assert_close(first.reconstruction, second.reconstruction, rtol=0.0, atol=0.0)
        torch.testing.assert_close(first.retrieval_feature, second.retrieval_feature, rtol=0.0, atol=0.0)
        prior = model.decode_prior(batch_size=2, generator=torch.Generator().manual_seed(7))
        self.assertEqual(tuple(prior.shape), (2, 1, 32, 32, 64))
        summary = model.architecture_summary()
        self.assertEqual(summary["downsample_steps"], 3)
        self.assertEqual(summary["latent_scales"], ((4, 4, 8), (8, 8, 16)))
        self.assertEqual(summary["padding_mode"], "reflect")
        self.assertEqual(summary["output_head_kernel_size"], 1)
        self.assertEqual(
            summary["encoder_feature_shapes"],
            ((16, 32, 32, 64), (32, 16, 16, 32), (64, 8, 8, 16), (64, 4, 4, 8)),
        )
        self.assertEqual(model.output_head.kernel_size, (1, 1, 1))
        for module in model.modules():
            if isinstance(module, nn.Conv3d) and module.padding != (0, 0, 0):
                self.assertEqual(module.padding_mode, "reflect")
        initial_losses = compute_nvae_loss(first, inputs, beta=0.001, lpips_weight=0.0)
        self.assertAlmostEqual(float(initial_losses.raw_kl.detach()), 0.0, places=6)

    def test_lr_warmup_scheduler_ramps_linearly_then_cosine_decays(self):
        model = nn.Linear(2, 2)
        config = TrainingConfig(
            epochs=10,
            learning_rate=5e-4,
            lr_warmup_epochs=5,
            lr_warmup_start_lr=1e-6,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        scheduler = build_lr_scheduler(optimizer, config)
        lrs = []
        for _ in range(config.epochs):
            lrs.append(float(optimizer.param_groups[0]["lr"]))
            optimizer.step()
            scheduler.step()
        self.assertAlmostEqual(lrs[0], 1e-6, places=10)
        self.assertAlmostEqual(lrs[4], 5e-4, places=10)
        for earlier, later in zip(lrs[:4], lrs[1:5]):
            self.assertLess(earlier, later)
        for earlier, later in zip(lrs[4:-1], lrs[5:]):
            self.assertGreater(earlier, later)

    def test_seeded_stochastic_forward_backward_reaches_every_group(self):
        torch.set_num_threads(1)
        model = HierarchicalNVAE3D(input_shape=(8, 8, 8), base_width=2, latent_channels=2, groups_per_scale=1)
        inputs = torch.randn(1, 1, 8, 8, 8)
        output_a = model(inputs, mode="sample", generator=torch.Generator().manual_seed(12))
        output_b = model(inputs, mode="sample", generator=torch.Generator().manual_seed(12))
        torch.testing.assert_close(output_a.reconstruction, output_b.reconstruction)
        losses = compute_nvae_loss(
            output_a,
            torch.randn_like(inputs),
            beta=0.001,
            lpips_weight=0.0,
        )
        losses.total.backward()
        for scale in (model.coarse_latents, model.mid_latents):
            for head in scale.posterior_heads:
                self.assertIsNotNone(head.weight.grad)
                self.assertTrue(torch.isfinite(head.weight.grad).all())
            for head in scale.prior_heads:
                self.assertIsNotNone(head.weight.grad)
                self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_gaussian_kl_total_and_warmup_are_exact(self):
        zero = torch.zeros(2, 1, 2, 2, 2)
        torch.testing.assert_close(gaussian_kl_per_example(zero, zero, zero, zero), torch.zeros(2))
        mean = torch.ones_like(zero)
        kl = gaussian_kl_per_example(mean, zero, zero, zero)
        self.assertTrue(torch.all(kl > 0))
        group = GaussianGroup(mean, zero, zero, zero)
        output = NVAEOutput(torch.ones_like(zero), (group, group), mean.flatten(1))
        target = torch.zeros_like(zero)
        breakdown = compute_nvae_loss(
            output,
            target,
            beta=0.001,
            warmup_factor=0.5,
            lpips_weight=0.0,
        )
        self.assertAlmostEqual(float(breakdown.mae), 1.0)
        self.assertAlmostEqual(float(breakdown.raw_kl), float(2.0 * kl.mean()))
        self.assertAlmostEqual(
            float(breakdown.total),
            float(breakdown.mae + 0.0005 * breakdown.kl_per_voxel),
            places=7,
        )
        self.assertEqual(kl_warmup_factor(0, 10), 0.1)
        self.assertEqual(kl_warmup_factor(9, 10), 1.0)


class NvaeResumeTests(unittest.TestCase):
    def test_validation_plot_labels_and_shared_amplitude_scale(self):
        import matplotlib.pyplot as plt

        dataset = ValidationPatchDataset(
            (_sources()[1],),
            (ValidationPatch("validation-a", (0, 0, 0), "dense", 5),),
            patch_shape=(8, 8, 8),
            arrays={"validation-a": 2.0 * _wave_patch()},
            trace_seed_ratio=0.0,
            cluster_probability=0.0,
        )
        config = TrainingConfig(input_shape=(8, 8, 8), base_width=2, latent_channels=2, groups_per_scale=1, lpips_weight=0.0)
        model = HierarchicalNVAE3D((8, 8, 8), 2, 2, 1)
        fig, metrics = train_3d_nvae._example_figure(
            model, dataset[0], "Validation", torch.device("cpu"), 4, config, None,
        )
        try:
            title = fig._suptitle.get_text()
            for label in ("epoch 4", "validation-a", "mode dense", "seed 5", "MAE", "LPIPS", "KL/voxel", "total"):
                self.assertIn(label, title)
            self.assertIn(f"MAE {metrics['mae']:.5g}", title)
            image_axes = [axis for axis in fig.axes if axis.images]
            self.assertEqual(len(image_axes), 6)
            self.assertEqual(len({axis.images[0].get_clim() for axis in image_axes}), 1)
        finally:
            plt.close(fig)

    def test_epoch_boundary_checkpoint_resume_matches_uninterrupted_step(self):
        torch.set_num_threads(1)
        config = TrainingConfig(
            input_shape=(8, 8, 8),
            base_width=2,
            latent_channels=2,
            groups_per_scale=1,
            batch_size=1,
            samples_per_epoch=1,
            epochs=2,
            learning_rate=1e-3,
            beta=0.001,
            kl_warmup_epochs=0,
            lpips_weight=0.0,
        )
        sources = _sources()
        inputs = torch.randn(1, 1, 8, 8, 8)
        targets = torch.randn_like(inputs)
        batches = [{"input": inputs, "target": targets}]

        torch.manual_seed(33)
        uninterrupted = HierarchicalNVAE3D((8, 8, 8), 2, 2, 1)
        uninterrupted_optimizer = torch.optim.Adam(uninterrupted.parameters(), lr=config.learning_rate)
        uninterrupted_scheduler = build_lr_scheduler(uninterrupted_optimizer, config)
        uninterrupted_model_rng = torch.Generator().manual_seed(33)
        uninterrupted_loader_rng = torch.Generator().manual_seed(34)
        first_metrics, _ = train_one_epoch(
            uninterrupted,
            batches,
            uninterrupted_optimizer,
            torch.device("cpu"),
            uninterrupted_model_rng,
            epoch_index=0,
            config=config,
            lpips_fn=None,
        )
        self.assertTrue(np.isfinite(first_metrics["total"]))
        uninterrupted_scheduler.step()

        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_path = Path(temporary) / "latest.pt"
            save_training_checkpoint(
                checkpoint_path,
                model=uninterrupted,
                optimizer=uninterrupted_optimizer,
                scheduler=uninterrupted_scheduler,
                config=config,
                sources=sources,
                completed_epochs=1,
                global_step=1,
                best_validation_mae=1.0,
                model_generator=uninterrupted_model_rng,
                loader_generator=uninterrupted_loader_rng,
            )
            train_one_epoch(
                uninterrupted,
                batches,
                uninterrupted_optimizer,
                torch.device("cpu"),
                uninterrupted_model_rng,
                epoch_index=1,
                config=config,
                lpips_fn=None,
            )
            uninterrupted_scheduler.step()
            expected = {key: value.detach().clone() for key, value in uninterrupted.state_dict().items()}

            resumed = HierarchicalNVAE3D((8, 8, 8), 2, 2, 1)
            resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=config.learning_rate)
            resumed_scheduler = build_lr_scheduler(resumed_optimizer, config)
            resumed_model_rng = torch.Generator().manual_seed(999)
            resumed_loader_rng = torch.Generator().manual_seed(998)
            completed, step, best = load_training_checkpoint(
                checkpoint_path,
                model=resumed,
                optimizer=resumed_optimizer,
                scheduler=resumed_scheduler,
                config=config,
                sources=sources,
                model_generator=resumed_model_rng,
                loader_generator=resumed_loader_rng,
            )
            self.assertEqual((completed, step, best), (1, 1, 1.0))
            train_one_epoch(
                resumed,
                batches,
                resumed_optimizer,
                torch.device("cpu"),
                resumed_model_rng,
                epoch_index=1,
                config=config,
                lpips_fn=None,
            )
            resumed_scheduler.step()
            for key, value in resumed.state_dict().items():
                torch.testing.assert_close(value, expected[key], rtol=0.0, atol=0.0)

    def test_synthetic_cli_checkpoint_resume_and_evaluation(self):
        torch.set_num_threads(1)

        class FixtureLPIPS(nn.Module):
            def forward(self, prediction, target):
                return (prediction - target).square().mean()

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_records = []
            for index in range(3):
                path = root / f"source-{index}.zarr"
                store = zarr.open_group(str(path), mode="w")
                store.create_array("seismic", data=_wave_patch((8, 8, 16)) * (index + 1))
                source_records.append(
                    {"source_id": f"source-{index}", "path": str(path), "key": "seismic"}
                )
            inventory = root / "sources.json"
            inventory.write_text(json.dumps(source_records), encoding="utf-8")
            manifests = root / "manifests"
            self.assertEqual(
                create_3d_nvae_manifests.main(
                    [
                        "--sources-json", str(inventory),
                        "--output-dir", str(manifests),
                        "--patch-shape", "8", "8", "16",
                    ]
                ),
                0,
            )
            source_manifest = manifests / "source_manifest.json"
            validation_manifest = manifests / "validation_manifest.json"
            boundary = root / "frozen-boundary.json"
            self.assertEqual(
                freeze_3d_nvae_amplitude.main([
                    "--source-manifest", str(source_manifest),
                    "--validation-manifest", str(validation_manifest),
                    "--output-json", str(boundary),
                ]),
                0,
            )
            common = [
                "--source-manifest", str(source_manifest),
                "--validation-manifest", str(validation_manifest),
                "--device", "cpu",
                "--epochs", "2",
                "--samples-per-epoch", "1",
                "--batch-size", "1",
                "--image-every", "2",
                "--validation-cohort-sha256", json.loads(boundary.read_text(encoding="utf-8"))["cohort_sha256"],
                "--authorize-training",
            ]
            with self.assertRaisesRegex(SystemExit, "Training is gated"):
                train_3d_nvae.main(common[:-1] + ["--output-dir", str(root / "not-authorized")])
            self.assertFalse((root / "not-authorized").exists())
            uninterrupted_dir = root / "uninterrupted"
            resumed_dir = root / "resumed"
            real_train_epoch = train_3d_nvae.train_one_epoch

            def interrupt_second_epoch(*args, **kwargs):
                if kwargs["epoch_index"] == 1:
                    raise RuntimeError("fixture interruption")
                return real_train_epoch(*args, **kwargs)

            with mock.patch.object(train_3d_nvae, "SliceLPIPSLoss", FixtureLPIPS):
                self.assertEqual(
                    train_3d_nvae.main(common + ["--output-dir", str(uninterrupted_dir)]),
                    0,
                )
                with mock.patch.object(train_3d_nvae, "train_one_epoch", side_effect=interrupt_second_epoch):
                    with self.assertRaisesRegex(RuntimeError, "fixture interruption"):
                        train_3d_nvae.main(common + ["--output-dir", str(resumed_dir)])
                checkpoint = resumed_dir / "latest.pt"
                self.assertTrue(checkpoint.is_file())
                self.assertEqual(
                    train_3d_nvae.main(
                        common + ["--output-dir", str(resumed_dir), "--resume", str(checkpoint)]
                    ),
                    0,
                )

            expected = torch.load(uninterrupted_dir / "latest.pt", map_location="cpu", weights_only=False)
            actual = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual((actual["completed_epochs"], actual["global_step"]), (2, 2))
            for key, value in expected["model_state"].items():
                torch.testing.assert_close(actual["model_state"][key], value, rtol=0.0, atol=0.0)
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            events = EventAccumulator(str(resumed_dir / "tensorboard"))
            events.Reload()
            self.assertEqual([item.step for item in events.Scalars("validation/mae")], [1, 2])
            self.assertEqual([item.step for item in events.Scalars("train/total")], [1, 2])
            learning_rates = events.Scalars("train/learning_rate")
            self.assertAlmostEqual(learning_rates[0].value, 1.0e-6, places=9)
            self.assertAlmostEqual(learning_rates[1].value, 1.0e-6 + (2.5e-3 - 1.0e-6) * 0.25, places=9)
            self.assertEqual([item.step for item in events.Images("training_examples/sample")], [2])
            self.assertTrue((resumed_dir / "representative_plots" / "epoch_0002" / "train.png").is_file())
            for mode in INPUT_MODES:
                self.assertEqual([item.step for item in events.Images(f"validation_examples/{mode}")], [2])
                self.assertTrue((resumed_dir / "representative_plots" / "epoch_0002" / f"validation_{mode}.png").is_file())
                self.assertEqual([item.step for item in events.Scalars(f"validation_examples/{mode}/mae")], [2])
            p0b_model = VAE3D(patch_shape=(8, 8, 16), base_ch=2, latent_dim=4)
            p0b_checkpoint = root / "synthetic-p0b.pt"
            torch.save({
                "model_state_dict": p0b_model.state_dict(),
                "patch_shape": [8, 8, 16],
                "base_ch": 2,
                "latent_dim": 4,
            }, p0b_checkpoint)
            p0b_sha256 = evaluate_3d_nvae._sha256_file(p0b_checkpoint)
            report = root / "report.json"
            evaluation_args = [
                "--source-manifest", str(source_manifest),
                "--validation-manifest", str(validation_manifest),
                "--checkpoint", str(checkpoint),
                "--device", "cpu",
                "--p0b-checkpoint", str(p0b_checkpoint),
                "--p0b-sha256", p0b_sha256,
                "--amplitude-boundary", str(boundary),
            ]
            self.assertEqual(
                evaluate_3d_nvae.main(evaluation_args + ["--output-json", str(report)]),
                0,
            )
            summary = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(summary["manifest_samples"], 3)
            self.assertEqual(set(summary["metrics"]["per_input_mode"]), set(INPUT_MODES))
            self.assertTrue(np.isfinite(summary["metrics"]["cohort"]["normalized_mae"]))
            self.assertEqual(summary["metrics"]["amplitude_boundary_status"], "frozen")
            self.assertEqual(set(summary["metrics"]["p0b"]["per_input_mode"]), set(INPUT_MODES))
            self.assertEqual(
                summary["metrics"]["cohort_sha256"],
                json.loads(boundary.read_text(encoding="utf-8"))["cohort_sha256"],
            )
            for source_id, delta in summary["metrics"]["p0b"]["paired_per_source_normalized_mae_delta"].items():
                candidate_mae = summary["metrics"]["per_source"][source_id]["normalized_mae"]
                p0b_mae = summary["metrics"]["p0b"]["per_source"][source_id]["normalized_mae"]
                self.assertAlmostEqual(delta, candidate_mae - p0b_mae)

            bad_hash_args = evaluation_args.copy()
            bad_hash_args[bad_hash_args.index("--p0b-sha256") + 1] = "0" * 64
            with self.assertRaisesRegex(ValueError, "P0b checkpoint SHA-256"):
                evaluate_3d_nvae.main(bad_hash_args + ["--output-json", str(root / "bad-hash.json")])
            self.assertFalse((root / "bad-hash.json").exists())

            validation_source = next(
                source for source in json.loads(source_manifest.read_text(encoding="utf-8"))["sources"]
                if source["split"] == "validation"
            )
            array = zarr.open_group(validation_source["path"], mode="r+")["seismic"]
            array[0, 0, 0] = 0.25
            with self.assertRaisesRegex(ValueError, "inputs and targets do not match"):
                evaluate_3d_nvae.main(evaluation_args + ["--output-json", str(root / "changed-data.json")])
            self.assertFalse((root / "changed-data.json").exists())

            payload = json.loads(validation_manifest.read_text(encoding="utf-8"))
            payload["samples"][0]["seed"] += 1
            validation_manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "validation manifest does not match"):
                evaluate_3d_nvae.main(
                    [
                        "--source-manifest", str(source_manifest),
                        "--validation-manifest", str(validation_manifest),
                        "--checkpoint", str(checkpoint),
                        "--output-json", str(root / "bad-report.json"),
                        "--device", "cpu",
                    ]
                )


if __name__ == "__main__":
    unittest.main()
