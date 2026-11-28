# 3D NVAE-Inspired Seismic Reconstruction: Implementation, Anti-Edge-Artifact Updates, and Run 1 Results

Date: 2026-11-28  
Branch: `experiment/3d-nvae-seismic` (base commit `1e7e642773c0cf6d44efa564e56d5a7ed6ccd3a0`)

## 1. Context and Goals

Following the [3D NVAE-inspired reconstruction plan](../plans/2026-11-27__3d_nvae_inspired_reconstruction_plan.md) and [NVAE literature and feasibility summary](./2026-11-27-nvae-transformer-vae-literature.md), this work implements and trains an opt-in hierarchical 3D VAE for reconstructing clean dense `32 x 32 x 64` signed seismic amplitude patches from sparse inputs (depth-local extrema, Poisson-disc voxel sampling, and dense inputs with clustered whole-trace dropout).

Primary goals:
1. Replace the flat single-vector `mu` bottleneck with a **multi-level spatial hierarchical latent representation** (`4x4x8` and `8x8x16` Gaussian groups) inferred from a U-Net-like 3D residual encoder, **without** passing deterministic encoder-to-decoder U-Net skip connections directly into the generative decoder.
2. Eliminate **"window frame" border/edge artifacts** observed in early training plots and improve optimization stability via reflection-padded convolutions, a `1x1x1` output head, zero-initialized latent heads with clamped `logvar`, linear learning-rate warmup, and global gradient-norm clipping.
3. Keep the experiment strictly opt-in (leaving `VAE3D`, existing training CLIs, and tokenizer defaults untouched), verify all contracts with synthetic-fixture unit/integration tests, run a full 100-epoch training run on MPS, and evaluate the best checkpoint on the frozen validation cohort.

---

## 2. What Was Done

### Opt-in Implementation
- **Model (`src/nvae3d.py`)**: Implemented `HierarchicalNVAE3D`, `ResidualCell3d`, `_LatentScale`, `GaussianGroup`, and `NVAEOutput`, including deterministic conditional-mean rollout (`mode="mean"`), stochastic reparameterized training (`mode="sample"`), and diagnostic prior-only decoding (`decode_prior`).
- **Data & Manifests (`src/nvae_data.py`, `src/augmentations.py`, `scripts/create_3d_nvae_manifests.py`, `scripts/freeze_3d_nvae_amplitude.py`)**: Added source-level train/validation/final-test manifest generation (`162 / 25 / 18` synthetic Zarr sources), frozen validation cohort/mask serialization, shared input-derived max-abs amplitude normalization (floored at `1e-6`), and frozen validation amplitude-quartile fingerprinting.
- **Objective (`src/nvae_loss.py`)**: Implemented `MAE + 0.1 * slice LPIPS + beta * KL-per-target-voxel` with FP32 analytic per-group Gaussian KL normalized by target voxel count (`65,536`).
- **Training & Evaluation (`scripts/train_3d_nvae.py`, `scripts/evaluate_3d_nvae.py`)**: Added gated training runner (`--authorize-training`), epoch-boundary checkpointing (`best.pt`, `latest.pt`) with full RNG/optimizer/scheduler state for exact resume, TensorBoard scalar & side-by-side center-X/center-Y slice logging (`representative_plots/`), and validation evaluator with depth-resolved, per-mode, and bottom-quartile metrics.
- **Documentation (`docs/training/3d_nvae_reconstruction.md`, `docs/training/README.md`)**: Documented frozen implementation choices, CLI usage, and verification contracts.

### Anti-Edge-Artifact & Training Stability Updates
- **Reflection padding**: Switched spatial `Conv3d` layers to `padding_mode="reflect"` (configurable via `--padding-mode`, automatically falling back to `"replicate"` on 1-voxel grids) and a `1x1x1` `output_head` to suppress zero-padding border/corner artifacts.
- **Latent initialization & clamping**: Zero-initialized all prior and posterior latent heads and clamped `logvar` to `[-6.0, 6.0]` so training starts aligned at `KL = 0` without early variance blow-up.
- **Optimization stability**: Added 5-epoch linear LR warmup (`1.0e-6 -> 5.0e-4`), cosine decay over the remaining 95 epochs, and global gradient-norm clipping (`max_norm = 1.0`).

### Verification
- `uv run python -m pytest tests/test_nvae_reconstruction.py tests/test_input_augmentations.py -q`: **51 passed** (covering all three input modes, clustered trace dropout, scaling edge cases, model shapes/gradients/deterministic rollout, analytic KL, synthetic Zarr manifest/train/resume parity, and real cached LPIPS forward/backward).

---

## 3. Deep Learning Model Design & Architecture

`HierarchicalNVAE3D` (`1,885,969` trainable parameters, FP32):

| Stage | Module | Tensor Shape `(C, X, Y, Z)` | Notes |
| --- | --- | --- | --- |
| Input | — | `(1, 32, 32, 64)` | Single signed continuous amplitude channel |
| Encoder stem | `Conv3d(3x3x3, reflect)` + `ResidualCell3d` | `(16, 32, 32, 64)` | GroupNorm + SiLU |
| Encoder down 1 | `Conv3d(k=4, s=2, p=1, reflect)` + `ResidualCell3d` | `(32, 16, 16, 32)` | Halving step 1 |
| Encoder down 2 | `Conv3d(k=4, s=2, p=1, reflect)` + `ResidualCell3d` | `(64, 8, 8, 16)` | Halving step 2; feeds mid posterior |
| Encoder down 3 | `Conv3d(k=4, s=2, p=1, reflect)` + `ResidualCell3d` | `(64, 4, 4, 8)` | Halving step 3; feeds coarse posterior |
| Coarse latents | 2 Gaussian groups (`_LatentScale`) | `2 x (8, 4, 4, 8)` | `2,048` latent scalars; residual posterior over conditional prior |
| Coarse → Mid | Trilinear 2x upsample + `Conv3d(1x1x1)` + `ResidualCell3d` | `(32, 8, 8, 16)` | Top-down state transition |
| Mid latents | 2 Gaussian groups (`_LatentScale`) | `2 x (8, 8, 8, 16)` | `16,384` latent scalars; residual posterior over conditional prior |
| Decoder up 1 | Trilinear 2x upsample + `Conv3d(3x3x3, reflect)` + `ResidualCell3d` | `(16, 16, 16, 32)` | No encoder-to-decoder U-Net skips |
| Decoder up 2 | Trilinear 2x upsample + `Conv3d(3x3x3, reflect)` + `ResidualCell3d` | `(16, 32, 32, 64)` | No encoder-to-decoder U-Net skips |
| Output head | `Conv3d(16 -> 1, k=1)` | `(1, 32, 32, 64)` | Unclamped signed continuous amplitude |

- **Total hierarchical latents**: 4 Gaussian groups across 2 scales (`18,432` latent scalars per patch).
- **Deterministic inference**: Conditional-posterior-mean rollout (`mode="mean"`).
- **Retrieval feature**: Flattened coarsest posterior mean (`group 0`), dimension `1,024` (`8 * 4 * 4 * 8`), unnormalized. Retrieval evaluation remains explicitly `unresolved` until independently valid cross-source relevance labels are supplied.
- **Training recipe (Run 1)**:
  - Splits: `162` train / `25` validation / `18` final-test synthetic Zarr sources (final-test untouched).
  - Input modes: `65%` depth-local extrema, `30%` Poisson-disc (`20%` keep fraction, `radius_scale=0.85`), `5%` dense; all modes receive clustered XY whole-trace dropout (`seed_ratio=0.07`, `cluster_prob=0.8`).
  - Objective: `MAE + 0.1 * slice_LPIPS + 0.001 * KL_per_voxel` with 10-epoch linear KL beta warmup.
  - Optimization: Adam, `batch_size=1`, `1,024` patches/epoch, `100` epochs (`102,400` optimizer steps), LR warmup `1e-6 -> 5e-4` over 5 epochs then cosine decay to `0`, global grad norm clip `1.0`, FP32 on Apple Silicon MPS.

---

## 4. Performance Summary (Run 1)

### Training Progression & Best Epoch
Run 1 completed all **100 epochs** (`102,400` steps) cleanly with exit code `0`.

- **Best epoch: Epoch 97** (`validation_mae = 0.064896`, `train_mae = 0.063210`, `train_lpips = 0.032730`, `train_kl_per_voxel = 0.7684`, `lr = 2.14e-6`, `train_grad_norm = 0.864`).

| Epoch | Val MAE | Train MAE | Train LPIPS | Train KL/vox | Group 0 KL | Group 1 KL | Group 2 KL | Group 3 KL | LR | Grad Norm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.190443 | 0.238684 | 0.386377 | 0.0096 | 20.5 | 41.4 | 255.7 | 311.9 | 1.00e-6 | 2.003 |
| 5 | 0.125444 | 0.139788 | 0.142625 | 10.6767 | 86,269.7 | 429,334.8 | 88,203.6 | 95,899.7 | 5.00e-4 | 4.543 |
| 10 | 0.091727 | 0.101546 | 0.095853 | 9.8828 | 2,468.3 | 272,935.2 | 183,176.9 | 189,095.8 | 4.97e-4 | 4.296 |
| 20 | 0.083917 | 0.085193 | 0.066223 | 0.8657 | 2,807.7 | 3,252.9 | 25,396.9 | 25,275.6 | 4.70e-4 | 3.458 |
| 40 | 0.073892 | 0.074137 | 0.048293 | 0.8445 | 1,651.1 | 974.7 | 26,841.3 | 25,880.9 | 3.53e-4 | 2.749 |
| 60 | 0.071158 | 0.069063 | 0.038793 | 0.8100 | 776.7 | 448.6 | 26,531.9 | 25,328.7 | 1.93e-4 | 2.083 |
| 80 | 0.066179 | 0.064002 | 0.033977 | 0.7822 | 853.0 | 296.0 | 25,731.5 | 24,380.9 | 5.67e-5 | 1.180 |
| **97 (best)** | **0.064896** | **0.063210** | **0.032730** | **0.7684** | **705.7** | **290.4** | **25,294.5** | **24,068.9** | **2.14e-6** | **0.864** |
| 100 | 0.064901 | 0.062690 | 0.031998 | 0.7707 | 707.3 | 296.7 | 25,388.0 | 24,117.1 | 1.34e-7 | 0.932 |

All four hierarchical latent groups remained active throughout training with no posterior collapse and smoothly bounded gradients.

### Frozen Validation Evaluation (`best.pt`, Epoch 97)
Evaluated with `scripts/evaluate_3d_nvae.py` across all **75 frozen validation patches** (25 validation sources × 3 input modes = `4,915,200` voxels) using deterministic conditional-mean rollout and the frozen validation amplitude boundary (`bottom_quartile_target_abs_boundary = 0.090987`):

| Cohort / Mode | Samples | Norm MAE | Norm RMSE | Orig MAE | Orig RMSE | First-8 Depth MAE | Interior Depth MAE | Last-8 Depth MAE | Bottom-Quartile MAE | Near-Zero Pred Frac (`abs <= 0.05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pooled (all modes)** | **75** | **0.064896** | **0.097557** | **15.6826** | **27.4846** | **0.072303** | **0.062956** | **0.069131** | **0.058537** | **0.1457** |
| Dense (+ trace dropout) | 25 | 0.058047 | 0.088358 | 12.6563 | 20.8352 | 0.063133 | 0.056749 | 0.060746 | 0.055595 | 0.1367 |
| Extrema (+ trace dropout) | 25 | 0.064006 | 0.095096 | 18.7945 | 33.9236 | 0.076930 | 0.060687 | 0.071001 | 0.056691 | 0.1496 |
| Poisson (+ trace dropout) | 25 | 0.072636 | 0.108174 | 15.5970 | 26.1016 | 0.076848 | 0.071432 | 0.075644 | 0.063811 | 0.1508 |

*(Signed means are well-centered: pooled predicted mean `-0.003864` vs target mean `-0.004620`.)*

---

## 5. Where to Find the Best Saved Model & Run Artifacts

All training artifacts live outside Git on `/Volumes/CrucialX9`:

- **Best model checkpoint (Epoch 97)**:  
  `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/best.pt`  
  - Size: `7.3 MiB`
  - SHA-256: `38ce8c449c93d87b6ff509a8114b296d96a2c3e78cd28b36aa47593abf149ce2`
  - `selected_epoch`: `97`, `validation_mae`: `0.0648962258050839`
- **Final epoch checkpoint (Epoch 100, resumable state)**:  
  `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/latest.pt` (`22 MiB`)
- **Validation evaluation report (with matched P0b metrics)**:  
  `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/validation_report.json`
- **Epoch metrics log**:  
  `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/metrics.jsonl`
- **TensorBoard logs & representative slice PNGs**:  
  - `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/tensorboard/`
  - `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/representative_plots/`
- **Frozen manifests & training log**:  
  - `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/source_manifest.json` (`sha256: cc18d38421f9ccccc3975458b5262d550812dd2d094fdee64d2b6e18b0b5de51`)
  - `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/validation_manifest.json` (`sha256: 9a3bf8f08baba2d474f9aa3f25ca3b1fa97f861f53192aa1fbdf6d78124118e0`)
  - `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/amplitude_boundary.json` (`cohort_sha256: e9b0cc5ffc1c48b9087bbf920e2d95c825c185e9366961be6f257844ddda227d`)
  - `/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/training.log`

### Loading `best.pt` for Future Inference
```python
import torch
from src.nvae3d import HierarchicalNVAE3D

ckpt = torch.load(
    "/Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/best.pt",
    map_location="cpu",
    weights_only=False,
)
cfg = ckpt["training_config"]
model = HierarchicalNVAE3D(
    input_shape=tuple(cfg["input_shape"]),
    base_width=cfg["base_width"],
    latent_channels=cfg["latent_channels"],
    groups_per_scale=cfg["groups_per_scale"],
    padding_mode=cfg["padding_mode"],
)
model.load_state_dict(ckpt["model_state"])
model.eval()
# Deterministic conditional-mean reconstruction:
# out = model(x, mode="mean")  # x: (B, 1, 32, 32, 64)
```

---

## 6. Commands: Training, Resume, Evaluation, and TensorBoard

Make sure you are on the `experiment/3d-nvae-seismic` branch inside `synthoseis-3dvae-poc` before running these commands.

### Training (Run 1 Configuration)
`scripts/train_3d_nvae.py` requires `--authorize-training` as an explicit gate. To reproduce Run 1 (or launch a new run with a new `--output-dir` / `--seed`):

```bash
uv run python scripts/train_3d_nvae.py \
  --source-manifest /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/source_manifest.json \
  --validation-manifest /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/validation_manifest.json \
  --output-dir /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1 \
  --device mps \
  --epochs 100 \
  --samples-per-epoch 1024 \
  --batch-size 1 \
  --learning-rate 5e-4 \
  --lr-warmup-epochs 5 \
  --lr-warmup-start-lr 1e-6 \
  --grad-clip-norm 1.0 \
  --padding-mode reflect \
  --beta 0.001 \
  --kl-warmup-epochs 10 \
  --lpips-weight 0.1 \
  --seed 20261127 \
  --image-every 1 \
  --validation-cohort-sha256 e9b0cc5ffc1c48b9087bbf920e2d95c825c185e9366961be6f257844ddda227d \
  --authorize-training
```

- **Resuming**: pass `--resume /path/to/run/latest.pt` with the identical manifest and training config flags to resume from the last completed epoch boundary.
- **Note**: `--learning-rate` defaults to `2.5e-3` in the CLI, so explicitly pass `--learning-rate 5e-4` to match Run 1.

### TensorBoard
To inspect training curves, per-group KL, and side-by-side center-X/center-Y reconstruction plots:

```bash
uv run tensorboard --logdir /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/tensorboard
```

### Validation Evaluation
```bash
uv run python scripts/evaluate_3d_nvae.py \
  --source-manifest /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/source_manifest.json \
  --validation-manifest /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/validation_manifest.json \
  --checkpoint /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/best.pt \
  --amplitude-boundary /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1-manifests/amplitude_boundary.json \
  --output-json /Volumes/CrucialX9/3dvae-poc_checkpoints/3d-nvae-20261127-run1/validation_report.json
```

---

## 7. Downstream Use: Encoder-Only `mu` Latents, Cloud Compression, and Segmentation Fine-Tuning

### Can the encoder be separated and `mu` used as a compressed patch proxy?
**Yes.** Because `HierarchicalNVAE3D` has **no deterministic encoder-to-decoder U-Net skip connections**, all information from the input seismic patch enters the generative decoder strictly through the four hierarchical latent tensors:
- **Coarse scale (`4x4x8`)**: `mu_0`, `mu_1` — each `(8, 4, 4, 8)` (`2,048` floats total).
- **Mid scale (`8x8x16`)**: `mu_2`, `mu_3` — each `(8, 8, 8, 16)` (`16,384` floats total).

Key practical details for local encoding → cloud transfer:
- **Compression ratio**: An input patch has `32 x 32 x 64 = 65,536` floats (`256 KiB` FP32 / `128 KiB` FP16). Sending all four `mu` tensors is `18,432` floats (**3.56x compression**: `72 KiB` FP32 / `36 KiB` FP16) and preserves full reconstruction fidelity.
- **Which `mu` tensors to keep**: In Run 1, the mid-scale groups (`group 2` KL ≈ `25,295`, `group 3` KL ≈ `24,069`) carry vastly more spatial information than the coarse groups (`group 0` KL ≈ `706`, `group 1` KL ≈ `290`). For fine-grained spatial tasks like fault, onlap, or channel segmentation, **retain all 4 `mu` tensors** rather than only `mu_0` (`1,024` floats, 64x compression).
- **Important NVAE boundary nuance**: In `HierarchicalNVAE3D`, `mu_1`, `mu_2`, and `mu_3` are *conditional* posterior means computed sequentially using the top-down `state`. Therefore, local encoding requires running the encoder **plus** the top-down latent-inference path (`coarse_seed`, `coarse_latents`, `coarse_to_mid`, `mid_latents`) in `mode="mean"`. Once `(mu_0, mu_1, mu_2, mu_3)` are saved, decoding them back into a `32x32x64` volume uses **only** `(mu_0, mu_1, mu_2, mu_3)` and the decoder-side modules (`coarse_seed`, `latent_projections`, `state_updates`, `coarse_to_mid`, `decoder_up1`, `decoder_up2`, `output_head`) — the input seismic patch and `encoder_*` weights are no longer needed.

### Parity Test Requirement (Before Splitting Local Encode / Cloud Decode)
`src/nvae3d.py` currently exposes `forward(inputs, mode="mean"|"sample")` and `decode_prior()`, not separate `encode()` / `decode_from_latents()` methods. **Yes — before relying on split local-encode / cloud-decode workflows, add those two methods and run a parity test** verifying that:
1. `recon_full = model(x, mode="mean").reconstruction`
2. `mus = model.encode(x, mode="mean")` → `recon_split = model.decode_from_latents(mus)`
3. `torch.allclose(recon_full, recon_split, atol=1e-6)` passes on real and synthetic patches using `best.pt`.

This guarantees zero drift between full-model inference and decoupled encoder/decoder execution.

### Fine-Tuning Patterns for Segmentation (Faults, Onlap Surfaces, Channels)
When adapting `best.pt` to supervised 3D segmentation (with updated label arrays, segmentation losses such as BCEWithLogits/Focal + Dice, and patch sampling that oversamples patches containing the target geological feature):

1. **Full-model fine-tuning**:
   - Replace `output_head` (`Conv3d(16, 1, kernel_size=1)`) with a segmentation head (`Conv3d(16, num_classes, kernel_size=1)` or a small multi-layer head).
   - Initialize the new head with small random weights (or zero weights for a single final `1x1x1` conv; avoid all-zero weights on multi-layer heads, which block gradients). For rare features like faults, initializing the final bias to `log(p / (1 - p))` prevents early all-background collapse.
   - Load all matching pretrained weights from `best.pt` and unfreeze the entire model (typically with a lower LR on pretrained layers than on the new head).
2. **Frozen-encoder / decoder-only fine-tuning**:
   - Freeze `encoder_stem`, `encoder_down1..3`, and the posterior heads (or precompute and cache `(mu_0, mu_1, mu_2, mu_3)` offline with `torch.no_grad()`).
   - Replace and re-initialize `output_head` as above, and update only the decoder-side weights (`decoder_up1`, `decoder_up2`, `output_head`, and optionally `latent_projections` / `state_updates` / `coarse_to_mid` if decoding from cached `mu` tensors).
3. **Cloud downstream model on precomputed `mu` tensors**:
   - Compute `(mu_0, mu_1, mu_2, mu_3)` locally on `best.pt` in `mode="mean"` (and optionally save in FP16 after checking numerical parity), transfer the compressed `mu` tensors to the cloud, and feed them into either the pretrained decoder backbone or a larger cloud segmentation/foundation architecture.

---

## Footnote: Matched P0b Reference Comparison

On the same 75-patch frozen validation cohort (identical corrupted inputs, clean targets, and shared input-derived scales; deterministic posterior-mean decoding for both models; P0b checkpoint `checkpoints/geoaware_p0b_r2_seed20260926_r2/vae_best.pt`, SHA-256 `090e6f14e9f68941b468a7189e22a7c2dfc41de8571efa7e9ccff5273c5f439b`), 3D NVAE Run 1 (`best.pt`, epoch 97) outperformed P0b on **25/25 validation sources**: pooled normalized MAE `0.064896` vs `0.133002` (**-51.2%**), extrema `0.064006` vs `0.118959` (**-46.2%**), Poisson `0.072636` vs `0.157486` (**-53.9%**), dense `0.058047` vs `0.122560` (**-52.6%**), first-8 depth MAE `0.072303` vs `0.147375`, last-8 depth MAE `0.069131` vs `0.137023`, and bottom-quartile MAE `0.058537` vs `0.089454`. Note that this matched clean-target evaluation compares full systems trained under different data/input protocols rather than an isolated architecture-only control, and real-data + independent-seed confirmation remain separate future steps.
