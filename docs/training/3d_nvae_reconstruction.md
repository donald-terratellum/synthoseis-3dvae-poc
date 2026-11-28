# Opt-in 3D NVAE-inspired reconstruction

This is a separate, opt-in experiment. It does not change `VAE3D`, the existing
training CLI, or tokenizer defaults. It is an independently implemented
hierarchical 3D model inspired by published concepts; it is not the original
NVAE implementation.

## Frozen implementation choices

- One signed amplitude channel; XYZ source patches have default shape
  `32x32x64`, three encoder downsampling steps, and no encoder-to-decoder skips.
  Spatial `Conv3d` layers default to `padding_mode="reflect"` (configurable via
  `--padding-mode`, falling back to `"replicate"` on 1-voxel grids) and a
  `1x1x1` `output_head` to suppress border/corner padding artifacts.
- Base width 16; the encoder widths are 16, 32, 64, 64. Two Gaussian groups
  (eight channels each) are used at `4x4x8` and two at `8x8x16`. Prior and
  posterior latent heads are zero-initialized with `logvar` clamped to
  `[-6, 6]` so training starts at `KL = 0` without early variance blow-up.
  The model's `architecture_summary()` reports the actual parameter count and
  tensor scales.
- Reconstruction uses a deterministic conditional-posterior-mean rollout for
  evaluation. Training uses reparameterized posterior samples; prior-only
  decoding is diagnostic. The retrieval feature is the flattened first
  coarsest posterior mean, with no learned projection or normalization.
- Each training sample selects exactly one base input mode with probabilities
  0.65 extrema, 0.30 Poisson-disc (20% voxel keep fraction, radius scale 0.85),
  or 0.05 dense. All modes then receive the same whole-trace XY cluster
  dropout (seed trace ratio 0.07, neighbor probability 0.8), including dense
  mode. The clean target is unchanged.
- No added noise, geometric transforms, or mask channel are enabled. These
  are deliberate zero-probability choices for this first implementation.
- After input corruption, both input and clean target use the maximum absolute
  observed input amplitude as a shared scale, floored at `1e-6`. Thus no clean
  target value is used to estimate inference-time scale. Empty extrema event
  sets and nonfinite patches raise errors; all-zero inputs use the explicit
  floor and remain finite.
- The objective is `MAE + 0.1 * slice LPIPS + 0.001 * KL-per-target-voxel`.
  KL is computed in FP32, sums each Gaussian group against its own conditional
  prior, then divides the per-example sum by target voxel count. The beta
  coefficient warms linearly over 10 epochs. The runner uses Adam with an
  initial learning rate of `2.5e-3`, a 5-epoch linear learning-rate warmup from
  `1.0e-6` (`--lr-warmup-epochs`, `--lr-warmup-start-lr`), cosine learning-rate
  decay over the remaining epochs, global gradient norm clipping at `1.0`
  (`--grad-clip-norm`), and no mixed precision.
  These are implementation defaults, not a training-budget approval.
- Validation coordinates, input modes, and corruption seeds are serialized in
  a separate validation manifest. Source-level splitting uses a seeded 80/10/10
  assignment; resolved array paths and optional source fingerprints are
  checked for cross-split reuse.
  Provenance beyond supplied IDs/fingerprints remains the data owner's
  responsibility.

## Manifest and execution flow

Create a JSON source inventory with `source_id`, `path`, and `key` fields;
include an independently verified `fingerprint` when available. Run
`scripts/create_3d_nvae_manifests.py` to inspect Zarr array metadata in
read-only mode, assign whole volumes to train/validation/final-test, and freeze
the validation patch/mask cohort. It does not open final-test stores. It refuses
to overwrite either manifest. To retain owner-reviewed source splits rather
than randomly assigning them, include a `split` field (`train`, `validation`,
or `final_test`) on every source and pass `--preserve-splits`.

For example, after preparing an owner-reviewed source list:

```bash
uv run python scripts/create_3d_nvae_manifests.py \
  --sources-json /path/to/approved_sources.json \
  --output-dir /path/to/frozen_nvae_manifests
```

`scripts/train_3d_nvae.py` reads only train sources for optimization and only
the fixed validation cohort for selection. It writes epoch-boundary checkpoints
with model, optimizer, scheduler, progress, RNG/sampler state, configuration,
and source-manifest identity. A restart must match both the serialized config
and manifest. It requires `--authorize-training`; use that flag only after
separate approval of data sources, resource limits, and training budget. A
weights-only restart is not a full-trajectory resume.

The runner writes TensorBoard scalar series for training loss components, KL,
learning rate and validation MAE under the run's `tensorboard` directory. Each
epoch by default it also logs one training sample and one fixed validation
sample per available input mode, selecting distinct validation sources where
possible and rotating the training sample by epoch. Like the pretrain-v2 plots, these show
input/prediction/target side by side for the center-X and center-Y sections,
with depth vertical. Images show
the epoch, source, origin, mode, seed, scale and that sample's deterministic
MAE, LPIPS, KL per voxel and weighted objective; shared amplitude limits are
derived from the input and target; predictions are shown unrescaled. PNG copies are saved under
`representative_plots`. Use `--image-every N` to change the cadence.
The images are fixed examples, not a representative performance guarantee.
Launch TensorBoard separately when needed:

```bash
uv run tensorboard --logdir /path/to/approved_run/tensorboard
```

The runner's explicit gate is intentional; the command below is an example
only, not authorization to start a run:

```bash
uv run python scripts/train_3d_nvae.py \
  --source-manifest /path/to/frozen_nvae_manifests/source_manifest.json \
  --validation-manifest /path/to/frozen_nvae_manifests/validation_manifest.json \
  --output-dir /path/to/approved_run \
  --authorize-training
```

`scripts/evaluate_3d_nvae.py` accepts a validation manifest only and reports
normalized and inverse-normalized errors, depth-resolved errors, shallow/deep
boundary bins, fixed `0.05` normalized near-zero prediction fractions, and
bottom-quartile target-amplitude errors. It cannot consume a final-test
manifest. Retrieval remains explicitly unresolved until independently valid
cross-source relevance labels and a matched P0b retrieval cohort are supplied;
the report records the top-group feature shape and normalization contract
without inventing a relevance target.

Before any substantive training, freeze the target-amplitude quartile and the
actual normalized inputs and targets for the validation cohort:

```bash
uv run python scripts/freeze_3d_nvae_amplitude.py \
  --source-manifest /path/to/frozen_nvae_manifests/source_manifest.json \
  --validation-manifest /path/to/frozen_nvae_manifests/validation_manifest.json \
  --output-json /path/to/frozen_nvae_manifests/amplitude_boundary.json
```

Freezing reads validation samples and requires the appropriate data approval;
it never reads final-test samples. The artifact records the cohort fingerprint,
manifest identities, corruption settings and target quartile. Keep it unchanged
and freeze it before training: the training CLI does not currently enforce
that ordering. Pass its `cohort_sha256` via `--validation-cohort-sha256` to
reject changed inputs, targets or scales at each validation epoch; the digest
is also part of the checkpoint configuration. Evaluation rejects changed
inputs, targets, scales or manifest settings before writing a report.

```bash
uv run python scripts/evaluate_3d_nvae.py \
  --source-manifest /path/to/frozen_nvae_manifests/source_manifest.json \
  --validation-manifest /path/to/frozen_nvae_manifests/validation_manifest.json \
  --checkpoint /path/to/approved_run/best.pt \
  --amplitude-boundary /path/to/frozen_nvae_manifests/amplitude_boundary.json \
  --p0b-checkpoint /path/to/verified_p0b.pt \
  --p0b-sha256 <approved-p0b-sha256> \
  --output-json /path/to/validation_report.json
```

The optional P0b arguments must be supplied together with the frozen amplitude
artifact. Both models receive the same input, target and scale in one pass;
P0b decodes its encoder mean, while NVAE uses its conditional mean rollout.
The report includes matched per-mode and per-source metrics and paired
per-source MAE differences. This clean-target comparison is not the historical
tokenizer recipe or an architecture-only comparison. Without the artifact,
NVAE-only evaluation labels its recomputed quartile `derived_not_frozen`.
Matched historical-recipe reporting, visualization, source-level uncertainty
and independently approved retrieval labels remain outstanding.

Historical Netherlands1-4 and Penobscot3D sources were used for train and
validation in earlier studies, so they are development data rather than fresh
independent confirmation. The inventory records duplicate copies of the
Netherlands stores; source lineage and content independence must still be
reviewed before selecting splits. Final-test access, further real-data smoke
tests, resource benchmarks, and training remain separate approval gates.

Focused synthetic-fixture tests are in `tests/test_nvae_reconstruction.py`.
They exercise the three corruption modes, trace dropout, normalization edge
cases, model sampling/gradients, analytic KL, and a synthetic Zarr manifest,
training, checkpoint/resume and evaluation flow without opening real seismic
stores or running substantive training. The end-to-end fixture uses a small
replacement perceptual loss; a separate forward/backward test uses real LPIPS
when AlexNet weights are already cached, and never downloads weights.
