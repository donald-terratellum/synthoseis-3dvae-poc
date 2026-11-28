# Plan: 3D NVAE-inspired seismic reconstruction

Date: 2026-11-27

Status: planning only. This document does not authorize implementation,
training, branch switching, copying third-party code, or model adoption.
Provisional numeric gates and the training budget require owner review before
the first training run.

## 1. Context and decisions

The [NVAE literature and feasibility summary](../sessions/2026-11-27-nvae-transformer-vae-literature.md)
describes the intended hierarchical VAE, technical limitations, and the 24-GiB
Mac mini. The [S1/S2/S3 outcome](../sessions/2026-11-27-streamed-overlap-s1-s2-s3-outcome.md)
records the earlier run, its incomplete final verification, poor visual
reconstructions, and the requested Git branch point. The
[sister-project screen](../sessions/2026-10-07-pretrain-v2-top5-architecture-loss-screen.md)
explains why its 128-cubed U-Net results cannot be directly compared with POC
patch metrics.

Owner decisions for this plan:

- Prioritize reconstructing a clean dense patch from sparse seismic extrema.
  Evaluate latent retrieval separately; it is not an initial success gate.
- Train primarily with sparse inputs and evaluate both sparse and dense inputs.
- Compare primarily with P0b and, where a defensible matched evaluation is
  feasible, also with the sister repository's U-Net.
- Benchmark the actual model and propose a training budget for **separate
  approval**. Propose measurable outcome criteria for review before training.
- Use one amplitude channel and three downsampling steps:
  `32x32x64 -> 16x16x32 -> 8x8x16 -> 4x4x8`, with corresponding
  upsampling. Prefer FP16 only if the actual model and operations are accurate
  and reliable; otherwise use FP32. FP64 is not the default.

The user's hypothesis about seismic feature sizes motivates the three-step
schedule, but feature-map size is not the same as receptive-field size, and
zero-mean amplitude alone does not determine the required depth.

## 2. Research questions and comparison

1. Can a small hierarchical 3D VAE improve sparse-to-clean reconstruction,
   particularly at the top and bottom of the patch and in low-amplitude regions,
   compared with the existing P0b checkpoint on identical input/target pairs?
2. Is the candidate practical on the Mac at an approved precision and batch
   size? Are its results repeatable on new sources and another training seed?
3. What useful reconstruction and retrieval information is retained in
   deterministic hierarchical posterior means? This is diagnostic, not a
   substitute for reconstruction or evidence that one group equals a mu128.
4. Can a representative sister U-Net checkpoint be compared on the same
   source voxels and sparse observation mask? If not, report the reason and do
   not substitute its historical workbook loss as a matched result.

The candidate differs from P0b in architecture, training input/target protocol,
initialization, and possibly losses. A matched **evaluation** compares useful
outcomes, but does not attribute a gain or loss to architecture alone. An
architecture-only claim would require a separately approved matched-training
control, with comparable data, objective, budget and selection.

## 3. Branch and working-tree preparation

The intended base is `experiment/streamed-overlap-retrieval` at
`1e7e642773c0cf6d44efa564e56d5a7ed6ccd3a0`, not the later streamed
implementation branch. Verify the branch still resolves to that exact commit
before branching. Proposed new branch name: `experiment/3d-nvae-seismic`.

The present worktree is dirty and contains untracked context, including this
plan and both linked 2026-11-27 session summaries. A new branch at the base will
not automatically contain those documents or later streamed implementation
files. Ask the owner to choose a new worktree location; then, after approval:

1. Inspect `git status --short --branch`, `git branch -vv`,
   `git worktree list` and `git rev-parse experiment/streamed-overlap-retrieval`.
2. Confirm the new path and proposed branch name are unused, then create a
   separate worktree and branch at the **verified commit**. For example, with
   the owner's selected empty location:

   ```sh
   git worktree add -b experiment/3d-nvae-seismic <new-empty-path> \
     1e7e642773c0cf6d44efa564e56d5a7ed6ccd3a0
   ```

3. Deliberately preserve/transfer this plan and the two cited untracked session
   summaries into that worktree, after checking destination conflicts and with
   owner approval. Follow the specific instructions below. Do not copy all dirty
   files, reset, stash or alter the current worktree. Keep external data,
   checkpoints and logs separately.

### Transfer the ignored plan and its context

The plan is currently excluded by `docs/plans/` in the local
`.git/info/exclude`; it is not tracked, is absent from ordinary `git status`,
and will not follow a branch or worktree automatically. This local exclude is
shared by linked worktrees, so copying the plan alone does not make Git track
it in the new worktree. The two linked session summaries are untracked but were
not ignored at review time. Do not change the exclude rule globally merely to
transfer these files.

After the owner approves transfer and the new worktree exists, substitute its
actual path for `<new-worktree>` below. From the current repository root:

1. Check that the three destination files do not already exist. Stop and review
   any conflict rather than overwriting it.
2. Copy the files, preserving the existing originals:

   ```sh
   cp -n docs/plans/2026-11-27__3d_nvae_inspired_reconstruction_plan.md \
     <new-worktree>/docs/plans/
   cp -n docs/sessions/2026-11-27-nvae-transformer-vae-literature.md \
     <new-worktree>/docs/sessions/
   cp -n docs/sessions/2026-11-27-streamed-overlap-s1-s2-s3-outcome.md \
     <new-worktree>/docs/sessions/
   ```

3. Compare each copied file with its original using `cmp`, then check the
   destination's state, including ignored files:

   ```sh
   git -C <new-worktree> check-ignore -v \
     docs/plans/2026-11-27__3d_nvae_inspired_reconstruction_plan.md
   git -C <new-worktree> status --short --ignored -- \
     docs/plans/2026-11-27__3d_nvae_inspired_reconstruction_plan.md \
     docs/sessions/2026-11-27-nvae-transformer-vae-literature.md \
     docs/sessions/2026-11-27-streamed-overlap-s1-s2-s3-outcome.md
   ```

4. If the owner approves adding these documents to the new branch, explicitly
   force-add only the ignored plan and add the two session summaries normally:

   ```sh
   git -C <new-worktree> add -f -- \
     docs/plans/2026-11-27__3d_nvae_inspired_reconstruction_plan.md
   git -C <new-worktree> add -- \
     docs/sessions/2026-11-27-nvae-transformer-vae-literature.md \
     docs/sessions/2026-11-27-streamed-overlap-s1-s2-s3-outcome.md
   git -C <new-worktree> diff --cached --stat
   ```

   Review the staged content and destination links before a separately
   authorized commit. Staging is not a commit, and merely copying the plan
   does not put it in branch history.

The base already has `scripts/train.py`, `src/model.py`, `src/augmentations.py`,
existing sampling/inference utilities and tests. The later
`scripts/streamed_overlap_*` implementation is **not** present at this base.
Inspect and reuse applicable base utilities; any selective reuse from the later
branch requires explicit review of dependencies and license, and must not
silently import its pair-objective experiment or dirty runtime changes.

## 4. Architecture and objective

### Initial candidate

Implement a new opt-in model, independent of production defaults, with:

- A one-channel signed continuous seismic input and output, 3D residual
  encoder/decoder blocks, three stated resampling steps, and no deterministic
  encoder-to-decoder U-Net skips. The output head must not clamp signed
  amplitudes as if they were RGB pixels.
- A compact starting configuration: base width 16; two latent scales at
  `4x4x8` and `8x8x16`; two Gaussian groups per scale; eight latent channels
  per group; one residual cell per conditional; no normalizing flows.
  Record actual per-level widths, parameter counts and tensor shapes. These
  are hypotheses for a feasibility benchmark, not an asserted memory fit.
- A top-down generative path with group-specific conditional Gaussian priors
  and posterior distributions. Combine bottom-up encoder features with
  top-down state **to infer** posterior groups; inject sampled groups into
  the generative path without passing encoder features straight to the
  generative decoder. Check conditional dependencies, sampling and gradients.
- A deterministic reconstruction mode that rolls out posterior **means**
  through the hierarchy. Later conditional means depend on earlier mean
  choices; call this a deterministic conditional-mean rollout, not a proven
  marginal posterior mean. Also provide a seeded stochastic mode and a
  prior-only decode path; deterministic reconstruction is the primary
  comparison with P0b. Prior-only samples are diagnostics, not a claim that
  unconditional generation is a project goal.
- A separately defined retrieval feature: initially flatten the top/coarsest
  posterior mean, with any normalization explicitly documented. Compare
  independently with a deterministic multigroup feature only if dimensions,
  spatial alignment, storage cost and comparison protocol are specified
  before evaluation. No trained retrieval projection or pair head in the
  first reconstruction screen.

The paper and repository are references for concepts, not drop-in 3D code.
The NVlabs code has a non-commercial research/evaluation license and notice
conditions. Implement independently from published concepts without copying
its code by default; review license and intended use before any copying or
derivative-code decision. Do not claim this is the original NVAE or that its
2D pretrained weights transfer.

### Loss

Start with a controlled adaptation of the existing reconstruction recipe:
`MAE + 0.1 * slice LPIPS + beta * hierarchical KL`, with initial
`beta = 0.001` as a provisional coefficient, not a claim of equivalent KL
strength to P0b. Compute the Gaussian KL for each group against its own
conditional prior, sum all groups per example, then divide by the number of
target voxels before averaging examples. Log raw and weighted MAE, LPIPS,
total KL and per-group KL, plus the exact optimized total. Use FP32 for KL,
loss reductions and other numerically sensitive calculations when needed.

Specify and record the KL warm-up schedule, optimizer, learning-rate schedule
and any group balancing before training; select a simple finite warm-up in
preflight and do not silently change it mid-run. Monitor per-group KL,
reconstruction with altered/removed latent groups, finite gradients and
posterior-collapse indicators. Altered-group ablations are diagnostic:
untrained ablations do not prove the contribution of a properly trained
reduced-latent model. Do not add overlap, geology, GAN or perceptual
objectives beyond the stated LPIPS in the initial screen.

## 5. Data selection and augmentation

### Source inventory and separation

Inventory available synthetic Zarr sources and real volumes read-only; verify
keys, shapes, coordinate support, channel conventions, metadata and access
before selecting them. The earlier plan audited 180 training and 25 validation
sources, but those facts do not certify new or regenerated stores. Do not
assume regenerated `fake_data_validation_v2` is ready: confirm completion,
audit and fingerprint it separately before use.

Split by independent source volume **before** drawing patches, with disjoint
training, validation and final-test source IDs. Avoid overlapping spatial
regions and near-duplicate/regenerated source identities across splits; audit
lineage and content fingerprints where available, and mark unresolvable
provenance explicitly. No final-test examples, metrics or images are used for
architecture, thresholds, checkpoint selection or augmentation tuning.
Historical real and synthetic test sets have already been inspected for prior
experiments; treat them as development/continuity data, not a fresh independent
final test. If truly untouched suitable sources cannot be established, report
the limitation and do not claim independent confirmation.

Freeze manifests containing source IDs, split, voxel bounds, random seeds,
normalization, extrema and corruption settings, and data/config fingerprints.
Balance sampling and reporting by source, not by patch count alone; record
depth strata and source/volume composition. Keep real data outside synthetic
training unless its provenance, labels and split policy are explicitly
approved. No raw seismic corpus or private source data is committed to Git.

### Clean targets and sparse inputs

For each sampled patch, apply the same allowed spatial geometric transform to
the clean dense target and its input precursor. Generate the sparse input from
that precursor by retaining peaks and troughs along depth and replacing other
samples with zero; add only approved input-side noise/corruption. The target
remains clean. Zero is ambiguous between missing and genuine zero amplitude;
the initial model keeps the requested one-channel contract, while an explicit
mask channel is an optional later ablation, not an implicit input.

Use the same deployable input-derived or externally supplied normalization
scale for input and clean target during training and evaluation. Record it for
inverse normalization; a clean target is not available to estimate scale at
inference. Before training, verify the scaling contract including sparse,
all-zero, near-zero, and low-energy patches. Freeze the exact scale estimator,
floor, extrema detection, handling of depth edges, retention and noise
distributions after inspecting available
base utilities and training data; do not silently copy S1-S3's different
smoothed target detector. Reject or explicitly report invalid/nonfinite inputs,
empty event sets and missing data rather than producing success-shaped outputs.

Assign each training patch to exactly one base input mode: **65%** use the
depth-local peak/trough extrema mask described above, **30%** use Poisson-disc
voxel sampling (for example, `apply_input_random_sparse_keep(input_data,
method="poisson")` from the pretrain-v2 masking utilities), and **5%** use the
unaltered dense precursor with every voxel retained. These percentages are
sample proportions, not voxel-retention rates. For Poisson sampling, freeze the
retained-voxel fraction and other sampler settings before training; the
referenced helper defaults to a 10–30% retained fraction.

Apply clustered whole-trace dropout as an additional input corruption across
all three base modes, including the dense mode. Select traces in the XY plane
and set their values to zero at every z index; the pretrain-v2
`apply_trace_cluster_dropout_to_mask()` is a reference for its 3x3 XY
neighborhood behavior. Freeze its seed-trace ratio and cluster probability
(the helper defaults are 0.07 and 0.8, respectively) before training. Thus,
the dense mode starts with all voxels present but may have entire traces
zeroed by this separate augmentation; do not apply voxel-level sparse sampling
to its other traces. Keep the clean target unchanged.

Freeze whether any additional input noise and spatial/physical augmentations
are used, and their probabilities; validate that flips or rotations preserve
the axes and seismic interpretation. Draw mode selection, sampling, trace
dropout and other randomness reproducibly across workers and epochs. Freeze
validation masks/cohorts for each input mode (extrema, Poisson and dense) for
all models. Evaluate inverse-normalized outputs as well as normalized errors.

## 6. Implementation and verification

1. **Contracts and data:** add a minimal opt-in configuration and manifest
   pipeline, source-level split and streamed/patch access appropriate to the
   chosen stores; reuse branch-base readers/transforms when their contracts
   match. Verify reproducibility, non-leakage, aligned geometry, all three
   input modes, whole-trace dropout across every z index, clean targets and
   scaling edge cases with focused synthetic fixtures.
2. **Model:** implement hierarchical posterior/prior, reparameterized sampling,
   top-down decode, mean rollout and explicit shape checks. Test batch sizes
   and all four spatial resolutions, deterministic repeatability, finite
   forward/backward values, gradients to every intended group, valid
   prior-only generation and save/load parity. No inferred U-Net skips.
3. **Objective:** test analytic Gaussian KL including identical-posterior/prior
   zero KL, group sum and voxel normalization; verify component totals,
   warm-up, gradients, LPIPS slice handling and reductions at both supported
   precisions. Log every objective term to avoid S1-S3's misleading
   reconstruction-only epoch total.
4. **Training/inference:** create an opt-in runner or integrate only through
   an explicit model selection. Save model, optimizer, scheduler, scaler if
   used, completed progress, RNG/sampler state, configuration and source
   manifest identifiers. Check resume parity against uninterrupted training
   at a documented boundary; treat a weights-only restart as a new trajectory.
   Handle device/IO failures explicitly and preserve evidence for recovery.
5. **Evaluation:** implement matching manifests, deterministic reconstruction,
   source-aware summaries, documented visualization and the retrieval
   diagnostic below. Verify on fixture volumes, including boundary bins,
   near-zero amplitudes, normalization/inverse-normalization and missing or
   corrupt artifacts. Ensure S3-style provenance verification failures stop the
   report and do not erase already completed training.
6. **Integration:** run focused existing and new tests, a small MPS real-data
   smoke, and an end-to-end checkpoint/evaluation/resume test. Any smoke uses
   authorized non-test data, is clearly labeled, and is not an outcome.

## 7. Precision and resource gates

Before any substantive run, use representative authorized real input and the
actual candidate, loss networks and optimizer. Warm up and measure multiple
full forward/backward/optimizer steps at prospective batch sizes on MPS. Record
step time, parameter/optimizer footprint, actual MPS allocator and driver
measurements, system memory pressure, and storage growth. Use a valid peak
measurement when available; otherwise label sampled maxima as lower bounds,
not true peaks. Include loss-network memory, warm-up, checkpoint writes and
other running processes. The previous small operator probe and MPS fraction 0.5
do not establish model fit or reserve memory.

Compare FP16 or mixed precision with an FP32 reference using identical weights,
inputs, Gaussian noise and training steps. Check finite outputs, per-group KL,
loss components, gradients and optimizer state; include weak-amplitude cases.
Proposed acceptance: no nonfinite values, and no more than 1% relative change
in aggregate reconstruction MAE on the fixed precision-check cohort; inspect
per-group KL with both absolute and relative tolerances chosen from its FP32
scale before the test. If these conditions fail, a required MPS operation is
unsupported, or results are unstable, use FP32; mixed precision may keep
FP32 accumulation and optimizer states. Do not infer retrieval quality from a
single precision probe. Record device and dependency versions and any
unsupported/fallback operations.

After measurement, present a proposed batch size, examples and steps per
epoch, epochs, wall-clock estimate, disk and memory headroom, checkpoints,
validation cadence and stop conditions for owner approval. Estimates must
include evaluation and possible retries. No budget or training is approved by
this plan.

## 8. Evaluation protocol

Freeze the validation manifest and extrema, Poisson and dense observation masks
before training. Evaluate P0b's reconstruction checkpoint and the new model on
the same physical patches, values, normalization/inverse normalization,
observation masks, targets, cohort weights and deterministic inference
settings; document any unavoidable interface differences. Verify checkpoint
identity and availability rather than assuming an old path is valid. Report
separately the prior full tokenizer recipe for continuity, and new clean-target
metrics for each input mode.
Do not compare a stochastic reconstruction for one model to a mean-mode
reconstruction for another without labeling it.

For each cohort, report pooled and per-source:

- MAE and RMSE in normalized and original amplitude units, and the historical
  MAE/LPIPS/KL recipe where it is meaningful and comparably defined.
- Depth-resolved MAE across all 64 samples, including first and last 8
  samples separately versus the interior. Fix these bins before training.
- Error and signed prediction/target amplitude statistics by **target**
  absolute-amplitude quantile, with the bottom 25% quantile boundaries derived
  from validation data and then frozen; inspect near-zero predictions and
  fraction of voxels in a predeclared small-amplitude interval. Define the
  interval in normalized units before scoring and also show distributions;
  near-zero predictions are not automatically errors when targets are near zero.
- Representative and worst-source slices along each axis and selected 3D
  views, with identical color scales, seed and indices across models. Summarize
  shallow/deep and weak-amplitude behavior separately rather than selecting
  only flattering examples.
- Runtime and peak/sampled memory, counts, source spread and paired per-source
  differences, with source-level bootstrap intervals where the independent
  source count supports them.

### Sister U-Net: conditional secondary reference

Identify a representative actual `128x128x128` checkpoint, model configuration
and inference preprocessing in the sister repository; confirm license,
availability and checkpoint provenance. The existing screen notes that its
U-Net uses multiscale encoder-to-decoder skips, source-volume normalization,
and different masks and crop sizes. Do not quote its old workbook metric as
equivalent to this project's 32-cubed patch score.

If feasible, construct a separate contextual comparison on shared held-out
source volumes: generate one sparse observation mask over the same source
region, feed the U-Net its valid 128-cubed context and the candidate/P0b their
32x32x64 windows, and score exactly the same interior output voxels against
the same clean target. Record context, masking, scaling, borders and source
weights and show any unavoidable differences. The U-Net has more context and
skip paths; label this a practical system comparison, **not** an
architecture-only or equal-context test. If preprocessing cannot be made
meaningfully comparable, report the blocker and omit the numerical ranking.

### Retrieval diagnostic

On a predeclared validation manifest with a valid non-overlap/cross-source
relevance definition, report deterministic top-group feature dimension,
normalization, nearest-neighbor and source-level retrieval summaries alongside
the P0b mu baseline where the target supports comparison. Exclude source
leakage and obvious identical/overlapping-patch shortcuts or report them
separately. Do not use the earlier coverage ranking as proof of semantic
retrieval: its positive labels were confounded with overlap. If appropriate
independently verified labels are unavailable, explicitly report retrieval as
unresolved instead of inventing a relevance target.

## 9. Provisional decision gates

These are **proposals for owner approval before training**, not already
authorized pass/fail criteria. Fix the relevant validation populations and
thresholds in the experiment record before the first optimizer step.

1. **Feasibility:** actual-model memory, throughput, finite gradients,
   precision and reproducible resume pass the approved resource limits.
2. **Reconstruction screen:** on a fixed sparse validation cohort, candidate
   pooled synthetic MAE is at least 5% lower than P0b; real sparse MAE is no
   more than 2% worse; first-8 and last-8 depth-bin MAEs and the bottom-quartile
   absolute-amplitude MAE are each no more than 2% worse than P0b, separately
   for synthetic and real cohorts. A zero or near-zero baseline requires
   predeclared absolute tolerances rather than an undefined relative ratio.
   Dense-input metrics and the prior recipe are reported separately.
3. **Visual and distribution review:** the owner reviews fixed source-balanced
   images, including top/bottom and low-amplitude examples. No unsupported
   claim that all images improved; report adverse source-level differences.
4. **Confirmation before adoption:** if the screen passes, preselect the
   checkpoint by validation MAE, freeze the protocol, repeat training with an
   independent seed, and evaluate on untouched source-separated synthetic and
   real test cohorts. Confirm the approved gates and inspect paired
   source-level differences/uncertainty. If data, resource limits or test
   independence are insufficient, label the result exploratory rather than
   adoptable.
5. **Decision report:** distinguish (a) adopt only after confirmation and
   deployment/integration review, (b) continue a narrowly justified follow-up
   after a promising but incomplete screen, or (c) stop/retain P0b when
   quality, reproducibility or resource gates fail. Retrieval can motivate a
   separate study but does not override reconstruction failures.

Do not select against the final test repeatedly. If a failed gate leads to
changed architecture or data, treat that as a new experiment with a newly
frozen protocol, not a retroactive change to the original decision.

## 10. Open items for owner review before execution

- Choose the new worktree path and approve creating the branch and transferring
  the three untracked planning/context files.
- Approve the candidate objective, KL schedule, source inventory/splits,
  sparse-to-clean augmentation and deployable scaling contract once specified.
- Review the provisional 5% / 2% thresholds, the boundary and weak-amplitude
  definitions, visual review and independent-seed/test requirements.
- After the benchmark, approve a concrete training budget and storage/memory
  limits; identify any intended commercial use before considering third-party
  implementation material.
- Confirm which sister U-Net checkpoint is appropriate once its provenance and
  matching feasibility are inspected. If no untouched real or synthetic test
  sources are available, decide whether to generate/acquire them or accept an
  explicitly exploratory result.
