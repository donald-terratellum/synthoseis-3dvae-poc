# Streamed overlap S1/S2/S3: implementation and training outcome

Date: 2026-11-27

## Summary and decision

This experiment added an opt-in streamed 3D VAE training and evaluation suite to
test whether physical-overlap and directional event-coverage supervision improve
the usefulness of latent representations while preserving reconstruction quality.
All three arms finished their 60 training epochs and saved final checkpoints.
The suite as a whole did **not** finish: post-training S3 provenance verification
failed on an invalid UTF-8 file.

On matched reconstruction guardrails, S1 and S2 both exceeded the permitted 2%
synthetic degradation versus P0b. S3's final matched comparison is incomplete.
The owner also found the reconstruction images disappointing, with visibly poor
matches near the top and bottom depths and near-zero blobs in low-amplitude
regions. These are qualitative observations, not quantified failure rates.

The owner's present decision is **not to adopt this experiment or spend further
effort on it**. Keep the results and code available for reference; do not treat an
incomplete suite as a successful adoption or infer that S3 failed a test it never
finished.

## Context and goals

Earlier P0b, E1 and mu512 studies sought useful geological neighbors in VAE
latent space while retaining reconstruction quality. The mu512 extension showed
some promising checkpoints, but no independent-seed confirmation and no clear
justification for adopting a wider latent. The streamed experiment therefore
used a fresh E1 mu128 model and a new pair-based task, rather than a mu512
warm start or another latent-width sweep.

The goals were to:

1. Train a reconstruction-only control (S1).
2. Test whether supervision on physical 3D overlap improves representations
   (S2).
3. Add directional, fluid-adjusted observable-event coverage supervision (S3).
4. Evaluate both latent-cosine and, where applicable, pair-head retrieval, while
   checking reconstruction against P0b using matched data and guardrails.

The governing [experiment plan](../plans/2026-11-08__streamed_overlap_and_semantic_retrieval_experiment.md),
[implementation handoff](../plans/2026-11-11__streamed_overlap_copilot_implementation.md),
and [target-contract proposal](../plans/2026-11-11__streamed_overlap_target_contract_proposal.md)
record the detailed design, approval gates, target audit and limitations. The
[mu512 outcome](2026-11-10-p9-mu512-screening-outcome-and-next-steps.md) provides
the preceding experimental context.

## What was implemented

- Streamed, bounded reads from synthetic seismic source volumes instead of
  materializing a complete patch-pair corpus. Each input is a single-channel
  `(32, 32, 64)` patch. Each batch contains 12 pairs: six same-source
  overlapping, three same-source disjoint and three different-source pairs.
- A common initialized E1 residual 3D VAE, shared data stream and augmentation
  protocol across the three sequential arms. Both A and B are encoded jointly;
  A is sampled and reconstructed. Inputs use sparse extrema with probability
  0.5; reconstruction targets are normalized augmented dense A, including noise.
- A physical overlap target and a directional observable-event coverage target,
  based on source geometry, smoothed seismic peaks and troughs, and a coarse
  fluid-closure adjustment. The coverage target is zero for disjoint and
  different-source pairs; it is not a geological-layer count or a direct
  cross-volume geological similarity label.
- A calibrated latent-mean cosine predictor for overlap, an ordered MLP pair
  head for directional coverage, and joint gradients through the shared encoder
  and the heads enabled by each arm.
- Frozen inputs and validation manifests, bounded input/label and geometry
  audits, independent reconstruction and retrieval checkpoint selections,
  periodic retrieval diagnostics and tokenizer searches, matched P0b
  reconstruction guardrails, journal/provenance checks, epoch-boundary resume,
  and TensorBoard reconstruction images. The plans document local preflights,
  resource review and the owner's separate training-launch approval.

The core model and objectives are in [streamed_overlap_model.py](../../scripts/streamed_overlap_model.py),
the training loss and logging in [train.py](../../scripts/train.py), and
post-training matching/provenance checks in
[streamed_overlap_matching.py](../../scripts/streamed_overlap_matching.py).
This was opt-in experimental infrastructure, not an update to production
tokenizer defaults.

## Objectives and comparison with P0b

All arms use the following shared reconstruction objective:

`MAE + 0.1 * LPIPS + 0.001 * KL`

KL is normalized by target voxel count; LPIPS is calculated from two central
vertical slices. S2 and S3 add pair-objective **MSE**, not voxelwise
reconstruction MSE:

| Arm | Optimized objective |
| --- | --- |
| S1 | Reconstruction objective above |
| S2 | S1 + `0.1 * overlap MSE` |
| S3 | S2 + `0.1 * valid directional coverage MSE` |

P0b used the same basic MAE/LPIPS/KL reconstruction recipe, but its training
objective also included `0.5 * supervised contrastive geology loss` and
`0.1 * geology classifier loss`. It used a warm-started five-block conventional
convolutional encoder; S1-S3 used fresh E1 residual encoders. Both use a
128-dimensional latent and skip-free decoders: neither passes U-Net-style
encoder-to-decoder skips around the bottleneck. Thus neither the training setup
nor the model is an isolated one-factor comparison with P0b.

The S1-S3 epoch `train_loss` reports reconstruction plus KL only, **excluding**
the overlap and coverage objectives even though the optimizer and step-level
`total_loss` include them. P0b's logged training total includes its auxiliary
objectives. Losses from different runs or projects also depend on data,
normalization, augmentations and reduction; the user's recollection of lower
historical losses is not a matched comparison.

## Run and completion

- Seed `20260926`; 60 epochs, 300 batches per epoch and 12 pairs per batch,
  sequentially for each arm. Each arm reached 18,000 logical steps and 216,000
  reconstructed A examples; across arms, 54,000 steps and 648,000 A examples.
  S3's batch CSV also contains retry/replay rows: its row count is not the
  number of distinct logical steps.
- Frozen configuration SHA-256:
  `054cbbd38853c2a7753c19258b095520c4e236d438e8f0551ee62b3e25ba4a75`.
  The launch used MPS memory fraction 0.5 and acknowledged the approved
  training and resource risks.
- The [initial run log](../../logs/streamed-overlap-60x300-seed20260926-20261123-01/training.log)
  starts 2026-11-23 07:17 UTC. S1 and S2 completed; S3 stopped during epoch 29
  on 2026-11-26 20:37 UTC. A Zarr missing-key error was followed by
  `OSError: [Errno 6] Device not configured` during cleanup. External-device
  availability is a plausible explanation, not a proven root cause. The last
  completed S3 checkpoint was epoch 28.
- The [first resume log](../../logs/streamed-overlap-60x300-resume-20261126-01/training.log)
  stopped immediately because the frozen reconstruction runtime recorded a
  different Darwin release. At the owner's request, the local runtime check was
  changed to treat the macOS release as informational while retaining the other
  runtime checks; four focused tests passed.
- The [second resume log](../../logs/streamed-overlap-60x300-resume-20261126-02/training.log)
  starts 2026-11-26 21:39 UTC. S3 resumed from the epoch boundary and all three
  `last.pt` checkpoints report completed epoch 60. On 2026-11-27 15:42 UTC,
  the suite failed during post-training provenance verification, reading invalid
  UTF-8 in S3 provenance event `c705e556f4af4c1fb556474339ec6301`, logical step
  8747, epoch 30 batch 47. The cause is unknown. Do not silently bypass the
  integrity check or assume a blind retry would fix the data.

The final reconstruction-only epoch figures are:

| Arm | Epoch 60 train loss | Epoch 60 validation total | Best reconstruction epoch |
| --- | ---: | ---: | ---: |
| S1 | 0.406947 | 0.407332 | 60 |
| S2 | 0.402405 | 0.402657 | 57 |
| S3 | 0.412192 | 0.414355 | 58 |

For comparison with the optimizer's actual objective, epoch 60 mean step totals
were S1 `0.406947`, S2 `0.409731` (including `0.007326` weighted overlap), and
S3 `0.420879` (including `0.005721` weighted overlap and `0.002967` weighted
coverage). These training and validation values are not the matched P0b
guardrail results below.

## Reconstruction results

The completed post-selection reconstruction checks used identical sets of 5,000
synthetic and 5,000 historical real patches. Lower is better:

| Checkpoint | Synthetic reconstruction recipe total | Change vs P0b | Historical real MAE |
| --- | ---: | ---: | ---: |
| P0b epoch 40 | 0.493198 | baseline | 0.710048 |
| S1 best reconstruction, epoch 60 | 0.516244 | approximately +4.7% | 0.700553 |
| S2 best reconstruction, epoch 57 | 0.503601 | approximately +2.1% | 0.701256 |
| S3 | Final matched comparison incomplete | not available | not available |

S1 and S2 both miss the planned synthetic guardrail of no more than 2%
degradation. Their historical real MAEs are numerically lower than P0b's, but
that does not cancel the synthetic guardrail failure. These are numerical
guardrails, not by themselves a formal adoption decision.

The user reported that the visual reconstructions mismatch labels at shallow and
deep boundaries, with nearly zero blobs in lower-amplitude areas. The saved
TensorBoard views are useful diagnostics, but no depth-stratified error or
low-amplitude failure rate was established here. Architecture, training data,
initialization and objectives all changed relative to P0b; the results do not
isolate a single cause of the visual difference.

## Retrieval results and limitations

Periodic validation did complete, even though final selected S3 comparisons
did not. At epoch 60, the frozen validation set's mean NDCG@10 for **mu cosine**
was S1 `0.632468`, S2 `0.711873`, and S3 `0.784782`, versus random
`0.603468`. Each score covers 300 eligible queries across the shallower and
deeper cohorts. S3's epoch-55 selected retrieval checkpoint scored `0.935977`
NDCG@10 with its **pair head**, not mu cosine; its epoch-55 mu-cosine score
was `0.777312`. Head and cosine results answer different questions and are not
interchangeable.

These are periodic validation results on one seeded experiment, not evidence of
independently replicated generalization or a completed final matched-stream
comparison. The pretraining geometry audit found all 900 positive coverage pairs
overlapped; on that audit, an overlap oracle achieved NDCG@10 `1.0`, versus
random `0.60358`. Consequently this frozen ranking can reward spatial
correspondence and cannot establish geological semantic similarity independent
of overlap. The fluid information is a coarse closure proxy, not verified
per-layer fluid labels. Retrieval metrics alone do not satisfy reconstruction
guardrails or establish adoption.

## Artifacts and reproducibility

The external suite is approximately 37 GiB as reported by `du` at review time:

```text
/Volumes/CrucialX9/3dvae-poc_checkpoints/streamed_overlap/streamed-overlap-60x300-seed20260926-20261123-01
```

Its `S1`, `S2`, and `S3` directories contain metrics, checkpoints, journals,
provenance and evaluation reports. The frozen preparation and input records are:

```text
/Volumes/CrucialX9/3dvae-poc_checkpoints/streamed_overlap/streamed-overlap-60x300-seed20260926-prep-20261123-01/suite-inputs-60x300-20261123-01
```

Preserve both directories and the local run logs/manifests if these results may
be revisited; they are not secured by the Git branch. In particular, keep the
invalid provenance file for diagnosis rather than deleting or rewriting it.
The second resume's
[run manifest](../../logs/streamed-overlap-60x300-resume-20261126-02/run_manifest.json)
records a dirty worktree and `git_diff_sha256` of
`f9fc725736178fa712ca68dfffbb1def801b6fd69dbc6899d70251b7ec215686`.
The commit alone does not reproduce that resumed runtime; preserve the modified
and untracked runtime files as well as the manifest. The initial launch was
recorded as clean at the same commit.

## Returning to the previous branch safely

At this review the current branch is
`experiment/streamed-overlap-copilot-implementation` at
`520702df218dce1713ce1607db0d029553198cbe`. Git reflog identifies the
immediately preceding branch as `experiment/streamed-overlap-retrieval`, at
`1e7e642773c0cf6d44efa564e56d5a7ed6ccd3a0`. That commit is also the fork
point before the 80 subsequent implementation commits. Its tree already
contains historical streamed-overlap planning documents; it is not necessarily
identical to the earlier pre-mu512 geology baseline. For reference,
`experiment/mu512-latent-scaling` also points to `1e7e642`, and the earlier
`geology-classifier-2026-09-25` branch points to `b5e7f98`.

The current worktree has modified and untracked files, including the runtime
changes used by the resume and session summaries. Switching branches directly
may carry changes or fail, and a reset or cleanup could destroy work. **No
branch switch, stash, reset, deletion, or commit was performed for this
summary.**

First inspect the current state without changing it:

```sh
git status --short --branch
git branch -vv
git worktree list
git log --oneline 1e7e642..experiment/streamed-overlap-copilot-implementation
```

The safest way to inspect or work from the previous branch while leaving this
worktree intact is an additional Git worktree. After choosing and confirming a
new, unused path and verifying the branch is not already checked out elsewhere:

```sh
git worktree add <new-empty-path> experiment/streamed-overlap-retrieval
```

This creates another working directory; it does not switch the current one or
bring its uncommitted changes and untracked files along. In particular, preserve
or deliberately copy the requested session summaries if needed in that
directory. If instead switching the current worktree is desired, first decide
with the owner how to preserve its modified and untracked files; do not discard
or stash them blindly. External data, checkpoints and logs also require their
own preservation independent of either branch.
