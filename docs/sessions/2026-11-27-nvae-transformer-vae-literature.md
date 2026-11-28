# NVAE, transformer VAEs, and skip connections

Date: 2026-11-27

## Purpose and conclusions

This note records the literature discussion about transformer VAEs, multiscale
latents, and encoder-to-decoder skips, and investigates adapting
[NVAE](https://arxiv.org/abs/2007.03898) to seismic reconstruction.

- A 3D NVAE-inspired model for a single-channel `32 x 32 x 64` patch is
  technically feasible, but the original NVAE code is a 2D CUDA implementation,
  not an MPS-ready 3D model.
- NVAE has **multiple spatial Gaussian latent groups**, not one 128-element
  posterior-mean vector. Its hierarchical inference uses encoder features at
  multiple scales, but the generative decoder is not given deterministic
  input-dependent U-Net skips.
- A **small** 3D variant is plausible on this 24-GiB Mac, but its peak training
  memory and speed are **not established**. A full-size NVAE should not be
  assumed to fit. The small MPS operator test below was not an NVAE benchmark.
- Reconstruction quality, useful mu-based retrieval, and successful
  unconditional generation are distinct goals. None of the cited results
  establishes that this approach improves 3D seismic reconstructions.

## NVAE: what the paper and code actually do

[Vahdat and Kautz, NVAE: A Deep Hierarchical Variational Autoencoder
(NeurIPS 2020)](https://arxiv.org/abs/2007.03898) propose a hierarchy of
Gaussian latent groups. The generative path proceeds from coarse to fine:
each group's distribution depends on earlier sampled groups, and decoder
features incorporate each sampled group. During inference, bottom-up encoder
features and top-down decoder features are combined to infer the next
posterior. Later posterior parameters are conditioned on earlier latent
samples; the paper uses residual parameterization of posterior distributions.

This is related to, but different from, both a flat VAE and a U-Net:

- The current POC exposes a single 128-element mu for each patch and decodes
  sampled `z` without encoder-to-decoder skips.
- NVAE's posterior has **many** means and variances, usually spatial tensors.
  The encoder's intermediate features inform inference at multiple levels.
  In the [reference forward pass](https://github.com/NVlabs/NVAE/blob/9fc1a288fb831c87d93a4e2663bc30ccf9225b29/model.py#L340),
  deterministic encoder features are combined with decoder state to infer
  posterior groups, not passed directly as U-Net features into the generative
  decoder. The code explicitly clears the previous encoder state before
  decoding.
- For deterministic retrieval, one could use the top group's posterior mean,
  or pool/project multiple groups into a fixed-length embedding. With later
  groups, a deterministic rollout that feeds earlier means instead of samples
  defines a reproducible representation, but those conditional means are not
  automatically the marginal posterior means. The reference code does not
  provide this project's `mu128` retrieval contract; it would need to be
  designed and evaluated.

NVAE uses residual cells, depthwise-separable convolutions in the generative
network, batch normalization, spectral regularization, and KL balancing during
warm-up. Its optional autoregressive normalizing flows increase complexity; the
paper reports only a small likelihood improvement from flows in its tested
settings. Its image likelihood and results are not the POC's
`MAE + 0.1 * LPIPS + 0.001 * KL` reconstruction recipe.

## Desired adaptation constraints

The user specified these preferences for an NVAE-inspired seismic experiment:

- Use three downsampling steps,
  `32x32x64 -> 16x16x32 -> 8x8x16 -> 4x4x8`, and corresponding
  upsampling steps. Do not extend the hierarchy to `2x2x4` or `1x1x2`.
  The user's reasoning is that seismic features are not expected to require
  further downsampling, and seismic amplitudes are zero-mean unlike photos.
  Treat this as a design hypothesis: feature-map dimensions are not the same
  as receptive-field size, and zero mean alone does not determine the needed
  spatial scale.
- Prefer FP16 for 3D seismic if the hardware and software perform the required
  operations accurately and reliably; otherwise use FP32. FP64 is not needed
  by default for seismic amplitudes. Verify precision on the actual model and
  data, including finite gradients, small amplitudes, KL and loss reductions,
  and reconstruction and retrieval metrics against FP32. Mixed precision with
  FP32 accumulation for numerically sensitive operations is a possible
  compromise to evaluate, not an already validated result. FP16 does not
  necessarily halve total training memory because optimizer state, workspaces,
  and some operations can remain FP32.

## What a 3D seismic adaptation requires

The reference examined was
[NVlabs/NVAE at `9fc1a288`](https://github.com/NVlabs/NVAE/tree/9fc1a288fb831c87d93a4e2663bc30ccf9225b29).
This is more than changing the input shape:

1. Replace or redesign 2D convolutions, depthwise/grouped convolutions,
   normalization, interpolation, pooling, factorized downsampling, squeeze
   and excitation, spectral regularization bookkeeping, and all 2D shape
   assumptions for five-dimensional `N, C, X, Y, Z` tensors. In particular,
   the original [operations](https://github.com/NVlabs/NVAE/blob/9fc1a288fb831c87d93a4e2663bc30ccf9225b29/neural_operations.py)
   include 2D-specific slicing, interpolation, and reduction axes.
2. Replace the scalar square-size assumptions in the
   [latent/prior construction](https://github.com/NVlabs/NVAE/blob/9fc1a288fb831c87d93a4e2663bc30ccf9225b29/model.py#L141)
   with explicit 3D shapes and use the user's three-step schedule above.
   The deeper five-scale schedule discussed in the memory illustration below
   is a comparison with the original architecture, not the desired design.
3. Use one input amplitude channel and one output amplitude channel. An
   optional second **mask** input could distinguish unobserved values from
   genuine zero amplitudes, but would be a separate experimental design.
   The original code's `2*x - 1`, RGB mixture likelihood, and binary-MNIST
   output are not directly suitable for signed, continuous seismic amplitudes.
   Explicitly define seismic normalization, inverse normalization, output
   head, and training target. MAE and the existing slice LPIPS could be used
   for a controlled comparison, with a carefully normalized sum of per-group
   KL terms; that would be an NVAE-inspired objective, not the paper's original
   image likelihood.
4. Replace CUDA-specific device calls, CUDA AMP, distributed NCCL, and
   custom CUDA-oriented/fused operations with tested MPS-compatible paths.
   Disable optional normalizing flows for an initial experiment or implement
   and validate 3D autoregressive masks and their ordering separately.
5. Add explicit support for deterministic hierarchical encoding, fixed-size
   retrieval embeddings, checkpointing, validation, and each required head.
   Existing 2D RGB checkpoints cannot be directly loaded into the changed
   convolutions and tensor shapes.

The [NVAE source license](https://github.com/NVlabs/NVAE/blob/9fc1a288fb831c87d93a4e2663bc30ccf9225b29/LICENSE)
restricts the software and derivative works to non-commercial research or
evaluation, with redistribution and notice conditions. Review those terms
before copying or adapting code, especially for commercial use.

## Memory and feasibility on this Mac

### Measurements and arithmetic

- Physical unified memory: **25,769,803,776 bytes = 24 GiB**. The project
  virtual environment reported PyTorch **2.12.0**, MPS available, and
  `torch.mps.recommended_max_memory()` = **19,069,665,280 bytes**, about
  **17.76 GiB**. A per-process MPS fraction of `0.5`, as in the earlier
  streamed run, corresponds to approximately **8.88 GiB** of that recommended
  maximum, not half of the 24-GiB physical total. This is an allocator limit,
  not a reservation or guarantee that system memory is available.
- A small, synthetic MPS probe with batch 1, a grouped/depthwise 3D
  convolution, `BatchNorm3d`, SiLU, trilinear upsampling, and backward
  completed with finite outputs and gradients. Its synchronized **post-backward
  snapshots** were 6,301,696 bytes of current tensor allocation and 65,470,464
  bytes of driver allocation. These are not peaks and do **not** establish
  full-model support, throughput, or NVAE training memory. No optimizer step,
  seismic data, or NVAE model was used in this probe.
- A `32 x 32 x 64` volume and a `256 x 256` image each have **65,536 spatial
  positions**; the RGB image has three input values per position. For batch 1,
  one full-resolution 32-channel FP32 feature map is **8 MiB**, and one
  192-channel map is **48 MiB**. A 6x channel expansion can therefore be
  costly even when a depthwise convolution has relatively few weights.
- Equal spatial positions do **not** imply equal training memory. A 3D
  `3x3x3` kernel has three times the spatial coefficients of a 2D `3x3`
  kernel; `5x5x5` has five times those of `5x5`, for equal channel/group
  counts. Activations retained for backward, hierarchy depth, temporary
  workspace, optimizer state, loss networks, dtype, and batch size matter.
  Parameters, gradients, and two FP32 optimizer-state tensors alone are
  approximately 16 bytes per trainable parameter, excluding other allocations.

For illustration only, using the paper's 36-group pattern with 20 latent
channels and the five 3D scales above gives 16, 8, 4, 4, 4 groups from finest
to coarsest: **2,796,960 latent scalars per sample**, or about **10.67 MiB**
for just one FP32 copy. This is about 42.7 times the 65,536 input voxels, and
does not count means, scales, features, gradients, optimizer, or workspace.
It is a shape calculation, not a memory estimate for the actual model.

### A starting point, not a measured fit

A restrained experiment could start with width 16 for encoder and decoder,
two latent scales, two groups per scale, eight latent channels per group,
one residual cell per conditional, no normalizing flows, and batch 1. Try FP16
if validated on the actual model and operations; otherwise use FP32.
For example, with two initial halving blocks and one between-scale halving,
the latent grids would be `8x8x16` and `4x4x8`. The four groups would contain
18,432 sampled latent scalars per patch. Widths grow as the network downsamples;
this is not equivalent to a constant-width network. These settings are a
proposal, not a tested or recommended final architecture.

For a decision, implement the actual candidate and run a separately approved,
bounded MPS forward/backward **and optimizer-step** benchmark with real input
and selected losses, after warm-up. Measure peak MPS/driver memory and system
memory pressure with headroom; also run a fixed-validation reconstruction and
retrieval check. Repeat at the intended batch size and configurations, since a
single small operator probe and post-operation memory snapshots cannot establish
peak demand. The original README's 256-pixel training uses 24 V100 GPUs with
32 GB each and batch 4 **per GPU**; that describes its original large
configuration, not a minimum or a measurement of this proposed 3D variant.

## Related literature from this discussion

### Transformer encoders and decoders with variational latents

- [ACTOR: Action-Conditioned 3D Human Motion Synthesis with Transformer VAE](https://arxiv.org/abs/2104.05670),
  Petrovich et al., ICCV 2021: transformer encoder and decoder, with Gaussian
  mu and covariance and a sampled sequence-level latent. The data are 3D human
  motion sequences, not 3D voxel arrays. The paper does not establish that it
  uses mu-only retrieval.
- [Finetuning Pretrained Transformers into Variational Autoencoders](https://aclanthology.org/2021.insights-1.5/),
  Park and Lee, 2021: converts a sequence-to-sequence text transformer into a
  VAE and studies posterior collapse. An expressive decoder can learn to ignore
  its latent; text results are not direct evidence for seismic reconstruction.
- [Denoising Vision Transformer Autoencoder with Spectral Self-Regularization](https://arxiv.org/abs/2511.12633),
  Xiang et al., 2025 preprint: ViT-based image encoder-decoder with a latent KL
  term and spatial latents. It uses 2D images; mu-only retrieval was not
  verified. Its large spatial latent is not a single 128-element vector.

### VAE latents and multiscale or skip features

- [Riesz-Quincunx-UNet Variational Autoencoder for Unsupervised Satellite Image Denoising](https://arxiv.org/abs/2208.12810),
  Thai et al., IEEE TGRS 2023: a VAE/U-Net for 2D satellite-image denoising,
  with wavelet processing in skip connections. It is not a 3D seismic
  reconstruction result.
- [A Probabilistic U-Net for Segmentation of Ambiguous Images](https://arxiv.org/abs/1806.05034),
  Kohl et al., NeurIPS 2018: combines conditional Gaussian latent samples with
  U-Net features for segmentation. Its latent models segmentation ambiguity;
  it does not establish a self-contained reconstruction embedding.
- [CUVAE: Strengthening Latent Representations in Skip-Connection VAEs](https://www.researchsquare.com/article/rs-9025529/v1),
  Kandpal and Verma, 2026 preprint: proposes weighted skips and latent
  constraints to address information bypass and latent organization in medical
  image reconstruction. Treat its reported results as preliminary.
- [Ladder Variational Autoencoders](https://arxiv.org/abs/1602.02282),
  Sonderby et al., NeurIPS 2016: combines bottom-up information and top-down
  generative distributions in a hierarchy of stochastic latent variables.
  It is not simply a single mu plus deterministic U-Net skips.

In a conventional skip-connected VAE, the output depends on both the
latent-derived signal and bypass features; the skips do not become part of mu
merely because the decoder combines them. A separate design can pool and fuse
multiscale encoder features **before** predicting one mu, without sending
deterministic skips to the decoder.

## Project-specific experiment implications

The previous comparison found that P0b and streamed S1-S3 use the same basic
MAE/LPIPS/KL reconstruction recipe but differ in architecture and auxiliary
objectives. Their reported loss values come from different datasets or
protocols, so do not equate loss magnitude with model quality without a
matched evaluation. The sister reconstruction U-Net uses multiscale
encoder-to-decoder skips; the POC VAEs do not.

For any NVAE-inspired comparison, hold the sparse-input and target protocol,
normalization, splits, reconstruction metrics, compute budget, and evaluation
patches fixed where possible. Record depth-dependent and low-amplitude errors,
as well as visual slices and 3D behavior. Evaluate fixed-length embedding
retrieval separately. Compare full hierarchical reconstruction against
top-group-only and/or altered group inputs, but interpret ablations cautiously
if those conditions were never seen during training. Do not infer strong
mu-only embeddings from good full-hierarchy reconstructions.
