---
title: Raster diffusion
description: Advance a persistent planar raster with explicit or implicit diffusion on the GPU.
---

# Raster diffusion

## `GPURasterDiffusion`

Import `GPURasterDiffusion` from `@luma-contributors/analysis/raster-analysis` and attach it with
`graph.add(new GPURasterDiffusion(props))`. Supply a row-major planar raster with axis-aligned
square cells and uniform ground distances. The caller initializes an imported, nontransient
`float32` state band with identity calibration and allocates a distinct, source-sized
`output.alternate` view. After every submission, the latest state is in `state.storage.values`
regardless of swap parity. The alternate is scratch. A state cell with NaN or zero validity
retains its value and closes every incident face.

### Diffusion and boundary conditions

The default `method: 'explicit'` uses forward time and centered space (FTCS), exchanging flux
across four faces per cell. The optional `diffusivity` band supplies calibrated nonnegative cell
coefficients. A shared face uses their harmonic mean. A zero coefficient closes the face. With
no band, the solver uses `uniformDiffusivity`. The optional `source` band supplies a signed field
change per unit time, integrated once per step.

The default `boundary: 'neumann'` gives exterior faces zero flux. With `'dirichlet'`, valid cells
on the outermost rows and columns are pinned to `dirichletValue` from the first update and ignore
their source rates.

`method: 'implicit-jacobi'` holds the old state fixed on the backward-Euler right-hand side and
compares the infinity norm of the diagonally scaled residual with `solverTolerance`. The
default budget is 64 updates per step. A zero budget checks the initial guess. If the budget is
exhausted, the graph commits the latest iterate and proceeds to the next step.

The first residual check uses the initial guess, even when updates are available. The residual
sum recovers local float32 addition errors so that a small term can survive cancellation.
If an open face has a positive weight that rounds to zero after diagonal scaling, that cell
contributes to `invalidCount`. The solve clears convergence and completeness and retains the
last completed time step. The optional `iterationLimitReached` view reports exhaustion in
any committed step.

For a cell-centered cosine mode `(k, l)` on a constant-diffusivity Neumann grid of width `W`,
height `H` and spacing `h`, the discrete negative-Laplacian eigenvalue is
`λ = 4 (sin²(π k / (2 W)) + sin²(π l / (2 H))) / h²`. Each backward-Euler step divides
the mode amplitude by `1 + timeStep * diffusivity * λ`.

### Per-submission parameters

Pack these six `float32` values in order with `getGPURasterDiffusionParameterValues`. Write the
packed values to a `GPUParameterBuffer` before submission.

| Setting | Meaning |
| --- | --- |
| `timeStep` | Positive time increment per step. |
| `uniformDiffusivity` | Scalar diffusivity when no band is supplied. Defaults to zero. |
| `dirichletValue` | Fixed value for active outer cells in Dirichlet mode. Defaults to zero. |
| `solverTolerance` | Absolute tolerance for the scaled backward-Euler residual. Defaults to `1e-6`. |
| `massTolerance` | Relative tolerance for optional Neumann mass diagnostics. Defaults to `1e-5`. |
| Spacing derived from `grid.affine` | Effective square cell spacing. |

Pass the submission's raster metadata as `grid` in the packer options with the same compiled
dimensions. Omission selects the spacing from the construction affine.
Band contents, validity and packed parameters can change on replay. The grid, band layouts,
method, boundary, construction bounds and step budgets are fixed. Time and cell area must be
positive normal `float32` values. The maximum diffusivity must be zero or a positive normal
`float32`. The GPU rejects an effective spacing below the construction grid spacing.

`maximumTimeStep * maximumDiffusivity / cellSize²` at the construction spacing must be at most
0.25 for explicit FTCS or 65,536 for implicit Jacobi. One graph contribution supports 1–1,024
steps and 0–512 implicit updates per step, within a 32,768 estimated command-node budget. Packed
face indexing allows up to 1,073,741,823 cells. Device limits bind first because face weights
need 16 bytes per cell in a single storage binding.

The graph checks `maxStorageBuffersPerShaderStage` before reserving scratch. Implicit Jacobi
requires eight storage-buffer bindings per shader stage. Explicit FTCS requires seven, or
eight when the state has a validity view and both optional bands are present.

The optional `diffusivity` and `source` texture views can come from the ESM or CommonJS entry
of `@luma.gl/graph/gpu-core`. They must match the raster extent and band format, have sampled
usage and belong to the graph receiving the contributor.

### Status and mass balance

Every status view holds one `uint32`. Out-of-envelope parameters, invalid active inputs or
arithmetic overflow set `invalidCount` and leave the last completed time step in `state`.
A positive face weight that rounds to zero is invalid and clears completeness before any
evolution.

| Status view | Meaning |
| --- | --- |
| `converged`, `complete` (optional) | One when every step completed and every implicit solve met tolerance. |
| `iterationCount` (optional) | Counts committed explicit steps or accepted Jacobi updates of committed steps. |
| `iterationLimitReached`, `approximation` (optional) | One when any committed implicit step exhausted its update budget. |
| `invalidCount` (optional) | Counts rejected cells or flags an invalid parameter record. |
| `massConserved` (optional, Neumann only) | One when a conservative mass error bound meets the tolerance. |

The optional Neumann `output.massBalance` contains four `float32` values for mass before,
mass after, integrated source mass and `after - before - sourceMass`. Each mass is scaled by
the effective cell area. The solver uses deterministic 96-bit fixed-point sums of stored
cellwise changes and integrated forcing to compute the balance error. The mass flag compares
a conservative error bound against `massTolerance * max(1, abs(before), abs(after), abs(sourceMass))`.
Quantization uncertainty can clear the flag even when the reported balance rounds to zero.
An invalid run or unrepresentable mass diagnostic writes NaN to the record and clears the flag.
Check convergence and mass balance independently for bounded implicit solves.

{/* lens:GPURasterDiffusion */}

{/* parameters: GPURasterDiffusion generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterDiffusion` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterDiffusion`.

- Packer: `getGPURasterDiffusionParameterValues(options)`, writes `GPU_RASTER_DIFFUSION_PARAMETER_LENGTH` (6) `float32` values.

Parameter-buffer settings packed by `getGPURasterDiffusionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `timeStep` | `number` | Per-step time increment, in the time units of the diffusivity and source rate. |
| `uniformDiffusivity` (optional) | `number` | Scalar diffusivity when no band is supplied. Defaults to zero; ignored with a band. |
| `dirichletValue` (optional) | `number` | Value imposed on valid outermost raster cells for Dirichlet boundaries. Defaults to zero. |
| `solverTolerance` (optional) | `number` | Absolute infinity-norm tolerance on the diagonally scaled backward-Euler residual. Defaults to 1e-6. |
| `massTolerance` (optional) | `number` | Neumann relative mass tolerance, with a unit floor on the reference mass. Defaults to 1e-5. |
| `grid` (optional) | `GPURasterMetadata` | Raster metadata for this submission. Omission uses the construction grid's affine. |

{/* /parameters */}
