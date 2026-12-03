# Ensemble Kalman filter

## `GPUEnsembleKalmanFilter`

Add `new GPUEnsembleKalmanFilter(props)` to a GPU command graph to update a scalar ensemble
on a unit-spaced, nonperiodic rectangular grid. The forecast driver supplies the ensemble and
measurements for each assimilation cycle. Each point observation samples one grid cell. Repeated
cell indices are supported, with independent errors for each measurement.

| Port | Layout |
| --- | --- |
| `background` | Exactly `width * height * memberCount` packed `float32` values, in row-major cell order with consecutive members per cell. |
| `observations.cellRows` | One packed `uint32` grid cell index per observation. |
| `observations.values` | One packed `float32x2` pair `[measurement, error variance]` per observation. The variance must be positive and finite. |
| `observations.mask` | Optional packed `uint32`, one word per observation. Zero skips the observation. |
| `perturbations` | Stochastic mode only. Packed `float32` independent standard normals, one per observation and member, in observation-major order. |
| `parameters` | Two packed `float32` words `[inflation, localizationRadius]`. Inflation multiplies forecast covariance. The radius is used by LETKF. |
| `output.values` | Packed `float32` analysis ensemble in the same layout as the forecast. |
| `output.validity` | One packed `uint32` flag per cell. An unresolved cell has flag zero and all its members are NaN. |
| `output.status` | Seven named one-row `uint32` views. |

Import the caller-owned views into the graph using storage buffers. Writable views use disjoint
aligned ranges and are disjoint from the inputs. Import a physical buffer once when any view of
it is writable. The graph owns scratch and leaves extra capacity in the two main outputs
untouched. Dimensions, method, sweep budget and view layouts are fixed at construction. Buffer
contents can be replaced between submissions. The stochastic method requires perturbations even
when the observation batch is empty. Use a zero-length view in that case. A caller generating
perturbations with `GPUCounterRandomStream` should use a distinct key per observation, member and
assimilation cycle.

### Local ensemble transform Kalman filter

Set `method: 'letkf'` to solve each cell with observations within the inclusive Euclidean
`localizationRadius` in grid cells. Radius zero uses observations at that cell. The distance
comparison uses the exact integer squared separation and the floor of the squared encoded
float32 radius. A cell with no selected observations returns the inflated forecast. Inflation
scales centered ensemble members by the square root of the covariance multiplier.

With ensemble size $k$, forecast anomalies $X$, observation anomalies $Y$, inflation $\rho$,
independent measurement covariance $R$, and innovation $y-\bar y$, define
$U=\sqrt{\rho/(k-1)}X$, $Q=\sqrt{\rho/(k-1)}R^{-1/2}Y$, $d=R^{-1/2}(y-\bar y)$,
and $M=I+Q^TQ$. LETKF adds the mean correction $UM^{-1}Q^Td$ and right-multiplies the
inflated centered members by the symmetric inverse square root $M^{-1/2}$. It recenters the
transformed anomalies before adding the analysis mean.
[Hunt, Kostelich and Szunyogh (2007), equations 20–25 and algorithm steps 5–8](https://doi.org/10.1016/j.physd.2006.11.008)

One-sided cyclic Jacobi orthogonalizes the columns of $Q$ in the eigenvector basis. The rotated
precision diagonal is the squared column norms plus one. Convergence compares each off-diagonal
magnitude divided by the geometric mean of its two precision diagonal entries against
$10^{-6}$. For $m$ selected observations, one sweep takes $O(k^2(m+k))$ work per cell, following
a scan of the input observations. A storage workspace is reused over groups of up to 256 cells.
At the largest supported member and observation counts the local workspace uses 12.125 MiB.

### Global stochastic ensemble Kalman filter

Set `method: 'stochastic'` to use all accepted observations for the whole grid. A streaming QR
factorization reduces the augmented matrix $[I;Q]$. It also rotates each member's right-hand side
$[\sqrt{k-1}e_i;d+\epsilon_i]$, where $e_i$ selects member $i$ and $\epsilon_i$ contains that
member's standard-normal perturbations. Back substitution gives ensemble-space weights. Applying
$U$ and adding the forecast mean gives the analysis. This route uses one global solve and up to
32 KiB of factorization workspace at 64 members.
[Burgers, van Leeuwen and Evensen (1998)](https://doi.org/10.1175/1520-0493(1998)126%3C1719:ASITEK%3E2.0.CO;2)

### Status and limits

| Status view | Meaning |
| --- | --- |
| `approximation` | One when any LETKF cell used its last finite iterate at the sweep limit. |
| `complete` | One when all solves converged and no unmasked observation was rejected. |
| `converged` | One when no cell was unresolved or reached its sweep limit. |
| `invalidCount` | Number of malformed unmasked observations skipped. |
| `iterationCount` | Maximum completed Jacobi sweep count across cells. Zero in stochastic mode. |
| `iterationLimitReached` | One when any LETKF cell reached its sweep limit before convergence. |
| `unresolvedCount` | Number of cells with unusable inputs or a nonfinite analysis. |

LETKF defaults to 16 sweeps per cell and accepts `maximumIterations` from zero through 32.
With zero sweeps, a coupled local system can publish a finite diagonal approximation. Omit
`maximumIterations` in stochastic mode. The reference implementation accepts 2–64 members,
0–128 observations and up to 1,048,576 cells, subject to the device's storage binding limit.
At 64 members, a 128 MiB storage binding fits 524,288 cells. The named construction limits are
`MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT`, `MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT`,
`MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT` and `MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS`.

Nonidentity updates require float32-representable centered differences and intermediate
increments. The forecast mean is represented as an anchor member and a separate displacement
to preserve small innovations. A cell with no selected observations and unit inflation copies
finite forecast members across the full float32 range. Invalid live parameters make cells
unresolved. Fixed input bytes and perturbations replay deterministically on the same adapter.

{/* lens:GPUEnsembleKalmanFilter */}

{/* parameters: GPUEnsembleKalmanFilter generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUEnsembleKalmanFilter` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUEnsembleKalmanFilter`.

- Packer: `getGPUEnsembleKalmanFilterParameterValues(parameters?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUEnsembleKalmanFilterParameterValues`:

| Field | Type | Description |
|---|---|---|
| `inflation` (optional) | `number` | Prior covariance multiplier. Its square root scales anomalies about the mean. Defaults to 1. |
| `localizationRadius` (optional) | `number` | Inclusive LETKF cut-off in grid cells. Zero uses only collocated observations. Defaults to 0. |

{/* /parameters */}

## `GPUParticleFilterLocalization`

Add `new GPUParticleFilterLocalization(props)` to a GPU command graph for one seeded bootstrap
filter step. Supply 1–4,096 prior poses in packed `float32x3` rows `[x, y, heading]` and one packed
`float32` prior mass per pose. Headings are counterclockwise from positive x in radians. Their
input magnitudes may reach one full turn. Poses, odometry and observations share a planar frame
with the native metric. Local position and length magnitudes are bounded by
`MAXIMUM_PARTICLE_LOCALIZATION_LENGTH` (2^24 native units).

`getGPUParticleFilterLocalizationParameterValues` packs seven `float32` words. Forward and
lateral displacement rotate by the prior heading. The GPU adds independent Gaussian motion
increments and wraps the updated heading to `[-π, π)`. Motion and noise default to zero.
`getGPUParticleFilterLocalizationRandomKeyValues` packs `[seed, scenario, step]` into three
`uint32` words. The counter stream uses draws 0–2 for motion at each row and draw 3 at row zero
for resampling. Advance `step` between filter steps. Fixed input bytes and key allow replay
on the same adapter.

### Observation likelihood

- `observation.kind = 'occupancy'` takes one packed `float32` band of raw occupancy probabilities
  and its grid affine. The likelihood is `1 - P(occupied)`. Off-grid, masked, no-data and fully
  occupied cells have zero likelihood. Area pixels are half-open in pixel coordinates. Point
  pixels use the nearest cell, with ties assigned to the higher index. The affine lookup removes
  the high and low origin words before applying the inverse axes. A finite no-data value is
  compared in float32. `MAXIMUM_PARTICLE_LOCALIZATION_GRID_CELL_COUNT` allows up to 16,777,216
  cells with one packed storage binding per raster field.
- `observation.kind = 'range'` takes one `float32x4` row
  `[landmarkX, landmarkY, range, standardDeviation]`, packed by
  `getGPUParticleFilterLocalizationRangeValues`. The GPU validates the row once per step. The
  Gaussian likelihood uses the residual between the predicted Euclidean range and the observed
  range. Coordinate subtraction, norm and residual formation use double-single arithmetic. Two
  passes select the smallest residual magnitude by its high and low limbs. Centering factors the
  difference of squared residuals before rounding the factors to float32. The standard deviation must be at least
  `MINIMUM_PARTICLE_LOCALIZATION_RANGE_STANDARD_DEVIATION` (2^-16 native units).

### Posterior and resampling

| Output | Layout and meaning |
| --- | --- |
| `poses` and `weights` | Packed `float32x3` rows and `float32` masses for the next step. |
| `posteriorWeights` | Packed normalized `float32` posterior weights in input row order, before resampling. |
| `ancestorIds` and `validity` | Packed `uint32` source row IDs and populated-row flags. |
| `estimate` | One `float32x3` row with posterior weighted x and y and circular mean heading, before resampling. The heading is NaN when the mean direction magnitude is at most `1e-6`. |
| `effectiveSampleSize` | One `float32` row containing `1 / sum(weight²)` for the posterior, or zero when unsupported. |
| `resampled` | One `uint32` flag, set when systematic resampling runs. |
| `status` | Four one-row `uint32` views, overwritten each step. |

Resampling runs when ESS is strictly below `particleCount * resampleThreshold`. The threshold
is in `[0, 1]` and defaults to 0.5. Next-state weights are uniform after resampling. Otherwise
next-state weights match the posterior. Unsupported rows carry NaN poses, zero weights, zero
validity and ancestor `0xffffffff`. Zero and positive subnormal prior masses are inactive.
Float32 underflow can erase extremely small posterior weights.

Systematic resampling uses one shared uniform offset in `[0, 1)` and selects the first strictly
greater prefix in a `uint32` CDF. The peak relative mass maps to
`Q = 2^min(24,floor(log2(2^31 / particleCount)))`, with a total of at most 2^31. Masses below half
an integer unit can contribute to the posterior and still receive zero CDF mass. For fixed
float masses, the CDF's normalized distribution differs by at most `particleCount / Q` in L1
distance. ESS decisions, raster lookups and ancestor IDs can vary near numerical boundaries.
Equal likelihoods retain prior odds after centering. The independent float64 spec oracle uses
direct Gaussian log likelihoods, which can round distinct extreme values to the same number.
[Douc, Cappé and Moulines (2005), §2.4](https://arxiv.org/abs/cs/0507025)

| Status | Meaning |
| --- | --- |
| `approximation` | One when resampling used the quantized CDF. |
| `complete` | One when a usable posterior exists and the step encountered zero malformed inputs. |
| `invalidCount` | Counts malformed particle rows encountered by executed stages at most once each. A malformed range row adds one rejection. |
| `unresolvedCount` | `particleCount` when there is no usable posterior. Zero otherwise. |

With no posterior, the estimate and poses are NaN, all weights and ESS are zero and `resampled`
is zero. A posterior can remain usable after a subset of malformed rows is rejected. Examples of
malformed rows include negative prior mass, an invalid positive-mass pose and a sampled
occupancy probability outside `[0, 1]`. Ordinary zero-likelihood exclusions reduce posterior support.

The caller owns storage views. Use disjoint input and output buffers and disjoint aligned
ranges among writable views. Import a physical buffer once when any of its views is writable.
Extra particle output capacity stays untouched. The particle count, observation route, raster
metadata and layouts are fixed at construction. Update buffer contents between submissions.
Feed `output.poses` and `output.weights` directly into a later step with distinct destinations,
using views of exactly `particleCount` rows for that step's inputs.

{/* lens:GPUParticleFilterLocalization */}

{/* parameters: GPUParticleFilterLocalization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUParticleFilterLocalization` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUParticleFilterLocalization`.

- Packer: `getGPUParticleFilterLocalizationParameterValues({
  forward = 0,
  lateral = 0,
  headingDelta = 0,
  forwardStandardDeviation = 0,
  lateralStandardDeviation = 0,
  headingStandardDeviation = 0,
  resampleThreshold = 0.5
}?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUParticleFilterLocalizationParameterValues({
  forward = 0,
  lateral = 0,
  headingDelta = 0,
  forwardStandardDeviation = 0,
  lateralStandardDeviation = 0,
  headingStandardDeviation = 0,
  resampleThreshold = 0.5
}?)`:

| Field | Type | Description |
|---|---|---|
| `forward` (optional) | `number` | Body-frame odometry in the old heading's coordinate frame. Defaults to zero. |
| `lateral` (optional) | `number` | - |
| `headingDelta` (optional) | `number` | Heading increment in radians, counterclockwise. Defaults to zero. |
| `forwardStandardDeviation` (optional) | `number` | Independent Gaussian standard deviations in body-frame units or heading radians. |
| `lateralStandardDeviation` (optional) | `number` | - |
| `headingStandardDeviation` (optional) | `number` | - |
| `resampleThreshold` (optional) | `number` | Resample when ESS is strictly below this fraction of particleCount. Defaults to 0.5. |

{/* /parameters */}
