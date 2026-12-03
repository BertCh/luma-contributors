# Sinkhorn divergence between spatial distributions (STM-09)

`GPUSinkhornDivergence` measures how different two mass fields on the same grid are, in the units of squared distance: the debiased entropic optimal transport cost (the Sinkhorn divergence of Genevay et al. 2018 and Feydy et al. 2019). It is zero for identical fields and grows as mass has to move farther, which makes it a verification score for forecast and observed fields that does not suffer the "double penalty" of cell-by-cell error, and a comparison of two density maps.

```ts
import {
  getGPUSinkhornDivergenceParameterValues,
  GPUSinkhornDivergence
} from '@luma-contributors/analysis/gpu-spatial-analysis';
```

The classes are in `src/gpu-spatial-analysis/optimal-transport/`.

## Definition

For masses `a` and `b` on the grid, normalized to sum to one, and the squared Euclidean cost `C` between cell centers,

```
OT(a, b) = min over couplings P of  <P, C> + epsilon KL(P | a x b)
S(a, b)  = OT(a, b) - OT(a, a) / 2 - OT(b, b) / 2
```

`S` is zero when `a = b`, never negative, and symmetric. Plain `OT(a, a)` is not zero (the entropic bias), which is why the divergence subtracts it. Both masses are normalized, so a difference in total mass is not seen, and there is no unbalanced (KL-marginal) variant. The POT function `ot.bregman.empirical_sinkhorn_divergence` (0.9.7.post1) is a different quantity: its documentation says it does not include the entropic terms, and it differs from `S` by 0.05 on the `epsilon` 0.5 fixture case.

## `GPUSinkhornDivergence`

```ts
import type {GPUCommandGraph, GraphDataView} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUSinkhornDivergence, getGPUSinkhornDivergenceParameterValues} from '@luma-contributors/analysis/gpu-spatial-analysis';

declare const graph: GPUCommandGraph;
declare const grid: GPURasterMetadata;
declare const source: GraphDataView<'float32'>;
declare const target: GraphDataView<'float32'>;
declare const parameterBuffer: GPUParameterBuffer<'float32'>;
const parameters = parameterBuffer.importToGraph(graph);
declare const divergence: GraphDataView<'float32'>;
declare const components: GraphDataView<'float32'>;
declare const marginalError: GraphDataView<'float32'>;
declare const converged: GraphDataView<'uint32'>;
declare const iterationLimitReached: GraphDataView<'uint32'>;
declare const iterationCount: GraphDataView<'uint32'>;
declare const invalidCount: GraphDataView<'uint32'>;
declare const approximation: GraphDataView<'uint32'>;

const sinkhorn = new GPUSinkhornDivergence({
  grid,             // GPURasterMetadata: only width and height are used
  source,           // GraphDataView<'float32'>, width * height masses in raster row order
  target,
  parameters,       // GraphDataView<'float32'> from getGPUSinkhornDivergenceParameterValues
  maximumIterations: 100,
  output: {
    divergence,     // 1 row
    components,     // optional, 3 rows: OT(a, b), OT(a, a), OT(b, b)
    marginalError,  // optional, 1 row
    status: {converged, iterationLimitReached, iterationCount, invalidCount, approximation}
  }
});
graph.add(sinkhorn);

parameterBuffer.write(sinkhorn.getParameterValues({
  cellWidth: 1,
  cellHeight: 1,
  epsilon: 2,
  tolerance: 1e-4,
  epsilonStart: 16,
  scalingFactor: 0.8
}));
```

Per-frame (no recompile): the contents of `parameters` (cell width and height, `epsilon`, `tolerance`, `epsilonStart`, `scalingFactor`) and of both mass fields. Compile-time (a new graph): the grid size, `maximumIterations`, `transportRadius`, and which optional outputs exist. Extra prop: `id`, `spatialContext` (planar/native only).

- `parameters` is `[cellWidth, cellHeight, epsilon, tolerance, epsilonStart, scalingFactor]` (`GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH` is 6). `epsilon` is in squared position units. Iteration `k` uses `max(epsilon, epsilonStart * scalingFactor^k)`; the defaults (`epsilonStart = epsilon`, `scalingFactor = 1`) are no schedule. `tolerance` defaults to `GPU_SINKHORN_DIVERGENCE_DEFAULT_TOLERANCE` (1e-4). The packer throws on a value that is not positive and finite, on `epsilonStart < epsilon` and on `scalingFactor` outside `(0, 1]`.
- Masses must be non-negative and finite. A negative or non-finite cell is counted in `status.invalidCount` and treated as zero. If either field has no mass, or the parameters are unusable, `divergence` and the other values are NaN, `iterationCount` is 0 and neither `converged` nor `iterationLimitReached` is set.
- Each field is normalized independently after rescaling by a power of two chosen from its largest finite mass. The multiplier stays normal and finite and every rescaled mass is below four, so even a raw total beyond float32 range is supported. For example, `[3, 2]` and `[2, 3]` give the same distributions when either or both fields are multiplied by `2^126`; every input remains finite. The CPU twin uses float64 totals and supports the same case.
- `components` are reported because the divergence is a difference of them and carries their rounding.
- `marginalError` is the L1 distance between the cross plan's target marginal and the normalized target masses, measured before the last target-side update. `converged` is one only when the cross plan and both symmetric self plans each have L1 marginal error at most `tolerance` before their updates, with the regularization at its final value. The symmetric plans have equal row and column residuals. A small `marginalError` alone does not certify convergence. `iterationLimitReached` is one when `maximumIterations` (1 to `GPU_SINKHORN_DIVERGENCE_MAXIMUM_ITERATIONS`, 1000; default `GPU_SINKHORN_DIVERGENCE_DEFAULT_MAXIMUM_ITERATIONS`, 100) ran out first, in which case the latest potentials are still used.
- The residual pass must use the exact packed final `epsilon`. A distinct `epsilonStart` with `scalingFactor = 1` never reaches it and exhausts the budget, even if it differs by only one float32 step. The website scene displays `iteration limit reached (estimate)` alongside its distance and cost readout when this flag is set; it clears the indication after a converged run.
- `transportRadius` (in grid cells; GPU integer range `[0, 2048]`, compile-time, default the longer side minus one, which is exact) limits each 1D blur window. A smaller radius drops Gibbs kernel terms beyond it. It is exact when the dropped terms are negligible against the nearest mass and sets `status.approximation`; a cell with no mass in its window gets a huge potential, so keep the window large against the gaps between masses.
- A positive-mass cell unreachable through the blur window contributes its entire normalized mass to the residual. Repeated unreachable potentials do not count as convergence. For example, `[1, 0, 0]` to `[0, 0, 1]` on a `3 x 1` grid with `transportRadius = 1` has cross marginal error `1` and reaches the iteration limit for tolerance below `1`.
- Grid sides are limited to `GPU_SINKHORN_DIVERGENCE_MAXIMUM_GRID_SIDE` (2048) because one blur invocation walks a row or a column. The cell limit is 2^24 (float32 counts). The command node estimate is `10 + 7 * maximumIterations`, plus one for cross-plan output. The fixed nodes include the per-field maxima before the rescaled mass sums.

The direct class publishes resolved destinations at `sinkhorn.output` after `graph.add(sinkhorn)`.
All three entry points capture declared grid fields and output and status destinations by name
at construction, including fields supplied through inherited getters.
Omitted `marginalError` and status destinations receive graph-owned views; explicit destinations are
preserved. `status.approximation` describes the configured support, including invalid or empty
frames that perform zero iterations. Bind these views to readback or downstream nodes before compiling the graph. Read `output.status.converged` and `output.status.iterationLimitReached` alongside the
retained iterate. `transportRadius: 0` requests diagonal-only support. Omit `transportRadius`
to use full support. Named operations capture the radius at construction. A truncated window
sets `approximation` on both backends.

Use `sinkhorn.getParameterValues(settings)` for checked uploads: when encoded `epsilonStart > epsilon`,
the encoded scaling factor must be below one. An omitted factor or one rounded to one is rejected.
The free packer retains the raw layout for applications testing solver exhaustion explicitly.

The direct contributor can also publish `output.crossPlan` for GPU composition. Supply distinct
packed `float32` destinations named `sourceLogMass`, `targetLogMass`, `sourcePotential`,
`targetPotential` and `epsilon`. The four field views each have a row per cell, in raster order.
The epsilon view has one row and holds the live regularization after the last update, including
when the iteration budget ends during an epsilon schedule. Zero-mass cells use a finite masked-log
sentinel. An unusable solve writes NaN to all five destinations. Inspect
`output.status.converged` and `output.status.invalidCount` before certifying a downstream result.

{/* lens:GPUSinkhornDivergence */}

{/* parameters: GPUSinkhornDivergence generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUSinkhornDivergence` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUSinkhornDivergence`.

- Packer: `getGPUSinkhornDivergenceParameterValues(settings)`, writes `GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH` (6) `float32` values.
- Packer: `instance.getParameterValues(settings)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUSinkhornDivergenceParameterValues`:

| Field | Type | Description |
|---|---|---|
| `cellWidth` | `number` | Cell width in position units. Positive and finite. |
| `cellHeight` | `number` | Cell height in position units. Positive and finite. |
| `epsilon` | `number` | Entropic regularization, in squared position units (the cost is the squared distance between cell centers). Positive. In float32 the log-domain exponents reach `maximum cost / epsilon`, and each carries an absolute rounding error of about `6e-8` times that, so keep `epsilon` at least about `1e-3` times the squared grid diagonal. |
| `tolerance` (optional) | `number` | Largest L1 marginal error allowed in each of the cross plan and both symmetric self plans before their updates at the final epsilon. Defaults to `GPU_SINKHORN_DIVERGENCE_DEFAULT_TOLERANCE`. |
| `epsilonStart` (optional) | `number` | First regularization of the epsilon schedule, at least `epsilon`. Defaults to `epsilon` (no scaling). |
| `scalingFactor` (optional) | `number` | Factor in `(0, 1]` applied to the regularization each iteration until it reaches `epsilon`: iteration `k` uses `max(epsilon, epsilonStart * scalingFactor^k)`. Defaults to 1. |

{/* /parameters */}


## `GPUTransportMorph`

`GPUTransportMorph` from `@luma-contributors/analysis/gpu-spatial-analysis` interpolates a weighted
point or raster distribution along a coupling. Put both distributions in one planar frame. A
positive plan entry at source position `x` and target position `y` keeps its mass and moves to
`(1 - time) * x + time * y`. This is McCann
displacement interpolation for an optimal coupling. The dense point route follows the plan the
caller supplies.

| Input route | Coupling | Limits |
| --- | --- | --- |
| `points`, `plan.kind: 'quantile'` | Monotone coupling of sorted 1D supports | 65,536 rows per support and at most `sourceCount + targetCount - 1` intervals |
| `points`, `plan.kind: 'dense'` | Packed source-major mass matrix with target row varying fastest | 65,536 rows per support and 1,048,576 source–target pairs |
| `sinkhorn-grid` | Cross coupling reconstructed from normalized log masses, dual potentials and live epsilon | 1,024 cells on one orthogonal affine grid and 1,048,576 cell pairs |

For point input, supply packed `float32x2` positions and one `float32` mass per row on each
side in common units. Coordinate components must be finite with magnitude at most 1e18. Point
masses and dense weights must be finite and in [0, 1e12]. Dense mode rejects pairs that touch a
rejected input row and retains legitimate zero masses for marginal diagnostics. It can also
inherit `complete` and `approximation` from the plan producer.

For the exact 1D route, supply ascending x positions with y equal to zero. Repeated positions
and zero masses are allowed. Cumulative mass is computed as uint64 on a shared power-of-two
lattice derived from the occupied bits. The source event owns a common interval when starts
coincide. Prefix overflow suppresses all atoms and increments `invalidCount`. Lost lattice
precision and positive subnormal input masses or intervals also contribute to invalidity.
Published masses and position reductions use float32.

For the raster route, add the direct Sinkhorn solver first with `graph.add(sinkhorn)`, requesting
`output.crossPlan`. Wrap its two normalized log-mass views with `makeGPURasterBand`, then pass the
potentials, live `epsilon`, solver `parameters` as `sinkhornParameters` and resolved
`sinkhorn.transportRadius` to the morph. Forward the solver's `converged` and `invalidCount`
destinations when available. Use identity-calibrated float32 buffer bands. The route accepts the
solver's masked-log sentinel, a band validity mask or raw no-data. Solver cell width and height
must match the grid's affine axis lengths within four float32 ULPs. A mismatch clears validity on
replay. The grid's affine controls the row order, cell centers and physical cell area. Its area
must be finite in float32 and at least 1e-30 square native units.

The raster route honors the solver's per-axis cutoff. It reconstructs each pair as
`exp(log(a) + log(b) + ((f + g) - cost) / epsilon)` for squared center-to-center distance.
Each moved atom deposits onto up to four cells with weights that sum to one.
`output.raster.density` integrates as `sum(density * abs(det(affine)))`. Regularization spreads
the coupling and deposition discretizes the moved mass. The resultant density can differ from
an unregularized displacement interpolation.

Add the contributor with `graph.add(morph)`. Pack `[time, massTolerance]` for replay using
`getGPUTransportMorphParameterValues`. For the raster route pass the same construction grid
to the packer, which appends its six affine coefficients. The grid, shape, buffer layout, plan
kind, radius and optional ports are fixed for a graph.

Each published atom has a position, positive mass, `sourceRows` and `targetRows`. Read the prefix
ending at `output.status.count`. Provision caller-owned atom views of the same capacity.
`requiredCount` and `overflow` describe any truncation. The source-row maps return the conditional
target mean in `barycentricPositions` and its interpolation with the source vertex in
`projectedPositions`. A row with empty or unusable plan mass has validity zero and NaN positions.
For a different display projection, use `projectTransportMorphRow` with the full source row's
weights and projected target coordinates. It averages the coordinates in the display frame
before interpolating. `interpolateTransportMorphProjection` accepts an already aligned
destination in that frame.

`massDiagnostics` is one `float32x4` row containing full atom mass, observed source marginal L1
error, observed target marginal L1 error and raster integral. The point routes repeat full
atom mass in the fourth word. Diagnostics, the maps and the raster density use the retained
plan before atom truncation. A positive usable raster result has valid zero density in empty
cells. Unusable or zero-mass raster results have zero validity and NaN density.

`status.complete` requires usable parameters and positive mass, no rejected records or truncated
atoms, marginal error bounds within tolerance, and any supplied upstream certificates. The bounds
include conservative float32 roundoff, so a tight tolerance can clear completeness even when
the observed errors are zero. Quantile mode also checks equality of the integer CDF totals.
Raster mode checks near-unit mass and closure of the raster integral. An unconverged supplied
plan can still yield an estimate with completeness clear. `status.approximation` marks the
raster route or approximation inherited from a supplied dense plan.

{/* lens:GPUTransportMorph */}

{/* parameters: GPUTransportMorph generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTransportMorph` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUTransportMorph`.

- Packer: `getGPUTransportMorphParameterValues(settings)`, writes `GPU_TRANSPORT_MORPH_PARAMETER_LENGTH` (2; points) or `GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH` (8; with `grid`) `float32` values.

Parameter-buffer settings packed by `getGPUTransportMorphParameterValues`:

| Field | Type | Description |
|---|---|---|
| `time` | `number` | Displacement time between zero (source) and one (target), inclusive. |
| `massTolerance` (optional) | `number` | Absolute tolerance on each L1 marginal error and on raster mass closure. Defaults to 1e-5. |
| `grid` (optional) | `GPURasterMetadata` | Shared raster grid. Omit for point inputs. Pass the grid used to construct the contributor. |

{/* /parameters */}

## How it runs

In the log domain the dual iteration is `g_j = -epsilon * LSE_i(f_i / epsilon + log a_i - C_ij / epsilon)` and the same for `f`. The Gibbs kernel `exp(-C / epsilon)` is separable in the two grid axes, so each log-sum-exp over all cells is two 1D passes, one along rows and one along columns: the raster convolution pattern in the log semiring, at `O(cells * (width + height))` per update instead of `O(cells^2)`. The three problems `(a, b)`, `(a, a)` and `(b, b)` run in one batch, the symmetric ones with the averaged update `f <- (f + T f) / 2`. Each first half-iteration measures all three marginal errors before applying the updates, using `mass * |exp((old - T(old)) / epsilon) - 1|`. A tiled reduction sums each plan's residual separately. A one-thread node requires all three to meet tolerance at the final epsilon, applies the schedule and disarms a GPU dispatch gate, so finished iterations launch nothing; zero-mass cells are masked rather than given a log of minus infinity. The divergence is `sum a (f_ab - f_aa) + sum b (g_ab - g_bb)`, with the differences formed before the tiled sum (plain float32 inside tiles of a few hundred cells, then a fixed pairwise merge; not a compensated float sum, which the test GPU's shader compiler removes).

`GPUSinkhornDivergenceOperation` and `CPUSinkhornDivergenceOperation` use the same three-plan stopping rule and explicit iteration budget. The CPU twin evaluates the same optional bounded transport windows in float64; near the tolerance, rounding can change the stopping iteration between the two forms.

## Single precision

The exponents reach `maximum cost / epsilon` and each carries a relative rounding of 6e-8, so keep `epsilon` at least about 1e-3 times the squared grid diagonal (the exponent range at most 1000; the specs run at most 200). The marginal-error test cannot resolve changes below about `6e-8 * maximum cost / epsilon`, so a tolerance below that never converges (at an exponent range of 100 and a tolerance of 1e-5, several random cases did not converge in 800 iterations even for identical inputs; they still agreed to 4e-6 of the cost).

## Validation

- **POT.** POT 0.9.7.post1 (MIT) was unpacked into a scratch directory, not installed; the generator is `test/oracles/stm09-sinkhorn-pot.py` and the fixture `fixtures/stm09-sinkhorn-pot.json` (seven grids from 8 by 8 to 16 by 16, the largest exponent range 196, with zero cells, anisotropic cells, identical inputs and point masses). The cost is evaluated from POT's coupling (`ot.sinkhorn`, `sinkhorn_log`, marginal tolerance 1e-13) as `<P, C> + epsilon KL(P | a x b)`. A converged GPU run agrees with POT to 3e-7 of the cost or better in the divergence and in each component (the spec allows 1e-6). The independent binary64 dense reference in the test directory agrees with POT to 1e-7.
- **Closed form.** Two point masses at squared distance `d2` give `S = d2` for any `epsilon` (one coupling cell, no entropy, `OT(a, a) = 0`); checked on three cell sizes.
- **Zero for identical inputs and non-negative.** On ten random sparse pairs (grids 5 to 7 cells a side, exponent range 30 to 150) with 400 iterations and the default tolerance, `S(a, a)` and the negative part of `S(a, b)` stay within `1.1 * 2^-24 * 150`, about 9.8e-6, of `OT(a, b)`; the plain `OT(a, a)` is above 0.1, so the debiasing is what makes it vanish. Converged runs are far closer: 1e-9 to 4e-7 of the cost. Distinct inputs are positive by at least 1e-3 of the cost, and `S(a, b)` and `S(b, a)` agree within the same bound.
- Also checked: invariance to the scale of each field, invalid cells, unusable inputs, the iteration limit, the epsilon schedule, a short blur window against the exact one (and a window of three cells that is clearly wrong), growth with distance, and bitwise repeatability.
- Not measured: GPU speed at 2048 by 2048.
