# Shared fitting kernels

See the [API index](../README.md) for the other analysis entry points.

## Overview

Import these building blocks from `@luma-contributors/analysis/analysis-core`. The fitting kernels
operate on caller-supplied models and keep gradients and state on the GPU. The counter random stream
also provides a CPU sampler for replaying individual simulation draws.
The adaptive time step producer keeps a periodic advection field and its trial decisions on the GPU.

Compile-time shapes and loop bounds are validated at construction. Mutable values live in graph
views. The following limits are enforced; a device may impose a smaller binding limit.
Every binding is checked against the device at the start of `getCommandNodes`.

| Subject | Condition / route | Enforced limit |
| --- | --- | --- |
| Total source `rowCount` | Gradient sums, minibatch order and coordinate encoding; includes masked rows and all encoder chunks | 2^24 = 16,777,216 (`GPU_FITTING_MAXIMUM_ROW_COUNT`) |
| Packed scalar fitting bindings | Gradient sums, minibatch order, Adam and encoder frequencies; each aligned binding range | 128 MiB = 134,217,728 bytes, and the device storage-binding limit |
| Encoder row chunks | Coordinates, mask, features and validity; each aligned chunk binding range | Device `maxStorageBufferBindingSize`; no additional 128 MiB fitting cap; at most 2^32 − 1 scalar elements per chunk |
| Encoder total work | Fourier, across all source rows and chunks | `rowCount * featureCount * dimensions <= 5,000,000,000` |
| Encoder total work | Spherical harmonics, across all source rows and chunks | `rowCount * featureCount * (maximumDegree + 1) <= 5,000,000,000` |
| Gradient-sum / Adam parameters | Gradient sums `parameterCount`; Adam `gradients.length` | 1–100,000 |
| Adam iteration budget | Each optimizer's `maximumIterations` | 1–10,000; `lossHistory` needs `maximumIterations + 1` floats |

Use minibatches to bound row-gradient and encoded-feature storage. These are planning bounds,
not throughput measurements on additional devices.

## `GPUFittingGradientSums`

Takes `rowCount`, `parameterCount`, row-major scalar `gradients`, optional uint32 `mask`, and
`output.sums` (one float per parameter). A zero mask skips the row. Empty input writes zero sums.
Finite retained gradients are required; non-finite terms propagate. For a mean gradient, scale
contributions by the retained batch size in the derivative kernel. A loss can be reduced as a term.

One invocation sums one parameter over at most 256 rows. Separate dispatches merge adjacent tile
partials in a fixed binary tree, including odd final tiles. The node count is
`1 + ceil(log2(max(1, ceil(rowCount / 256))))` (at most 17). Padding invocations never access rows.
Results are repeatable on a device/compiler; floating-point reassociation and trig precision mean
there is no cross-device bit identity guarantee. No atomics or compensated-sum identity is used.

## `GPUAdamStep`

Implements [Kingma and Ba, Algorithm 1](https://arxiv.org/pdf/1412.6980):

`first = beta1 * first + (1 - beta1) * gradient`,
`second = beta2 * second + (1 - beta2) * gradient²`,
`weight -= learningRate * (first / (1 - beta1^t)) / (sqrt(second / (1 - beta2^t)) + epsilon)`.

The second-moment contribution uses a significand/exponent decomposition for gradients above
2^63, so a compiler cannot square the unscaled gradient before its small multiplier. The corrected
square root likewise divides bounded significands, takes a square root in a bounded range, and
restores half the exponent difference. Integer bit operations separate these calculations from
the original magnitudes and prevent floating-point reassociation across the decomposition.
For a first gradient of 1e20, the stored moments and the roughly 1e20 denominator are representable,
while both an unscaled square and `second / secondCorrection` would require roughly 1e40.
The final update also multiplies/divides bounded significands, combines the learning rate,
first-moment correction and denominator exponents, and restores only the final update's scale.
This preserves representable updates when `learningRate * correctedFirst` would overflow or
underflow. Scale restoration uses integer float32 encoding, with nearest-even rounding at
subnormal boundaries; device flushing of subnormal arithmetic results can still apply.

Pass finite current gradients, a scalar current loss and `parameters` packed by
`getGPUAdamStepParameterValues` (a float32 `GPUParameterBuffer` can host it). The packer accepts
`learningRate`, `beta1`, `beta2`, `epsilon`, `tolerance` and `skipZeroGradient`. Defaults are
0.001, 0.9, 0.999, 1e-8, zero (convergence disabled) and false. Values can change without recompiling.
Changing betas during a fit uses the new beta raised to the global step count; keep them fixed for
standard Adam. Zero betas are supported. Epsilon must be at least 1e-30.

Bias correction keeps the gap `C(t) = 1 - beta^t` directly, starting from `C(1) = 1 - beta`.
It composes blocks using `C(2n) = C(n) * (2 - C(n))` and
`C(n+m) = C(n) + (1 - C(n)) * C(m)`, by the bits of t (at most 14 rounds for the budget).
The sum has nonnegative terms and never subtracts an approximate power from one;
[WGSL pow accuracy](https://www.w3.org/TR/WGSL/#floating-point-accuracy) inherits the error of
`exp2(t * log2(beta))`, which that subtraction would amplify near one. Headless regressions
compare both the corrections and single-step weights to NumPy at the first step, binary block
boundaries and the 10,000-step budget, including the largest float32 beta below one.

The output owns persistent `weights`, `firstMoment`, `secondMoment`, `lossHistory`, and required
uint32 status scalars `iterationCount`, `converged`, `iterationLimitReached`, `invalidCount`.
Use separate buffers. Initialize moments and all status scalars to zero and supply initial weights.
The history has `maximumIterations + 1` floats (budget 1–10,000). Entries through the latest evaluated
iterate are valid; later entries have unspecified contents. Reset state explicitly to start a new fit.

Each call emits two nodes: record the loss and decide whether to step, then an indirect-gated update.
The caller evaluates the model and its derivatives between steps. Call once more after the final
update with its loss to record `lossHistory[iterationCount]`; no additional update is performed.
A complete fit composes evaluation and step nodes for the budget, followed by this final evaluation
and step. Return the current weights even at the limit. The last update sets `converged=0` and
`iterationLimitReached=1`; a plateau detected at the final evaluation sets converged instead.
The helper itself never unrolls a fit or reads status back to the CPU. A composing contributor must
budget its whole graph and gate its evaluation nodes too, keeping each run to tens of dispatches.

A positive tolerance stops before an update when
`abs(loss - previousLoss) <= tolerance * max(1, abs(previousLoss))`. The implementation compares
a normalized relative change to tolerance, using a magnitude ratio and the losses' signs when
`abs(previousLoss) >= 1`. The ratio uses exponent/significand decomposition, so large opposite
losses cannot overflow the difference or tolerance product and falsely indicate convergence.
Same-sign losses use their finite difference before normalization, preserving small changes
between adjacent float32 values. For smaller previous losses the denominator is one and the
direct difference stays in range.
The current loss is recorded.
Finished calls preserve optimizer state. Invalid loss or packed parameters sets `invalidCount=1`
and skips the update. Gradients, weights and moments must be finite and second moments nonnegative;
they are not scanned by the control node. `skipZeroGradient` preserves weights and moments at zero
gradient, using the global bias-correction clock (not a sparse per-entry clock).

{/* parameters: GPUAdamStep generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUAdamStep` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUAdamStep`.

- Packer: `getGPUAdamStepParameterValues(settings?)`, writes `GPU_ADAM_STEP_PARAMETER_LENGTH` (6) `float32` values.

Parameter-buffer settings packed by `getGPUAdamStepParameterValues`:

| Field | Type | Description |
|---|---|---|
| `learningRate` (optional) | `number` | Positive multiplier on the bias-corrected weight update, defaulting to 0.001. |
| `beta1` (optional) | `number` | First-moment decay coefficient in [0, 1), defaulting to 0.9. |
| `beta2` (optional) | `number` | Second-moment decay coefficient in [0, 1), defaulting to 0.999. |
| `epsilon` (optional) | `number` | Stabilizer added to the square-root denominator, at least 1e-30 and defaulting to 1e-8. |
| `tolerance` (optional) | `number` | Relative loss plateau threshold; zero disables early convergence. |
| `skipZeroGradient` (optional) | `boolean` | True to skip weight and moment updates for exactly zero gradients, defaulting to false. |

{/* /parameters */}

## `GPUFittingMinibatchOrder`

Takes `rowCount`, three uint32 `parameters` packed by
`getGPUFittingMinibatchOrderParameterValues([seedLow, seedHigh], epoch)`, and `output.order`.
`output.order` contains zero-based source row indices in `[0, rowCount)`, rather than external IDs.
A registered Philox 4x32-10 purpose generates one 32-bit key per original row; published stable
`GPUSort` sorts keys and original row IDs. Equal keys retain source order. Every row occurs exactly
once, even on collisions; finite-key ties introduce a small bias relative to an exactly uniform
permutation. Empty input is a no-op. Change the epoch for a different reproducible order. Slice
consecutive ranges of this permutation into minibatches in the model's GPU derivative kernel;
the final batch may be short. There is no row-sized CPU shuffling. The published sort has a
128-node conservative allowance, verified at the maximum row count by the node audit.

{/* parameters: GPUFittingMinibatchOrder generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUFittingMinibatchOrder` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUFittingMinibatchOrder`.

- Packer: `getGPUFittingMinibatchOrderParameterValues(seed, epoch)`, writes the `uint32` parameter view.
  - `seed` (`readonly [number, number]`)
  - `epoch` (`number`)

{/* /parameters */}

## `GPUCounterRandomStream`

Generate one `uint32`, `uniform`, `normal` and `exponential` sample per key row with
`graph.add(new GPUCounterRandomStream({keys, parameters, output, workgroupSize}))`. Pack each
`uint32x4` key row as `(scenario, cell, step, draw)`. Use
`getGPUCounterRandomStreamParameterValues(seed)` to fill a caller-owned one-word `uint32`
`GPUParameterBuffer`. All five address components accept integers from 0 through 2³² − 1.
Update the seed and key contents between submissions. Recompile when view layouts, row count or
workgroup size change.

Supply four packed result views of at least `keys.length` rows and two packed one-row `uint32`
status views. All views must belong to the target graph. Bound buffers require storage usage.
Writable buffers must be disjoint from input buffers, and aligned writable binding ranges must
be disjoint from one another. Only the first `keys.length` result rows are written. The key view
supports up to `MAXIMUM_COUNTER_RANDOM_STREAM_DRAW_COUNT` (8,388,608) rows. Each aligned binding
must fit the device. `workgroupSize` defaults to 64 and accepts device-supported powers of two
from 2 through `MAXIMUM_COUNTER_RANDOM_STREAM_WORKGROUP_SIZE` (256).

After submission completes, `output.status.complete = 1` certifies that all requested rows were
written. `output.status.approximation = 1` marks the fixed-point distribution transforms on
nonempty batches. An empty batch writes only `complete = 1` and `approximation = 0`.

The CPU function `getCounterRandomSample(key)` returns all four samples. In shaders, include
`COUNTER_RANDOM_STREAM_WGSL`, construct `CounterRandomKey(seed, scenario, cell, step, draw)` and
call `counterRandomUint32`, `counterRandomUniform`, `counterRandomNormal` or
`counterRandomExponential`. This stream supplies Philox 4x32-10 with
`(cell, step, draw, 0x43525331)` as its counter and `(seed, scenario)` as its key.
[Salmon et al., Parallel Random Numbers](https://random123.com/papers/random123sc11.pdf)

The uniform float uses the top 24 bits of the first word, scaled into `[0, 1)`. The unit-rate
exponential uses the second word. The standard normal uses the last two words for the radius
and 24-bit angle of a Box–Muller draw. Both logarithms take 23-bit midpoint uniforms in
`[2⁻²⁴, 1 − 2⁻²⁴]`. This gives finite tails, with normal radius at most about 5.77 and exponential
at most about 16.64. CPU and GPU use the same fixed-point log and cosine polynomials, integer
square root, and round-to-nearest-even float32 conversion.

For paired comparisons with common random numbers, reuse the same `seed` and `scenario` across
modeled scenarios and keep stable `cell`, `step` and `draw` addresses for corresponding events.
Equal addresses replay regardless of execution order, batching or workgroup size. Assign each
event its own draw address so that skipping one event leaves later draws in place. Change the
`scenario` key to address a different stream.

Computation lens coverage is pending (GN-TWIN-05).

{/* lens:GPUCounterRandomStream */}

{/* parameters: GPUCounterRandomStream generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUCounterRandomStream` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUCounterRandomStream`.

- Packer: `getGPUCounterRandomStreamParameterValues(seed)`, writes the `uint32` parameter view.
  - `seed` (`number`)

{/* /parameters */}

## `GPUMultilevelMonteCarlo`

Import `GPUMultilevelMonteCarlo` from `@luma-contributors/analysis/analysis-core`. It estimates
the expected scalar payoff of the finest supplied forward model. Pass the models in one trusted
WGSL function, indexed from coarsest to finest. Use the same random addresses for shared
stochastic inputs. For example, a coarse time grid can aggregate increments from the fine grid.
Keep each path's work bounded and preserve each model's marginal distribution when coupling.

```wgsl
fn evaluateMonteCarloModel(level: u32, key: MultilevelMonteCarloKey) -> f32 {
  let draw = counterRandomUniform(multilevelMonteCarloRandomKey(key, 0u, 0u));
  return f32(level) + draw;
}
```

Use `multilevelMonteCarloRandomKey(key, step, draw)` with the shared Philox uint32, uniform,
normal and exponential samplers. The pilot and production phases for term `termIndex` use
scenarios `scenarioOffset + 2 * termIndex` and `scenarioOffset + 2 * termIndex + 1`.
The path's index within its phase is the counter's cell word. Use disjoint scenario ranges for
independent runs that share a seed. The WGSL signature and module are checked at graph compilation.

Pass `parameters` as a caller-owned `uint32` view of length `4 + levelCount`. Pack it with
`getGPUMultilevelMonteCarloParameterValues`. The seed is a uint32, and `scenarioOffset` defaults to
zero and can be at most `0xfffffff0`. Costs are per forward evaluation and must be within the
float32 bounds from 1e-12 to 1e12. `targetMSE` must be within the float32 bounds from 1e-20 to 1e20.
Optional packed `modelParameters` are read-only float32 scalars. In WGSL,
`readMultilevelMonteCarloModelParameter(parameterIndex)` returns NaN outside that view. Declare the
contributor with `graph.add(contributor)` and submit the compiled graph. Update the two parameter
buffers in place to replay with new settings.

The default `method: 'multilevel'` takes 1–8 models. Its terms are the coarsest payoff and each
adjacent fine-minus-coarse payoff. Each pair shares a random key, and its path cost is the sum of the
two evaluation costs. Pilot paths estimate the term variances. The continuous allocation uses
`clamp(scale * sqrt(variance / cost), 2, maximumSampleCount)` with a shared scale chosen to meet the
sampling MSE target when feasible. It rounds each count up. Positive-variance terms reach their
caps when the pilot estimates make the target unattainable. See [Giles (2008), equation (12)](https://people.maths.ox.ac.uk/~gilesm/files/OPRE_2008.pdf)
for the allocation before imposing the sample bounds.

With `method: 'control-variate'`, supply exactly two models and set `coarseMean` to the exact
expectation of the coarse model. The first half of a pilot with at least four paths fits
`beta = Cov(fine, coarse) / Var(coarse)`. The remaining pilot paths estimate the variance of
`fine - beta * (coarse - coarseMean)` directly. A constant control in the fitting subset gives
beta zero. With two or three pilot paths, beta is zero and all pilot paths estimate the fine
variance. Fresh production pairs estimate the adjusted mean. Modeled cost includes both evaluations
for every attempted pair, including the small-pilot fallback.

Both sample budgets accept 2–262,144 paths per term. `output.mean`, `output.variance`,
`output.pilotVariance` and `output.sampleCount` have one row per term, with one term for control
variates. `sampleCount` counts attempted production paths, with two coupled evaluations counting
as one path. Both variance outputs use the sample divisor `N - 1`. The scalar `output.estimate`
sums the term means, keeping the high and low float32 parts through the telescoping sum. Published
means and the estimate are individually rounded to float32. Subnormal corrections can be lost,
and extreme finite payoffs can overflow the float32 moments.

`output.estimatedMSE` is the sum of production term variances divided by their respective path
counts. It measures sampling error about the finest model expectation. Bias from model choice or
discretization is outside that estimate. `output.estimatedCost` includes pilot and production
evaluations in the supplied cost units. `output.controlCoefficient` is zero in multilevel mode.
A usable estimate sets `output.validity` and `output.status.approximation` to one. Check the
estimated MSE against the target because pilot noise and caps affect the achieved precision.

A nonfinite payoff or correction counts once per path in `output.status.invalidCount` and
invalidates the combined estimate. Invalid pilot results suppress production. Invalid settings
and moment failures also invalidate the combined estimate. The invalid-path counter counts payoff
or correction failures. Affected production terms, the combined estimate and estimated MSE publish
NaN, while attempted counts and usable diagnostics remain available. Invalid settings publish zero
counts and NaN cost. Output views may share one graph handle when their logical ranges are disjoint.
Views written by the same pass also need disjoint aligned storage-binding ranges.

Computation lens coverage is pending (GN-MF-01).

{/* lens:GPUMultilevelMonteCarlo */}

{/* parameters: GPUMultilevelMonteCarlo generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUMultilevelMonteCarlo` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUMultilevelMonteCarlo`.

- Packer: `getGPUMultilevelMonteCarloParameterValues(options)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPUMultilevelMonteCarloParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` | `number` | - |
| `scenarioOffset` (optional) | `number` | First scenario address in the shared counter stream. Defaults to zero. |
| `targetMSE` | `number` | Requested sampling MSE relative to the expectation of the finest supplied model. |
| `costs` | `readonly number[]` | Positive costs of one forward evaluation, ordered from coarsest to finest. |
| `coarseMean` (optional) | `number` | Exact expectation of the coarse model. Required for the control-variate method. |

{/* /parameters */}


## `GPUAdaptiveTimeStep`

Import `GPUAdaptiveTimeStep`, `GPUParameterBuffer` and `getGPUAdaptiveTimeStepParameterValues`
from `@luma-contributors/analysis/analysis-core`. Provide a packed `float32` scalar field on a
uniform periodic line. Positive `cellCrossingRate` moves values toward increasing cell indices.
Negative values move them toward decreasing indices. Use distinct physical buffers for every
port, including each status word and any replacement bindings used during encoding.

```ts
import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  GPUAdaptiveTimeStep,
  GPUParameterBuffer,
  getGPUAdaptiveTimeStepParameterValues,
  type GPUAdaptiveTimeStepOutput
} from '@luma-contributors/analysis/analysis-core';

declare const device: Device;
declare const graph: GPUCommandGraph;
declare const initialValues: GraphDataView<'float32'>;
declare const output: GPUAdaptiveTimeStepOutput;

const controls = new GPUParameterBuffer(device, {
  id: 'advection-controls',
  format: 'float32',
  length: GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH,
  values: getGPUAdaptiveTimeStepParameterValues({
    cellCrossingRate: 1,
    maximumTimeStep: 1,
    errorTolerance: 0.125
  })
});
// initialValues and output contain caller-owned graph views.
graph.add(new GPUAdaptiveTimeStep({
  initialValues,
  parameters: controls.importToGraph(graph),
  maximumSteps: 2,
  maximumIterations: 6,
  maximumRetries: 1,
  output
}));
```

The initial duration is capped by `min(maximumTimeStep, courantFactor / abs(cellCrossingRate))`.
At zero rate the cap is `maximumTimeStep`. The first-order donor-cell stencil compares a full
step with two half steps. It computes the embedded error from the snapshot's second upwind
difference and the squared half-Courant number before rounding the candidate field. A GPU
maximum reduction gives one error per trial. Within tolerance, the GPU accepts the two-half-step
field and doubles the next proposal up to the cap. Otherwise it restores the snapshot and tries
half the duration if the budgets and float32 representation allow it.

The method is diffusive and uses a constant rate across the line. `errorTolerance` is absolute,
in field units, and applies locally to one trial. Nonfinite inputs or unusable packed controls
clear validity. At nonzero rate, a trial with a half-Courant number below the smallest positive
normal float32 counts as a rejection and stops the encoding. A duration below that minimum
also stops the encoding.

| Prop | Contract |
| --- | --- |
| `initialValues` | One packed `float32` view of 1–1,048,576 scalar cells. |
| `parameters` | A packed four-word `float32` view. Rewrite its contents between encodings. |
| `maximumSteps` | 1–256 requested physical steps. Also sizes `output.acceptedTimeSteps`. |
| `maximumIterations` | 0–256 fixed trial slots per encoding, including rejected attempts. |
| `maximumRetries` | 0–8 retries after a physical step's first failed error test. Defaults to 8. |
| `output` | Distinct caller-owned destinations for the accepted field, duration history and status. |

| Output | Meaning |
| --- | --- |
| `values` | Source-sized `float32` field. Publishes the last accepted field, or the original when no step was accepted. |
| `acceptedTimeSteps` | `float32` durations in seconds. The first `stepCount` entries are in acceptance order. The rest are zero. |
| `status.stepCount`, `status.rejectionCount`, `status.iterationCount` | Accepted steps, rejected trials and their sum for the encoding. |
| `status.converged` | One when all requested physical steps were accepted. |
| `status.iterationLimitReached` | One when the trial budget is exhausted before convergence. |
| `status.retryLimitReached` | One when a failed error test exhausts the retry budget. Both limit flags can be set on the same trial. |
| `status.validity` | Zero for unusable inputs or controls, a duration below the minimum, or a nonnormal half-Courant number at nonzero rate. |
| `status.approximation` | One for this numerical scheme. |

Each status field is a one-row `uint32` view. View shapes and budgets are fixed at construction.
Each encoding begins with the current input field and resets history and status. GPU gating skips
unused slots and still allows terminal rollback. The largest graph has 2,055 command nodes.
The caller submits the graph and can use the accepted field as input to a later encoding with a
distinct destination. Readback is optional after submission.

Computation lens coverage is pending (GN-ADAPT-02).

{/* lens:GPUAdaptiveTimeStep */}

{/* parameters: GPUAdaptiveTimeStep generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUAdaptiveTimeStep` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUAdaptiveTimeStep`.

- Packer: `getGPUAdaptiveTimeStepParameterValues(settings)`, writes `GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUAdaptiveTimeStepParameterValues`:

| Field | Type | Description |
|---|---|---|
| `cellCrossingRate` | `number` | Normal float32 signed velocity in cells per second, or zero. Positive moves toward increasing indices. |
| `maximumTimeStep` | `number` | Positive normal float32 cap on a proposed duration, in seconds. |
| `courantFactor` (optional) | `number` | Courant safety factor in [smallest positive normal float32, 1]. Defaults to 1. |
| `errorTolerance` | `number` | Finite nonnegative absolute local error tolerance, in the units of the input field. |

{/* /parameters */}
## `GPUFittingCoordinateEncoder`

Takes scalar-packed `coordinates`, `rowCount`, optional `mask`, `spatialContext`, and
`output.features`/`output.validity`. Invalid/masked rows are zero-filled with validity zero. The
encoding, row count, widths and spatial context are compile-time; coordinates, masks and caller
frequency vectors are per-frame. Output is row-major, one scalar float per feature.

For `encoding: 'fourier'`, specify `dimensions` (2 or 3), `frequencyCount` (1–256) and caller-supplied
`frequencies` shaped `[frequencyCount, dimensions]`, in cycles per normalized coordinate unit.
The output interleaves `[cos(2π b·x), sin(2π b·x)]` per frequency, unit amplitude, as in
[Tancik et al., page 2](https://arxiv.org/pdf/2006.10739). Use a planar context and normalized local
coordinates (with an optional normalized third time/height component). No CRS transformation,
normalization or frequency sampling is implicit. A non-finite coordinate or phase, or absolute
phase above 8192 radians, invalidates the whole row.

For `encoding: 'spherical-harmonics'`, specify `maximumDegree` (0–39) and explicitly supply a
longitude/latitude context with metric `none` or `great-circle`. Coordinates are longitude then
latitude in **degrees**, in [-180,180] × [-90,90]. There are `(maximumDegree + 1)²` features.
The degree-39 limit supports 1600 basis values but does not imply compatibility with a pretrained
model's basis convention. No pretrained model is supplied.

The complex basis is [DLMF 14.30.1](https://dlmf.nist.gov/14.30.E1), including the Condon-Shortley
phase. For each degree l, write orders m=-l..l at index `l*l+l+m`:

| Order | Real feature |
| --- | --- |
| m < 0 | sqrt(2) Im(Y_l^abs(m)) |
| m = 0 | Y_l^0 |
| m > 0 | sqrt(2) Re(Y_l^m) |

The associated Legendre recurrence is [DLMF 14.10.3](https://dlmf.nist.gov/14.10.E3), with
normalization carried through each step to avoid factorial overflow. The diagonal follows
[Rodrigues' formula](https://dlmf.nist.gov/14.7.E8). Latitude uses `sin(latitude)` and `cos(latitude)`
to preserve polar offsets. Both poles and both representations of the antimeridian are covered.
The NumPy/SciPy fixture generator under `test/analysis-core/fitting` compares this convention to
[`scipy.special.sph_harm`](https://docs.scipy.org/doc/scipy-1.15.1/reference/generated/scipy.special.sph_harm.html),
whose arguments are azimuth then colatitude in radians. Converting from another basis convention
is the caller's responsibility. GPU tolerances are stated in the headless specs.

## `GPUDenseNetwork`

Evaluate a batch of feature rows or differentiate a small dense model with `GPUDenseNetwork`.
Supply `rowCount`, `inputWidth`, `layers`, packed `float32` inputs, model `parameters`, runtime
`controls` and caller-owned `output.predictions` and `output.status.complete`. The row count, layer
descriptors, backward mode and view layout are fixed when you construct the graph. Rewrite the
input, parameter or control bytes before replaying the graph with new values.

Each layer selects an output `width`, optional affine `layerNorm` and an `activation`. The default
activation is `identity`. The other choices are `relu`, `gelu` (tanh approximation), `sine`, `tanh`
and `sigmoid`. ReLU uses a zero derivative at zero. LayerNorm runs on the biased channels of each
row before activation and uses population variance. Separate passes store the biased channels
and their differences from the first channel before computing the mean and variance. The graph
uses luma.gl `GPUMatMul` and `GPUTranspose` for batch multiplication and backpropagation.

Call `getGPUDenseNetworkLayout(inputWidth, layers)` for the parameter count and layer offsets.
Each layer stores its weights in input-channel-major order, with element `(input, output)` at
`weightOffset + input * width + output`. Biases follow the weights. Layers with normalization
then store gamma followed by beta. Parameter gradients follow the same layout. Inputs,
predictions, targets, output adjoints and input gradients use packed batch-row-major storage.
Each view must match its declared shape. Use separate backing buffers for inputs and outputs,
and keep writable views from overlapping. Give the one-word `uint32` status its own buffer.

Pack `controls` with `getGPUDenseNetworkControlValues(layout, settings)`. It writes two float32
values per layer (`sineFrequencies` and `layerNormEpsilons`), followed by `huberDelta`. Sine
frequency defaults to 30 and accepts 1e-6 through 1e6. Epsilon defaults to 1e-5 and Huber delta
to 1. Both must be finite and at least 1e-30. The rounded float32 sine phase must be within
±128 radians. The shader reduces accepted phases to ±π in integer units of 2^-24 radians before
evaluating sine or cosine. An out-of-range phase clears `status.complete`.

Use `initializeGPUDenseNetworkParameters(layout, [seedLow, seedHigh], settings)` for deterministic
uniform Glorot, He or SIREN initialization. The default scheme chooses SIREN for sine, He for
ReLU and Glorot for other activations. SIREN uses a bound of `1 / inputWidth` for the first
layer and `sqrt(6 / inputWidth) / frequency` for subsequent layers. Supply the same layer
sine frequencies to the initializer and the control packer when you override them. Biases and
LayerNorm shifts start at zero. LayerNorm scales start at one.

| Mode | Views |
| --- | --- |
| Prediction | Omit `backward`. |
| External objective | Pass `backward.outputGradients` at the desired scale. The graph writes the vector–Jacobian product to `backward.parameterGradients` and `backward.inputGradients`. |
| Supervised loss | Pass `backward.targets`, `backward.loss` (`'mse'` or `'huber'`) and `backward.meanLoss`, plus both gradient outputs. |

MSE averages squared residuals across rows and output channels. Huber averages `0.5 * residual²`
up to delta and `delta * (abs(residual) - 0.5 * delta)` beyond delta. For opposite-sign tails,
Huber halves both magnitudes before adding them to preserve representable scaled loss when the
unscaled residual would overflow. Parameter gradients reduce within 256-row tiles and merge
adjacent partials in a fixed tree with odd tails carried forward. Gradient bits repeat on the
same device and compiler. CPU float64 and other WebGPU implementations can round differently.

`status.complete` is one when inputs, parameters, predictions and requested gradients and loss
are finite and the active controls are valid. Check it before consuming results. An incomplete
supervised submission writes NaN to `backward.meanLoss`, which prevents `GPUAdamStep` from
advancing. To train, pass the mean loss and flat parameter gradient to `GPUAdamStep` and bind
its weights to the same model parameter view. Adam owns iteration status and loss history.
To reorder rows, gather paired inputs and targets using `GPUFittingMinibatchOrder`.

Supported shapes have 1–32 layers, 1–1,024 channels per layer and input, 1–16,777,216 rows and at
most 100,000 parameters. Each evaluation allows at most 5,000,000,000 multiply-accumulates.
The 256 MiB graph scratch cap sums logical transient sizes before lifetime reuse, including
the gradient and loss trees. Each binding is capped at 128 MiB or the lower device limit.
Reduce the batch size when the plan exceeds these bounds.

Embed `DENSE_NETWORK_LAYER_WGSL` once per shader to reuse the weight indexing, LayerNorm,
activation and derivative helpers. Pass a stored anchor-relative value and its relative mean to
`denseNetworkStandardize`. Include `getNaN` and `isFiniteValue` only once in the resulting shader.

Algorithm references include [Layer Normalization](https://arxiv.org/abs/1607.06450),
[GELU](https://arxiv.org/abs/1606.08415) and [SIREN](https://arxiv.org/abs/2006.09661).
Computation lens coverage is pending.

## `GPUEnsembleCMAES`

Import `GPUEnsembleCMAES` from `@luma-contributors/analysis/analysis-core`. Fit continuous
parameters by minimizing one scalar loss per candidate. The default `strategy: 'cma-es'` uses
positive-weight rank-one and rank-mu covariance updates and cumulative step-size adaptation.
`strategy: 'particle-swarm'` uses global-best particle swarm with independent per-component draws
and Clerc–Kennedy constriction. Both strategies search unconstrained coordinates. Rescale parameters
in the forward model when they have very different units.

Set `initialParameters` to the initial mean or swarm center, `initialStepSize` to the initial
search scale, `populationSize` to the candidates per generation, `maximumIterations` to the
generation budget and `seed` to a uint32 root seed. Each generation uploads candidate-major
float32 rows to `batch.parameters` and one common uint32 seed to `batch.seed`. Both buffers
require `STORAGE | COPY_DST`. The distinct `batch.scores` buffer requires `STORAGE | COPY_SRC`.

Set `maximumModelCommandNodes` to bound the nodes returned by `addModelNodes(context)`. Return
compute or copy nodes that read the supplied `parameters` and optional `seed` views and write one
float32 loss per candidate to the supplied `scores` view. The optimizer schedules the returned
nodes after clearing the score prefix to NaN. Failed lanes may leave NaN in place or write a
nonfinite score. Reset any model state that depends on the population and keep losses comparable
across generations. To use common random numbers, key corresponding draws in each candidate by
the shared seed and model-local coordinates and draw indices.

`await optimizer.run()` starts a fresh search and reuses the compiled batch graph. Each generation
uses one submission and one readback of `4 * (populationSize + 1)` bytes, including a completion
token. A missing or stale token rejects the run and preserves the previous result. Keep borrowed
buffers and output arrays live and dedicated to one in-flight run. Destroy the optimizer and any
caller-compiled graphs before releasing borrowed buffers.

`output.parameters` receives the exact float32 row of the best evaluated candidate and
`output.score` receives its loss. Ties select the lowest candidate index within a generation and
retain the incumbent across generations. CMA-ES adapts its latent float64 distribution using the
sampled steps. At very small step sizes, distinct latent samples can project to the same float32
row. With fewer than `floor(populationSize / 2)` finite scores in a generation, CMA-ES retains the
distribution and evolution paths.

The returned status reports `validity`, `iterationCount`, `invalidCount`, `converged`,
`iterationLimitReached`, `numericalFailure` and `approximation`. A finite incumbent sets
`validity`. `iterationCount` counts completed batches, and `invalidCount` counts nonfinite scores.
`converged` means an optional `targetScore` was met. A zero budget or an all-failed search publishes
NaN to the result prefix and score. Exhausting the generation budget sets `iterationLimitReached`,
including a zero budget. A host distribution breakdown, such as a covariance condition number
above 1e14, sets `numericalFailure`. The search also stops with this status before uploading a
population containing any parameter that projects to nonfinite float32. Any prior incumbent is
retained. The bounded search always reports approximation.

The hosted search accepts 1–100 parameters, 2–256 candidates and 0–4,096 generations. Aligned
storage bindings must fit the device. Each generation uses at most `2 + maximumModelCommandNodes`
nodes, capped at 32,768. Each attempted generation consumes a nonzero uint32 completion token
across runs on the same instance.

Use `computeEnsembleCMAESOnCPU` for CPU-resident models. Its synchronous callback receives the same
candidate layout and common seeds. Fixed seeds and model inputs reproduce the search on the same
runtime. Differences in score rounding near ties can change the subsequent search.

Algorithm references include [Hansen, The CMA Evolution Strategy](https://arxiv.org/abs/1604.00772),
Appendix A, and [Clerc and Kennedy, The Particle Swarm](https://doi.org/10.1109/4235.985692),
section IV.A.

{/* lens:GPUEnsembleCMAES */}

## `GPUEnsembleCMAESBatch`

Use `GPUEnsembleCMAESBatch` to score a single population in a command graph. Supply packed
`GraphDataView` ports for float32 `parameters`, uint32 `seed` and float32 `scores` with
`parameterCount`, `populationSize`, `maximumModelCommandNodes` and `addModelNodes`. The
producer checks aligned storage ranges before declaring nodes or invoking the adapter. It
clears the score prefix to NaN and declares at most `1 + maximumModelCommandNodes` nodes,
capped at 32,768. A direct `graph.add(optimizer)` also declares this single forward batch from
the optimizer’s borrowed buffers.

In a semantic `GPUGraph`, `GPUEnsembleCMAESBatchOperation` and
`CPUEnsembleCMAESBatchOperation` use the same named `parameters`, `seed` and `scores` ports.
Provide the appropriate GPU or CPU forward adapter. Each operation publishes one packed
score vector with NaN for omitted lanes. The graph owns submission and output readback.
`computeEnsembleCMAESBatchOnCPU` scores the same inputs directly with a synchronous adapter.

**Hosted-search operation-form exception.** The host consumes the completed, verified score
readback before it can sample another population. The command-operation lowerer expands its
graph before submission, so the matched operation forms apply to the forward batch boundary.
The hosted CPU helper shares the result and status contract of `GPUEnsembleCMAES.run()`.

{/* lens:GPUEnsembleCMAESBatch */}

## `GPUPoseLeastSquares`

Import `GPUPoseLeastSquares` from `@luma-contributors/analysis/analysis-core`. Add it to a
command graph with `graph.add(new GPUPoseLeastSquares(props))` to make one damped
reprojection attempt per independent calibrated pinhole camera.

Supply packed camera-frame `cameraPositions` (`float32x3`, x right, y down, z forward),
normalized pinhole `observations` (`float32x2`), and `mask` (`uint32`). Each view has
`batchCount * observationCount` rows, with the slots for each camera contiguous. A
nonzero mask retains the slot. Account for distortion and intrinsics when preparing the
observations. Every retained depth must exceed `minimumDepth` at the current pose
and under the trial transform. The optional `spatialContext` uses native planar units.

Supply one finite, nonnegative `damping` value per pose and a four-word `parameters` view
filled by `getGPUPoseLeastSquaresParameterValues`. The words are
`[huberScale, minimumDepth, minimumDamping, maximumDamping]` and default to
`[0, 1e-6, 0, 1e3]`. The damping bounds must be ordered and lie within [0, 1,000,000].
A zero Huber scale selects quadratic loss. A positive normal float32 scale applies one
Huber weight to the two-component reprojection residual. A raw subnormal scale gives
`INVALID_INPUT`. Shape, view layouts and spatial context are compile-time. Packed input
contents can change each frame.

The solver uses the equilibrated Cholesky factorization shared with DEM registration.
It checks the relative squared pivots of the undamped system against 1e-5, then solves
`(Jᵀ W J + damping · diag(Jᵀ W J)) step = −Jᵀ W residual` using clamped damping.
It evaluates fresh Huber costs over the original retained slots. The signed sum of
per-observation loss changes determines acceptance even when the published totals round
to the same float32 word. The GPU uses rounding-aware sums for totals and their change.
A strict decrease accepts the step and halves the damping down to the floor. A rejected
trial quadruples damping up to the ceiling, using 1e-6 to restart from zero. Rank
failures and exactly stationary rows keep the clamped damping.

Each observation loss is limited to 2^120 so 64 admitted terms fit in a float32 sum.
An oversized current loss gives `NUMERICAL_FAILURE`. An oversized trial loss gives
`TRIAL_INVALID`. The GPU also rejects residual components larger than 2^126 in
magnitude before evaluating the norm.

Provide caller-owned output views on distinct buffers, disjoint from the input buffers.
The `step` view holds six float32 words per pose, with a rotation vector in radians
followed by camera-frame translation. Unaccepted rows write a zero step. Apply an
accepted increment as `pointNext = Exp(rotationVector) * point + translation`, then
relinearize using the retained pose. The `diagnostics` view holds one
`float32x4` row per pose with current objective, trial objective, retained objective
and next damping. Missing objectives, unattempted trials and invalid trial objectives
are NaN. Invalid packed parameters or input damping leave next damping NaN. The
`flags` view holds one uint32 bitset per pose.

| Flag | Value | Meaning |
| --- | ---: | --- |
| `VALID` | 1 | The current linearization and solve were usable |
| `ACCEPTED_STEP` | 2 | The trial reduced the objective |
| `RANK_DEFICIENT` | 4 | The weighted undamped system failed the rank test |
| `DAMPING_LIMIT_REACHED` | 8 | A rejected trial's next damping reached the configured maximum |
| `INVALID_INPUT` | 16 | Parameters, damping, or an unmasked current point or observation were invalid |
| `NUMERICAL_FAILURE` | 32 | The current objective, factorization or increment was unusable |
| `TRIAL_INVALID` | 64 | A trial projection or the trial objective was unusable |
| `STATIONARY` | 128 | The full-rank system had an exactly zero computed gradient |

The reference-tier GPU path handles up to 4,096 poses and 64 observation slots per
pose. The undamped rank check uses a 6 × 6 factorization. A positive damping value
requires a second factorization of the same size. The caller owns initialization,
damping feedback, relinearization and the outer stopping rule. In a semantic
`GPUGraph`, `GPUPoseLeastSquaresOperation` and `CPUPoseLeastSquaresOperation`
use the same five named inputs and three named outputs. For CPU-resident arrays,
call `computePoseLeastSquaresOnCPU`. The CPU forms accept larger shapes within
safe packed lengths and available typed-array storage. Both paths use the same
rank criterion. Float32 and float64 arithmetic can give different decisions near
rank and acceptance thresholds.

{/* lens:GPUPoseLeastSquares */}

{/* parameters: GPUPoseLeastSquares generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPoseLeastSquares` parameters

Import from `@luma-contributors/analysis/analysis-core`: `GPUPoseLeastSquares`.

- Packer: `getGPUPoseLeastSquaresParameterValues(parameters?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUPoseLeastSquaresParameterValues`:

| Field | Type | Description |
|---|---|---|
| `huberScale` (optional) | `number` | Huber transition radius in normalized image coordinates. Zero selects quadratic loss. |
| `minimumDepth` (optional) | `number` | Strict lower bound for positive camera depth, in camera position units. |
| `minimumDamping` (optional) | `number` | - |
| `maximumDamping` (optional) | `number` | - |

{/* /parameters */}

## Inverse-problem testing

Import `TwinExperiment`, `FiniteDifferenceGradientCheck` and `AdjointDotProductCheck`
from `@luma-contributors/analysis/testing/inverse-problem`. Each takes its
options at construction and returns a host report from `await check.run()`.
Callbacks may be synchronous CPU functions or asynchronous GPU graph adapters.
Callbacks receive independent Float64Array inputs and own their graph,
submissions and readback. Run checks sequentially when their callbacks share
mutable GPU resources. Choose step sizes and tolerances for the adapter's
precision.

### `TwinExperiment`

Supply `trueParameters`, a `forward` callback and an `invert` callback.
The inversion receives the observations after optional additive noise.
Supply `noise: {seed, sample}` with a uint32 seed and a sampler that returns
the same perturbation for the same seed and zero-based observation index.
The caller chooses the distribution and the inversion's work budget.

The report contains clean and noisy observations, recovered parameters,
Euclidean `recoveryError`, `relativeErrorPerParameter` and `status.passed`.
Recovery passes when the Euclidean error is within `recoveryTolerance`
and every parameter is within `parameterRelativeTolerance`. Relative
error divides the absolute difference by the greater of the truth
magnitude and `parameterScaleFloor`, which defaults to 1e-12.
Zero relative tolerance requires an exact match.
Parameter and observation vectors each contain 1 to 65,536 values.

### `FiniteDifferenceGradientCheck`

Supply a scalar `objective`, a `gradient` callback and the `parameters`
at which to compare them. The check evaluates central differences from
`maximumStepSize` to `minimumStepSize` at `stepSizeCount` log-spaced sizes.
Each size is multiplied by the greater of one and the magnitude of the
perturbed parameter. Each coordinate must meet the sum of
`absoluteTolerance` and `relativeTolerance` times the greater of the supplied
gradient's magnitude and `gradientScaleFloor`.

Each step reports the largest relative component error, relative slope gap,
one-sided Taylor remainder, and observed orders for the central derivative
error and Taylor remainder. For smooth objectives the Taylor remainder
approaches second order before rounding dominates. The observed order is
null when either of the adjacent error magnitudes is zero or unavailable.
`bestRelativeError` and `bestStepSize` describe the best usable step and
prefer the finer step on ties. A pass requires the finest usable step and
its immediate predecessor to meet tolerance without persistent asymmetry.

Flat readbacks can make the result inconclusive. Use `assumeConstantObjective`
only on objectives known to be constant along a flat coordinate. Finer
unresolved stencils and material error growth can flag noise.
`status.complete` means every requested stencil was usable. When every
stencil is unusable, `status.validity` is false and both best-step fields
are null. Weighting that erases both one-sided slopes by underflow invalidates
that stencil. Scale the objective so those slope contributions are representable.

The sweep supports 1 to 64 parameters and 2 to 32 step sizes, with at most
4,097 objective calls and one gradient call.

### `AdjointDotProductCheck`

Supply `applyJacobian` and `applyAdjoint` at the same linearization and
two nonzero probes, `parameterProbe` and `observationProbe`. Each probe
can contain up to 65,536 values. The check invokes each callback once and
compares the signed dot products `<Jv, w>` and `<v, Jᵀw>`. The tolerance is
`absoluteTolerance + relativeTolerance * max(abs(left), abs(right))`.
Products, sums and the tolerance comparison use exact arithmetic on the
float64 inputs. Reported dot products and errors are rounded to float64.

If a nonzero product falls below the normal float64 range, both dot
products and both error diagnostics are null, with `status.complete` and
`status.passed` false. Use scaled probes and repeat with several independent
pairs for broader coverage of the linearization.

## `GPUScenarioEnsemble`

`GPUScenarioEnsemble` from `@luma-contributors/analysis/analysis-core` runs a caller-supplied GPU
forward model over counterfactual parameters and mutable state. It reuses one fixed-layout
executable per containing command graph, binding the buffers for each batch during encoding.
An existing [`GPUEnsembleFold`](../gpu-dataframe-analysis.md#gpuensemblefold) reduces the
resulting scalar observations per cell. The model defines the cell order, coordinate system,
units and convergence criteria. Use the same cell order for every scenario.

### Model adapter and batch buffers

| Prop or port | Contract |
| --- | --- |
| `scenarioCount`, `cellCount` | Number of live scenarios and aligned scalar cells per scenario. |
| `scenarioOffset`, `seed` | First global scenario ID (default `0`) and a replayable uint32 seed buffer. |
| `scenariosPerBatch` | Fixed lane capacity, default `1`. The last batch may have fewer live lanes. |
| `parameterCount`, `batches` | Number of float32 parameters per lane and one buffer set per batch. |
| `shared`, `stateLayout` | Named shared read-only vectors and per-scenario strides for named mutable state. |
| `addModelNodes`, `maximumModelCommandNodes` | Adapter returning concrete compute or copy commands and its per-batch command budget. |
| `fold` | Replayable packed fold settings, optional percentile queries and named uint32 scratch buffers. |
| `output` | Scenario values, optional validity and named per-cell summaries with scalar status buffers. |

Allocate `ceil(scenarioCount / scenariosPerBatch)` batches. Each batch holds a full lane width
even at the tail. `context.batch[0]` is the first global scenario ID and `context.batch[1]` is
the live lane count. Guard inactive lanes. Index `context.output.values` and optional
`context.output.validity` by `lane * cellCount + cell` and add the generated storage offsets when
using `createWGSLKernelNode`. Nonzero validity keeps a cell. Parameters and each mutable state
view use the same lane-major layout with their own per-scenario strides. Initialize any scratch
the adapter reads on each invocation. Declare every resource access and write every live output.
The adapter returns its commands from `addModelNodes(context)`. The ensemble schedules them and
rejects writes to the batch descriptor, seed, parameters and shared inputs.

Embed `SCENARIO_ENSEMBLE_RANDOM_WGSL` once in the model shader. Pass
`scenarioEnsembleRandomKey(seed, firstScenario, lane, cell, step, draw)` to a counter sampler,
for example `counterRandomUint32`. Reuse the seed, scenario IDs and step and draw addresses to
replay samples across different batch widths. Use global cell IDs when tiling cells.

### Fold and execution

Size scratch with `getGPUEnsembleFoldStateLengths` and pack inputs with
`getGPUEnsembleFoldParameterValues` and `getGPUEnsembleFoldPercentileValues` from
`@luma-contributors/analysis/dataframe-analysis`. Pass compatible `cellCount`, `binCount` and
`thresholdCount`, with `maximumIterations: scenarioCount`. Supply the exceedance scratch and
output when `thresholdCount` is positive. Supply both the percentile settings and the
percentile output to request queries. Every supplied buffer starts at byte zero. If either port
writes, use distinct physical buffers. Scenario `values` and `validity` require `STORAGE` and
`COPY_SRC`. Other ports require `STORAGE` and any copy usage the caller needs for uploads or
readback. Each scheduled phase checks its largest storage binding against the device limit.

Use `graph.add(ensemble)` to declare the model and fold in a caller-owned graph. For standalone
use, `submit()` compiles lazily and encodes all the batches and the fold in one command buffer.
Model state persists across replays. Upload fresh initial state when restarting a model. Seeds,
parameters, shared input values and fold queries can change between submissions. Discard an
encoder on encoding failure and retry with a fresh one. Destroy caller-compiled graphs before
the ensemble and destroy the borrowed buffers afterward.

For already-produced scenarios, add the commands from `ensemble.getSummaryCommandNodes(graph)`.
Import the shared buffers before adding the summary and reuse those views in adjacent nodes.
`graph.importGPUData` can also retrieve a view of an already imported buffer for a consumer.

### Summary and limits

The summary resets on every run. `iterationCount` counts live scenarios, including all-missing
ones. An ensemble schedules exactly its fold budget, so `iterationLimitReached` stays zero on a
normal run. A cell with zero finite, valid observations has `validity = 0` and NaN statistics. Moments
include population variance and standard deviation. Strict exceedances (`value > threshold`)
are divided by all live scenarios, including missing observations at the cell. Exceedance and
percentile results are packed map-major. An observation outside the configured fixed-point or
histogram coverage clears `status.complete` and makes the affected moments or percentiles NaN.
`status.approximation` signals the approximate fold. The adapter reports any model status through
its own state or result values.

The fold supports up to 65,535 scenarios, 64 histogram bins, 16 thresholds and 16 percentile
queries. The command budget further limits the live scenario count. For a batch count of
`ceil(scenarioCount / scenariosPerBatch)` the bound is
`5 + 3 * scenarioCount + hasThresholds + hasPercentiles + batchCount * maximumModelCommandNodes <= 32768`,
with each `has` flag equal to zero or one. `scenarioOffset + scenarioCount - 1` must fit uint32.
The adapter owns its numerical coverage, model stepping and dispatch splitting. The published
command graph's buffer rebinding supports one compiled forward executable across batches. The
semantic graph's `prepare()` would compile each invocation separately in the installed luma.gl.

Computation lens coverage is pending (GN-TWIN-01).

{/* lens:GPUScenarioEnsemble */}
