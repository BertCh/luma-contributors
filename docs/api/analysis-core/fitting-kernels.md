# Shared fitting kernels

See the [API index](../README.md) for the other analysis entry points.

## Overview

Import these building blocks from `@luma-contributors/analysis/analysis-core`. The fitting kernels
operate on caller-supplied models and keep gradients and state on the GPU. The counter random stream
also provides a CPU sampler for replaying individual simulation draws.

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
