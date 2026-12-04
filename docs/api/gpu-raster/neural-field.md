# Raster neural fields

## `GPURasterNeuralField`

Fit a coordinate network to a multiband raster and evaluate it on a grid in the fitted frame.
Import `GPURasterNeuralField` from `@luma-contributors/analysis/raster-analysis`, construct it
with `mode: 'fit'` or `mode: 'decode'`, and add it to a `GPUCommandGraph` with `graph.add(producer)`.

### Model buffers and coordinates

Both modes take a `model` with `bandCount`, `hiddenWidths`, `encoding` and an optional
`coordinateFrame`, which defaults to `'planar'`.

- `{kind: 'fourier', frequencyCount}` encodes normalized planar coordinates with interleaved
  cosine and sine features from a fixed Gaussian basis. The optional hidden layers use tanh.
- `{kind: 'siren'}` applies sine activations and requires at least one hidden layer. Its input
  is either normalized planar coordinates or a WGS84 unit vector.

Both have a linear final layer. `initializeGPURasterNeuralField(model, settings)` returns
`initialWeights`, `denseControls`, `minibatchParameters`, and `frequencies` for Fourier models.
Set `seed` to two uint32 words for repeatable initialization. Fourier `frequencyScale` defaults
to 0.5 cycles per normalized coordinate unit and accepts values in (0, 32]. SIREN
`sineFrequency` defaults to 12 and accepts values in [1e-6, 1e6]. Fourier phases are limited to
±8,192 radians and reduced modulo one cycle before trigonometry. Rounded SIREN phases are
limited to ±128 radians.

`getGPURasterNeuralFieldLayout(model)` returns the packed buffer lengths. Each dense layer
stores row-major weights followed by biases. The first unit-sphere SIREN layer reads three
input components.

For a planar model, pack the six affine coefficients in `gridParameters` with
`getGPURasterNeuralFieldGridParameterValues(grid, referenceGrid)`. For fitting, omit
`referenceGrid` to use the training grid itself. For decoding, use the destination as `grid`
and supply the original training grid as `referenceGrid`. The affine controls row orientation,
rotation and shear. Both grids must share a CRS. Pixel-center shifts are applied in reference
pixels after composing the linear transforms. Cell centers lie inside the normalized training
footprint for area and point rasters. Decode can sample outside that footprint within the
encoding's phase limits. Reconstruction accuracy depends on the model and training samples.

### Fit and decode a field on the unit sphere

Set `model.encoding.kind` to `'siren'` and `model.coordinateFrame` to `'unit-sphere'`.
Declare a grid affine whose first output is longitude and second output is WGS84 latitude,
both in degrees. The optional grid CRS authority is `EPSG:4326` or `OGC:CRS84`. If you supply
`spatialContext`, use `coordinateSpace: 'longitude-latitude'`, `metric: 'none'` and, if needed,
a WGS84 datum declaration. The affine sets axis order, orientation and shear. Area grids add
half a pixel on both axes. Point grids use the declared sample points.

Call `getGPURasterNeuralFieldSphereGridParameterValues(grid)` for each fit or decode grid.
The packer returns six float32 affine coefficients in longitude-first order and wraps the
first center longitude into `[-180, 180)` before rounding. This preserves cell offsets even
for large finite longitude origins. After that reduction, center longitudes must lie within
±720 degrees and center latitudes within ±90 degrees. The shader wraps longitude before
trigonometry and evaluates the unit vector
`[cos(latitude) cos(longitude), cos(latitude) sin(longitude), sin(latitude)]`.
The axes point through longitude 0 degrees, longitude 90 degrees east and the north pole,
respectively. Both poles have zero horizontal components. A small-angle evaluation preserves
the horizontal components near the poles. To allow for float32 affine rounding, the shader
tolerates longitude overshoot of up to `2^-11` degrees and clamps outward latitude overshoot of
up to `2^-14` degrees to the pole.

On replay, the shader checks all six affine words for finiteness before applying the affine.
Coefficients that contribute to an evaluated cell must have magnitude at most `2^100` degrees.
Invalid coefficients or coordinates outside the supported angular ranges fail the evaluation.
Check the named status before using the weights or predictions.

### Reuse or store the fitted model

The fit instance exposes `fittedModel`, which pairs the model shape and coordinate frame with
the fitted weight, control and completeness views and any Fourier coefficients. Add the fit
producer before the decode producer. After checking that `fit.fittedModel` is defined, spread
it into the decode props and supply the destination grid, its packed `gridParameters` and
the caller-owned decode output. A zero `fitComplete` suppresses decode.

For storage, persist the model metadata with the fitted weight and control bytes and any
Fourier coefficients. For planar storage, also persist `fittedModel.trainingGrid` and use it
as `referenceGrid` when packing the destination grid. With the global unit-sphere frame,
packing coordinates requires only the destination grid.

### Fit

Supply one packed float32 buffer band per output channel in model order. A cell is eligible
when all bands pass their optional `validity` masks and raw NoData tests and have finite
calibrated values. Each graph execution copies `initialWeights` and resets Adam state and loss
history. `minibatchParameters` packs `[seedLow, seedHigh, epoch]` as uint32 words. Minibatches
take consecutive blocks of the Philox-shuffled eligible rows, wrapping between batches. Padding
repeats an eligible coordinate with zero contribution to the gradient and loss.

The six float32 slots in `adamParameters` hold `learningRate`, `beta1`, `beta2`, `epsilon`,
relative plateau `tolerance`, and `skipZeroGradient` (0 or 1), in that order. The defaults are
`[0.001, 0.9, 0.999, 1e-8, 0, 0]`. Plateau convergence applies when the batch covers all
eligible cells. Smaller minibatches run to the iteration budget unless the fit becomes invalid.
The MSE is reduced relative to the largest residual exponent before restoring its float32 scale.

Allocate `output.weights` with `parameterCount` float32 values and `output.lossHistory` with
`maximumIterations + 1` float32 values. History row `i` is minibatch MSE after `i` Adam updates.
The final budget row evaluates the next scheduled minibatch at the final weights. Unwritten
rows hold NaN. Each status field is a distinct one-row `uint32` view.

| Status field | Meaning |
| --- | --- |
| `iterationCount` | Adam updates completed. |
| `converged` | One when the full-batch loss meets the plateau tolerance. |
| `iterationLimitReached` | One when a finite fit uses the full budget without converging. The weights are usable. |
| `invalidCount` | One for an empty fit, invalid parameters or numerical failure. |
| `complete` | One when the model and loss are finite at the reported iterate. |
| `approximation` | One for this neural representation. |

The fit instance reports `compression.ratio` as the number of original float32 samples
divided by the number of stored weights, biases and Fourier coefficients. It excludes masks,
grid metadata and scalar controls. Small inputs or large models can produce a ratio below one.

### Decode

Use the same model shape, dense controls and Fourier coefficients as the fit. Supply
`output.values` with `grid.width * grid.height * bandCount` float32 values. Bands are
interleaved within each row-major cell. Decode writes `complete` and `approximation` status
words. A failed evaluation or a zero `fitComplete` writes NaN predictions and clears `complete`.
Each writable view uses a separate caller-owned buffer, distinct from the stage's inputs.

### Fit aligned frames and query time

Set `model.temporalLayout` to `'aligned-frames'` and use `GPURasterNeuralFieldTemporalFitProps`
with `frames.layout: 'frame-major'`. Supply `frames` in place of `bands`. All frames share one
grid, including its affine, CRS, pixel interpretation, dimensions, and cell order. Pack calibrated
`float32` values into `frames.values` at `(frame * cellCount + cell) * bandCount + band`. An
optional packed `uint32` `frames.mask` has one row per frame and cell. A zero mask word or any
nonfinite band excludes the whole observation.

Supply at least two acquisition times in `frames.observationTimes`, with one packed `uint32x2`
row per frame. Put the low word first and the high word second. Times are signed Int64 ticks
in strictly increasing order. Set `frames.temporalContext` to `encoding: 'int64-words'` and
`axis: {kind: 'irregular'}` and declare the tick unit and epoch. A regularly sampled series can
use this explicit axis. Use `getInt64TimeWords` from `@luma-contributors/analysis/dataframe-analysis`
to pack a `BigInt64Array`, or upload the words from a matching Arrow timestamp column.

Allocate `output.timeNormalization` as a distinct writable `uint32x2` view of two rows. Fit
stores the first and last times as four original words. The descriptor retains this view and
the temporal context alongside the weights. The appended coordinate is
`(instant - first) / (last - first)`. The kernels subtract the timestamps in integer words
before converting the differences to float32 for division. The first and last times evaluate
at exactly zero and one. Nearby instants on a wide interval can round to the same coordinate.
Time is the final coordinate for planar and WGS84 SIREN. Each planar temporal Fourier basis
frequency stores three coefficients in horizontal, vertical, time order. Use
`getGPURasterNeuralFieldLayout(model)` to size the buffers.

To decode, spread the fitted descriptor into the decode props and supply `queryTime` as a
one-row `uint32x2` view in the fitted unit and epoch. For planar fields, use the training grid as
the reference in `getGPURasterNeuralFieldGridParameterValues`. For WGS84 SIREN, pack the
destination grid with `getGPURasterNeuralFieldSphereGridParameterValues`. Each submission
evaluates a single band-interleaved destination grid. In a decode-only graph, change the query
row and submit again while reusing the fitted buffers. The network evaluates between
acquisitions and can extrapolate outside the interval subject to the encoding's phase limits.

Duplicate or decreasing times prevent optimizer updates and write `complete = 0` and
`invalidCount = 1`. Decode with an invalid normalization interval or a supplied zero
`fitComplete` writes NaN predictions and `complete = 0`. Fit and decode reject unsupported
status destinations, including non-enumerable status views. Archive completed fits with the
model shape, spatial metadata, weights, controls, any Fourier coefficients, the temporal
context, and the exact normalization words. Preserve bigint epochs exactly when archiving as
JSON. For a single-frame model, omit `temporalLayout` and use the spatial fit and decode props.

The aligned stack is limited to 1,048,576 cell observations before masking, counted as the
number of frames times the cells per frame. A batch may use up to the smaller of 4,096 and
the observation count. The model, iteration, command, work, and scratch limits below apply.
The reported model-scalar compression ratio excludes the normalization words and metadata.

### Limits

Each grid can contain up to 1,048,576 cells and 16 bands. The model supports up to 256 Fourier
frequencies and four hidden layers of up to 512 channels. The stored model, including fixed
Fourier coefficients, is limited to 100,000 scalars. Fit accepts 1–4,096 rows per batch and
1–512 Adam updates, further bounded by 32,768 declared command nodes, five billion planned
multiply-accumulates, 512 MiB of estimated logical graph scratch, and device and binding limits.
Bands requiring calibration or validity canonicalization must also fit the radius-zero raster
dispatch, which uses 8 × 8 workgroups.

{/* lens:GPURasterNeuralField */}

{/* parameters: GPURasterNeuralField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterNeuralField` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterNeuralField`.

- Packer: `getGPURasterNeuralFieldGridParameterValues(grid, referenceGrid?)`, writes the `float32` parameter view.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
  - `referenceGrid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges
- Packer: `getGPURasterNeuralFieldSphereGridParameterValues(grid)`, writes the `float32` parameter view.
  - `grid` (`GPURasterMetadata`): the frame grid, which supplies the cell size and row edges

{/* /parameters */}

## `GPURasterNeuralTileCodec`

Fit a coordinate network per tile of one planar raster band, quantize the models to int8, and
reconstruct the field from overlapping tiles. Import `GPURasterNeuralTileCodec` from
`@luma-contributors/analysis/raster-analysis` and add the encoder or decoder with
`graph.add(producer)`. Both modes take the original `grid`, `model`, `tileSize`, `haloSize`,
`denseControls`, and Fourier `frequencies` when applicable. The grid affine allows rotation and
shear and determines cell placement for area and point rasters.

### Encode a slice

Call `getGPURasterNeuralTileCodecLayout(grid, model, tileSize, haloSize)` to size the caller-owned
model and validity views. Supply a packed float32 buffer band with optional validity, raw
NoData sentinel, scale and offset. Use `initializeGPURasterNeuralField` for `initialWeights`,
`denseControls`, `minibatchParameters` and the optional Fourier basis. Pack `adamParameters` with `getGPUAdamStepParameterValues` and
`errorParameters` with `getGPURepresentationErrorReportParameterValues`. The optimizer starts
with fresh moments in each clipped halo. Omit `warmStart` to use the initializer for every tile.
Set `{kind: 'neighbor'}` to initialize from the tile on the left, or the tile above at the start
of a row. Use `{kind: 'previous', models}` to use the corresponding model from a previous slice
with the same grid, tile sizes, topology, dense controls and Fourier basis. Empty, failed and
malformed predecessors fall back to the complete supplied initializer. Neighbor weights retain
their learned pattern relative to the new tile's origin.

Each tile in `output.encoded.models` has a float32 magnitude header and signed int8 parameters
in dense-network order, packed four per uint32 word beginning at the low byte. The magnitude
maps signed codes from −127 to 127. The code −128 is reserved and unused bytes are zero.
Subnormal parameters encode as zero. A zero or entirely subnormal model uses a zero header and
zero codes. Header `0x7fc00000` denotes an empty training halo and `0x7f800000` denotes a failed
fit. `output.encoded.validity` packs one bit per source cell in row order, low bit first, with
zero tail bits.

`output.reconstruction` decodes the quantized models on the original grid. `output.error.tiles`
reports maximum absolute error, RMSE, PSNR, bias, tolerance exceedance and NoData agreement
for row-major core tiles. `output.error.global` summarizes the whole raster weighted by paired
cells. `layout.ratio` divides the original float32 sample bytes by the combined byte size of the
model words, validity words, dense controls and Fourier basis for one slice. This accounts
for packed padding and tile headers. Grid metadata and container framing are outside the byte count. For an 8 × 8
constant field with one direct Fourier tile and one basis vector `(0, 0)`, 36 encoded bytes
represent 256 float32 sample bytes, about 7.11×. Error depends on the fitted model and the
samples. Source-grid error does not certify other resolutions or times.

### Decode a slice or interpolate in time

Pass the encoded slice as `encoded` and reuse the encoding configuration. `resolution` defaults
to the source dimensions. A resize changes cell spacing on the same outer footprint and
preserves the CRS and pixel interpretation. Use `codec.outputGrid` for the output affine.
Identity resolution preserves overview metadata, and a genuine resize drops `level` and
`levelZeroOrigin`. Halo predictions are feathered in both axes. The containing source cell's
validity determines which output cells are eligible. An unusable positive-weight tile
contribution clears completeness and can leave a partial reconstruction. Invalid output cells
have NaN values and zero validity.

For temporal decode, pass the earlier slice as `encoded`, the later slice as `temporal.upper`,
and one declared epoch and tick unit with `temporal.temporalContext.encoding` set to
`'float32-relative'`. Pack `[lowerTime, upperTime, time]` with
`getGPURasterNeuralTileCodecTimeParameterValues`. A finite positive normal float32 interval
must bracket the query. At an endpoint, only that slice determines completeness and validity.
At interior times, both samples must be valid and their reconstructed values are interpolated
linearly. Invalid time parameters write NaN, zero validity and zero completeness.

### Status and limits

Use distinct one-row uint32 status views. Both modes set `approximation` to one. Encode
sets `complete` when the fits, validity-preserving reconstruction and error report are complete.
Decode sets it when every required contribution is usable. During encode, `iterationCount` is
the maximum number of updates across tiles. `converged` requires at least one nonempty fit
and convergence of all nonempty fits. `iterationLimitReached` marks any usable fit that
exhausted its budget. `invalidCount` counts unusable nonempty fits. All-NoData input produces
empty models without a fit failure.

Tile sides support 2–64 cells, halo sizes support 1 through half the tile side, and there may
be up to 64 tiles. Models support up to two hidden layers of at most 32 channels and up to
16 Fourier frequencies. `batchSize` accepts 1–4096 and is clipped to each training window.
`maximumIterations` accepts 1–128. Each fit is limited to five billion planned
multiply-accumulates and 512 MiB of logical scratch. The graph has a 32,768 declared-node
limit. Inspect `codec.estimatedCommandNodeCount` before adding the producer. Decode supports
up to 4,096 cells per axis, 1,048,576 cells overall and 262,144 cells per tile evaluation
window, subject to device limits. Grid, topology, mode, view layouts, fit budgets, warm-start selection and
resolution are fixed at construction. The bound data, optimizer, error and time buffers may
change on replay.

The [reconstruction error lens](./representation-error.md#comparing-codec-size-and-error)
compares this codec's single-update fit and decoded raster with a block codec round trip on
the same synthetic field.

{/* lens:GPURasterNeuralTileCodec */}

### Neural Globe showcase

The showcase fits five synthetic scalar frames on a 48 × 24 longitude–latitude grid spanning
168° W to 168° E and 72° S to 72° N. The codec fits in planar tile coordinates with two 24 × 24
cores, three-cell halos, three fixed Fourier frequencies, a single linear output, and up to 16
Adam updates per tile. The first requested frame starts from a fixed initializer. Each later frame
starts from the preceding frame's quantized tile weights with fresh Adam moments. The view plays
discrete frames and shows source, decoded and absolute-error maps with cell samples across the
tile seam. [Neural Globe example source](https://github.com/visgl/luma-contributors/blob/master/examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe.scene.ts)

The same view supports fractional playback. The showcase option `frameIndex` is zero-based,
and the controls display positions from 1 to 5. Finite positions clamp to `[0, 4]` and round
to float32 before slice selection. Nonfinite positions select the first frame. An integer
position reuses the completed frame's source, decoded values, absolute errors and validity.
The slider and autoplay use 0.05-frame steps. Paused seeks retain off-step positions at
float32 precision.

For an interior position, the playback receiver waits for the two adjacent completed slices.
It checks each packet for exactly six model words and 36 packed validity words before
uploading either slice, then updates the three float32 time values on a reusable decode graph.
The codec linearly blends the decoded values and requires both slices to be valid at each cell.
The source map evaluates the analytic wave at the requested position. The absolute-error map,
RMSE and maximum error compare the interpolated decode with that source over jointly valid cells.
The two-slice size readout compares 372 encoded bytes with 9,216 source bytes, counting both
model and validity payloads and one copy of the shared Fourier basis and dense controls.

The scene keeps the last complete display visible while required slices or a readback are
pending. It allows one playback decode in flight and publishes its result only if the scene
is still active and the request still matches the current position. Autoplay waits until
all five frames are ready and pauses advancement during a decode. Scene replacement or
abort suppresses updates from the old stream. Playback receiver resources are released
after active readbacks settle.

`createNeuralGlobeFrames(device, options?)` yields CPU snapshots of the source, decoded values,
validity, absolute error and packed model and validity words. It defaults to the full sequence
and accepts a contiguous range via `startFrameIndex` and `frameCount`. An `AbortSignal` closes
the iterator, with cleanup after active readbacks settle. The receiver uploads the packed words
verbatim to a separate decode graph. An incomplete encode or decode stops publication, and the
scene retains its last complete frame. A complete fit can use the full iteration budget.

One standalone slice accounts for 204 bytes of model and validity words, dense controls and
Fourier coefficients, compared with 4,608 bytes of float32 source values. With shared settings
resident, the receiver uploads 168 bytes per frame. Both counts exclude grid metadata and
container framing. RMSE and maximum absolute error describe the lossy reconstruction at source
cell centers. The scene reports decode wall time from submission through values, validity and
status readbacks, including preceding GPU queue delay. The host uses the live graphs for
execution statistics, and the scene opts out of replay timing.

{/* parameters: GPURasterNeuralTileCodec generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterNeuralTileCodec` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterNeuralTileCodec`.

- Packer: `getGPURasterNeuralTileCodecTimeParameterValues(lowerTime, upperTime, time)`, writes the `float32` parameter view.
  - `lowerTime` (`number`)
  - `upperTime` (`number`)
  - `time` (`number`)

{/* /parameters */}
