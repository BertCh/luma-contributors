# Raster neural fields

## `GPURasterNeuralField`

Fit a coordinate network to a multiband raster and evaluate it on a grid in the same planar
coordinate frame. Import `GPURasterNeuralField` from `@luma-contributors/analysis/raster-analysis`,
construct it with `mode: 'fit'` or `mode: 'decode'`, and add it to a `GPUCommandGraph` with
`graph.add(producer)`. To keep the fit on the GPU, feed `output.weights` and
`output.status.complete` to the decoder as `weights` and `fitComplete`.

### Model buffers and coordinates

Both modes take a `model` with `bandCount`, `hiddenWidths` and `encoding`.

- `{kind: 'fourier', frequencyCount}` encodes coordinates with interleaved cosine and sine
  features from a fixed Gaussian basis. The optional hidden layers use tanh.
- `{kind: 'siren'}` applies sine activations to normalized planar coordinates and requires at
  least one hidden layer.

Both have a linear final layer. `initializeGPURasterNeuralField(model, settings)` returns
`initialWeights`, `denseControls`, `minibatchParameters`, and `frequencies` for Fourier models.
Set `seed` to two uint32 words for repeatable initialization. Fourier `frequencyScale` defaults
to 0.5 cycles per normalized coordinate unit and accepts values in (0, 32]. SIREN
`sineFrequency` defaults to 12 and accepts values in [1e-6, 1e6]. Fourier phases are limited to
±8,192 radians and reduced modulo one cycle before trigonometry. Rounded SIREN phases are
limited to ±128 radians.

`getGPURasterNeuralFieldLayout(model)` returns the packed buffer lengths. Each dense layer
stores row-major weights followed by biases. Keep the trained weights, dense controls, fixed
Fourier coefficients if present, model shape and training grid for later decoding.

Pack the six affine coefficients in `gridParameters` with
`getGPURasterNeuralFieldGridParameterValues(grid, referenceGrid)`. For fitting, omit
`referenceGrid` to use the training grid itself. For decoding, use the destination as `grid`
and supply the original training grid as `referenceGrid`. The affine controls row orientation,
rotation and shear. Both grids must share a CRS. Pixel-center shifts are applied in reference
pixels after composing the linear transforms. Cell centers lie inside the normalized training
footprint for area and point rasters. Decode can sample outside that footprint within the
encoding's phase limits. Reconstruction accuracy depends on the model and training samples.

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

{/* /parameters */}
