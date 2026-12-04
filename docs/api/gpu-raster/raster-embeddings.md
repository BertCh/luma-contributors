# Embedding rasters

Contributors for rasters of learned embedding vectors, such as the AlphaEarth Satellite Embedding V1
annual layers (64 bands, 10 m, unit-length vectors): decoding the int8 files, similarity search, change
between years, clustering, classification, principal components and per-polygon descriptors, and
overviews that average vectors correctly. Import from `@luma-contributors/analysis/raster-analysis`.

K-means and nearest-pixel search follow the same producer API as the other embedding contributors:
use `graph.add(contributor)` or obtain unscheduled passes with `contributor.getCommandNodes(graph)`.
Their former `addToGraph` method has been removed.
Inspecting their nodes repeatedly on the same graph reuses the materialized passes; an inspection
can be followed by `graph.add(contributor)` without consuming the producer or duplicating scratch.
The cached node lists are frozen and returned as readonly arrays; inspecting them cannot change
the passes that a later `graph.add` schedules. The same rule applies to the four spectral indices.

Optional outputs can be omitted independently: projection supports RGB without the projected
score view, a linear probe supports labels/confidence without the full probability table, and
change detection supports similarity without angle. Pyramid vectors do not require validity or
support-count outputs, and zone means do not require weights. Omitting these views does not
change the remaining numerical results.

Layout. A raster is `pixelCount` pixels, row-major, each with `dimensions` float32 components.
Five packed classes accept 1–128 dimensions: `GPURasterEmbeddingNearestPixels`,
`GPURasterEmbeddingKMeans`, `GPURasterEmbeddingCovariance`, `GPURasterEmbeddingZoneMean`, and
`GPURasterEmbeddingPyramidLevel`. Seven chunk-capable classes accept 1–1,024 dimensions:
`GPURasterEmbeddingDequantize`, `GPURasterEmbeddingQuantize`, `GPURasterEmbeddingSimilarity`,
`GPURasterEmbeddingChange`, `GPURasterEmbeddingKNearestClassifier`, `GPURasterEmbeddingLinearProbe`,
and `GPURasterEmbeddingProjection`. Their pixel chunks preserve complete vectors:

`vectors[pixel * dimensions + band]`. An invalid pixel is marked by `mask` (zero) or by a non-finite
component; the decoder writes NaN for every component of a NoData pixel. int8 data is `uint32` words of four
little-endian signed bytes, pixel-major, as an `Int8Array` uploaded unchanged. Band-sequential files are
interleaved by the host adapter. The component-address limit is below 2^32 per pixel chunk on streaming routes and for the whole input
on packed routes. A
128-band float32 raster of 262,144 pixels fills one 128 MiB storage binding on a default device; tile larger
rasters.

Reference. NumPy in binary64, written from the documented definitions
(`test/oracles/rts03-embedding-rasters-numpy.py`). scikit-learn was not installed, so the kNN, logistic
regression and PCA semantics are written from its documentation and nothing was run or copied from it.
Additional verified TESSERA int8 and binary16 decoding, masks, and AlphaEarth int8 encoding are
described in [Embedding raster codecs](./raster-embedding-codecs.md). Model inference
(TerraMind, Prithvi, Clay) and training are outside these codecs.

## `GPUTesseraNanoEncoder`

Encode one annual observation history per co-registered pixel with caller-supplied TESSERA v2
Nano weights. Import `GPUTesseraNanoEncoder` and `getTesseraNanoWeightLayout` from
`@luma-contributors/analysis/raster-analysis` and add the contributor with `graph.add(encoder)`.
Use the same pixel order for every sensor. Replicate a shared acquisition calendar across pixel
rows when packing observations. The model takes an ordinal day-of-year feature in `[1, 365]`,
stored as float32. Pixel alignment and the raster's spatial metadata are managed by the caller.

| Port | Packed layout |
| --- | --- |
| `sentinel2.observations` | Float32 `[pixelCount, observationCount, 11]`. L2A DN in B04, B02, B03, B08, B8A, B05, B06, B07, B11, B12 order, then day-of-year. |
| `sentinel2.mask` | Optional uint32 `[pixelCount, observationCount]`. Zero skips a cloudy or missing frame. Omission keeps every optical frame, including all-zero bands. |
| `sentinel1Ascending.observations` | Float32 `[pixelCount, observationCount, 3]`. RTC VV, VH, then day-of-year. |
| `sentinel1Descending.observations` | Same layout as ascending. Descending frames follow ascending frames in the merged radar history. |
| `sentinel1Ascending.mask` | Optional uint32 `[pixelCount, observationCount]`. Zero skips the slot and nonzero keeps it, including when both bands are zero. If omitted, two zero bands mark a missing frame. |
| `sentinel1Descending.mask` | Same meaning for the descending orbit. |
| `weights` | Float32 view with exactly `weightLayout.elementCount` elements. |
| `weightLayout` | Canonical version 1 tensor shapes and element offsets from `getTesseraNanoWeightLayout(qkNorm)`. Linear weights use row-major `[inputChannels, outputChannels]`. |
| `output.vectors` | Float32 `[pixelCount, 128]`, pixel-major. All components are NaN for an invalid pixel. |
| `output.validity` | Uint32 `[pixelCount]`. One indicates a finite result from at least one observation. |
| `output.status.invalidCount` | One uint32 with the number of pixels with zero validity. An empty batch writes zero. |
| `output.quantized.words` | Optional uint32 `[pixelCount, 32]`. Each word carries four signed int8 components in increasing byte significance. |
| `output.quantized.scales` | Optional float32 `[pixelCount]`, supplied together with `words`. |

Supply `pixelCount` in `[0, 64]`, and submit larger rasters in batches. Optical input and the two
radar streams combined each support up to 512 raw slots per pixel. Omit streams with zero slots.
Supply exact packed views with storage usage. Output ranges must be aligned and nonoverlapping,
with separate buffers from inputs. Quantized outputs also need separate buffers from vectors
and validity because the quantizer reads those views in the same dispatch.

The model keeps valid frames in input order and pads a positive frame count to a multiple of
eight, capped at 256. It fills padding from the middle of contiguous splits, or cycles through
the original valid observations when the padding exceeds the frame count. Longer histories
are subsampled at evenly spaced integer positions including both endpoints. An empty modality
contributes one zero-band, day-zero token. A pixel is invalid when both modalities are missing
or a selected observation has a nonfinite band or a day outside the integers 1 through 365.
Masked and unselected frames do not affect validity.

The default `standardize: true` applies the Nano training statistics, with separately
standardized ascending and descending radar. Set `standardize: false` for prestandardized bands. Supply a mask
for each radar orbit whose observed bands can both be zero.

| Stream | Mean | Standard deviation |
| --- | --- | --- |
| Sentinel-2 | 1633.0042, 1341.1090, 1539.5536, 3054.8269, 3117.4658, 2004.1648, 2694.7275, 2945.1504, 2266.6079, 1657.3094 | 1999.4603, 2014.7549, 1929.2201, 1754.2493, 1649.9807, 1936.8988, 1748.6041, 1708.6991, 1207.5250, 1108.6046 |
| Sentinel-1 ascending | 5909.3921, 3405.0322 | 1507.1750, 1531.2615 |
| Sentinel-1 descending | 5816.1382, 3277.7576 | 1554.6475, 1546.4733 |

Observation, mask and weight contents can change on each submission. Pixel count, sensor
capacities, view layouts, weight schema and standardization are fixed at construction.

Nano uses sinusoidal day features, two four-head transformer layers per modality, attention
pooling and a fusion MLP with non-affine LayerNorm. The default weight layout has 1,066,402
parameters. Use `getTesseraNanoWeightLayout(true)` for weights with 288 additional QK RMSNorm
gains. Attention uses fixed-order float32 reductions per workgroup without allocating a
global attention matrix. Its work grows quadratically with the padded sequence length.

Pass `output.vectors` and `output.validity` as `vectors` and `mask` to the embedding operators
with `dimensions: 128`. For a shorter Matryoshka prefix, gather the first 16, 32 or 64
components of every 128-stride row into a new packed view.

Quantization uses a per-pixel scale of `max(maximum absolute component, 1e-12) / 127` and
rounds signed codes to nearest even in `[-127, 127]`. Invalid pixels have words of
`0x80808080` and a zero scale. To preserve NoData when decoding, include the validity mask.

```ts
import {
  GPURasterEmbeddingDequantize,
  type GPUTesseraNanoEncoderOutput
} from '@luma-contributors/analysis/raster-analysis';

declare const pixelCount: number;
declare const encoderOutput: GPUTesseraNanoEncoderOutput & {
  quantized: NonNullable<GPUTesseraNanoEncoderOutput['quantized']>;
};
declare const decodedOutput: ConstructorParameters<typeof GPURasterEmbeddingDequantize>[0]['output'];

const decoded = new GPURasterEmbeddingDequantize({
  pixelCount,
  dimensions: 128,
  format: 'tessera-int8',
  quantized: encoderOutput.quantized.words,
  scales: encoderOutput.quantized.scales,
  mask: encoderOutput.validity,
  output: decodedOutput
});
```

Supply checkpoint weights for model inference. The website preview uses illustrative random
weights. With NumPy installed and a local Nano checkpoint, the repository's extractor writes
the packed weights and layout under `.typecheck/gn/streams/tessera/`.

```sh
python3 -I modules/analysis/test/gpu-raster/tessera-encoder/extract-tessera-nano.py /path/to/student_nano.pt
```

The headless reference includes synthetic mixed-orbit histories, a masked int8 round trip and
an opt-in checkpoint comparison enabled by `VITE_TESSERA_NANO_WEIGHTS`. Set it to the packed
weight file's path within the Vite workspace.
See the [TESSERA v2 Nano model card](https://huggingface.co/geotessera/TESSERA-V-2.0-2B-N).

{/* lens:GPUTesseraNanoEncoder */}

### `GPUTesseraNanoEncoderOperation`

The graph operation takes the same counts and options and binds observations, the optional
optical mask and weights by graph value name. It allocates the requested named outputs with the
same formats and lengths as the contributor.

## `GPURasterGalileoEncoder`

Import `GPURasterGalileoEncoder` from `@luma-contributors/analysis/raster-analysis` to
encode a co-registered multimodal tile. `model: 'nano'` uses 128 channels, four
transformer blocks and eight attention heads. `model: 'tiny'` uses 192 channels,
12 blocks and three heads. Both run full-depth float32 inference.

Pass a square `grid` of at most 256 pixels per axis, a `patchSize` from 1 to 8 that
divides the width, and a `timeCount` from 1 to 24. Supply at least one group in
`getGalileoEncoderGroupBands(group)` order. Normalize bands to the model's input
convention and co-register them before upload.

| Band group | Packed order for values and optional validity |
| --- | --- |
| Space-time, such as Sentinel-1 or NDVI | `[row, column, acquisition]`, acquisition contiguous |
| Space, such as SRTM | `[row, column]` |
| Time, such as ERA5 | `[acquisition]` |
| Static, such as latitude and longitude encoded in `location` | One value per band for the tile |

Omit unavailable groups. A zero validity flag, matching float32 no-data marker
or nonfinite value in any band or pixel of a group footprint masks that group's
token for that footprint and acquisition. Temporal groups require packed
`uint32` `months` with January = 0 and December = 11. Out-of-range months mask that
acquisition's temporal tokens. The order in the packed bands establishes the acquisition slots.
Upload one float32 word from
`getGPURasterGalileoEncoderParameterValues(inputResolutionMeters)` to control
spatial phase. The packer defaults to 10 metres per pixel and accepts
0.001–1,000,000 metres per pixel. An invalid raw word masks all tokens. The input
affine governs output coordinates and row order.

NASA Harvest publishes the MIT-licensed checkpoints as PyTorch state dictionaries.
Convert the chosen `encoder.pt` to safetensors with its tensor names, dtypes and
shapes preserved. `loadGalileoEncoderSafetensors(bytes, model, patchSize)` accepts
F32, F16 and BF16 tensors, fuses Q, K and V, and resizes the spatial projections.
Upload its packed float32 result to `weights` for the same model and patch size.
`getGalileoEncoderWeightLength(model, patchSize)` reports the required word count.
[Galileo model card](https://huggingface.co/nasaharvest/galileo) ·
[Nano checkpoint directory](https://huggingface.co/nasaharvest/galileo/tree/main/models/nano) ·
[Tiny checkpoint directory](https://huggingface.co/nasaharvest/galileo/tree/main/models/tiny).

Pass caller-owned output views and add the contributor with `graph.add(encoder)`
before compiling the command graph. The graph owns scratch storage. Output views
can share a buffer if their ranges are disjoint and meet WebGPU binding rules.
Use distinct buffers for patch vectors and patch validity because the vector
publication dispatch reads validity.

| Output view | Format and meaning |
| --- | --- |
| `patches.vectors` | Packed float32 `[cell, dimensions]`. Each row averages the visible, final-normalized tokens in that patch and the visible tile-wide temporal and static tokens. |
| `patches.validity` | One uint32 per patch. Zero marks an invalid row whose components are all NaN. |
| `pixels` | Optional `vectors` and `validity` views in the same formats. Each pixel receives its containing patch's result. |
| `status.complete` | One uint32, set to 1 when every patch is valid and every visible attention query completed in all blocks. |

The contributor reports `dimensions`, `patchGrid` and `pixelGrid`. Both grids retain
the input affine orientation and CRS. Packed vectors and validity can feed the
raster embedding operators directly. A patch requires finite float32 channel sums.
Overflow before division invalidates the patch even when the mean would fit.

Every block attends across the visible tokens in the tile. There are at most 1,536
declared token slots, including masked ones, subject to device buffer, workgroup
and dispatch limits. Attention work and temporary summary storage grow quadratically
with the slot count. Replay can change band values, validity, months, resolution
and packed weights while preserving the construction-time shape.

{/* lens:GPURasterGalileoEncoder */}

### `GPURasterGalileoEncoderOperation`

Use the same grid, model, patch size and slot count with a published `GPUGraph`.
Supply single-chunk graph value names for each band's `values` and optional
`validity`, plus `months` where required, `parameters` and `weights`. The operation
allocates the requested named patch and optional pixel outputs and the complete
word. Add it to the graph with `graph.add(operation)`.

{/* parameters: GPURasterGalileoEncoder generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterGalileoEncoder` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterGalileoEncoder`.

- Packer: `getGPURasterGalileoEncoderParameterValues(inputResolutionMeters?)`, writes the `float32` parameter view.
  - `inputResolutionMeters` (`unknown`)

{/* /parameters */}


## `GPURasterPrithviEncoder`

Encode one co-registered tile sequence with Prithvi-EO-2.0 Tiny-TL. Import
`GPURasterPrithviEncoder`, `packPrithviEncoderWeights` and `getPrithviEncoderWeightLayout`
from `@luma-contributors/analysis/raster-analysis`. Add the contributor with
`graph.add(encoder)`. Supply one shared `GPURasterMetadata` and one to four `frames`
in acquisition order. Grid axes must be multiples of 16 from 16 to 224 cells.

| Prop | Contract |
| --- | --- |
| `frames` | Six packed row-major float32 buffer bands per acquisition, named `blue`, `green`, `red`, `narrowNir`, `swir1` and `swir2`. Use identity band scale and offset. Mark finite no-data sentinels with zero in the band's optional `validity` view. |
| `standardize` | Defaults to `true` and applies the six Tiny-TL means and standard deviations to HLS digital numbers. Pass `false` for already standardized samples. |
| `temporalCoordinates` | Optional packed float32 `[year, dayOfYear]` pairs in frame order. Years are integers 1–9999. The Gregorian ordinal starts at 1 and ends at 365, or 366 in a leap year. The caller resolves calendar instants and time zones before packing. |
| `locationCoordinates` | Optional packed float32 `[latitude, longitude]` pair in WGS84 degrees for the tile centre. Supply `spatialContext` with longitude-latitude coordinates and datum `EPSG:4326`. The metadata is independent of the raster CRS. |
| `weights` | Caller-uploaded float32 shards in the packed encoder layout. |
| `maximumWeightBufferBytes` | Defaults to 32 MiB. If overridden, supply the same value to the contributor and weight packer. |
| `output` | Caller-owned `vectors`, `validity` and `status.complete` views. |

Pass decoded checkpoint tensors to `packPrithviEncoderWeights`. The packer accepts
state-dictionary names with or without `encoder.`, transposes the Conv3d and linear
weights into the packed layout and derives the frozen 3D positional table.
`getPrithviEncoderWeightLayout` describes the shard lengths and tensor offsets for an
existing packed upload. Obtain and decode the checkpoint separately.
[Prithvi-EO-2.0 Tiny-TL model card](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-tiny-TL)

The encoder projects 1 × 16 × 16 patches and adds their fixed position embeddings.
Optional time and location encodings use checkpoint scales and reduce their angles
before sine and cosine. Twelve pre-normalized attention and MLP blocks run in float32
with the erf-based GELU approximation. Attention spans up to 785 tokens, including
CLS. The encoder discards CLS after final normalization. The native positional grid
has 14 × 14 patches per frame. Smaller axes use endpoint-aligned bicubic interpolation,
with a singleton axis reading source coordinate zero.

Allocate `(width / 16) * (height / 16) * (192 * frames.length)` float32 values in
`output.vectors`, one uint32 per patch in `output.validity` and one uint32 in
`output.status.complete`. Each row-major patch stores 192 features from each
acquisition, concatenated in frame order. All three output ranges must be logically
disjoint. The vectors and validity also need disjoint aligned binding ranges because
they bind together. The complete word can immediately follow the validity range.

The encoder exposes `embeddingGrid`, `pixelCount` and `dimensions` for these patch
vectors. The source affine governs patch order. The patch affine keeps the origin on
area grids and moves it to the centre of the first patch on point grids. The patch
pyramid preserves the source overview `level` and divides `levelZeroOrigin` by 16,
including fractional patch offsets. Use `output.validity` as the embedding consumer's
mask and check its dimension limit before connecting it.

A masked or nonfinite band sample, malformed supplied metadata, numerical failure or
final hidden magnitude above `1.7014117331926443e38` results in NaN vectors, zero
validity and `complete = 0` for the tile. All tokens can influence one another.
The magnitude bound protects the final LayerNorm's float32 anchor subtraction.
Replay can change GPU view contents. The grid, acquisition count, band and weight
layouts, standardization mode and optional port presence are fixed at construction.

{/* lens:GPURasterPrithviEncoder */}

### `GPURasterPrithviEncoderOperation`

The named graph operation accepts the same grid and options. It takes each band's
`values` and optional `validity`, any coordinate views and each weight shard by graph
value name. It allocates the named vectors, validity and complete outputs.
## `GPUFourierNeuralOperator`

Import `GPUFourierNeuralOperator` from `@luma-contributors/analysis/raster-analysis` and
add it with `graph.add(new GPUFourierNeuralOperator(props))`. Supply a complete periodic
raster and caller-trained weights for forward inference. Prepare scaling, features and
any coordinate channels before upload. Each Fourier block adds a pointwise affine skip to
a truncated spectral convolution, then applies its activation. Pointwise affines lift
the input to hidden channels and project the final hidden tensor to output channels.
The forward FFT is unscaled and the inverse divides by the cell count.

| Port | Packed layout |
| --- | --- |
| `input.values` | Float32 `[row, column, inputChannel]` in native raster row order. |
| `input.validity` | Optional uint32 per cell. Zero invalidates the entire grid. |
| `weights.lifting`, `weights.layers[N].skip`, `weights.projection` | Float32 `weights` in `[inputChannel, outputChannel]` order and `bias` with one value per output channel. |
| `weights.layers[N].spectralWeights` | Float32 `[retainedRowModeCount, modeCountX, hiddenChannelCount, hiddenChannelCount, 2]`. The final axis stores real then imaginary. |
| `output.values` | Float32 `[row, column, outputChannel]` on the input affine, with NaN on incomplete submissions. |
| `output.validity` | One uint32 per cell. All cells share the same validity. |
| `output.status.complete` | One uint32. One certifies a finite inference across the grid. |
| `output.status.approximation` | One uint32. One identifies a usable surrogate result. |

`modeCountX` and `modeCountY` include DC and can extend through Nyquist. Each retained row
uses FFT order. For height eight and `modeCountY: 3`, pack rows `[0, 1, 2, 6, 7]`.
Count Nyquist once. Strictly negative column modes use the conjugate of the opposite
two-dimensional bin. For column zero and horizontal Nyquist, taking the real inverse
projects the supplied boundary weights onto the Hermitian spectrum. Independently specified
weights at these boundary bins can share one effective real response.

Use `packFourierNeuralOperatorSafetensors(source, shape)` to decode F32, F16 or BF16 tensors
into nested float32 arrays. Use `lifting.weight`, `lifting.bias`, `layers.N.skip.weight`,
`layers.N.skip.bias`, `layers.N.spectral.weight`, `projection.weight` and `projection.bias`
as checkpoint tensor names. Upload the decoded arrays as graph views using the layouts above.

Grid axes must be powers of two from 2 to 2,048 cells. The transform wraps on both axes and
operates in raster index space. Use up to 64 channels per stage and eight layers. Each weight
and output binding must fit the device. Logical scratch is capped at 256 MiB, including
FFT allocations. Use distinct writable destinations. Grid metadata, tensor layouts, mode
counts and activations are fixed at construction. Input, validity and weight contents can
change on each submission.

A missing cell or a nonfinite input, weight or checked intermediate clears both status
words and all validity flags. Complex products, accumulations and FFT intermediates must fit
float32 even when the real projection discards an imaginary component. At a self-conjugate bin
the operator checks the discarded product for overflow. For example, a unit 2 × 2 input
and DC weight `0 + 1e38i` clear `complete` even though the exact real result is zero.
Model accuracy and applicability depend on the checkpoint and its training distribution.
See [Li et al., Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895).

{/* lens:GPUFourierNeuralOperator */}

## `GPUTiledInference`

Import `GPUTiledInference` from `@luma-contributors/analysis/raster-analysis` to run a dense model
on overlapping tiles. `planGPUTiledInference` derives a row-major tile lattice from the full raster
`grid`, `tileWidth`, `tileHeight`, `halo` and the model's `receptiveFieldRadius` in pixels. The
stride is tile size minus twice the halo on each axis, and final tiles shift inward when necessary.
Each stride must be positive. The source affine governs both tile and output affines, including
rotation and shear.

Tile grids translate the level-zero origin from the supplied origin or `[0, 0]`, matching
`planRasterWindows`. A shifted overview tile clears that origin because the overview
downsample ratio is absent from the grid descriptor.

Call `plan.getWindow(outputBounds)` to obtain the required `inputBounds` and `inputGrid` for
a half-open output window on the source grid. Omit `outputBounds` for the full raster. Load
each packed float32 band over `inputBounds` in source row order. Use the same global tile lattice
for every window. Output views cover `window.outputGrid`, including when the source is loaded
a window at a time.

The caller provides `model.addTileToGraph(graph, tile)`. Add compute or copy nodes that read
`tile.input` and write `tile.prediction` on the same tile lattice. Both use packed NCHW order with
batch size one. Parallel uint32 `tile.validity` records valid input samples, including observed
zeros. Masked, raw nodata and nonfinite or nonfinite-calibrated samples have value zero and
validity zero. Predictions start as NaN. Supply a finite value for every prediction channel at a
pixel to contribute. Use the supplied `tile.scratch` buffers for mutable intermediate state,
one buffer per `model.scratchByteLengths` entry. Import persistent weights as read-only views.
Set `model.maximumCommandNodeCount` to cover all compute and copy nodes added per tile.

Bands may supply static scale, offset and raw nodata. A two-word float32 `calibration` view
allows scale and offset to change on replay. Pack four words to update raw nodata matching too
with `getGPUTiledInferenceCalibrationParameterValues(scale, offset, noDataValue)`. Pass NaN
as the third argument to disable sentinel matching in the four-word form. Matching uses the raw
sample before calibration.

Stitching excludes `min(halo, receptiveFieldRadius)` cells at each internal tile edge.
The `blend` modes are `none`, `linear`, `cosine` (default), and `gaussian`.
They apply over the remaining eligible halo, with unit weight in the core and at true raster
edges on that axis. Corner weights multiply. The stitcher updates a normalized weighted mean
with a float32 rounding correction per output value and keeps the weight sum separately.
A deterministic local model with sufficient halo, matching true-boundary behavior, and consistent
feature phase preserves a bitwise-identical prediction wherever eligible tiles agree. Different
predictions and tapered weights are subject to float32 rounding. Global-context models can
require approximate tiling.

| Output | Format | Meaning |
| --- | --- | --- |
| `values` | `float32` | One packed window plane per prediction channel, NaN where weight is zero. |
| `weightSum` | `float32` | Sum of eligible prediction weights per cell. |
| `validity` | `uint32` | One per cell when an eligible finite prediction contributed. |
| `labels` | `uint32` | Optional zero-based argmax with lowest-channel tie breaking and `0xffffffff` for nodata. |

`maximumTileBatchByteLength` must fit a four-byte correction word per window output value
and at least one tile slot. The slot holds four bytes per input, validity and prediction
element plus declared scratch. Account separately for input and output buffers, model weights
and backend overhead. There are at most 384 input bands, 384 prediction channels and 256
declared scratch views per slot. Tile and window-local element counts must fit uint32 and
buffers must fit device limits. Use smaller windows, tiles, or adapter scratch as appropriate.

Call `graph.add(new GPUTiledInference(props))` and compile. The contributor reports
`tilesPerBatch`, `batchCount` and `graphPartitionCount`. A graph has at most 32,768
estimated commands. For a window spanning multiple graphs, construct identical settings
with successive zero-based `graphPartition.index` values, including index zero. Import the same
input, weights, output and separate float32 `graphPartition.correction` buffers in every graph.
The correction has one word per output value. Submit partitions in index order on one queue for
each replay, releasing each compiled partition once its work completes to bound resident scratch.

To submit one logical batch at a time on a dedicated graph, use
`compiled.createExecution({maximumInvocationCount: Number.MAX_SAFE_INTEGER}, {publicationPolicy: 'progressive'})`
and submit each `encodeNext` with a fresh encoder. A single submission per graph also works.

| Status view | Meaning |
| --- | --- |
| `tileCount` | Tiles processed for this output window. |
| `batchCount` | Logical tile batches stitched so far. |
| `budgetLimitedBatchCount` | Additional batches required by the byte budget for the tiles processed so far. |
| `complete` | One when the final mosaic and validity have been published, including marked nodata. |
| `approximation` | One for insufficient halo on a tiled raster, adapter-declared approximate tiling, or misaligned tile origins. |

All status views are one-word uint32 outputs. Each output requires a distinct caller-owned
buffer. Read the mosaic and labels after the final checkpoint.
`model.tileOriginAlignment` defaults to `[1, 1]` in source columns and rows.
End-tile shifts can violate alignment even when regular strides satisfy it. Read
`tile.tile.bounds` to resolve the actual origin. Declare `model.approximateTiling` when
tile-local context changes predictions.

{/* lens:GPUTiledInference */}

### Model adapters for tiled inference

Use the [model tensor I/O schema](./model-tensor.md) to select and order bands. The tiler provides
batch-one NCHW float32 tiles with a parallel uint32 validity view. Budget conversion workspace
for NHWC, float16, padding or resizing. Carry the tile affine into preprocessing and restore
predictions to the tile lattice before writing `tile.prediction`.

Size each slot's scratch from the model's workspace plan, including conversion and intermediate
outputs. Pass the slot allocator to the model's node builder and import weight buffers read-only.

| Model | Adapter work |
| --- | --- |
| TESSERA Nano | Allocate its planned workspace in the slot. Pack channel planes into acquisitions, including day of year. Intersect band and quality masks per acquisition. Transpose the 128-element embeddings back to channel planes and carry pixel validity. |
| RAFT Small | Pack both RGB inputs and masks, align tile origins to the feature lattice, and budget recurrence and correlation state. Preserve the flow units and publish both displacement planes. Exact tiling requires a known context and displacement bound. |
| Depth Anything V2 | Budget the encoder and decoder workspace. Preserve patch alignment, native resize conventions and relative inverse-depth units. Global attention makes tiled inference approximate. |
| MobileSAM | Budget the encoder and decoder tensors, map prompts into tile coordinates and preserve mask identities. Restore logits to the tile lattice before applying the mask threshold. Declare approximate tiling for tile-local image context. |
| XFeat | Allocate feature tensors in the slot and restore dense scores or descriptors to the tile lattice. Perform sparse keypoint selection, matching and affine fitting after stitching. |
| MoGe-2 | Budget activations and preserve the camera frame and depth scale. Split XYZ and normals into prediction planes with shared validity. Compute image-wide camera quantities separately and declare approximate tiling. |
| DINO dense features | Use the builder's scratch plan and preserve patch phase. Run once per tile and transpose all 384 features into channel planes. Gate every channel block with the same pixel mask and declare approximate tiling for global attention. |
| `GPURasterCloudMask` | Pass red, green and near-infrared bands and use the model's declared scratch slots. Exclude invalid or failed predictions before stitching four logit planes with a linear taper. Apply softmax once to the mosaic. Tile-local normalization and global context make multi-tile predictions approximate. See [Cloud-mask tile blending](./remote-sensing.md#cloud-mask-tile-blending). |

### `TiledInferenceViewportCache`

Import `TiledInferenceViewportCache` from `@luma-contributors/analysis/raster-analysis` to reuse
complete prediction and embedding tiles from one source pyramid. Each entry in `levels` supplies
the same grid, tile dimensions, halo and receptive field radius as the tiler for that overview,
plus its initial `inputRevision`. Declare unique `grid.level` values. A missing grid level means
zero. Create a fresh cache when the source or its geometry changes.

Call `requestViewport({level, modelId, kind, outputBounds})` with half-open bounds in level pixel
coordinates. Omit `outputBounds` to request the full level. The result contains the tiler's window,
the current input revision and row-major tile descriptors, including overlap contributors.
Each descriptor's `tile.grid` carries its affine footprint. Read the borrowed `tiles[i].value`
on a hit. On a miss, evaluate the full `tiles[i].tile.bounds`, including the halo, then call
`tiles[i].publish({values, validity, byteLength})` once the artifact is ready for use. Include
weights, preprocessing, calibration and other artifact-affecting options such as prompts in a
nonempty `modelId`. An embedding can use an encoder identity shared by multiple prediction heads.

The cache retains the original payloads by reference, preserving their prediction or embedding
words and validity. Both payload fields must be non-null. Successful publication consumes that
tile request even after eviction. Request the viewport again to repopulate an evicted tile.
Malformed payloads throw before eviction and leave an otherwise eligible request available for
retry. A stale, duplicate or oversized result, or a result published after disposal, is declined.

After an edit, call `invalidate(level, nextInputRevision, pixelBounds)` for every affected
overview, accounting for resampling and preprocessing. A level's revisions are nonnegative safe
integers and must strictly increase. Edit bounds have ordered uint32 half-open edges. Any
intersection with a tile's full input footprint, including its halo, removes that tile's
artifacts across models and kinds. Touching exclusive edges and empty edits preserve entries.
Omit the bounds to clear the level. Unaffected payloads carry forward to the new revision. Discard
old viewport snapshots after a revision advance.

`maximumEntryCount` and `maximumViewportTileCount` must be positive uint32 counts.
`maximumCacheByteLength` and each payload's `byteLength` must be positive safe integers. Both
artifact kinds share one least-recently-used cache budget. Charge all bytes retained by an entry,
including validity. The caller accounts for outstanding borrowed references and external
allocations. Keep payloads immutable and alive while cached or borrowed. Use the payloads returned
by `publish().evicted`, `invalidate()` and `destroy()` to retire storage after the last cache
reference and GPU use, accounting for shared handles. The caller manages model execution, GPU
submissions, synchronization and overview selection.

The Node and WebGPU viewport cache specs exercise half-open edits, reuse and publication. The
synthetic WebGPU sequence compares prediction, embedding and validity words with uncached
recomputation, counts encoder and head evaluations, and checks reuse of one encoder's embedding
by a second head. [Node spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/tiled-inference-viewport-cache.node.spec.ts) · [WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/tiled-inference/tiled-inference-viewport-cache.spec.ts)

{/* parameters: GPUTiledInference generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTiledInference` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTiledInference`.

- Packer: `getGPUTiledInferenceCalibrationParameterValues(scale?, offset?, noDataValue?)`, writes the `float32` parameter view.
  - `scale` (`unknown`)
  - `offset` (`unknown`)
  - `noDataValue` (`number`)

{/* /parameters */}

## `GPURasterEmbeddingDequantize`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

AlphaEarth stores each component as an int8 `q` and decodes it as `sign(q) * (q / 127.5)^2`, with `q = -128`
as NoData; a pixel with NoData in any band is invalid. The decoded vector has length close to one, not
exactly one, because of the 8-bit rounding; set `normalize` to divide by the length so dot products are
exact cosines. `output.validity` is optional.

```ts
import {GPURasterEmbeddingDequantize} from '@luma-contributors/analysis/raster-analysis';
import type {GraphDataView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
// Borrowed application inputs and allocated output views.
declare const graph: GPUCommandGraph;
declare const width: number, height: number;
declare const int8Words: GraphDataView<'uint32'>;
declare const vectors: GraphDataView<'float32'>;
declare const validity: GraphDataView<'uint32'>;
graph.add(new GPURasterEmbeddingDequantize({
  pixelCount: width * height,
  dimensions: 64,
  quantized: int8Words, // an uploaded Int8Array
  normalize: true,
  output: {vectors, validity}
}));
```

## `GPURasterEmbeddingSimilarity`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

Cosine (or dot) similarity of every pixel to up to 64 query vectors: `similarity` for every pixel and
query, the `maximum` over the queries, the `bestQuery` (the lowest on ties) and a `matches` mask for a
per-frame threshold. Queries come from clicked pixels or from `GPURasterEmbeddingZoneMean` (the mean of a
polygon, renormalized). Cosine follows the published `GPUSimilaritySearch`: two zero vectors have
similarity one and exactly one gives zero. A non-finite query receives a NaN score and is excluded
from the winner reduction. With no eligible query, maximum is NaN, bestQuery is `0xffffffff`, and
matches is zero. Only finite computed scores are eligible: finite dot-product inputs can overflow
to an infinite score, which remains in the score table but cannot win. For pixel `[2^64]` and query
rows `[2^64]`, `[1]`, scores are `[+Infinity,2^64]` and the second query wins. Finite negative dot products remain eligible, including values below `-3e38`.

Similarity dot products and linear-probe logits accumulate in float32. Decisions near a threshold
or competing logit have an accumulation-error margin and can vary with band order and compiler
reassociation. For weights `[.5,.5,.5]`, the exact score of `[.5,2^-26,-.5]` and
`[.5,-.5,2^-26]` is `2^-27`. At threshold (or competing class-0 bias) `2^-28`, exact arithmetic
would give match 1 and class 1. Sequential float32 addition gives scores 0 and `2^-27`, hence
matches/classes 0 and 1 respectively. These boundary decisions are not a portable exact-arithmetic
guarantee; callers needing stable labels must keep their decision margin larger than rounding error.

{/* parameters: GPURasterEmbeddingSimilarity generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingSimilarity` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingSimilarity`.

- Packer: `getGPURasterEmbeddingSimilarityParameterValues(settings)`, writes `GPU_RASTER_EMBEDDING_SIMILARITY_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPURasterEmbeddingSimilarityParameterValues`:

| Field | Type | Description |
|---|---|---|
| `matchThreshold` | `number` | A pixel matches when its best similarity is at least this value. |

{/* /parameters */}

## `GPURasterEmbeddingNearestPixels`

"Find places like this one": the `resultCount` pixels most similar to each query, ranked by cosine, as pixel
indices and scores. It runs the published exact `GPUSimilaritySearch` of
`@luma.gl/graph/gpu-vector-search` on the raster's vectors, so equal scores order by pixel index and the
query-by-pixel matrix is never stored.
`output.pixelRows` contains physical zero-based raster rows, with `0xffffffff` for missing matches.
Kepler exposes these as the `pixel_row` column; these values are not caller identities.

## `GPURasterEmbeddingChange`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

The use Google recommends for AlphaEarth: the dot product between two years. Outputs are the cosine
similarity, the angle between the vectors (computed as `2 atan2(|u - v|, |u + v|)` of the two unit
vectors, not `acos` of the float32 cosine, so angles far below 5e-4 rad are resolved), the length of the
change vector `|after - before|` and a mask where the
cosine is below a per-frame threshold. A pixel invalid in either year is NaN. Combine the similarity with
`GPURasterFalseDiscoveryRateMask` or a percentile threshold when a map must show only significant change.

{/* parameters: GPURasterEmbeddingChange generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingChange` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingChange`.

- Packer: `getGPURasterEmbeddingChangeParameterValues(settings)`, writes `GPU_RASTER_EMBEDDING_CHANGE_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPURasterEmbeddingChangeParameterValues`:

| Field | Type | Description |
|---|---|---|
| `similarityThreshold` | `number` | A pixel is changed when its cosine similarity between the two years is below this value. |

{/* /parameters */}

## `GPURasterEmbeddingTrajectory`

Measure how each pixel's embedding changes across chronological, co-registered rasters. Import
`GPURasterEmbeddingTrajectory` from `@luma-contributors/analysis/raster-analysis` and add it with
`graph.add(new GPURasterEmbeddingTrajectory(props))`. Use one of these input layouts.

- For a packed stack, supply `vectors[(pixel * yearCount + yearIndex) * dimensions + band]` and,
  optionally, `mask[pixel * yearCount + yearIndex]`.
- For separate decoder outputs, supply `annual` with `yearCount` entries in chronological order.
  Each entry holds `vectors[pixel * dimensions + band]` and an optional `mask[pixel]`.

A vector is usable when its mask is absent or nonzero, its components are finite, and its norm is
nonzero. Nonzero subnormal components are supported. Use the same raster pixel order for every
year. The contributor preserves that order, so the caller can use the original raster affine with
the outputs. Every chunked view shares complete-pixel boundaries. Empty chunks must belong to the
graph and require no dispatch or binding.

Allocate one packed `uint32` for `parameters` and write
`getGPURasterEmbeddingTrajectoryParameterValues(baseYearIndex, yearCount)` before submission. All
seven output views are caller-owned. Replay the graph with new vector, mask, or base-year contents.

| Output | Format and meaning |
| --- | --- |
| `similarity` | One `float32` cosine per pixel and year in pixel-major order. A usable vector compared to itself gives 1. |
| `similarityValidity` | One `uint32` flag per pixel and year. A comparison requires both the base year and the compared year to be usable. |
| `netAngle` | One `float32` angle in radians from base to last per pixel. Read its validity from the last year's comparison flag. |
| `largestStepYearIndex` | One `uint32` zero-based end-year index per pixel for the largest consecutive angle. Equal comparisons choose the earliest end year. |
| `largestStepAngle` | One `float32` angle in radians for the largest consecutive step per pixel. |
| `cumulativeAngle` | One `float32` sum of successive angles in radians per pixel. |
| `validity` | One `uint32` full-path flag per pixel. Every year must be usable, independent of the chosen base year. |

Invalid floats are NaN, invalid flags are zero, and a missing step index is `0xffffffff`. A usable
one-year stack has zero cumulative angle and no largest step. Its net angle is zero when the base
index is valid. The full path requires every year, while net angle requires only the base year and
last year. An out-of-range base index written directly to the parameter buffer invalidates the
base-year comparisons and net angle.

Angles use `2 atan2(|u - v|, |u + v|)` for unit vectors `u` and `v`, with a small-angle branch.
Pairwise reductions reduce rounding loss from small bands and successive turns. Step ranking
compares float32 chord geometry before rounding to radians, so distinct ranks can publish the same
angle.

The stack supports 1–64 years, 1–1,024 dimensions and 1–4,294,967,295 total pixels. Each flattened
chunk must fit uint32 indexing. Each dispatched view and each annual scratch allocation must fit the
device's storage limits. With the 32,768-node budget, packed input supports up to 16,383 nonempty
chunks, and annual input supports `floor(32767 / (yearCount + 2))`. Each nonempty chunk runs two
pixel-parallel trajectory passes, with five storage views per pass or six with a mask. Annual input
adds one packing pass per year per chunk on each submission. Work per pixel is proportional to
`yearCount * dimensions`.

{/* lens:GPURasterEmbeddingTrajectory */}

{/* parameters: GPURasterEmbeddingTrajectory generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingTrajectory` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingTrajectory`.

- Packer: `getGPURasterEmbeddingTrajectoryParameterValues(baseYearIndex, yearCount)`, writes `GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH` (1) `uint32` values.
  - `baseYearIndex` (`number`): Zero-based index of the reference year in chronological input order.
  - `yearCount` (`number`): Number of years in the input stack; bounds the accepted base year index.

{/* /parameters */}

## `GPURasterEmbeddingChangeClassifier`

Classify change between two dates with `graph.add(new GPURasterEmbeddingChangeClassifier(props))`.
Pass decoded float32 `before` and `after` views with `pixelCount * dimensions` values each. Use
`pixel * dimensions + band` order on the same co-registered grid. The per-pixel outputs
follow that order. Use the same grid affine when wrapping them as raster bands. An optional
uint32 `beforeMask` or `afterMask` excludes pixels whose mask word is zero.

| Model | Inputs | Per-pixel result |
| --- | --- | --- |
| `model.kind: 'weights'` | `classNames`, packed `parameters`, optional `hiddenWidth` | Sum of changed-class softmax probabilities and highest-logit class index. |
| `model.kind: 'fit'` | `classNames`, parallel uint32 `pixelRows` and `labels` | Same learned outputs, using the fitted linear head. |
| `model.kind: 'cosine-otsu'` | Both embedding rasters and any masks | Cosine dissimilarity `(1 - cosine) / 2` and a binary label. |

The learned feature blocks are `[before, after, abs(before - after), before * after]`.
Name the unchanged class at index 0 and the change categories at later indices. The lowest
index wins a logit tie. Call
`getGPURasterEmbeddingChangeClassifierLayout(dimensions, classNames.length, hiddenWidth)` for
the parameter count and offsets. Each layer stores input-major weights followed by biases.
A supplied `hiddenWidth` adds one ReLU layer before the logits.

Fit uses equal-prior, unit-variance nearest-centroid classification. It skips invalid examples
and counts repeated examples with their multiplicity. Every class needs a usable example.
Class sums use a shared 96-bit fixed-point accumulator, then round to float32 for centroid
formation. For a class centroid μ and the class-zero centroid μ₀, the head writes weights
μ − μ₀ and bias −(μ − μ₀)·(μ + μ₀)/2. Provide `output.fittedParameters` to reuse those
coefficients as a linear weights head. Fit accepts embedding components in [−32,768, 32,768].

The cosine baseline uses 256 equal-width bins on [0, 1]. Two zero vectors give score zero,
and one zero vector gives score 0.5. A score at or above a nonzero threshold receives label 1.
A histogram with no nonempty split gives threshold zero and label 0 for every valid pixel.
Supply `output.threshold` to read the boundary.

Write `output.changeProbability` to float32, and `output.labels` and `output.validity` to uint32,
with one row per pixel. Pixels excluded by QA or nonfinite embeddings write NaN,
`0xffffffff` and zero, respectively. Learned routes also exclude nonfinite lifted features.
`output.status.complete` is one for a completed classification under these validity rules.
A missing training class, nonfinite weights or nonfinite dense predictions clears `complete`
and invalidates the entire prediction. The
one-row uint32 `output.status.approximation` is one for the binned baseline and zero for the
learned routes.

Pair optional `zones: {zoneRaster, zoneCount}` with `output.zones: {mean, validCount}`.
The uint32 keys span 0 through `zoneCount - 1`, with out-of-range values ignored. Each zone
gets the arithmetic mean of its valid pixel outputs and a uint32 count. Empty zones get NaN
and zero. Use separate buffers for read and write ports, including zone inputs and outputs,
and disjoint aligned ranges for writes.

Learned modes support 1–1,048,576 pixels, 1–256 dimensions, 2–16 classes, up to 32 hidden units
and up to 4,096 labelled rows. Cosine-Otsu supports 1–65,536 pixels and 1–1,024 dimensions.
The cosine pixel cap keeps histogram integer moments exactly representable in float32. The
Otsu objective also uses float32 arithmetic. Each binding fits within 128 MiB or the lower
device limit. The learned passes use up to 128 MiB of logical scratch. Zones support
1–65,536 groups with an 8 MiB reduction scratch budget.

View contents may change between submissions. Reconstruct to change the model route, class
names, hidden width, shape or presence of any binding, or the zone count.

{/* lens:GPURasterEmbeddingChangeClassifier */}

### `GPURasterEmbeddingChangeClassifierOperation`

For a mixed GPU graph, construct `GPURasterEmbeddingChangeClassifierOperation` with the same
props and replace each view with its logical graph value name. The operation declares the same
per-pixel outputs, status and optional route-specific outputs.

## `GPURasterEmbeddingKMeans`

Unsupervised clustering with the published `GPUKMeans` of `@luma.gl/graph/gpu-vector-search`: deterministic
evenly spaced valid rows as seeds (not k-means++), up to 64 Lloyd iterations encoded and skipped once the
labels stop changing, Euclidean centres and an optional `[iterations, changedLabels, converged]` status.
Normalize the vectors first to cluster by direction. This is a different contract from the planar
`GPUSpatialKMeans` of `gpu-spatial-analysis`. The check compares a converged run on separated blobs with NumPy's
blob means; it does not reproduce scikit-learn's seeding.
The optional status is `[iterationCount, changedLabels, converged]`, with `converged = 1` only
when labels stopped changing. Reaching the iteration budget with `converged = 0` leaves a provisional
clustering. Kepler requests this status for its fixed 32-round budget and refuses to publish the
label column if convergence was not reached; the error reports executed rounds and changed labels.
`output.counts[cluster]` is the membership count of that specific cluster, in the same order as
`output.centroids`; the sum alone does not validate the count vector. For vectors `[0,0,10,10,10]`
and two clusters, deterministic seed rows 0 and 2 produce counts `[2,3]`. The first round reports
`[1,5,0]`; a second round confirms unchanged labels and reports `[2,0,1]`. Omitting status keeps
the same labels, centers and counts. Call `contributor.getResult(graph)` to obtain all output views,
including a graph-owned `status` when none was allocated by the caller. This materializes passes
without scheduling them; schedule with `graph.add(contributor)`. Decode a uint32 or byte read with
`decodeGPURasterEmbeddingKMeansStatus` from `@luma-contributors/analysis/raster-analysis`.

```ts
import {
  decodeGPURasterEmbeddingKMeansStatus,
  type GPURasterEmbeddingKMeansStatus,
  type GPURasterEmbeddingKMeansResult
} from '@luma-contributors/analysis/raster-analysis';
declare const result: GPURasterEmbeddingKMeansResult;
declare const statusReadback: Uint8Array;
const stopping: GPURasterEmbeddingKMeansStatus = decodeGPURasterEmbeddingKMeansStatus(statusReadback);
console.log(result.status, stopping.converged);
```

Convergence tests unchanged assignments, not a center-displacement tolerance, and the last iterate
remains available even at the iteration limit.

## `GPURasterEmbeddingKNearestClassifier`

Default `searchStructure: 'tiled'` performs exact exhaustive training with at most 256 training rows
per tiled invocation. The `'brute-force'` route accepts at most 4,096 training rows total.
The tiled route uses two scratch bindings, each `pixelChunkLength × neighborCount` elements
(one float32 distance and one uint32 training-row index per neighbor). Training count times dimensions must fit uint32 addressing, device
bindings and the command budget; aligned whole-pixel chunks support 1–1,024 dimensions.

Exact tiled k-nearest-neighbour classification against a labelled training set, with
scikit-learn's `KNeighborsClassifier` semantics: uniform votes among the `neighborCount` (at most 16)
nearest, the smallest class on a vote tie, the lower sample on equal distances. `metric` is `'euclidean'`
or `'cosine'` (distance `1 - cosine`; two zero vectors have similarity 1 and exactly one zero vector gives
0, as in the published `GPUSimilaritySearch`). Outputs are the label, the vote share of the winner and the share of
every class. The cost is `pixelCount x trainingCount x dimensions`.
Both routes are compared against the published `GPUSimilaritySearch`, including zero vectors,
invalid rows, ties, and training-tile boundaries. Upstream search can retain a valid row whose
float32 Euclidean distance is infinite; the local classifier requires a finite distance to count
that row as a vote. Infinite upstream distances therefore do not imply local vote eligibility.

## `GPUEmbeddingFewShotClassifier`

Import `GPUEmbeddingFewShotClassifier` and its helpers from
`@luma-contributors/analysis/raster-analysis`. Supply a fixed `grid` and decoded float32
`vectors[pixel * dimensions + component]` in raster order. An optional uint32 `mask` excludes
pixels with zero. Add the classifier with `graph.add(classifier)` and reuse the compiled graph
for later label batches.

Pack `edits` as uint32 pairs `[slot, class]` and `positions` as float32 pairs
`[worldX, worldY]`. Slots are caller-chosen stable addresses and classes are zero-based. Class
`0xffffffff` deletes a slot, ignoring its position. A batch applies edits in input order.
A rejected edit preserves the previous label. Distinct slots can share a pixel and each slot
contributes to its class.

Positions use the grid's native CRS and axis order. Planar and declared longitude/latitude grids
use their affine directly, so supply positions in the grid's coordinate span. Inversion subtracts
the origin with split precision, then uses a float32 inverse linear transform. Area grids use
containment and point grids use the nearest centre, with interior ties rounded toward the higher
index subject to float32 precision. Optional `grid.level` is a nonnegative safe integer.
`grid.levelZeroOrigin` takes two finite coordinates when supplied.

Allocate `state.words` using `getGPUEmbeddingFewShotClassifierStateWordCount(pixelCount,
dimensions, classCount, labelCapacity)`. Allocate `state.memoryVectors` with
`labelCapacity * dimensions` float32 values and `state.memoryClasses` with `labelCapacity`
uint32 values. Import each state buffer plus the destinations for `output.prototypes` and
`output.classCounts` as persistent storage. Give every writable view a distinct physical
buffer disjoint from the inputs. Reuse those buffers on one queue and leave their contents to
the classifier. Write the packed record to an imported uint32 `GPUParameterBuffer` before
each submission. Use `reset: true` on the first submission and whenever vectors or mask
values change. Reset clears prior labels before applying the current batch.

`output.prototypes` holds raw class means in class-major order and NaN for empty classes.
Edits add and retract float32 components as exact signed integer sums. Only touched classes
refresh their means, which round once to float32 with ties to even. In `method: 'prototype'`
each nonempty class receives softmax mass from its negative cosine distance divided by
temperature. The winning label follows ranked cosine scores even if probabilities round to
a tie. In `method: 'knn'` the search retains up to `neighborCount` occupied slots and pools
their softmax mass by class. Equal scores or pooled masses favor the lower class ID.
Equal neighbour scores favor the lower slot. Two zero vectors have cosine similarity one.
Pairing exactly one zero vector with a nonzero vector gives similarity zero.

Read normalized mass at `output.probabilities[pixel * classCount + class]`. Unmatched classes
get zero mass on valid pixels. `output.margin` is the largest probability minus the
second largest, counting a missing class as zero. Masked or nonfinite vectors, missing
support and invalid raw temperatures produce label `0xffffffff`, zero `output.validity`
and NaN in the probability and margin views.

`output.suggestions.ids` holds valid unlabelled pixel indices in ascending margin order, then
ascending row-major pixel index order. A pixel occupied by any slot is ineligible. The destination
holds 1 through `pixelCount` rows. Convert indices to world centres using the input affine and
pixel interpretation. In
`output.suggestions.status`, `requiredCount` is the exact eligible count, `count` is the number
that fit in `ids`, and `overflow` is one when some were omitted. Unused ID slots contain
`0xffffffff`. In `output.status`, `invalidCount` counts rejected rows in the processed prefix,
`candidateOverflow` is one when edit count exceeds edit capacity, and `complete` is one when
all edits were accepted, the temperature was usable and all eligible suggestions fit.

The classifier accepts 1–1,048,576 pixels, 1–1,024 dimensions, 1–32 classes, 1–1,024 label
slots and an edit capacity of 1–32 rows. The kNN route requires
`1 <= neighborCount <= min(16, labelCapacity)`. Exhaustive search, built on
`GPUSimilaritySearch`, requires pixel count times candidate capacity times dimensions to
be at most 268,435,456. Candidate capacity is `classCount` for prototype mode and
`labelCapacity` for kNN. Views and scratch must fit device binding and allocation limits.
Portable cosine ranking supports zero and normal float32 components in both queries and
candidates, including computed prototypes. Subnormal components can flush to zero during
search. The temperature must round to a float32 value in [2^-126, 2^126].

{/* lens:GPUEmbeddingFewShotClassifier */}

### Few-shot map correction lens

Import `FewShotMapCorrectionLens` and `mountFewShotMapCorrectionLens` from
`@luma-contributors/lenses/gpu-raster/computation-pack/index`. Construct the lens with a
WebGPU device and `{classes, bind, temperature?, coordinator?, id?}`. Supply display names
in classifier class ID order. Use a distinct `id` per session on a shared `LadderCoordinator`.
`temperature` uses the classifier packer and defaults to 0.1.

`bind(importBuffer)` returns the existing classifier props. Import each caller-owned packed
view by name, GPU buffer, scalar format, element length and optional byte offset. The lens
captures the named classifier properties once, including inherited getters and non-enumerable
ports, and compiles one private graph. Give all imports `STORAGE`, the `positions`, `edits` and
`parameters` inputs `COPY_DST`, and the inspected outputs `COPY_SRC`. The three replay inputs
may share a buffer with each other, the embedding raster or the mask when their byte ranges
are disjoint. The classifier's writable state and outputs require distinct buffers disjoint
from the inputs. Retain the buffers and keep the embedding raster and mask fixed for the
session.

Start with `await lens.applyEdits(0, seedEdits)`, passing an empty array to start without labels.
Each `set` edit supplies a stable slot, original class ID and native `[x, y]`. It adds a label to
an empty slot or changes the class or location of an occupied slot. `erase` clears a slot.
`set-pixel` takes a row-major `pixelId` and verifies that its packed float32 centre reliably maps
to the selected cell. If that check fails, the batch is refused before uploading edit inputs.
`positionForPixel(pixelId)` returns the native cell centre, including the half-pixel offset for
area grids. Encodable but invalid native-coordinate edits are counted in the classifier status.
Valid rows in the same batch still apply in order.

Submit subsequent batches with the last applied frame's `revision`. The lens checks it again
when a queued batch reaches the GPU. A stale request returns the current revision without
changing the classifier state. An applied result includes `notificationFailure` if a coordinator
subscriber throws after the commit. Use the revision on the applied frame for the next edit.
The lens publishes the inspected pixel and committed revision under `lens.pixelParam` and
`lens.revisionParam`.

Treat frame arrays as read-only snapshots. Use `validity` to interpret `labels` and the
pixel-major `probabilities`. The frame preserves the classifier's float32 probability and margin
words, class IDs and occupied-slot counts. Read the first `suggestions.count` IDs in classifier
rank order, and use `getSuggestion(rank)` for a native position and margin at a zero-based rank.
The frame also reports suggestion requirements and overflow and the classifier's `invalidCount`,
`candidateOverflow` and `complete` status.

Mount the optional editor with `mountFewShotMapCorrectionLens(element, lens)`. Pointer and keyboard
inspection select source cells in the raster preview. The editor colors cells by class and
uses the probability margin for color strength. Suggestions can select a cell for the slot
editor. Call the returned unmount function, then await `lens.destroy()` before releasing the
caller-owned buffers.

The lens inherits the classifier's limits above, including 32 classes, 1,024 slots, 32 rows
per edit batch, 1,048,576 pixels and 268,435,456 search component comparisons. Each applied frame
reads the complete inspected raster columns back to the CPU. The editor bounds the preview's
longest side to 384 pixels and shows up to 12 suggestions. Try the editor on the
[few-shot classifier page](/fn/raster-embedding-few-shot-classifier).

{/* parameters: GPUEmbeddingFewShotClassifier generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUEmbeddingFewShotClassifier` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUEmbeddingFewShotClassifier`.

- Packer: `getGPUEmbeddingFewShotClassifierParameterValues(settings?)`, writes `GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH` (3) `uint32` values.

Parameter-buffer settings packed by `getGPUEmbeddingFewShotClassifierParameterValues`:

| Field | Type | Description |
|---|---|---|
| `temperature` (optional) | `number` | Positive softmax temperature, default 0.1. |
| `editCount` (optional) | `number` | Number of front entries presented in the edits and positions buffers, default 0. |
| `reset` (optional) | `boolean` | Start with empty memory before applying the batch, default false. |

{/* /parameters */}

## `GPURasterEmbeddingLinearProbe`

Aligned GraphVectorView pixel records support chunked input with 1–1,024 components; whole embedding
records stay together.

Inference of a host-trained linear probe: `softmax(W x + b)`, the prediction of a multinomial
`LogisticRegression` (`coef_`, `intercept_`) with up to 64 classes, computed with the maximum subtracted so
large logits do not overflow. A binary scikit-learn model has one row; pass the two rows `[0, w]` with
intercepts `[0, b]`.

## `GPURasterEmbeddingHead`

Use `graph.add(new GPURasterEmbeddingHead(props))` to predict class probabilities or continuous
bands from aligned per-pixel embeddings or calibrated multispectral channels. Pass `grid` and a
float32 `vectors` view in raster row order with the feature dimension varying fastest. An
optional uint32 `validity` view masks whole vectors with zero. An encoder that writes this layout
can feed the head directly. Output bands carry the grid's affine, CRS, pixel interpretation and
overview metadata.

Set `model.kind` to `'classification'` with `classCount`, or `'regression'` with `bandCount`.
Omit `model.hiddenWidths` or pass an empty array for a linear head. One or two widths add ReLU
layers before the final affine layer. `getGPURasterEmbeddingHeadLayout(model)` gives the packed
weight and bias offsets. For a layer of width `W`, the coefficient at input channel `i` and
output channel `j` is at `weightOffset + i * W + j`. Biases follow the weights. Use
`initializeGPUDenseNetworkParameters` from `@luma-contributors/analysis/analysis-core` to generate
initial weights in this layout.

In `mode: 'inference'`, supply `weights` and one caller-owned view per output band.
Classification writes softmax `output.probabilities` and uint32 argmax `output.labels`. The
lowest class index wins ties. Regression writes float32 `output.values` in model channel order.
Both routes expose a borrowed `raster` and write `output.validity` and `output.status.complete`.
Band IDs are `probability-0` onward and `labels`, or `regression-0` onward. Invalid pixels have
zero validity, NaN floats and, for classification, label `0xffffffff`. An invalid model or an
optional `fitComplete` word other than one clears `complete` and invalidates all predictions.

In `mode: 'fit'`, supply `pixelRows` containing one `row * grid.width + column` per observation,
`targets`, `initialWeights`, `adamParameters` from `getGPUAdamStepParameterValues`, and
`maximumIterations`. Classification takes zero-based uint32 targets. Regression takes float32
targets with the output channel varying fastest. Repeated indices contribute repeated observations.
The fit excludes out-of-range indices, masked or invalid vectors, invalid classes and rows with
nonfinite targets. It minimizes mean cross-entropy over accepted observations or mean squared error
over accepted observations and channels. Each execution copies the initial weights, clears the
optimizer moments and resets the loss history.

`output.lossHistory[k]` holds the objective after `k` updates, with NaN in unused slots. The
status fields count excluded observations (`invalidCount`) and Adam updates (`iterationCount`).
A usable iterate with a finite objective and a nonempty accepted batch sets `complete`. A
plateau sets `converged`. A usable fit that exhausts its budget keeps the final weights and sets
`iterationLimitReached`. A zero budget evaluates the initial objective. A failed fit clears
both stop flags and `complete`. Connect `output.weights` and `output.status.complete` to
`weights` and `fitComplete` on a later inference contributor in the same graph.

### Limits

The head accepts 1–1,024 input dimensions, zero to two hidden layers of width 1–64, and 1–64
output channels. One grid may have at most 1,048,576 cells. Fit accepts up to 4,096 labelled
observations and 0–64 updates. Dense layout and planning cap parameters at 100,000, planned
multiply-accumulates at five billion, each binding at 128 MiB or the lower device limit, and
inference scratch at 256 MiB before lifetime reuse. The effective size depends on the
combination of shape, work and binding limits.

Linear classification bounds feature, weight and bias magnitude at 2^56. A feature beyond
that bound invalidates its pixel. Out-of-range model parameters clear `complete` and invalidate
all predictions. All routes require relevant forward intermediates and fit gradients to remain
representable in float32.

### Pretrained segmentation

A compatible permissively licensed head can supply its class order and weights after converting
its affine or 1×1 projection to the dense layout. A decoder with spatial context, feature
pyramids or upsampling requires an architecture-specific inference producer. Use GN-GCV-09 for
feature order and normalization and GN-GCV-10 to stitch tile logits on the source grid. Create
probability bands from the stitched logits and attach validity and the affine. Verify the licenses
of the code and the exact weight artifact independently under DEC-NN-USE. This contributor takes
caller-supplied weights.

{/* lens:GPURasterEmbeddingHead */}

## PCA to RGB

`GPURasterEmbeddingProjection`: Aligned GraphVectorView pixel records support chunked input with
1–1,024 components; whole embedding records stay together.

Three steps, with only the eigenproblem on the CPU:

1. `GPURasterEmbeddingCovariance` writes the mean vector and the sample covariance (divisor `n - 1`) of the
   usable pixels. The sums are two-pass and in fixed-order partial ranges (`rangeCount` up to 256), so the
   result is reproducible.
2. `getRasterEmbeddingPrincipalComponents(covariance, dimensions, componentCount)` finds the components in
   binary64 (cyclic Jacobi, at most 128 x 128). The sign of each component makes its largest loading
   positive, scikit-learn's `svd_flip(u_based_decision=False)` convention, so maps agree with a NumPy or
   scikit-learn reference. `getRasterEmbeddingStretchRanges(eigenvalues, 2)` gives a two-sigma stretch.
3. `GPURasterEmbeddingProjection` writes the scores `(x - mean) . component` and, for three or more
   components, an RGB image stretched to `[0, 1]`.

Only positive finite spreads after float32 conversion are usable. An unusable spread falls back
to the widest usable spread; if none is usable, every range is `[-1,1]`. For eigenvalues
`[1e100,0,0]`, even the first binary64 spread overflows float32, so all three use `[-1,1]`.
Projection normalizes wide finite stretch endpoints in a common power-of-two frame before subtraction;
`[-2^127,2^127]` maps score zero to 0.5. Covariance centers in an anchor-relative frame,
independently of the rounded public mean, to retain low-contrast variance. Compensated range sums
and their compensated merge compute the public mean separately in caller units, so an unrepresentative
anchor does not introduce cancellation into a sparse band’s public mean.

```ts
import {
  getRasterEmbeddingPrincipalComponents,
  getRasterEmbeddingStretchRanges,
  getGPURasterEmbeddingProjectionParameterValues
} from '@luma-contributors/analysis/raster-analysis';
declare const covarianceReadback: Float32Array;
const {components, eigenvalues} = getRasterEmbeddingPrincipalComponents(covarianceReadback, 64, 3);
const stretchRanges = getRasterEmbeddingStretchRanges(eigenvalues, 2);
const parameters = getGPURasterEmbeddingProjectionParameterValues({stretchRanges});
```

{/* parameters: GPURasterEmbeddingProjection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingProjection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingProjection`.

- Packer: `getGPURasterEmbeddingProjectionParameterValues(settings)`, writes `GPU_RASTER_EMBEDDING_PROJECTION_PARAMETER_LENGTH` (6) `float32` values.

Parameter-buffer settings packed by `getGPURasterEmbeddingProjectionParameterValues`:

| Field | Type | Description |
|---|---|---|
| `stretchRanges` | `readonly (readonly [number, number])[]` | `[low, high]` of the first three components, mapped to `[0, 1]` and clamped. Use `getRasterEmbeddingStretchRanges(eigenvalues)` for a two-sigma stretch. |

{/* /parameters */}

## `GPURasterEmbeddingZoneMean`

The mean embedding of each polygon, weighted by coverage and renormalized to unit length: a descriptor to
search with, or to compare zones. Pixels come from a `zoneRaster` (one id per pixel, weight one) or from
the complete output of `GPURasterFractionalCoverage`, so a
border pixel shared by two polygons counts toward each in proportion to its overlap. Sums are 96-bit
fixed-point integers added atomically, so they do not depend on thread order; the only rounding is the
conversion to float32. `output.meanLengths` is the length of the mean before renormalization, 1 when the
zone points one way and near 0 when its pixels cancel. A zone without usable weight is NaN.

Pass the whole producer output as `tuples: coverage`. `status.count` bounds the readable compact
prefix; tails are unspecified. Without candidate exhaustion, `requiredCount` counts required tuples,
and `overflow` means tuple output did not fit. With candidate exhaustion, `candidateOverflow` is nonzero
and `requiredCount` is the sentinel `0xffffffff`: the true required tuple count is unknown, so this
sentinel is not a tuple-capacity request. Increase the candidate budget and rerun this route before
sizing tuple output from the resulting count. `overflow` can still be zero on candidate loss.
`zoneValidity` is in the zone row domain; zero suppresses the corresponding zone's mean and weight. The reducer suppresses incomplete means and weights as NaN
when these controls indicate loss. `zoneValidity` must occupy a different physical buffer from
writable means/weights, even when byte ranges would be disjoint. A count-only tuple input is appropriate
only for externally certified complete tuples.

```ts
import {
  GPURasterEmbeddingZoneMean,
  GPURasterFractionalCoverage
} from '@luma-contributors/analysis/raster-analysis';
import type {GraphDataView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
declare const graph: GPUCommandGraph;
declare const coverage: ConstructorParameters<typeof GPURasterFractionalCoverage>[0]['output'];
declare const pixelCount: number, zoneCount: number;
declare const vectors: GraphDataView<'float32'>;
declare const means: GraphDataView<'float32'>;
declare const weights: GraphDataView<'float32'>;
graph.add(new GPURasterEmbeddingZoneMean({
  pixelCount, dimensions: 64, zoneCount, vectors, tuples: coverage,
  output: {means, weights}
}));
```

## `GPURasterEmbeddingPyramidLevel`

The unit-vector-mean overview. The generic mean overview (`GPURasterOverview`, `gdaladdo -r average`) is wrong
for these data: on raw int8 values it averages a nonlinear code, and on decoded vectors the mean of unit
vectors is shorter than one, which biases later dot products. AlphaEarth's own rule is to average the
decoded vectors and renormalize to unit length; this contributor does that for each footprint (partial
footprints at odd edges, scale 1 to 16 per axis) from either `vectors` or the packed `quantized` input.
`output.meanLength` and `validCount` say how coherent and how complete each footprint was.

Compute each overview from the original vectors, or request `output.vectorSums` and
`output.validCount` and pass that pair to the next level as
`aggregation: {vectorSums, validCount}`.

Give exactly one input mode: `vectors`, `quantized`, or `aggregation`. Aggregation sums contain
`sourceWidth * sourceHeight * dimensions` float32 components; counts contain one uint32 per child
pixel. Original-pixel counts must total at most 2^32 - 1 in each output footprint. Every level
retains the 1–16 scale limit per axis and 1–128 dimensions; sums/counts allow arbitrarily many
levels within the count and storage limits. Chaining preserves original-pixel weights up to
float32 summation rounding. Feeding normalized overview vectors into `vectors` gives each child
equal weight and loses both support size and concentration: `[east, east, north]` becomes
`(east + north) / sqrt(2)` after two scale-two reductions, instead of `(2 east + north) / sqrt(5)`.

An empty footprint has sums zero, count zero, mean length NaN and vector validity 0. An exactly
cancelling footprint has sums zero, a positive count, mean length zero and vector validity 0.
Its normalized vector is NaN, but its sums/counts remain usable for the next level. Do not use
the child's vector validity as the aggregation mask: that would discard cancellation support.
An explicit aggregation mask excludes whole child footprints.
Normalization scales by the largest absolute sum component before computing the squared norm.
For sums `[1, 0]` and `[-1, 2^-80]` with one supporting pixel each, the result retains count 2,
sum `[0, 2^-80]`, valid north direction `[0, 1]` and mean length `2^-81`; squaring that mean
directly in float32 would incorrectly classify it as cancellation. Sizes and nested aggregation/output
port maps are captured at construction, while GPU views retain their per-frame contents.

Writing an overview back as int8 needs the inverse of the decoder,
`q = sign(v) round(127.5 sqrt|v|)`, provided by `GPURasterEmbeddingQuantize` (nearest-even rounding with saturation).

## `GPURasterEmbeddingAnomaly`

Use `graph.add(new GPURasterEmbeddingAnomaly(props))` with decoded float32 embeddings in
`vectors[pixel * dimensions + band]` order and an optional uint32 `mask`. Pass packed views or
whole-pixel chunks with matching boundaries across the inputs and per-pixel outputs. Empty
chunks belong to the same graph and issue no GPU work. Preserve the source raster affine
and pixel order for every result.

| Model | Required shared inputs | Required outputs | Optional per-pixel output |
| --- | --- | --- | --- |
| `method: 'mahalanobis'` | `mean`, `covariance` | `distance`, `validity`, `status.validity`, `status.notPositiveDefinite` | `pValue` |
| `method: 'nearest-label'` | `labelVectors`, `labelCount` | `distance`, `validity`, `nearestLabelIndex` | |

For Mahalanobis, place `GPURasterEmbeddingCovariance` earlier in the same graph and pass
its `output.mean` and `output.covariance` views directly, or supply a finite packed mean
and an exactly symmetric, finite row-major covariance. The contributor factors
`covariance + ridgeLambda * I` once per submission and reports the unsquared distance
after the triangular solve and diagonal weighting. It accepts 1–128 dimensions and
uses `dimensions * (2 * dimensions + 1)` floats of factor scratch. Pack a nonnegative
`ridgeLambda` into a caller-owned float32 `GPUParameterBuffer` for `model.parameters`
to update the ridge between submissions. Omit that view to use a zero ridge.

The two model status views each hold one uint32. `status.validity` is one when the
model yields a usable factor. `status.notPositiveDefinite` is one on a detected
nonpositive principal minor or Schur pivot. Nonfinite model data, an asymmetric
covariance or a malformed ridge value leaves both flags zero. The optional `pValue`
is the chi-square upper tail of squared distance with `dimensions` degrees of freedom.
Its calibration assumes a Gaussian population with known mean and covariance.
Estimating those parameters from a sample or applying a ridge changes the null
distribution.

Nearest-label accepts 1–1,024 dimensions and 1–256 packed label rows. It reports
unsquared Euclidean distance by default. With `metric: 'cosine'` it reports cosine
distance in [0, 2]. Two zero vectors have cosine distance zero, and one zero vector
has distance one. The published top-one search seeds a bounded refinement that
compares scores before final rounding. Equal refined scores choose the lowest row
index in `labelVectors`. Nonfinite label vectors are ineligible.

Each score view holds one value per pixel. Masked pixels, nonfinite embeddings
and unusable scores yield NaN distance and zero per-pixel validity. A missing
nearest label has index `0xffffffff`, and invalid Mahalanobis pixels have NaN
`pValue` when requested. Model views and whole-pixel chunks must fit device storage
bindings. Keep read-only and writable bindings in separate physical buffers when
used in the same dispatch.

Very ill-conditioned models can be sensitive to rounding. The forward solve and
cosine directions use float32 significands, and subnormal values may flush to
zero. GPU view contents can change on each submission. Reconstruct the contributor
to change the method, metric, dimensions, label count, binding layout or enabled outputs.

{/* lens:GPURasterEmbeddingAnomaly */}

{/* parameters: GPURasterEmbeddingAnomaly generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterEmbeddingAnomaly` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterEmbeddingAnomaly`.

- Packer: `getGPURasterEmbeddingAnomalyParameterValues(settings?)`, writes `GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPURasterEmbeddingAnomalyParameterValues`:

| Field | Type | Description |
|---|---|---|
| `ridgeLambda` (optional) | `number` | Nonnegative diagonal addition to the covariance, in covariance units. Defaults to zero. |

{/* /parameters */}
