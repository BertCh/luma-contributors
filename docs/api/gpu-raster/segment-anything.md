# Promptable image segmentation

## `GPUImageSegmentAnything`

Use `GPUImageSegmentAnything` from `@luma-contributors/analysis/raster-analysis` to
encode an RGB image once and decode a mask for each set of points or a box. MobileSAM
predicts a mask for the prompt. For example, a positive point can identify the building
or water body to outline in an aerial image. The caller supplies the model weights.

Add an encoder with `graph.add(new GPUImageSegmentAnything({stage: 'encode', ...props}))`.
Supply the original `grid` dimensions, the graph's WebGPU `device` and three row-major,
packed `float32` RGB bands in [0, 255]. Use identity scale and offset and represent
missing data with optional per-band `uint32` validity views. The encoder rounds RGB
samples to bytes with half ties upward. It uses Pillow-compatible bilinear resizing,
with a wider filter for downsampling and byte rounding after each axis. It scales the
longer side to the model canvas, retains at least one pixel per axis, applies SAM's RGB
normalization and pads the bottom and right with normalized zeros. The default canvas
produces a 64 × 64 × 256 embedding in row-major order with interleaved channels.

Add a separate contributor with `stage: 'decode'`, using the same original `grid` and
the GPU-written `embedding`. Pass the encoder's completeness word as
`inputStatus.complete` when chaining stages. The decoder takes at least one prompt.
Point coordinates are packed x,y pairs with one `uint32` label per point. Label 1
includes the point and label 0 excludes it. An optional box is four scalars in
left, top, right, bottom order. Coordinates use original image pixels with a top-left
origin, x right and y down. Points stay inside the image and box edges may touch its
bounds. The decoder uses no raster affine transform.

Use `getMobileSAMOutputSizes(grid, pointCount, hasBox, multimask, configuration)` to size
the exact packed scalar views. Use zero points and false for both flags to size the
encoder's embedding. Both stages require a one-row `uint32` completeness output.

| Stage | Output | Contract |
| --- | --- | --- |
| Encode | `output.embedding` | One float32 embedding vector per model patch, with interleaved channels. |
| Decode | `output.lowResolutionLogits` | Float32 mask logits on the native square, 256 × 256 by default. |
| Decode | `output.maskLogits` | Float32 logits resampled to the original image grid. |
| Decode | `output.iou` | One predicted IoU score per output mask, in model order. |
| Decode | `output.promptEmbedding` | Optional float32 rows for the IoU token, four mask tokens, then the prompt tokens. Point-only prompts include a padding token. |
| Both | `output.status.complete` | One means the stage produced a complete result. |

The logit outputs are mask-major, then row-major. The decoder interpolates logits to
the canvas, crops to the resized image and interpolates back to the original grid,
keeping float32 logits throughout. The default mode emits mask token 0. With
`multimask: true`, it emits tokens 1 through 3 in model order. To retain one mask,
select by predicted IoU and threshold its logits at zero.

Invalid RGB samples or a nonfinite encoder result produce NaN embedding values and
`complete = 0`. Invalid prompts, nonfinite embeddings or predictions, or an incomplete
input certificate produce NaN mask logits and scores and `complete = 0`. The optional
prompt embedding is valid when decoder inputs are valid. Update buffer contents such
as point coordinates and labels on replay. Rebuild for stage, model, grid size,
point count, box presence, multimask mode or view topology changes. Multiple decodes
can share the embedding. The caller owns all buffers and controls graph submission
and readback.

{/* lens:GPUImageSegmentAnything */}

## `GPUImageSegmentAnythingOperation`

Use this form in a `GPUGraph` with names for the same stage inputs, weight groups and
outputs. The operation declares the exact output lengths for the selected stage.
When supplying `inputStatus`, give `inputStatus.complete` a nonempty graph value name
for a one-row `uint32` view.

## `addPromptExtractionImageRecipe`

Use `addPromptExtractionImageRecipe` from `@luma-contributors/analysis/raster-analysis`
to encode a georeferenced RGB raster once for interactive prompt edits. Supply three
packed float32 RGB buffer bands in [0, 255] and caller-supplied MobileSAM encoder
weights. Import persistent views for `output.embedding` and `output.status.complete`.
Size the embedding with `getMobileSAMOutputSizes(grid, 0, false, false, configuration).embedding`
and supply a one-row uint32 completeness view.

Compile and submit the encoder graph once, then retain `result.outputs.cache` and
its buffers. The cache carries the captured source affine, grid and model configuration.
Reencode when RGB samples, source validity, encoder weights or model configuration
change. An invalid RGB sample invalidates the whole embedding. The source grid is
limited to 1,024 pixels per axis and 262,144 cells. MobileSAM model and device limits
also apply.

{/* lens:addPromptExtractionImageRecipe */}

## `addPromptExtractionRecipe`

Use `addPromptExtractionRecipe` from `@luma-contributors/analysis/raster-analysis`
to extract a mask and foreground polygons from positive and negative clicks, a drawn
box, or both. Pass the image recipe's cache directly in the encoder graph,
or import its embedding and completeness buffers into a separate decoder graph and
replace both cache views with the new graph's views. Order the encode submission
before any decode that consumes its cache. Use decoder weights from the same
checkpoint. For text-grounded extraction, use
[`addTinyCLIPPromptExtractionRecipe`](#addtinyclippromptextractionrecipe).

Pack the prompt with `getGPUPromptExtractionParameterValues(cache.grid, {points, box, threshold}, spatialContext)`.
Click coordinates are planar world XY in the raster CRS. Label 1 includes a point
and label 0 excludes it. The box uses `[minimumX, minimumY, maximumX, maximumY]`
in the same CRS. Use the same optional `spatialContext` for packing and declaration.
The default uses native planar coordinates.

The packer inverts the source affine in float64 and accounts for area-pixel centers.
Clicks use the image footprint with inclusive top and left edges and exclusive
bottom and right edges in raster coordinates. Coordinates between a first center and
its outer edge clamp to zero on that axis. The packer clips the transformed box to
the footprint before taking its raster-coordinate envelope. The overlap must have
positive area and the envelope must retain positive extent after decoder clipping
and float32 rounding.

Supply the packed uint32 words in `parameters`, with `pointCount` and `hasBox`
matching the prompt. The view has `2 + 3 * pointCount + (hasBox ? 4 : 0)` words,
including the final approximation flag. There must be at least one prompt. A decode
accepts up to 32 clicks and one box. Rewrite the same view to replay new coordinates,
labels or threshold. Rebuild the decoder graph when the prompt shape changes and
reuse the same image cache. A finite logit strictly above the threshold is foreground.
The threshold defaults to zero. The default uses one mask token. Set `multimask: true`
to take the highest predicted IoU among three masks, resolving ties in model order.

Supply independent caller-owned mask values and validity, polygon positions and
offsets, polygon class, area and source row columns, and one-row uint32 status views.
The mask uses the source grid's affine and row order. Value 0 with validity 1 is
background. Invalid cells carry value and validity 0. Mask `complete` certifies
that every cell is valid. The prompt stage's `approximation` word records clipping
to decoder coordinates or a box that requires an envelope because the affine mixes
axes. Supply `output.mask.status.approximation` to retain that word in a caller-owned
buffer.

Polygonization traces class 1 with four-connectivity and writes closed rings.
Areas use squared CRS units. Add `outputs.polygonLocalOrigin` to positions in float64
to recover world XY. The origin defaults to the source translation. Polygon
`complete` requires both a complete mask and enough capacity for every polygon.
Required counts report the full result. Capacity loss retains a prefix of whole
polygons and sets `overflow`. A valid empty detection has zero counts and
`complete = 1`. An invalid decode returns zero counts and `complete = 0`.

The caller owns the external buffers, graph compilation, submission and cleanup.
Use a distinct recipe `id` for each declaration in the same graph.

{/* lens:addPromptExtractionRecipe */}

## Weights and limits

Pass a named float32 tensor archive and its `MobileSAMCheckpointLayout` to
`prepareMobileSAMWeights(values, layout, configuration)`. The packer checks shapes
and finiteness, folds TinyViT batch normalization and packs projection matrices for
tiled multiplication. Upload each returned array to its own storage buffer and
pass the views keyed by group name. The
[offline checkpoint extractor](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/segment-anything/extract-mobile-sam.py)
reads the pinned archive with isolated Python and interprets its tensor metadata
as data. The checkpoint is caller-supplied.

The original image can have up to 1,024 pixels on each axis. The padded model canvas
is 16 to 1,024 pixels per side in multiples of 16. Each decode accepts up to 32 points
and one box for a single image. Construction checks the device's buffer, binding,
dispatch and workgroup limits and the command-node budget.

The [WebGPU spec](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/segment-anything/gpu-image-segment-anything.spec.ts)
compares the synthetic encoder and decoder with an independent NumPy reference.
Set `VITE_MOBILE_SAM_WEIGHTS` to the directory of extracted tensors and reference
activations to enable the optional checkpoint checks. Those checks cover a reduced
canvas, a default encoder window and standalone default-canvas decoding. The full
default encoder has declaration and resource coverage. The preview generates
illustrative weights. Supply real weights for real output.

## `GPUVideoSegmentAnything`

Use `GPUVideoSegmentAnything` from `@luma-contributors/analysis/raster-analysis` to
segment one prompted object and follow it through ordered RGB frames. The default
configuration is EfficientTAM-Ti 512 (`efficienttam_ti_512x512`). Decode the caller's
checkpoint into named float32 tensors in their original PyTorch shapes, then pass those
tensors to `prepareEfficientTAMWeights`. Upload each returned group to STORAGE and pass
the views keyed by group name.

Supply three packed planar RGB bands with calibrated float32 values in [0, 1], scale
one and offset zero. Optional per-band `uint32` validity views mark missing pixels.
Each input axis spans 1 to 1,024 pixels. The encoder stretches the frame to the square
model canvas with half-pixel bilinear sampling and applies ImageNet normalization.
The model canvas is 16 to 512 pixels per axis in multiples of 16. Input-grid output
uses the original row order and raster affine.

Use `getGPUVideoSegmentAnythingOutputSizes(grid, configuration)` to size the exact
packed outputs, `memory` and `memoryState` for forward submissions. Allocate the
memory bank and state as persistent STORAGE buffers and zero the three uint32 state
words before the first initialization. Omit `frameIndex` in forward mode.
Add a contributor with `graph.add(new GPUVideoSegmentAnything({stage: 'initialize', ...props}))`
to condition the stream. Supply up to 32 points and an optional box, a box alone, or a
binary `maskPrompt` on the square model canvas. Point coordinates are packed input-grid
x,y pairs with the upper-left origin. Label 1 includes a point and label 0 excludes it.
Box coordinates are left, top, right, bottom in input-grid pixels. A mask prompt uses
0 and 1 and is exclusive with points and a box.

Compile a `stage: 'track'` contributor with the same physical bank and state imported
into its graph. Omit prompts, update the frame buffers, and submit once per frame in
sequence. A successful initialization replaces the conditioning anchor and resets
history. Use separate state and bank buffers for independent objects or retained runs.
Stage, direction, dimensions, model configuration, prompt kind, point count and
view identities are fixed at construction.

The float32 bank stores one conditioning anchor and six recent spatial memories, then
one anchor pointer and fifteen recent object pointers. Each spatial slot is row-major
with interleaved channels. The state words hold anchor readiness, the recent-frame
count saturated at fifteen, and the rolling cursor modulo thirty.

| Output | Contract |
| --- | --- |
| `output.maskLogits` | Selected float32 mask logits on the input grid. Positive values indicate foreground. |
| `output.lowResolutionLogits` | Selected float32 logits at one-quarter of the model canvas resolution per axis. |
| `output.iou` | One float32 predicted mask IoU. A binary mask prompt returns one. |
| `output.objectScoreLogit` | One float32 presence logit. Positive values indicate presence. |
| `output.status.complete` | One uint32 word. One certifies the result and its memory update. |

With at most one sparse token before padding, the SAM decoder selects the highest
sigmoid IoU score from mask tokens one through three. Ties select the earliest token.
Two or more sparse tokens select token zero. The box contributes two tokens. A binary
mask prompt publishes ±10 logits on the model canvas before resampling. A complete
SAM prediction of occlusion publishes -1024 mask logits and adds a learned no-object
pointer to history. An invalid frame, prompt or memory state publishes NaN in all four
float outputs, clears `complete`, and preserves the bank and state.

Both directions use ordinary rotary memory attention. Pooled attention, multiple
conditioning anchors, correction of past frames, hole filling and stability fallback
remain outside the supported scope.
The [reduced WebGPU fixture](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/video-segment-anything/gpu-video-segment-anything.spec.ts)
exercises mask selection and memory replay with synthetic weights. Full-checkpoint
parity and complete default-frame resource measurements remain open.

### Reverse propagation

EfficientTAM supports forward and reverse propagation through `direction`. Its binary
initialization mask uses `maskPrompt`. SAM 2's decoder-bypass
[`inputMode: 'binary-mask'`](./segment-anything-2.md) is specific to SAM 2. Reserve
`inputMode` for an explicit initialization path if EfficientTAM adds another path.

Set `direction: 'reverse'` on both initialize and track. Use
`getGPUVideoSegmentAnythingOutputSizes(grid, configuration, 'reverse')` to size the
outputs and persistent views. The float32 bank uses the same layout in both
directions. Zero the four uint32 reverse state words before the first initialization
and let the contributor manage the header during tracking. It records readiness,
the saturated pointer count, the ring cursor and the last accepted frame index.

Bind `frameIndex` as a packed one-row uint32 STORAGE view and update it for each
submission. Initialize with a prompt at any uint32 index. Each subsequent track
must supply the last accepted index minus one, down to zero. For example, initialize
at 12 and submit 11, 10 and 9. If frame 10 is refused, retry 10 before sending 9.
A successful new prompt can restart at any uint32 index and discard prior history.

The reverse tracker refuses a borrowed header if the number of higher uint32 indices
above its last accepted frame cannot accommodate the minimum history implied by the
header. That minimum is the recent pointer count before saturation. At saturation,
it is the cursor for values 15–29 and the cursor plus 30 for values 0–14. Refusal
publishes NaN in all four float outputs, clears `complete` and preserves the bank
and state bytes.

Recent reverse age is the stored frame index minus the current frame index. Spatial
age one uses the first learned recent-frame embedding, and the anchor uses its own
embedding. Recent pointers follow the anchor pointer in nearest-first order.
Ti-512 applies no temporal embedding to pointer rows.

{/* lens:GPUVideoSegmentAnything */}

## `GPUVideoSegmentAnythingOperation`

Use `GPUVideoSegmentAnythingOperation` from `@luma-contributors/analysis/raster-analysis`
to initialize, track or reset one EfficientTAM stream in a GPU-only `GPUGraph`.
Compile a graph for each needed stage. Stage, direction, names, grid dimensions,
model configuration, prompt kind and point count are fixed at construction. To
replay a stage, update or rebind the input GPU vectors.

For `'initialize'` and `'track'`, declare the stage's inputs with `graph.addInput`.
Give `image` three `{values, validity?}` name maps in RGB order. The values are packed
float32 in [0, 1] and validity is optional uint32. Map the required groups from
`prepareEfficientTAMWeights` to graph value names in `weights`. Initialize with
`points: {count, coordinates, labels}` and/or `box`, or with a binary `maskPrompt`
on the model canvas. Track is prompt-free. All named values resolve to one packed chunk.
The model, prompt, grid and device limits above apply.

For reverse initialize and track, set `direction: 'reverse'`. Declare a one-row
packed uint32 vector with `graph.addInput` and pass its name as `frameIndex`.
Populate it with the frame index for each submission. Forward submissions omit
`frameIndex`.

Use `getGPUVideoSegmentAnythingOutputSizes(grid, configuration, direction)` to size
the state and outputs. Declare `memory` as a float32 vector and `memoryState` as a
uint32 vector with `graph.addState`. Use three state rows for forward mode and four
for reverse mode. Bind both caller-owned STORAGE vectors by name in
`compiled.run({inputs, state, outputTargets})`. Start with zeroed state words,
share the vectors across stages and submit frames in the selected order. A
`GPUGraphState` object belongs to the compiled graph that created it. One compiled
tracker can serve independent streams by rebinding each stream's state and any
output targets. Each writable binding needs a physical buffer separate from every
other named binding, including when two views occupy disjoint ranges.

Name `maskLogits`, `lowResolutionLogits`, `iou`, `objectScoreLogit` and
`status.complete` under `output`. A successful initialization replaces the anchor
and logically discards prior history. `complete = 1` certifies both the result and the
state update. A completed prediction of occlusion still advances history. A rejected
frame publishes NaN in all four floating outputs, sets `complete = 0` and preserves
the bank and state. Callers own the returned frame vectors.

The `'reset'` stage binds only `memoryState` and returns no frame outputs. Match
`direction` to the borrowed state. Forward reset clears three words, and reverse
reset clears all four, including the last accepted frame index. Omit `frameIndex`
in either reset mode. The bank retains its bytes. Tracking requires a new successful
initialization before reading history again.

```ts
import type {Device} from '@luma.gl/core';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import type {GPUVector} from '@luma.gl/graph/gpu-data';
import {GPUVideoSegmentAnythingOperation} from '@luma-contributors/analysis/raster-analysis';

async function resetEfficientTAM(device: Device, stateVector: GPUVector<'uint32'>) {
  const memoryState = 'efficienttam-memory-state';
  const graph = new GPUGraph();
  graph.addState(memoryState, gpuGraph.vector('uint32', {length: 3}));
  graph.add(new GPUVideoSegmentAnythingOperation({stage: 'reset', memoryState}));
  const compiled = graph.compile(device);
  try {
    await compiled.run({state: {[memoryState]: stateVector}});
  } finally {
    compiled.destroy();
  }
}
```

## `addInstanceSegmentationRecipe`

Use `addInstanceSegmentationRecipe(graph, props)` from
`@luma-contributors/analysis/raster-analysis` to delineate prompted instances across
overlapping RGB tiles. It encodes each tile with MobileSAM, decodes one mask per
declared prompt slot, deduplicates tile labels and polygonizes the common mosaic.

Supply an area-pixel `grid` with an affine, and place each tile at zero-based integer
`columnOffset` and `rowOffset` within the grid. Tile bands contain planar RGB in
[0, 255]. Use `prepareMobileSAMWeights` to pack the caller-supplied checkpoint.
Each explicit prompt may include positive or negative points, a box, or both.
`detections.boxes` takes packed `float32x4` rows in tile-local original pixels, in
left, top, right, bottom order. A supplied detector `status.count` selects the live
prefix. Count or required-count loss, `overflow`, `candidateOverflow` or an incomplete
`complete` certificate clears labeling completeness and leaves available rows usable.
The recipe refuses other defined detector status fields. Detector confidence stays with
the source rows. Polygon scores come from MobileSAM's IoU head.

Pack the replayable `maskLogitThreshold` and `intersectionOverUnionThreshold` with
`getGPUInstanceSegmentationParameterValues` into a float32 view of
`INSTANCE_SEGMENTATION_PARAMETER_LENGTH` words. Both comparisons are strict. The
logit cutoff accepts signed zero and finite normal float32 values. A raw subnormal
or nonfinite cutoff produces background and clears labeling completeness.
Subnormal model predictions are subject to WGSL floating-point precision. Reserve
a separate caller-owned `GPUParameterBuffer<'float32'>` of
`GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH` words for `polygonParameters`.
The recipe stages the static affine and optional `localOrigin` there.

A foreground cell claimed by multiple prompts on the same tile goes to the highest
predicted IoU, with ties going to the earlier prompt slot. Mask IoU is measured over
the observed tile overlap. Each merged component uses its minimum flat prompt row
as its ID and its highest owning-prompt score as its score. The common raster uses
this score and then the smaller ID to resolve claims. Polygonization joins cells
across tile seams by shared edges. Disconnected parts of one ID receive separate
polygon rows.

| Output | Contract |
| --- | --- |
| `labels` | One uint32 ID per common-grid cell in affine row order. Background is `0xffffffff`. |
| `polygons` | Compact XY positions, offsets, component IDs in `polygonClassValue`, areas, first occupied mosaic cells in `sourceFeatureRows` and scores. |
| `lineage` | One row per declared prompt slot. Columns hold the instance ID, raw score, validity and tile ownership. |
| `status` | Labeling, deduplication and aggregate completeness. Polygonization has its own compact status in `polygons.status`. |

Lineage rows follow tile order, explicit prompts first and detector rows second.
Use `promptTileOffsets` and `callerPromptCounts` to recover the source tile and row.
A prompt that owns tile cells keeps its root ID with `ownership = 1`. A fully
suppressed nonempty mask links to the mosaic root covering the most cells of that
mask, with ties going to the smaller root. Its ownership is zero. A linked ID has
`validity = 1`. Inactive, failed and empty slots have missing IDs. Every successful
decode retains its raw score, including empty masks. Inactive and failed slots
carry NaN scores. Lineage can retain tile evidence when a component loses its
mosaic cells or polygon capacity drops its geometry. Join retained polygons to
lineage using `polygonClassValue`.

Read the compact geometry and scores through their retained counts, including
the terminal entries in the ring and polygon offsets. Add `result.localOrigin`
to stored positions to recover native XY. Areas are in squared CRS units.
`result.status.stages` includes labeling, deduplication, polygonization and the
aggregate certificate. Any stage loss clears the aggregate certificate while
available rows remain usable. Use separate buffers for labeling's `invalidCount`
and `complete`, and separate or disjoint aligned writable ranges for the lineage
columns. Stage certificates that are only read together may share a buffer.

The reference-tier path allows one to four tiles, up to eight declared prompt slots
including inactive detector capacity, and up to 262,144 common-grid cells. The
`pairCapacity` defaults to the number of unordered prompt pairs. The
`maximumIterations` budget defaults to 16 and accepts 1 to 64 GPU-gated rounds.
Construction also checks the inherited MobileSAM grid and device limits and the
graph command budget. Rebuild on tile placement, model or view shape, grid affine
or capacity changes. Destroy the compiled graph before destroying its imported
buffers. Graph-owned scratch views follow the compiled graph's lifetime.

{/* lens:addInstanceSegmentationRecipe */}

## `GPUTinyCLIPEncoder`

Use `GPUTinyCLIPEncoder` from `@luma-contributors/analysis/raster-analysis` to
encode a query or one RGB crop into a common vector space. Supply float32
weights, embeddings and normalization vectors from the same model. The
ViT-8M/16 Text-3M shape fits within these bounds. Weight loading, checkpoint
parity, crop preparation, training and performance qualification remain open.

For text, construct `TinyCLIPTokenizer` with explicit byte-alphabet pieces,
ranked merge pairs and distinct beginning, end and padding IDs. Word-final
pieces carry `</w>`. The tokenizer lowercases NFC Unicode text and splits
words, individual numeric characters, contractions and punctuation. It accepts
up to 1,024 UTF-16 code units. Perform checkpoint-specific text repair or HTML
decoding before tokenization. Missing pieces in the retained prefix throw.
Truncation retains the end token and sets `truncated` on the host. Bind the
returned `tokenIds` and `endTokenPosition` as packed uint32 views. The text
tower masks future keys and pools the supplied end position. Tokens after
that position are padding.

For imagery, supply one normalized planar `[3, imageSize, imageSize]` RGB
crop. The image tower projects nonoverlapping patches without bias, prepends
a class token, adds position embeddings and applies input LayerNorm. It
pools the class row. Both towers run pre-norm residual transformer blocks
with GELU feed-forward layers. The pooled row passes through terminal
LayerNorm and a bias-free projection. Use token-major position rows,
`[out, in]` block matrices and a `[modelWidth, embeddingWidth]` final projection.

| Shape | Supported range |
| --- | --- |
| Text context, including beginning and end tokens | 2–77 positions |
| Vocabulary | 2–49,408 rows for the encoder and 3–49,408 for the tokenizer |
| Square image size, patch size and patch count | 1–224 pixels, 1–32 pixels and 1–196 patches, plus a class row |
| `modelWidth`, `headCount` and `hiddenWidth` | 1–512, 1–16 and 1–2,048 |
| `embeddingWidth` and transformer block count | 1–512 and 1–12 |

`patchSize` divides `imageSize` and `headCount` divides `modelWidth`. The
ViT-8M/16 Text-3M shape uses a 224-pixel crop, 16-pixel patches, model width 256,
four heads, hidden width 1,024, ten image and three text blocks, text context
77, vocabulary 49,408 and embedding width 512. Its LayerNorm epsilon is
1e-5. For finite anchor subtraction, keep LayerNorm inputs including residual
sums within `TINYCLIP_LIMITS.maximumLayerNormOperandMagnitude`, approximately
1.70e38. The GELU negative tail is subject to device subnormal handling.

Read `pooledEmbedding` for the projected row and `embedding` for the unit
vector. Both are packed float32 views of `embeddingWidth` rows. Invalid
live tokens, nonfinite execution results or a zero projected norm clear
`status.complete` and leave a zero unit-vector output. Treat the projected
row as diagnostic when completeness is zero. Update tokens or crop
values, weights and epsilon on replay within the declared shape.

{/* lens:GPUTinyCLIPEncoder */}

{/* parameters: GPUTinyCLIPEncoder generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTinyCLIPEncoder` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTinyCLIPEncoder`.

- Packer: `getGPUNeuralLayerNormParameterValues(epsilon?)`, writes the `float32` parameter view.
  - Import `getGPUNeuralLayerNormParameterValues` from `@luma-contributors/analysis/analysis-core`.
  - Input port: `parameters`.
  - `epsilon` (`unknown`)

{/* /parameters */}

## `GPUTinyCLIPDetectionSelection`

Supply a normalized text embedding and its `status.complete`, a packed
`[capacity, embeddingWidth]` matrix of normalized crop vectors, one uint32
`imageComplete` certificate and one caller `objectIds` value per detector
slot. `0xffffffff` marks an invalid identity. Use an embedding width of
1–512 and reserve capacity for 1–8 detector rows. If supplied, `detections.status.count`
sets the live prefix, which may be empty. Supply original tile-pixel boxes
in left, top, right, bottom order. With detector `queryIds`, provide the
original boxes as a separate row-aligned `pixelBoxes` view beside the
world envelopes in `boxes`. Hand-supplied records without `queryIds` may
put their tile-pixel boxes directly in `boxes`.

The cutoff lies in [-1, 1] and inclusively compares the published float32
dot product, clamped to that interval. It is applied before temperature
or softmax. At a cutoff of 1, a dot product rounded to 0.99999994 is excluded
even when both input vectors have the same components. Inactive or invalid
rows have NaN scores. An invalid cutoff prevents matches and clears
completeness. Invalid live crop or query records, missing identities and any supplied
detector loss, including a nonzero `invalidCount`, clear selection completeness. Available matches
remain in the compact prefix when other rows are incomplete.

Read `boxes`, `objectRows` and `objectIds` over `[0, status.count)`.
The compact order is ascending source detector row. `requiredCount` equals
`count` and `overflow` is zero because output capacity covers all detector
slots. A valid empty result has `complete = 1`. Read dense `scores` by
source row even if a candidate has no selected mask.

{/* lens:GPUTinyCLIPDetectionSelection */}

{/* parameters: GPUTinyCLIPDetectionSelection generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTinyCLIPDetectionSelection` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTinyCLIPDetectionSelection`.

- Packer: `getGPUTinyCLIPSelectionParameterValues(minimumSimilarity)`, writes the `float32` parameter view.
  - Input port: `parameters`.
  - `minimumSimilarity` (`number`)

{/* /parameters */}

## `addTinyCLIPPromptExtractionRecipe`

Use `addTinyCLIPPromptExtractionRecipe(graph, {...instanceProps, grounding})`
from `@luma-contributors/analysis/raster-analysis` to filter caller-supplied
detector boxes before MobileSAM decodes them. Pass one grounding entry or
`undefined` per tile. Each entry supplies a text vector, row-aligned crop
vectors and certificates, identities, a cutoff and selection destinations.
For crop row `i`, bind the encoder's unit vector and `complete` word to
subviews at that row in the packed crop and certificate arrays. Allocate the
projected rows separately. Declare encoders before the recipe in the command
graph or import their persisted results from an earlier submission.

On grounded tiles, request `output.pixelBoxes` from RF-DETR or D-FINE and pass
the row-aligned `boxes`, `pixelBoxes`, `queryIds` and full detector `status` as
`detections`. The pixel view uses the original tile edges before the world-envelope
transform or any point-grid shift. A rotated or sheared world envelope loses
corner correspondence. For a tile whose grounding entry is `undefined`, the
recipe uses `pixelBoxes` from the same detector record and forwards `count`,
`requiredCount`, `overflow` and `complete` to the instance recipe. It also
forwards `candidateOverflow` when present. The detector's `complete` already
accounts for `invalidCount`. For caller-supplied tile-local boxes, supply them
directly as `detections.boxes`.

The recipe preserves the source area-pixel grid and its affine. It inherits
the one-to-four tile limit, eight total explicit prompt and detector capacity
slots, 262,144 common-grid cells, 1–64 deduplication rounds and MobileSAM
model and device limits. Allocate selection and segmentation destinations
disjointly from each other and from their inputs. Keep selection views on
buffers distinct from `polygonParameters`. One grounded tile can reserve
at most eight detector rows, and inactive rows count toward its capacity.

Read the original object ID in `result.outputs.selections[tile].objectIds`.
Selected compact row `j` on tile `t` maps to lineage slot
`promptTileOffsets[t] + callerPromptCounts[t] + j`. Check lineage validity
and `instanceIds` for the resulting merged root, and read the selection
and segmentation stages for loss. The recipe uses supplied detections
and weights. Released-model accuracy and open-vocabulary candidate
generation remain open.

{/* lens:addTinyCLIPPromptExtractionRecipe */}
