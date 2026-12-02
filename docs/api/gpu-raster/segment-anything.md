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
