# SAM 2.1 promptable image segmentation

## `GPUImageSegmentAnything2`

Use `GPUImageSegmentAnything2` from `@luma-contributors/analysis/raster-analysis` to encode an RGB
image once and reuse the encoder features with point, box or prior-mask prompts. The contributor
implements image-mode SAM 2.1 Hiera-Tiny. The caller supplies the checkpoint.

Add the encode stage with `graph.add(new GPUImageSegmentAnything2({stage: 'encode', ...props}))`.
Supply the graph's WebGPU `device`, the original `grid` dimensions and three packed planar
`float32` bands in red, green and blue order. Supply calibrated values in [0, 255] with scale 1
and offset 0. Use optional `uint32` validity, where zero marks missing samples.
A separable antialiased triangle filter resamples the original image to a 1024 × 1024 square,
then ImageNet means and standard deviations normalize the RGB channels. The Hiera trunk uses
12 blocks. Its feature pyramid produces one embedding with a learned no-memory vector and
two projected high-resolution maps.

The default `embeddingMode: 'image'` includes the learned no-memory vector. Set
`embeddingMode: 'video'` for the raw embedding consumed by
[`GPUVideoSegmentAnything2`](#gpuvideosegmentanything2). Both modes publish the two skip
maps and the encoder completeness word.

Add a decode stage with the same original dimensions and pass the entire encode output as
`features`, including `status.complete`. Supply at least one prompt. Points have packed
`float32` x,y coordinates, with `uint32` labels 0 for background and 1 for foreground. A box
contains left, top, right and bottom, with positive area. Coordinates start at the top left,
with x right and y down, and use original image pixels. Points must be inside the grid.
The box's right and bottom edges may touch the grid boundary. Use the original raster row
order for inputs and outputs. A prior mask is a packed, row-major 256 × 256 `float32` logit
plane, such as one plane from a previous `lowResolutionLogits` result.

Call `getSAM2OutputSizes(grid, multimask)` for the exact scalar view lengths. All stages use
caller-owned buffers.

| Stage | Output | Contract |
| --- | --- | --- |
| Encode | `output.embedding` | 64 × 64 pixels with 256 interleaved channels per pixel. |
| Encode | `output.highResolutionFeatures` | 256 × 256 × 32 and 128 × 128 × 64, in that order, with interleaved channels. |
| Decode | `output.lowResolutionLogits` | One 256 × 256 plane per mask, clamped to [-32, 32]. |
| Decode | `output.maskLogits` | One plane per mask, in original grid order, resized from the raw native logits by half-pixel bilinear interpolation. |
| Decode | `output.iou` | One predicted intersection-over-union score per mask, in mask order. |
| Decode | `output.objectScoreLogit` | One raw score logit. Its sign does not gate image masks. |
| Both | `output.status.complete` | One `uint32` word that certifies all stage outputs. |

`multimask` defaults to true and publishes mask tokens 1–3 in model order. Set it to false
for a single mask, normally token zero. In single-mask mode, `dynamicMultimask` defaults
to true. If token zero has stability below 0.98, the decoder picks the highest-IoU token
among 1–3, breaking ties in token order. Stability divides the count of native logits
above +0.05 by the count above −0.05. An empty denominator is stable.

Use `getSAM2WeightLayout('encode' | 'decode')` to inspect the packed group lengths and tensor
descriptors. `prepareSAM2Weights(tensors, stage?)` accepts materialized float32 tensors in Meta
state-dictionary names and shapes. It transposes ordinary affine and convolution tensors
and preserves the IOHW order of transposed-convolution weights. Upload the returned groups
as packed storage views under their group names. Obtain weights separately, for example from
the [Apache-2.0 SAM 2.1 Hiera-Tiny checkpoint](https://huggingface.co/facebook/sam2.1-hiera-tiny).

Every submission checks the packed weights for finiteness. Encode also checks calibrated RGB,
attention certificates and output features. Decode checks the incoming certificate, feature maps,
prompt coordinates and labels, projected queries and keys, and predictions. Failed checks write
`complete = 0` and publish NaNs in the stage's floating outputs. Query and key magnitudes must
be at most 10¹⁸. The scaled float32 dot products then fit the fixed decoder head width.

Each original grid axis supports 1–4,096 pixels subject to storage, binding and dispatch
limits. Each decode takes one image and prompt set with up to 64 points, one box and one prior
mask. Buffer contents can change on replay. Rebuild after changing the stage, device, dimensions,
point count, prompt presence, output mode, coordinate model or view topology. Video memory,
batched prompts, thresholding and connected-component mask cleanup are outside the image API.

{/* lens:GPUImageSegmentAnything2 */}

## `GPUImageSegmentAnything2Operation`

Use this form with `GPUGraph`. Supply logical value names for the packed weight groups, stage
inputs and outputs. For encoding, give each RGB band a `values` name and, where present, a
`validity` name. Give the decoder the same four logical feature views that the encoder writes,
including the completeness word. Each input resolves to a single packed chunk. The operation
declares the same output lengths and formats as the command contributor.

On `stage: 'encode'`, the operation also accepts `embeddingMode: 'image' | 'video'` and
forwards it to the command contributor.

## `GPUVideoSegmentAnything2`

Use `GPUVideoSegmentAnything2` from `@luma-contributors/analysis/raster-analysis` to
prompt one object and propagate its mask through consecutive frames. Encode each RGB
frame with `GPUImageSegmentAnything2({stage: 'encode', embeddingMode: 'video', ...props})`
and bind its entire output as `features`. The raw 64 × 64 × 256 embedding travels with
the 256 × 256 × 32 and 128 × 128 × 64 decoder skip maps and the encoder certificate.
Decoder initialization adds the learned no-memory vector before decoding.

Use `getSAM2VideoMemorySizes(memoryCapacity)` to allocate the imported, caller-owned
`memory` and `memoryState` buffers. Keep them together and serialize submissions that
use the bank on the construction device. Each contiguous `float32` slot holds 4,096
pixel-major rows with 64 channels each, followed by a 256-channel pointer. Initialize
the `uint32` header `[count, lastFrameIndex, objectId]` with count zero. Use the same
grid, checkpoint, bank capacity and declared clip length throughout a sequence. Use
distinct contributor IDs if declaring multiple producers in one graph.

Pack `parameters` as the three `uint32` words `[frameIndex, objectId, totalVideoFrames]`.
SAM 2 tracks forward only. [EfficientTAM](./segment-anything.md#reverse-propagation)
supports reverse propagation. Reserve `direction` for a future SAM 2 propagation
option. SAM 2's `inputMode: 'binary-mask'` initializes memory directly from a supplied
mask.

Frame indices range from 0 to `0xffffffff` and cannot wrap. Object IDs range from 0 to
`0xfffffffe`. Zero `totalVideoFrames` denotes an unknown length.

- `stage: 'initialize'` with `inputMode: 'decoder'` (the default) requires points, a box
  or a dense `maskPrompt` containing 256 × 256 prior logits. Points and boxes use the
  image API's zero-based source-pixel coordinates. To initialize from a supplied binary
  mask, choose `inputMode: 'binary-mask'` and bind `binaryMask`. Either route writes slot
  zero on success and starts a sequence at any frame and object ID. Only the committed
  prefix participates in attention. Older bytes may remain beyond that prefix.
- `stage: 'track'` takes the next consecutive frame index of the committed object.
  Omit all prompt inputs. A positive `totalVideoFrames` limits the number of commits
  including the initial frame, regardless of its index. A clip length of one permits
  only the initial frame. A bank of seven permits one initial frame and up to six tracking frames.
  A bank at capacity refuses the next consecutive frame and has no eviction.

To discard a sequence without processing a frame, set the count in `memoryState` to zero
after pending bank submissions complete. Tracking resumes after successful initialization.

Allocate the four floating outputs with `getSAM2OutputSizes(grid, false)`.

| Output | Contract |
| --- | --- |
| `lowResolutionLogits` | One unclamped 256 × 256 native plane. |
| `maskLogits` | One unclamped source-grid plane, bilinearly resized from the native logits. |
| `iou` | One predicted mask IoU after sigmoid in decoder mode, or the constant placeholder `1` in binary-mask mode. |
| `objectScoreLogit` | In decoder mode, a nonpositive score denotes occlusion and produces −1024 mask logits. In binary-mask mode, a nonempty mask gives +10 and an empty mask gives −10. |
| `status.complete` | One `uint32` word. One certifies the finite outputs and one committed frame. |
| `status.overflow` | One `uint32` flag for a consecutive frame of the committed object when the bank is full, including when the clip length is also exhausted. |
| `status.inputIncomplete` | One `uint32` flag when the encoder certificate differs from one. |

A refused frame sets `complete = 0`, publishes NaN to all four floating outputs and
preserves every byte of the bank and header. This includes a refused prompt over an
existing sequence and a frame that would exceed the clip length. Retry the same frame
after correcting the cause.

In decoder mode, a box or multiple points use mask zero when its stability at thresholds
±0.05 is at least 0.98. Otherwise the highest-IoU token among 1–3 supplies the mask and
its IoU, with token zero retained for the pointer. With zero or one point and no box,
both use the highest-IoU token among 1–3. Ties go to the earliest token. An occlusion
uses a learned no-object pointer and a learned spatial occlusion embedding. The memory
encoder combines raw current features with selected logits resized to the model canvas.
Points and boxes use logits binarized at zero after resize, then scaled to ±10. Dense-only
prompts and propagation use sigmoid probabilities scaled by 20 and shifted by −10.

Four pre-norm attention layers use two-axis rotary position on image rows, spatial and
age position on spatial memory keys, and temporal position without rotary position on
pointer keys. Pointer age uses `min(totalVideoFrames, 16) - 1` as the divisor for clips
with more than one frame. One-frame clips have no past pointer. Unknown-length clips
use the trained 16-frame horizon.

Use `getSAM2VideoWeightLayout(stage)` for packed tensor shapes and offsets and
`prepareSAM2VideoWeights(checkpoint, stage)` to pack caller-supplied float32 tensors.
Both helpers use `initialize` and `track`. Omit the stage from the packer to pack both.
Use `prepareSAM2Weights(checkpoint, 'encode')` for encoder weights.

Each original grid axis supports 1–4,096 pixels subject to device binding and allocation
limits. The model canvas is fixed at 1024 × 1024, and a sparse prompt can supply up to
64 points. Construction checks storage bindings, weighted attention summaries, workgroup
storage and the command-node budget. Predictor mask cleanup, bfloat16 bank storage,
reverse propagation, trained-checkpoint parity and native-resolution memory and timing
remain open. The API covers inference.

Model references include the [SAM 2 paper](https://arxiv.org/abs/2408.00714), the
[Hiera-Tiny configuration](https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/configs/sam2.1/sam2.1_hiera_t.yaml),
the [memory attention](https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/modeling/memory_attention.py)
and [memory encoder](https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/modeling/memory_encoder.py).

### Initialize a video bank with a binary mask

Construct `GPUVideoSegmentAnything2` with `stage: 'initialize'` and
`inputMode: 'binary-mask'`. Bind `binaryMask` as a packed `GraphDataView<'uint32'>`
with `STORAGE` usage and exactly 1,048,576 words. Supply one row-major 1024 × 1024
plane of zero and one. Place it on the model canvas using the same square stretch
as the frame encoder. Omit `points`, `box` and `maskPrompt`. Supply the same raw
video embedding, decoder skip maps and encoder certificate as in decoder mode.

Use `getSAM2VideoWeightLayout('initialize', 'binary-mask')` and
`prepareSAM2VideoWeights(checkpoint, 'initialize', 'binary-mask')` for this route.
The layout includes the 17-word `mask_downsample` group with tensors
`mask_downsample.weight` of shape `[1, 1, 4, 4]` and `mask_downsample.bias` of shape
`[1]`. The pointer decoder uses the raw embedding, so the binary initializer layout
omits `no_mem_embed`. Pass `undefined` for the packer's stage to pack the binary
initializer and ordinary tracking together. The caller owns the weights and storage views.

The bypass maps foreground to +10 and background to −10 on the model canvas, then
publishes one 256 × 256 native plane using half-pixel antialiased bilinear reduction
by four. `maskLogits` resizes that native plane to the source grid by half-pixel
bilinear interpolation. `iou` is a placeholder equal to one. Any supplied foreground
pixel sets `objectScoreLogit` to +10. An empty mask sets it to −10 and adds the learned
spatial no-object embedding on commit.

For spatial memory, the initializer bilinearly reconstructs the published native
logits on the model canvas. The memory encoder takes +10 where those logits are
strictly positive and −10 elsewhere, together with the raw image embedding. An
isolated foreground pixel can vanish during reconstruction while still reporting
object presence. [Predictor preflight](https://github.com/facebookresearch/sam2/blob/main/sam2/sam2_video_predictor.py#L467-L488) · [Predictor defaults](https://github.com/facebookresearch/sam2/blob/main/sam2/build_sam.py#L112-L123)

The pointer path applies the learned stride-four `mask_downsample` convolution to
the zero and one samples. It uses that dense prompt and the raw frame features in
the decoder, then projects mask token zero. The learned no-object pointer is used if
the decoder's object score is nonpositive or if the supplied mask is empty. The
binary certificate checks the decoder's pointer path. The conditions for a commit
also include finite values in all bound weight groups. The next `track` submission
uses the committed spatial memory and pointer through forward memory attention.
Omit the binary initialization fields on `track`. [SAM 2 mask and pointer semantics](https://github.com/facebookresearch/sam2/blob/main/sam2/modeling/sam2_base.py#L390-L430)

The GPU checks the supplied mask on each submission. Any word above one refuses the
frame, sets `complete` to zero, publishes NaN to all four floating outputs and leaves
every bank and header word intact. Initialization writes zero to `overflow`.
`inputIncomplete` reports whether the encoder certificate differs from one.

{/* lens:GPUVideoSegmentAnything2 */}

{/* parameters: GPUVideoSegmentAnything2 generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVideoSegmentAnything2` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVideoSegmentAnything2`.

- Packer: `getSAM2VideoFrameParameterValues(frameIndex, objectId, totalVideoFrames?)`, writes 3 `uint32` values.
  - Input port: `parameters`.
  - `frameIndex` (`number`)
  - `objectId` (`number`)
  - `totalVideoFrames` (`unknown`)

{/* /parameters */}
