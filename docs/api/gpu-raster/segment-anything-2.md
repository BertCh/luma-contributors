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
