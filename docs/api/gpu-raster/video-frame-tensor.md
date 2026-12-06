# Video frame tensors

Prepare model tensors and source-coordinate transforms from video or replay frames.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUVideoFrameTensor`

Plan dimensions with `getGPUVideoFrameTensorPlan([sourceWidth, sourceHeight], settings)`. Allocate a
tensor of `plan.tensorWordCount` scalar words, a uint32 validity view of width × height and a
one-word uint32 completeness view. Use `float32` for float32 outputs or `uint32` for binary16, with
two consecutive values per word and the first value in the low half. The unused high half of an
odd-sized tensor is zero. Add the contributor with `graph.add(new GPUVideoFrameTensor({...settings,
device, source, output}))`.

For a reusable texture, use `source: {kind: 'texture', view}`. Allocate the texture with
`Texture.SAMPLE | Texture.COPY_DST | Texture.RENDER` for WebGPU external copies. Acquire each
decoded frame in the caller and call `texture.copyExternalImage({image: frame, width, height,
colorSpace: 'srgb'})` before encoding. For an opaque frame, use `graph.importExternalTexture({id,
width, height})` and `source: {kind: 'external', texture: handle}`. Acquire with
`device.createExternalTexture({source: frame, colorSpace: 'srgb'})`, pass
`externalTextures[handle.id] = {texture, frameId}` into the encoding, and submit while the source is
live. The contributor samples the opaque input in a graph render pass into a reusable `rgba16float`
attachment. Both source routes then use the same compute passes. The opaque route adds one
full-frame attachment at eight bytes per pixel and stores straight RGBA as binary16 before
filtering. An external source accepts optional `alphaMode: 'straight' | 'premultiplied'`, defaulting
to `'straight'`. Set it to `'premultiplied'` when the binding returns premultiplied RGB so the
render pass can recover straight colour. Supply straight alpha in a copied or uploaded texture
for the SmolVLM profile. The graph
requires a fresh wrapper and a strictly increasing encoding frame ID. Media ownership, presentation,
and decoder or camera scheduling belong to the caller. The source may be a WebCodecs `VideoFrame` or
an `HTMLVideoElement` on either path.

For a Chromium WebCodecs `VideoFrame` whose external binding returns premultiplied RGB, use:

```ts
import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';

declare const device: Device;
declare const graph: GPUCommandGraph;
declare const frame: VideoFrame;
declare const frameId: number;

const {displayWidth: width, displayHeight: height} = frame;
const handle = graph.importExternalTexture({id: 'camera-frame', width, height});
const source = {kind: 'external', texture: handle, alphaMode: 'premultiplied'} as const;
const texture = device.createExternalTexture({source: frame, colorSpace: 'srgb'});
const externalTextures = {[handle.id]: {texture, frameId}};
```

Pass `source` to the tensor contributor and `externalTextures` when encoding the graph.

| Preset | Grid and resize | Default normalization |
| --- | --- | --- |
| `custom` | Source size, half-pixel bilinear stretch | Unit RGB |
| `moge-2` | Prepared encoder tensor, aspect-derived 14-pixel patch grid with 3,600-token default, antialiased bilinear | ImageNet RGB |
| `moge-2-raw` | Native `GPUImageGeometryEstimate` input grid, longest edge at most 1024, antialiased bilinear | Unit RGB |
| `depth-anything-v2` | 518 short-edge lower bound, round axes to multiples of 14, replicated-edge OpenCV-style cubic | ImageNet RGB |
| `sam` | 1024 longest edge with right and bottom padding, antialiased byte bilinear | ImageNet RGB |
| `sam-2` | 1024 square, antialiased float bilinear | ImageNet RGB |
| `efficienttam` | 512 square, antialiased float bilinear matching the upstream checkpoint image transform | ImageNet RGB |
| `efficienttam-live` | 512 square, half-pixel float bilinear matching this repository's live sampler | ImageNet RGB |
| `rf-detr` | 384 square, half-pixel float bilinear without antialiasing | ImageNet RGB |
| `dinov2-classification` | Classification evaluation defaults, 256 short-edge resize and 224 center crop with antialiased byte cubic | ImageNet RGB |
| `tinyclip` | 224 short-edge resize and center crop with antialiased byte cubic | OpenAI CLIP RGB |
| `florence-2` | 768×768 stretch with antialiased byte bicubic and no centre crop | ImageNet RGB |
| `smolvlm-single-view` | 512 square single view with antialiased byte Lanczos-3 resize of premultiplied RGBA, then white compositing | Mean and deviation 0.5 per channel |

`smolvlm-single-view` defaults to one stretch with image splitting and the initial longest-edge
resize disabled. Set `smolvlmInitialResize: true` to add the checkpoint's 2,048-pixel long-edge
byte resize before the final stretch. This option requires the full source, the
`smolvlm-single-view` preset and `resizeMode: 'stretch'`. The plan reports `initialResizeSize`.
The short edge is scaled proportionally, truncated and rounded up to an even pixel count, with
a minimum of one. The published affine still maps back to the original source.
Use [`GPUSmolVLMFrameTiles`](#gpusmolvlmframetiles) for the 256M
checkpoint's default split-image preprocessing. A 1024×512 source first resizes to 2048×1024 and
produces eight local tiles and one global image. Pass `tensorSize` to select a fixed consumer grid,
such as 512 square for RF-DETR Small.
`sourceCrop` selects an integer subrectangle and constrains filter taps. `resizeMode` selects
stretch, letterbox or center crop. The latter retains crop coordinates from the resized grid.
Overrides for filter, antialiasing, channel statistics and fill apply independently. The byte
profiles round to RGB bytes between the separable passes.

### Prepared versus raw image inputs

- For `GPUFlorence2` encode, use `florence-2`, `imageSize: 768`, and pass the video output's float32 NCHW tensor, validity and `status.complete` as `image`. For `GPUSmolVLM`, use `smolvlm-single-view` and pass the same three views as one entry in `tiles`. Set `smolvlmInitialResize: true` to match the pinned checkpoint's preprocessing with image splitting disabled. The default model expects each tile to be float32 NCHW at 512×512. Both consumers check completeness and reject an image with any invalid pixel. Their prepared input paths skip resizing and normalization.
- `GPURasterMonocularDepth`, `GPUImageGeometryEstimate`, and `GPUImageDenseFeatures` currently take raw planar RGB in [0, 1] and run their own model preprocessing. Use `moge-2-raw` for native MoGe-2. For the others, use `custom` with unit RGB and a grid accepted by the consumer. `GPUImageSegmentAnything2` takes planar RGB bands in [0, 255] and runs its own preprocessing. For raw byte-valued bands, use `custom` with standard deviations of 1/255 and zero means.

For the native MoGe-2 contributor, use `moge-2-raw` with its default NCHW float32 layout and unit
RGB, then pass its output grid and three planar band views to `GPUImageGeometryEstimate`. The preset
preserves in-limit source dimensions and proportionally shrinks larger sources to a longest edge of
1024. The native contributor checks RGB in [0, 1] and applies checkpoint normalization in its own
patch kernel. The `moge-2` profile is for prepared encoder tensors. Existing raster contributors
that normalize their own RGB bands can also use the custom profile, identity normalization, NCHW,
and float32. Select a grid that meets each consumer's limits. Create three planar views over the
tensor buffer at byte offsets 0, `width * height * 4`, and `width * height * 8`. Use the same
validity view for each band. For MobileSAM's calibrated RGB inputs in [0, 255], use standard
deviations of 1/255 and zero means.

For full-frame DINOv2 dense matching on a 1280×720 source, use `{preset: 'custom', tensorSize: [448,
252], antialias: true, layout: 'NCHW', dtype: 'float32'}`. The 16:9 grid fits the dense-feature
consumer's default 512-axis maximum and yields 32×18 patches at 14 pixels per patch. Use
`GPUImageDenseFeatures` with this grid, a DINOv2 model such as
`IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL`, and the unit RGB bands above. Retain the video
tensor's transform `[20/7, 20/7, 0, 0]` in the frame identity when mapping dense features or
correspondences back to source coordinates. `dinov2-classification` selects the classification
center crop for callers that need that transform.

An optional parameter view holds seven float32 values written by
`getGPUVideoFrameTensorParameterValues`. These are RGB mean, RGB standard deviation and normalized
fill, in that order. Mean magnitudes are bounded by `MAXIMUM_VIDEO_FRAME_ABSOLUTE_MEAN` (65,504).
Each standard deviation is at least `MINIMUM_VIDEO_FRAME_STANDARD_DEVIATION` (2⁻¹⁶). An optional
two-word uint32 `cropOrigin` view supplies the current source left and top. Its extent stays fixed
at `sourceCrop.width` and `sourceCrop.height`, so a tracker can move the crop by updating the view
before encoding. Without the view, the contributor uses the origin from `sourceCrop`. Out-of-bounds
crops and invalid normalization clear the tensor, validity and completeness. Padding on a valid
submission writes the fill with validity zero.

`getFrameIdentity(stamp)` returns the immutable host record for a fixed crop. Use
`getFrameIdentity(stamp, [left, top])` with a replay crop view, passing the submitted origin. Host
identity and GPU packing use the shared camera stamp. Use safe `number` integers or exact `bigint`
values within the unsigned 64-bit frame index and signed 64-bit microsecond timestamp ranges. To
publish identity on GPU, write the four words from `getGPUVideoFrameStampWords` into `frameStamp`
before encoding and supply a 20-word `output.frameIdentity`. The GPU record contains low/high words
for index and signed timestamp, source and tensor dimensions, the requested crop rectangle, the
content rectangle, and float32 affine words. Each affine offset is rounded to float32 after
combining it with the crop origin. An invalid crop writes zeros to the four affine words.
Invalid normalization still records a valid crop geometry. For a tensor point in edge coordinates,
multiply by the returned axis scale and add the offset. For a center index, first add 0.5 and
subtract 0.5 after the affine. Clip boxes or masks to the content rectangle before mapping when
padding is present. Use `getGPUVideoFrameTensorIntrinsics` to map source pinhole calibration
onto the tensor grid. It accepts the `{fx, fy, cx, cy}` object or the camera-rig
`[fx, fy, cx, cy]` tuple and returns an object with integer-centre calibration.

{/* parameters: GPUVideoFrameTensor generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUVideoFrameTensor` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUVideoFrameTensor`.

- Packer: `getGPUVideoFrameTensorParameterValues(settings?, id?)`, writes the `float32` parameter view.
  - `id` (`string`)

Parameter-buffer settings packed by `getGPUVideoFrameTensorParameterValues`:

| Field | Type | Description |
|---|---|---|
| `mean` (optional) | `GPUVideoFrameRGB` | Channel means in encoded RGB units, where a byte value of 255 is 1. |
| `standardDeviation` (optional) | `GPUVideoFrameRGB` | - |
| `fillValue` (optional) | `number` | Fill in normalized units, shared by all channels. Defaults to zero. |
| `dtype` (optional) | `GPUModelTensorDtype` | - |
| `preset` (optional) | `GPUVideoFrameTensorPreset` | Model input profile. Defaults to custom (identity normalization and bilinear stretch). |

{/* /parameters */}

## `GPUSmolVLMFrameTiles`

Prepare one frame for the default SmolVLM-256M-Instruct split-image processor. Use
`getGPUSmolVLMFramePlan([width, height])` to allocate the ordered destinations and get the split
grid dimensions and tile-to-source crop transforms. The default ID is `smolvlm-frame-tiles`.

| Port | Layout |
| --- | --- |
| `device` | The WebGPU device of the command graph. |
| `source` | A single-sampled 2D `rgba8unorm` or `bgra8unorm` texture view with sampling usage, an external video texture, or `{kind: 'unavailable', sourceSize: [width, height]}`. Each source axis is 1 to 8,192 pixels. |
| `availability` | Optional one-word `uint32` view on a texture route. Exactly one admits the frame. |
| `output.tiles` | Exactly one destination per plan entry. Each has a packed `float32` RGB tensor in NCHW order, a `uint32` validity plane and a one-word `uint32` `status.complete`. |

The processor resizes byte RGBA to a 2,048-pixel long edge, then to a grid of 512 × 512 tiles.
It writes up to 16 local tiles in row-major order, followed by one 512 × 512 global tile. After
resizing it composites on white and scales RGB to [−1, 1]. Unavailable frames write zero tensor
values, zero pixel validity and zero completeness for every tile.

Source dimensions, texture topology and destination views are fixed at declaration. Supply a
fresh external binding on every submission. To clear the destinations on a missing frame,
submit a separately compiled unavailable-source graph over the same destination buffers.
Keep frame stamps with the calling code.

Use `getGPUVideoFrameBatchCamera` to take zero-copy views of one camera's float32 NCHW tensor,
pixel validity, per-camera certificate and optional frame stamp. Use `getGPUVideoFrameRGBBands`
to expose a float32 NCHW frame as three zero-copy bands in the consumer's expected units.

## `VideoFrameReplaySource`

`new VideoFrameReplaySource([{source, timestampMicroseconds}, ...])` snapshots a sequence's source
references and nondecreasing signed microsecond timestamps. Replay accepts both safe number and
exact bigint timestamps and preserves their supplied types. Frame indices are zero-based positions
in the supplied sequence. Iteration restarts from index zero each time. For example, pass fixed RGBA
arrays and use a reusable sampled texture for camera-free replay. It can also sequence
caller-decoded frames. The replay payloads are borrowed, so the caller retains ownership and
controls mutation and lifetime. On seek or loop, propagate marked clock resets to the scheduler or
supply a separate monotonic scheduling clock. The stamp remains media time.

The public planning and parameter packers accept an optional diagnostic ID as their final argument.
Camera-rig code uses `getGPUVideoFrameTensorPlan(sourceSize, model, contextId)` and
`getGPUVideoFrameTensorParameterValues(model, contextId)` from the video index.
