# Camera rig frames

Synchronize timestamped camera captures and prepare a resident tensor batch.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## Camera rig configuration

Construct with the cameras in desired tensor order. Each has a unique ID, pinhole intrinsics `[fx,
fy, cx, cy]`, optional Brown-Conrady coefficients `[k1, k2, p1, p2, k3]`, a row-major 3×4 proper
rigid camera-to-rig transform, a positive `nominalRateHz` and a signed
`timestampOffsetMicroseconds`. A legacy row-major 3×3 K is accepted only with zero skew. Legacy
grouped distortion coefficients are also accepted. The `cameras` snapshot uses the shared float32
records and declares `pixelOrigin: 'integer-centres'`.

Rectify skewed or distorted pixels and supply the rectified intrinsics with zero distortion before
using pinhole-only stages such as rig calibration, BEV or TSDF. `getPinholeIntrinsics(cameraIndex)`
enforces the zero-distortion handoff and returns calibration on the source grid. Route a live GPU
`cameraToRig` pose from the calibration stage to the geometry consumer using the shared matrix
record.

For geometry on the resized or letterboxed tensor, pass the source intrinsics and
`cameraPlans[cameraIndex].cropTransform` to the video entry's `getGPUVideoFrameTensorIntrinsics`. It
applies the inverse crop affine to the principal point with the half-pixel origin conversion and
divides the focal lengths by the source-per-tensor scales.

## `CameraRigFrameSynchronizer`

Call `synchronize(referenceTimestampMicroseconds, windows, previousFrameSet)` for each tick. The
windows are keyed by camera ID and sorted by source timestamp, then by frame index. Give only the
frame candidates available for the intended live or replay decision, and omit the previous set after
a seek or source replacement. The synchronizer adds the configured offset, picks the least absolute
skew, prefers the earlier timestamp on ties, and then takes the lowest index at that timestamp. The
tolerance includes its endpoints. Corrected time, signed skew and elapsed capture time use bigint
microseconds. Use the frame-index stamp for propagation age in frames. The nominal rate can inform
caller scheduling. The reference tick must be a safe integer number or bigint. A selected frame
within tolerance must have a safe nonnegative integer index and a timestamp that fits a signed
64-bit microsecond stamp.

| Status | Meaning |
| --- | --- |
| `fresh` | The nearest frame is within tolerance and its stamp differs from the previous selected frame. |
| `stale` | The nearest frame is within tolerance and repeats the previous set's selected stamp. `ageMicroseconds` counts elapsed time since capture, clamped to zero. |
| `dropped` | The camera contributed an empty or absent window. |
| `out-of-tolerance` | The nearest candidate exceeds tolerance. The diagnostic carries its index and skew, and the slot is invalid. |

Supply `VideoFrameReplaySource.frames` or equivalent entries to `replayCameraRigFrames` with
deterministic reference ticks. Omit missing entries. A skipped capture between still-available
candidates can result in out-of-tolerance. Live availability, queue retention and decode remain with
the caller. Alignment can run independently through `CameraRigFrameSynchronizer`.

## `GPUCameraRigFrames`

Use one stable source binding per camera in `GPUCameraRigFrames`. At submission copy selected
`VideoFrame`s into sampled textures with luma.gl `Texture.copyExternalImage`, supply graph texture
replacements, or bind fresh luma.gl external textures. External sources accept the video tensor
source's `alphaMode`, which defaults to `'straight'`. Leave a valid bound texture in rejected
copied slots. An external slot always requires a fresh per-encoding binding, so use a
caller-provided placeholder for a rejected external slot. Write
`getGPUCameraRigFramesParameterValues(frameSet)` into the caller-owned uint32 `GPUParameterBuffer`
before encoding with the corresponding textures. Keep decoded frames and acquired textures alive
through the required luma.gl encoding lifetime.

Availability defaults to fresh captures. Call the packer with `{reuseStale: true}` for consumers
that explicitly reuse a repeated capture. The capture keeps its original identity and elapsed
capture time even when reused. The uint32 availability input admits a camera when its word equals
one.

To publish capture identity on the GPU, supply `frameStamps` and `output.frameStamps` together as
packed uint32 views of `4 * cameraCount` words. The source buffer needs `STORAGE | COPY_SRC` and the
destination needs `STORAGE | COPY_DST`. Write `getGPUCameraRigFrameStampValues(frameSet)` before
encoding. Each selected frame, including an unavailable stale frame, publishes index low/high and
original signed source timestamp microseconds low/high in two's complement. Missing selections
publish `[0xffffffff, 0xffffffff, 0, 0]`. `cameraValidity` is the authority for whether a frame
contributed to the tensor. The source timestamp preserves the recorded media clock. The corrected
capture time and reference tick remain separate fields on the host frame set.

Choose a shared `GPUVideoFrameTensorSettings` preset and fixed `tensorSize` when different inputs
would infer different model grids. The shared settings accept `smolvlmInitialResize` under the
[same full-source stretch requirements](./video-frame-tensor.md#gpuvideoframetensor) as the
standalone tensor producer. The model settings supply default normalization. To change RGB
mean, standard deviation or normalized fill between submissions, pass the optional
`normalizationParameters` view. Write seven float32 words with
`getGPUVideoFrameTensorParameterValues` before each submission that changes them, including the
first use of the view. All camera mappers read the same view. Malformed normalization words clear
the affected batch's tensor, validity and completeness.

The output tensor follows `inputShape`, validity is `[N, height, width]`, and `cameraValidity`
contains one uint32 per slot. FP16 values pack continuously across cameras, with the low lane first
and zero in any final unused lane. Rejected slots publish zero tensor values and zero validity.
`status.complete` is one only if all cameras were accepted and every delegated mapper published
complete output. Intentional model padding and accepted stale slots allow completeness. The
application can pass camera validity to downstream work or skip a submission requiring all views.
The library keeps dense data on the GPU. Fixed graph slots run their delegated preprocessing on each
execution, including bound placeholders.

For a prepared VLM input, select one camera's contiguous float32 NCHW tensor and pixel-validity
slices and its one-word `cameraValidity` slice as `status.complete`. Use `smolvlm-single-view` for a
SmolVLM tile or `florence-2` for the Florence-2 encoder image. Both consumers require a fully valid
prepared image. For raster-band models that normalize their input, follow the video API's raw-band
profiles, including `moge-2-raw` for `GPUImageGeometryEstimate`.

Construction uses the delegated mapper's actual node estimates and verifies each camera's scratch on
an uncompiled preparation graph before declaring caller graph resources. `estimatedCommandNodeCount`
includes one batch publication node and one copy when stamp ports are bound.

{/* parameters: GPUCameraRigFrames generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUCameraRigFrames` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUCameraRigFrames`.

- Packer: `getGPUCameraRigFramesParameterValues(frameSet, {reuseStale = false}?)`, writes the `uint32` parameter view.
  - `{reuseStale = false}` (`GPUCameraRigFrameAvailabilityOptions`)

Parameter-buffer settings packed by `getGPUCameraRigFramesParameterValues`:

| Field | Type | Description |
|---|---|---|
| `referenceTimestampMicroseconds` | `number \| bigint` | - |
| `cameras` | `readonly GPUCameraRigFrameSelection<unknown, number \| bigint>[]` | - |

{/* /parameters */}
