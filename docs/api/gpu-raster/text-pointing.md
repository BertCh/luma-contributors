# Text-guided instance pointing

Select instance proposals and find interior image points using embeddings or phrase matches.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUTextPointing`

Add `new GPUTextPointing(props)` to the command graph after the detector, encoders and any SAM
decoders. Set `detections.pixelBoxes` to the explicit RF-DETR or D-FINE pixel destination and
forward the detector status views. Every live row up to `status.count` uses its original detector
row index throughout. Values beyond that count are spare capacity.

For `query.kind = 'tinyclip'`, use the normalized text embedding and its certificate from the
TinyCLIP text tower. Supply one normalized crop embedding and one encoder certificate per detector
slot, in detector order. The operator scores these with luma.gl's `GPUMatVec`, as used by
`GPUTinyCLIPDetectionSelection`. The existing selector targets the eight-prompt segmentation recipe.
Pointing uses the dot product directly to preserve alignment across the full detector output and
admit masks before suppression.

For `query.kind = 'dinov2'`, provide `GPUImageDenseFeatures` patch outputs, patch rows and columns,
and one exemplar embedding in the same feature space. `GPURasterEmbeddingSimilarity` computes patch
cosines after pointing validates patch and exemplar directions. Zero vectors have no usable
direction. Each box takes the largest cosine of its usable patches. Exact comparisons of the
rational patch center to the float32 box edges include the lower edge and exclude the upper edge. A
box with no usable centered patch is excluded and counted as invalid.

For cropped, resized or letterboxed feature input, declare `query.patchTransform.tensorSize` and
upload `getGPUTextPointingPatchTransformValues({tensorSize: plan.tensorSize,
...plan.cropTransform})` into `query.patchTransform.parameters`. Use the current frame's transform
when the crop origin changes. The graph rejects patch centers outside the half-open tensor content
rectangle, then assigns remaining centers by the packed tensor-to-source affine. Omitting this port
means patches tile the entire detector image evenly.

For Florence, call
`packGPUTextPointingPhraseProposals(getFlorence2TextPointingProposals(decodeResult), phrase)` and pass the packed
result to `uploadGPUTextPointingPhraseProposals(graph, packed)`. The adapter returns graph-ready
`detections` and a `phrase-selected` query. Call its `destroy()` after the graph finishes using the
uploaded buffers. Masks follow packed slot order. `output.instance` maps back to the original
decoder row. This route applies the IoU threshold and preserves supplied confidence. Missing
confidence remains NaN and unscored proposals tie in source order behind scored proposals.

Pack per-frame parameters with `getGPUTextPointingParameterValues`. The embedding cosine cutoff is
inclusive. Fit the cutoff and logistic confidence midpoint and scale on separate representative data
for the chosen embedding route. `confidence = sigmoid(confidenceScale * (cosine -
confidenceMidpoint))`. Hard NMS uses clipped boxes and walks scores descending, breaking ties by
source row. The lower-ranked row is suppressed when IoU from the packed box endpoints,
rounded to nearest-even float32, strictly exceeds the packed cutoff. Near the cutoff the kernel
uses exact endpoint products to decide which side the rounded ratio lies on.

Leave an entry of `masks` unspecified to use the clipped box center. Box fallback uses subpixel
center coordinates clamped to the first and last pixel centers on each axis for geometry sampling.
Nonzero clipped coordinates, both spans, and the area must be normal float32 values. A supplied mask
entry accepts one original-image plane of SAM logits or a binary mask. Borrow a single mask plane if
the decoder returns multiple mask tokens. Positive logits or nonzero binary cells are foreground.
From the full supplied mask, `GPUDistanceField` finds the largest squared Euclidean distance to a
background pixel center, including a one-pixel exterior halo. Equal clearances take the first
row-major foreground pixel. A supplied empty mask, failed certificate or nonfinite logit excludes
that proposal before NMS.

Read `points`, `confidence` and `instance` only below `output.status.count`. Each point is
`[xCentre, yCentre, xNorm, yNorm]`. Each normalized coordinate starts at
`(centre + 0.5) / size`. Near a pixel edge the kernel can adjust the normalized word so
converting back with the image size selects the same half-open pixel as the native coordinate.
Supply `output.pixelPoints`
to publish the same XY into a packed geometry query buffer. Its padded rows are NaN, so
fixed-capacity geometry consumers can reject their tails. Convert live rows at serialization time
with `getGPUTextPointingMolmoPoint(row, mediaIndex)`. Omit a nonfinite confidence from the Molmo
element.

The contributor's `output` includes `coordinateConvention: 'pixel-centre'`. Pass it directly as
`compactPrediction` to `GPUPerceptionMetrics` with `metric: 'points'`. The evaluator reads the same
point, confidence, count and completeness views.

`requiredCount` gives the number of NMS survivors before output capacity clips the result. It can be
a lower bound when the proposal producer supplies incomplete input. `invalidCount` counts locally
unusable live rows after a usable query and parameter check. These counts describe the supplied
rows. `complete = 1` additionally requires `detections.status.complete = 1` and, on the DINOv2
route, `query.features.status.complete = 1`. A missing or zero certificate leaves usable points
available and clears `complete`. Source loss, an invalid input row, an unusable query or parameter
set, or output overflow also clears it.

Status destinations may use disjoint aligned binding ranges of one buffer. A zero-capacity points
view may end at its buffer's last byte boundary. Submission, readback and resource lifetime remain
caller-owned.

All shapes, query kind, and optional view topology are fixed when declaring the graph. Rewriting the
values in the declared views makes replay use the new frame, query and calibration. Each declared
mask slot incurs a full exact transform on replay. Dense data stays GPU-resident.

{/* parameters: GPUTextPointing generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUTextPointing` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUTextPointing`.

- Packer: `getGPUTextPointingParameterValues({
  minimumSimilarity,
  intersectionOverUnionThreshold,
  confidenceMidpoint,
  confidenceScale
})`, writes `GPU_TEXT_POINTING_PARAMETER_LENGTH` (6) `float32` values.

Parameter-buffer settings packed by `getGPUTextPointingParameterValues({
  minimumSimilarity,
  intersectionOverUnionThreshold,
  confidenceMidpoint,
  confidenceScale
})`:

| Field | Type | Description |
|---|---|---|
| `minimumSimilarity` | `number` | Inclusive cosine cutoff calibrated by the caller for this model and data. |
| `intersectionOverUnionThreshold` | `number` | A lower-ranked box is suppressed when its IoU with a kept box exceeds this value. |
| `confidenceMidpoint` | `number` | Cosine value at which the published confidence is 0.5. |
| `confidenceScale` | `number` | Positive multiplier on cosine minus midpoint before applying the logistic function. |

{/* /parameters */}
