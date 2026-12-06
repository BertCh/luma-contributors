# Perception evaluation metrics

Score depth, normals, points, masks, oriented boxes and tracks.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUPerceptionMetrics`

Declare one contributor per metric with a distinct graph ID and add it via `graph.add(new
GPUPerceptionMetrics(props))`. Allocate the typed outputs on that graph. Per-frame buffer contents
may change across submissions. Metric choice, optional port presence, dimensions, coordinate
metadata, alignment mode, and missing-normal policy are fixed at construction. Buffers must be
packed. Caller-owned writable ranges must be disjoint from each other. Output and input views
must use physically distinct buffers even when their aligned byte ranges are disjoint. Every nonempty
port must support storage binding. The AP result uses a buffer distinct from the pair-IoU matrix
because the AP dispatch reads that matrix.

- **Depth.** Supply paired float32 buffer bands already in evaluation units, with optional per-band validity. Rows with nonfinite or nonpositive depth on either side are excluded. The metrics row is `[AbsRel, RMSE, deltaBelow1.25, scale]`. `'none'` uses scale 1, `'median'` takes the median of reference/prediction ratios for one image (average the two middle ratios for even support), and `'least-squares'` fits a scalar through the origin. Both fits use the same included pairs for alignment and scoring. Ratio sort keys retain exponent order above the float32 value range. For an even median, one overflowing middle ratio can still contribute a finite half before addition. AbsRel divides each absolute residual by the reference depth. Delta compares the difference of the larger and smaller positive depths with one quarter of the smaller depth, using a strict comparison. The result is NaN with `output.validity = 0` when no pairs qualify or the float32 fit or score becomes unusable. `validCount` records eligible pairs. [Molmo 3, Appendix D.1 and Table 33](https://allenai.org/papers/molmo3#page=58)
- **Normals.** Supply paired packed float32x3 rows in the same basis with optional uint32 validity. The optional row-aligned `mask` selects evaluation rows independently of prediction availability. A reference must be present, finite, and nonzero to be answerable. The default `missingPrediction: 'penalize'` scores missing, nonfinite, or zero-vector predictions on answerable rows as 180°. Explicit `'exclude'` reports paired-valid statistics. Oriented angular error uses normalized vectors. The metrics row is the mean in degrees and fractions strictly below 11.25°, 22.5°, and 30°. `validCount` counts the rows scored under that policy. Empty support writes NaN metrics, count zero, and `output.validity = 0`. [Molmo 3, Table 34 and Appendix D.2](https://allenai.org/papers/molmo3#page=59)
- **Mask IoU.** Supply matched binary instance stacks with `cellCount` values per plane. Nonzero uint32 means foreground. Each paired instance is scored by intersection divided by union. An empty union scores one.
- **Points.** Supply packed float32x3 `[column, row, score]` rows and the binary ground-truth mask stack for one image or query. Packed XY defaults to the shared integer pixel-centre convention. Pixel i covers [i − 0.5, i + 0.5). Set `coordinateConvention: 'pixel-edge'` at an external edge-origin boundary. Finite scores rank high to low with input row as the tie-breaker. Each point claims the first unused containing mask in reference row order. Duplicate points and out-of-image finite-score predictions can contribute false positives. Nonfinite scores mark absent rows. Outputs are `[precision, recall, F1]` and uint32x3 `[TP, FP, FN]`. A both-empty query scores one. If only one side is empty all three metrics are zero. This is the requested greedy point-in-mask metric. The published Molmo evaluation uses bipartite matching, so overlapping masks can produce different scores. [Molmo 3, Appendix D.7](https://allenai.org/papers/molmo3#page=70)
- **Compact pointing input.** Supply `compactPrediction` in place of `prediction`, with the producer's packed float32x4 `points`, separate float32 `confidence` and uint32 `status.count`. Only the live prefix is read. The normalized fields are ignored. Set `coordinateConvention: 'pixel-centre'` for `GPUTextPointing`, whose first two words use integer-centre coordinates and pixel i covers [i − 0.5, i + 0.5). Use `'pixel-edge'` when the producer supplies edge-origin XY. A live point with unavailable confidence still counts and ranks after points with finite confidence. Both paths can score all 300 rows without CPU readback. Supply a one-word `output.status.complete`. It is one when the producer certifies the result, the count fits the input capacity, and supplied loss diagnostics are clear. If completeness is missing or fails, metrics and TP/FP/FN describe the available prefix and `complete` is zero.
- **Boxes.** Supply x/y/z center and yaw in radians packed as float32x4 and positive local x/y/z full sizes as float32x3. The box extrusion follows +z in a common linear Cartesian frame. A convex footprint intersection clipped against the other rectangle gives the horizontal overlap, multiplied by common vertical height. This is the geometric IoU for gravity-aligned boxes, subject to float32 precision near degeneracies. The output pair matrix is prediction-major. Missing scene IDs (`0xffffffff`), malformed geometry, and boxes whose larger horizontal extent exceeds 2²⁰ times the smaller extent produce NaN. AP3D applies the same per-box test as the IoU matrix. Valid cross-scene pairs have zero IoU.
- **AP3D.** Optionally supply one finite confidence score per active prediction and one positive threshold per result row. `getGPUPerceptionAP3DParameterValues()` packs the 0.05 through 0.50 sweep. Run a separate contributor per class. Within each run, optional scene IDs bound matching to the same scene while score ranking spans all scenes. At each threshold the highest-IoU unclaimed reference is matched first, with equal IoUs replacing the current match so ties go to the last available input reference. Missing prediction scores or scene IDs exclude those rows. Invalid or out-of-range scored predictions are false positives. Invalid or out-of-range references are excluded. The precision envelope is sampled at the 101 COCO recall points. Zero usable references or invalid threshold data produces NaN. These are per-class scores on the supplied boxes and references. Omni3D dataset preprocessing and ignore or size filters belong to the caller. [Omni3D evaluation](https://github.com/facebookresearch/omni3d/blob/main/cubercnn/evaluation/omni3d_evaluation.py)

For fitted v1 boxes, use the
[perception box record adapter](../pointcloud-analysis/perception-metrics-adapters.md#gpuperceptionboxrecordadapter)
to prepare the common gravity frame and AP3D rows.

## `GPUPerceptionLabelMaskStack`

Pass a packed row-major label image and its count of zero-based object slots. The adapter writes a
binary plane per slot. Zero is a valid label and `GPU_BACKGROUND_LABEL` is missing. Use the planes
directly for mask IoU or as point F1 references. Align prediction and reference slot IDs before
using paired mask IoU.

## `GPUPerceptionMaskLabelStack`

Add the producer to the command graph after the mask producers. It assembles a resident label
stack for consumers such as `GPUObjectTracks3D`. The default ID is
`gpu-perception-mask-label-stack`.

| Port | Layout |
| --- | --- |
| `cellCount`, `objectCount` | Pixels per frame and size of the shared object table. The object count can be 0 to 256. |
| `frames` | One list per frame with unique zero-based slots below `objectCount`. Each listed mask supplies `slot`, `maskLogits` as `cellCount` packed `float32` values and one `uint32` certificate `complete`. Omit intentionally absent objects. |
| `inputComplete` | Optional one-word `uint32` certificate for the entire input clip. |
| `output.labels` | Packed `uint32[frame, y, x]`. Each pixel gets the slot with the highest eligible logit, with ties going to the lowest slot. Unclaimed pixels get `GPU_BACKGROUND_LABEL` (`0xffffffff`). |
| `output.status.complete` | One `uint32` word. It is one when every listed mask has `complete = 1` and any supplied `inputComplete` is one. |

Only masks with `complete = 1` compete, and eligible logits are finite and at least the smallest
positive normal float32 (2⁻¹²⁶). Certified masks still produce labels on a partially certified clip.
Declare 1 to 256 frames with at least one pixel per frame and at most 4,194,304 pixels across the
clip. The command-node budget allows up to 32,768 nodes for one status initialization, one clear
per frame and one dispatch per listed mask. The slots, counts and views are fixed at declaration.
Logits and certificates can change across submissions. Keep the two writable ranges disjoint.
Each writable view must use a physical buffer distinct from every input buffer, including when
its aligned byte range is disjoint from the input range.

### computePerceptionHOTAOnCPU

Pass a single sequence of frame records with persistent unique IDs on each side per frame. For
`GPUObjectTracks3D` host snapshots, `getPerceptionHOTAFramesFromObjectTracks` drops unobserved rows
from each object-major table for caller-aligned frames, requires both completeness certificates, and
gathers caller-supplied similarities by original frame and slot. Each similarity matrix has one row
per reference detection and one column per prediction in reference-major order. Similarity can be 2D
or 3D IoU, point-in-mask membership, or another caller-provided [0, 1] localization match score.
For snapshots with separate packed frame timelines, use
`getPerceptionHOTAFramesFromStampedObjectTracks` to align exact frame indices or timestamps. The
helper uses `readPerceptionHOTAFrameTimeline` to decode the four-word records to bigint and check
that both fields increase strictly. An empty aligned selection is valid. Both adapters require a
uint32 validity word for every allocated slot and frame. The 256-detection cap applies after
compaction of observed rows per side and frame.
When using the box GPU metric, transpose its prediction-major result before passing it to the CPU
helper. The helper computes TrackEval's normalized global alignment and solves a rectangular
maximum-weight assignment for each frame in float64. It thresholds the same assignment at 0.05
through 0.95 by default. Custom sweeps take 1–19 populated thresholds in (0, 1]. It forms detection
and trajectory-association Jaccards and averages their geometric mean. It reports TP/FP/FN counts
and localization accuracy for each threshold. Exact assignment ties use deterministic input order.
The assignment budget allows up to 10,000 frames, 256 detections per side per frame and
33,554,432 estimated assignment updates across the sequence.
Any readback for HOTA is caller-controlled and can be limited to compact per-frame associations or
pair similarities. [HOTA paper](https://doi.org/10.1007/s11263-020-01375-2) ·
[TrackEval](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/metrics/hota.py)

The [offline Molmo 3 reference
runner](https://github.com/visgl/luma-contributors/blob/master/examples/perception/molmo-reference/README.md)
includes a box-comparison example that uses a common gravity frame.
