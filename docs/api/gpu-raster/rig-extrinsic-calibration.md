# Rig extrinsic calibration

Estimate camera-to-rig poses from matched camera pairs or known targets.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPURigExtrinsicCalibration`

Add the contributor to a `GPUCommandGraph` with caller-owned packed input and output views. Camera 0
defines the rig frame. Pass one observation per camera pair and route in each synchronized frame
set. `frameSet` is a caller label. Synchronization and image undistortion precede calibration.

For `kind: 'matches'`, pass `first.coordinates`, `second.coordinates` and `matches` from the
corresponding LightGlue result as `leftCoordinates`, `rightCoordinates` and `matches`. Coordinates
are flat float32 pairs in the shared integer pixel-centre convention, with the top-left centre at
(0, 0). Match indices refer to the original keypoint rows, with distinct rows on each side as in
LightGlue. The compact prefix is rejected for an inconsistent required count, overflow, or a
supplied certificate other than 1. A supplied zero `converged` or nonzero `iterationLimitReached`
also rejects the prefix and sets `inputIncomplete`, including when the certificate view is absent.
Nonfinite, out-of-range and unsupported rows are skipped before sampling. Intrinsics are one
zero-skew float32x4 row `[fx, fy, cx, cy]` per camera, using the shared pinhole record. The
intrinsics and features must describe the undistorted image grid. Convert any edge-origin
coordinates and principal points at the source boundary with `pixelEdgeToCentre`. Each focal length
is in [0.001, 1,000,000] pixels and each principal point component has magnitude at most 1,000,000
pixels. Calibrated ray coordinates have magnitude at most 16 on each axis.

The calibration limit applies to the two bound match row views. For a direct LightGlue handoff,
allocate its `matches.leftRows`, `matches.rightRows`, and `matches.scores` at the same capacity, at
most `Math.min(keypointCount, 256)`. The separate keypoint views may keep their full sizes. When
LightGlue already writes larger match arrays, bind the first 256 slots through non-owning graph
subviews and pass its original scalar status views.

```ts
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUImageFeatureMatchLightGlueOutput,
  GPURigExtrinsicMatchObservation
} from '@luma-contributors/analysis/raster-analysis';

declare const graph: GPUCommandGraph;
declare const lightGlueOutput: GPUImageFeatureMatchLightGlueOutput;

const matchPrefix = (rows: GraphDataView<'uint32'>) =>
  graph.createDataView(rows.buffer, {
    format: 'uint32',
    byteOffset: rows.byteOffset,
    length: Math.min(rows.length, 256)
  });
const matches: GPURigExtrinsicMatchObservation['matches'] = {
  leftRows: matchPrefix(lightGlueOutput.matches.leftRows),
  rightRows: matchPrefix(lightGlueOutput.matches.rightRows),
  status: lightGlueOutput.matches.status
};
```

Keep the producer's count, required count, overflow, completeness certificate, and iteration flags.
A live count above the bound suppresses the observation and sets `inputIncomplete`, even if the
original LightGlue allocation fit all of its matches.

Set `scale` to `{kind: 'baseline', baseline}` with a one-row view of positive camera-centre
distance, or `{kind: 'depth', depth}` with one axial Z value per left keypoint. The depth route
estimates translation magnitude as the median of at least three positive per-row metric ratios among
inliers with usable triangulation. Baselines, usable depths and inferred magnitudes are in [0.00001,
100,000] metres.

For `kind: 'known-target'`, supply a shared 12-word `targetToCamera` pose and its validity per
camera. A fixed-intrinsics `GPUAbsolutePoseConsensus` result in `p3p` mode can also pass through
directly as `{transform, validity}`. Its first 12 words have the same layout and its focal scale
must be 1. Each solve takes caller 3D points expressed in the same metric target frame and pixel
observations in that camera. The cameras can observe disjoint target landmarks. For target-to-camera
transforms \(A_l,A_r\), the measurement maps right-camera coordinates to left-camera coordinates via
\(A_l A_r^{-1}\). The GPU checks both Gram matrices and the determinant of each supplied rotation
at the shared 0.002 rigidity tolerance. The 100,000 m limit per translation component applies to
the composed measurement. The target can move between frame sets. A single target coordinate frame must
describe both solves within a set. This handoff keeps the raster contributor independent of the
downstream GPU-spatial-analysis entry and requires no readback.

Pack `parameters` with `getGPURigExtrinsicCalibrationParameterValues`. Its eight uint32 words
contain the exact Philox seed and scenario, Sampson tolerance in pixels, minimum sine of
triangulation angle, minimum inliers, Huber radius, translation scale in metres per radian, and
convergence tolerance. The float settings occupy float32 bit patterns. The seed, scenario,
observation slot, hypothesis and draw slot address the counter stream.

Hartley-normalized eight-point hypotheses are scored with pixel-space Sampson error, a numerical
nullspace separation check, and a cheirality vote with minimum parallax and a uniqueness margin. The
winner's positive-depth support must pass the nullspace check. A preferred refit also has to pass on
its own support. A second eigenvalue up to twice the relative rank floor is considered degenerate
when the minimum gap also fails. This handles near-zero repeated eigenvalues from planar support
without admitting any additional fits. If the draw budget finds no winner, the edge reports no
consensus unless the eligible rows show rank deficiency or an epipolar consensus failed the pose
vote. Metric measurements are oriented from higher to lower camera index for the seed, fit and
residual report.

Joint damped Gauss–Newton fits the camera-zero component with radial Huber weighting of rotation-log
and metric translation residuals. It uses shared Cholesky and the left retraction and
normal-equation conventions from `GPUPoseLeastSquares`. It switches to camera-centred steps when
`dot(t / translationScale, t / translationScale) * 0.0001 > 1` for any camera translation
`t`. If an anchored edge between two nonzero cameras crosses the same threshold for their
relative displacement, refinement moves subtrees of a camera-zero spanning tree. The tree
prefers edges with more support, and each subtree rotates about its selected edge's right camera.
The line search caps the rotation angle of each initial trial at 0.5 radians and accepts updates
that decrease the loss.
Ordinary convergence requires the scaled step and every component of the Huber gradient to pass their
thresholds. Each gradient component is measured against the sum of its incident Huber derivative
bounds, with a relative tolerance floor of 0.004 for float32 pose resolution. When an initial trial
has zero loss change, the solver can double it up to the angular cap to reach a representable
change. If the line search finds no decrease, it can still certify convergence when the scaled
step and the angular gradient meet their thresholds and changing any nonzero translation
component to either adjacent float32 value yields a finite, nonnegative loss change. The output
residuals are unweighted edge discrepancies in radians and metres.

| Destination | Packed layout |
| --- | --- |
| `output.cameraToRig` | Flat float32 storage of length `12 * cameraCount`. Record `camera` starts at word `12 * camera` and has three consecutive `[rotation row, translation component]` tuples. Camera zero is identity. An unanchored camera has twelve NaNs. |
| `output.validity` | One if the camera belongs to camera zero's usable metric component. Camera zero is the fixed gauge. Combine this calibration flag with the frame's camera availability in downstream operators. |
| `output.residuals` | Float32x2 RMS rotation and translation error. Each component has independent finite-value checks. An exact half-turn retains its angular magnitude and the linear residual, while refinement reports numerical failure at the rotation log cut. A camera with no usable anchored edges has two NaNs. |
| `output.edgeCounts` | Usable incident observations for each camera in the anchored component. |
| `output.edgeStatus` | Observation order. The named codes are `ok`, `insufficientOverlap`, `degenerateGeometry`, `noConsensus`, `missingMetricScale`, `inputIncomplete`, `invalidInput`, and `unavailable`. |
| `output.status` | Separate one-word views for code, complete, inputIncomplete, iterationCount, converged and iterationLimitReached. Global codes are `ok`, `notConverged`, `partial`, `invalidInput`, and `numericalFailure`. `complete` certifies that all observations yielded usable edges, all cameras were anchored and refinement converged. |

A disconnected result retains estimates for the anchored component. A viable result at the iteration
cap retains its latest accepted estimate and publishes `iterationLimitReached`. A constrained
zero-budget run publishes the spanning-tree seed with the same exhaustion flag. Degenerate geometry
is detected through numerical rank, parallax and cheirality checks. The report is a float32
conditioning diagnosis, without a formal proof of scene identifiability. Rotations on the principal
log cut can prevent refinement. All output views are overwritten on submission.

{/* parameters: GPURigExtrinsicCalibration generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURigExtrinsicCalibration` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURigExtrinsicCalibration`.

- Packer: `getGPURigExtrinsicCalibrationParameterValues(parameters?)`, writes the `uint32` parameter view.

Parameter-buffer settings packed by `getGPURigExtrinsicCalibrationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `seed` (optional) | `number` | Counter random stream key. Use a dedicated scenario for each calibration replay. |
| `scenario` (optional) | `number` | - |
| `maximumSampsonError` (optional) | `number` | Sampson radius in pixels, with each camera's focal lengths applied separately. |
| `minimumParallax` (optional) | `number` | Minimum sine of the angle between corresponding rays after rotation compensation. |
| `minimumInliers` (optional) | `number` | - |
| `huberThreshold` (optional) | `number` | Huber radius in the joint norm of radians and scaled metres. |
| `translationScale` (optional) | `number` | Metres per radian of residual weight. One metre has weight 1 / translationScale. |
| `convergenceTolerance` (optional) | `number` | Tolerance for the scaled step and relative Huber gradient, with a 0.004 gradient floor. |

{/* /parameters */}
