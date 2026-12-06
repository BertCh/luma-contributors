# Pose graph optimization

Refine a connected graph of rigid camera poses and relative measurements.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUPoseGraphOptimization`

Add the contributor with `graph.add(new GPUPoseGraphOptimization(props))`. Use one packed graph view
per port. The command graph owns transient solver data. The caller owns all input and output
buffers, encodes and submits the graph, and can consume the optimized poses directly on the GPU.

| Port | Shape and convention |
| --- | --- |
| `initialWorldToCamera`, `output.worldToCamera` | Packed `float32`, 12 row-major `[R \| t]` words per pose using `GPU_POSE_RECORD_LAYOUT`. Each record maps world points to its camera, as in `GPUDepthOdometry.output.path.transform`. Translation is in metres. |
| `edgeNodes` | `uint32x2`, one `[source, destination]` per measurement. Self edges are invalid. Repeated edges contribute separately. |
| `destinationToSource` or `sourceToDestination` | Supply exactly one packed `float32` view of shared 12-word measurements in edge order. Use `sourceToDestination` for first-to-second odometry on edges ordered `[first, second]`. The contributor inverts those measurements on the GPU before optimization. |
| `information` | `float32`, 21 words per edge. Write the lower triangle of a symmetric positive-definite 6×6 matrix in row-major order, including the diagonal. Supply information in the solver residual frame after any required direction inversion. Components are rotation in radians followed by translation in metres. |
| `rowOffsets`, `incidences` | `uint32`. The first has `nodeCount + 1` entries from 0 to `2 * edgeCount`. Each row of the second lists strictly increasing `2 * edgeIndex + side`, where side is 0 for the source and 1 for the destination. |
| `parameters` | `float32`, five words from `getGPUPoseGraphOptimizationParameterValues`. A caller-owned `GPUParameterBuffer` can supply the view and update it on replay. |
| `output.objective` | One `float32` scalar, the sum of retained robust edge losses. NaN when validation or initial numerical failure prevented a usable objective. |
| `output.status` | Five distinct one-row `uint32` views named `code`, `validity`, `iterationCount`, `converged` and `iterationLimitReached`. |

The default parameters are quadratic loss, unit loss scale, initial damping 0.001, absolute gradient
norm tolerance 1e-5, and relative linear residual norm tolerance 1e-5. Set damping to zero for
Gauss–Newton. Positive damping selects Marquardt diagonal scaling. The damping halves after an
accepted decrease and quadruples on rejection, with positive damping bounded by 1e-8 and 1e6. The
default budgets are 12 outer rounds and 32 linear iterations. Counts, budgets, spatial context, and
the selected edge port are fixed at declaration. Contents of all views can change on replay. Every
port requires storage-buffer usage. Outputs must be physically distinct from one another and from
all inputs, including when two luma.gl wrappers share a native allocation. If spatial frame
metadata declares `unit.metersPerUnit`, it must equal one.

Absolute pose conversion uses `GPUPoseRecordConvert`. Internally, T maps a node's local frame to
world and the solver keeps quaternion records. It converts accepted estimates back to
world-to-camera matrices. For canonical edge measurement Z, the error is the principal SE(3)
logarithm of `inverse(Z) * inverse(Tsource) * Tdestination`. Let s be the square of its Mahalanobis
radius and c the robust scale. The three losses are quadratic `s/2`, radial Huber with transition at
radius c, and Cauchy `c²/2 * log(1 + s/c²)`. The kernel differentiates the logarithm under
right-multiplicative tangent motions and proposes `T * Exp(step)`. The first pose's output words
exactly match its input words. All records are copied word for word if no proposal is accepted.
Position and information scaling must fit the float32 solve. Public records must contain finite
words and proper rigid rotations within the shared converter tolerance. The objective can be
evaluated at a half-turn. At the exact cut, the first nonzero component of the principal axis is
positive. Linearization excludes errors with absolute error quaternion scalar component at or below
1e-6. Each squared whitened residual must fit finite float32, including for robust losses and when
the outer budget is zero. A squared radius that overflows makes the initial objective NaN and
reports `diverged`, even if a robust loss of the exact radius would fit.

Edges write private contributions. Translation residuals and the signed right-hand sides carry
paired float32 words through the relative transform, the logarithm and whitening. One invocation per
pose uses compensated accumulation for its ordered right-hand-side segment. The linear solver uses a
6×6 block-Jacobi factor for every free pose and the shared gated field reducer for PCG scalars.
Connectivity is checked before optimization so disconnected components return a singular result even
at zero gradient. A finite stationary gradient takes precedence over preconditioner quality. A small
positive pivot remains usable. A truncated linear solve can propose its current iterate. The loss
decision aggregates exact sums of signed digits of quantized paired edge changes, then requires a
decrease beyond the fixed-point quantization error. Rotation and local transform coefficients retain
float32 precision.

| Code | Meaning |
| --- | --- |
| `ok` (0) | The assembled gradient norm meets its threshold. `validity` and `converged` are 1. |
| `notConverged` (1) | The outer budget ended before a gradient convergence observation. `validity` and `iterationLimitReached` are 1. A zero budget evaluates the initial objective and retains every initial pose. |
| `diverged` (2) | Initial numerical failure, unusable normal equations, failure to obtain a decrease in Gauss–Newton mode or at the damping ceiling, or failure to convert the retained poses for publication. |
| `singular` (3) | The usable graph has an unanchored component, an undamped block lost rank, or the linear solve encountered nonpositive preconditioned norm or curvature above tolerance. |
| `invalidInput` (4) | Invalid topology, information, pose words or parameters. |

`iterationCount` counts outer linearizations actually attempted, including the final gradient check.
All error codes have zero validity and convergence flags. Poses retain the latest accepted state, or
the original input if no proposal was accepted. If retained-pose conversion fails, publication
copies the original input poses and writes a NaN objective. The retained objective remains available after a
singular exit or a failed proposal if an objective was already evaluated. The solver is local to the
initialization and optimized for bounded keyframe graphs. Reachability declares up to `nodeCount -
1` propagation rounds. Reachability, outer iterations and PCG use alternating indirect banks with
separately initialized slots for each round. A decision can enable its successor without writing its
own indirect buffer. Local row gathering requires caller-supplied incidence lists. The CPU oracle
uses float64 central differences and dense pivoted elimination over fixed-size fixtures.

### Refinement and map integration

- Bind a 12-word view of the requested `output.worldToCamera` row directly for a world-to-camera consumer such as scale drift. Carry the optimizer's `output.status.validity`.
- For `cameraToWorld` ports in unprojection, TSDF or 3D tracks, chain `GPUPoseRecordConvert` in `invert` mode on the same command graph. Use one row for a single-camera port or the whole batch for a track history. Converter row status is a code with `ok = 0`. When a consumer accepts a nonzero validity flag, combine the optimizer's validity with a check for that row code.
- For a relative camera-A-to-camera-B input such as cross-view queries or depth reprojection, apply `inverse(worldToCameraA)` followed by `worldToCameraB`. The shared WGSL `invertPoseRecord` and `composePoseRecords` operate on those resident 12-word records. Supply the consumer's independent pinhole calibration in the shared four-word layout.
- The fixed regression submits both named edge directions with noncommuting rotations, then checks the world-to-camera result and a same-graph inversion against independently calculated matrices.

{/* parameters: GPUPoseGraphOptimization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPoseGraphOptimization` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUPoseGraphOptimization`.

- Packer: `getGPUPoseGraphOptimizationParameterValues({
  loss = 'quadratic',
  lossScale = 1,
  damping = 1e-3,
  gradientTolerance = 1e-5,
  linearTolerance = 1e-5
}?)`, writes the `float32` parameter view.

Parameter-buffer settings packed by `getGPUPoseGraphOptimizationParameterValues({
  loss = 'quadratic',
  lossScale = 1,
  damping = 1e-3,
  gradientTolerance = 1e-5,
  linearTolerance = 1e-5
}?)`:

| Field | Type | Description |
|---|---|---|
| `loss` (optional) | `'quadratic' \| 'huber' \| 'cauchy'` | - |
| `lossScale` (optional) | `number` | Radius in Mahalanobis units. |
| `damping` (optional) | `number` | Zero selects Gauss–Newton. Positive values select adaptive Marquardt damping. |
| `gradientTolerance` (optional) | `number` | Absolute Euclidean norm of the anchored gradient in pose tangent coordinates. |
| `linearTolerance` (optional) | `number` | Relative Euclidean residual norm of the GPU linear solve. |

{/* /parameters */}
