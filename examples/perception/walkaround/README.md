<!-- SPDX-License-Identifier: MIT -->
<!-- SPDX-FileCopyrightText: Copyright (c) vis.gl contributors -->

# Walkaround

Walkaround plays a 360-frame procedural room through the resident WebGPU perception pipeline.
The pinhole camera follows a fixed path at 30 source frames per second. Use **Step** to advance
one frame, **Restart replay** to clear the map, or click a map cell to request a route. The frame
counter follows the source clock. On a slower device, the example presents the replay more
slowly and preserves frame order. The timing table shows measured throughput, source-frame age
since the last submission, and the latest sampled GPU time when timestamp queries are available.

From the repository root, with the existing workspace dependencies installed and a WebGPU browser:

```sh
yarn exec vite examples/perception/walkaround --config examples/perception/walkaround/vite.config.ts
```

The default replay has no asset requests, camera prompt, or model load. Ray tracing supplies exact
axial depth, color, instance masks, and backward image correspondence. An injected multiplicative
drift makes the depth scale stage visible on replay. The scripted motion drives replay reprojection
and mapping. The amber overlay shows visual odometry from flow-derived depth matches. Live
mode uses its estimated pose for map fusion and suppresses integration when the pose is invalid.

## Recorded or live video

Enter a CORS-accessible safetensors URL, its exact byte length, and the expected SHA-256 digest for
the **MoGe-2 ViT-S normal checkpoint** with the tensor names and shapes published by
`getImageGeometryWeightLayout()`. Choose a local clip or explicitly
start the camera. Camera access requires a secure context such as HTTPS or localhost, permission,
and a browser with WebGPU. The clip and all intermediate outputs stay in the browser. The sole
external request made by this example is for the caller-selected weights. The shared weight cache
verifies the digest and length. The example checks the device's buffer limits and its 256 MiB
packed-weight budget before fetching, then uploads the verified tensors for the source session.
The decoded checkpoint length is capped separately at 256 MiB.

Video mode submits only new presented frames and preserves their sequence. Clips use their
media timestamp. Cameras use the browser presentation timestamp, which continues to advance
when a camera stream omits media time.
The clock also shows the separate analyzed-frame count. Scheduler lineage and stage ages use the
source sequence, so skipped frames count toward age. MoGe-2 runs at a lower cadence. Between
inferences, Lucas–Kanade transports masks and supplies a display-only depth stand-in. Its
gather keeps the previous camera's axial Z. The map keeps the last accepted camera pose, and
only replay has a calibrated between-frame pose for metric reprojection. Live scale fitting
withholds the display-only reference and carries the unit-scale prior. Odometry fits the same fresh,
scale-corrected depth and validity used by fusion against the last accepted RGB-D keyframe.
A failed fit skips integration and preserves that keyframe for recovery. Recovery requires enough
overlap with the retained view. After an extended loss, start a new source session to establish a
new map origin.

The optional video calibration takes `fx`, `fy`, `cx`, and `cy` in displayed video pixels with
integer pixel centres. Use the raster after aspect correction and rotation. Supply all four for
an undistorted, zero-skew pinhole. The video tensor's
centre crop maps that calibration to the 160 × 96 working image for odometry, obstacle lifting,
box fitting, TSDF, and occupancy. MoGe-2 supplies the axial depth through its own camera estimation.
Leaving the fields blank uses the example's fixed working-grid pinhole. A source resolution change
ends the session so a new session can establish its calibration.

Scene queries measure separation between oriented boxes fitted from visible depth samples.
Replay uses the fixture labels as persistent IDs. Live video assigns up to three persistent map
slots from localized fitted boxes. A fit within 0.35 m of one retained centre updates that slot
when it is the only contender. An unmatched fit can use an empty slot. Ambiguous fits, failed fits,
and new fits without space leave existing slots alone. The current mask uses these same IDs, and a
failed pose or unconverged component pass keeps the previous reference for flow propagation. Both
modes retain each slot's last usable box and source stamp when the object is absent. This bounded
association assumes static obstacles and can lose correspondence as visible support changes. If
the component table truncates, the whole observation is withheld and masks keep propagating.
Live objects have geometric IDs. Starting a new source resets the map, path, and observations.

## Resident pipeline

- Replay RGB is rasterized to a padded RGBA8 buffer and copied to the same sampled-texture
  input used for video. `GPUVideoFrameTensor` publishes planar RGB and source identity. Video frames
  enter through luma.gl `Texture.copyExternalImage`.
- `PerceptionScheduler` admits observation, fresh depth, tracking, mapping and route bundles.
  The example submits at most one analysis frame at a time and requests optional timestamp queries.
  Video keyframes use the scheduler's 10 Hz periodic target with measured-cost admission.
  Live routes use the remaining frame budget and stay pending when they need another frame.
  Keyframe work beyond the 1,000 ms ceiling leaves the display running and reports that fresh
  depth is paused. The example exercises cadence and admission with one fixed 160 × 96
  working resolution.
- Replay retains the last fresh depth and its camera, then `GPUDepthReprojection` projects it
  directly into the current view. `GPUDepthScaleConsistency` uses up to 63 aligned replay
  samples. Propagated references can adjust the scale mean while preserving the predicted
  variance. That prediction uses elapsed source frames since the previous successful scale
  submission, including skipped frames, and starts with a one-frame gap.
  Replay and video use `GPUObjectPropagation` to compose backward fields to the last fresh mask
  before sampling it.
- `GPUDepthOdometry` lifts up to 384 flow-derived matches. `GPUDepthUnprojection` supplies
  camera-frame points to `GPUObjectBoxes3D` and world-space ray endpoints to occupancy.
  Bootstrap fits the fresh depth samples to themselves and requires the same support and rank
  checks as tracking. Live odometry requires the model's completeness certificate and, once
  anchored, convergence of flow against that anchor. This gates persistent geometry while the
  display can still show approximate depth and flow.
  `GPUObjectBoxTransform` moves each usable box record into the map frame.
  `GPUDepthTSDFFusion` and
  `GPUVolumeOccupancyFusion` use the same 32 × 12 × 32, 0.25 m voxel grid. Surface samples are
  shown directly from observed TSDF cells. The side map checks the middle height band for hits,
  requires free evidence in both central navigation layers, and leaves a one-cell clearance margin.
- `GPUCostDistance` and `GPUCostDistancePath` publish a D8 route from a nearby traversable cell
  reached by a bounded four-neighbour search from the camera through observed free cells.
  Each map or goal update invalidates the previous route. An empty overlay can indicate an
  unobserved camera cell or goal, a blocked corridor, or an exhausted solve.
- `GPUObjectRelations` computes separation from the resident observed box records.
  `SpatialPerceptionQuery` dispatches the scene and box questions. The on-demand GPU answer
  includes the relation producer's completeness certificate and validity diagnostics. The live
  center-depth answer requires a fresh certified pixel. Replay also answers from pose-reprojected
  depth. The luma.gl WebGPU display uses resident buffers directly.

## Tests

The example-local config selects these specs from the repository root:

```sh
yarn exec vitest run --config examples/perception/walkaround/vitest.config.ts --project walkaround-node
yarn exec vitest run --config examples/perception/walkaround/vitest.config.ts --project walkaround-headless
```

The headless project requires Chromium and a working WebGPU adapter. The reference enumerates
the six faces of each room solid independently of the shader's slab traversal. The composition
fixtures also exercise cropped pinhole lifting, live slot reassociation, source-frame gaps,
propagated scale variance, and route invalidation after a goal, map or pose change.
