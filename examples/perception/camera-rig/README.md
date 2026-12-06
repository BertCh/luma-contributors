<!-- SPDX-License-Identifier: MIT -->
<!-- SPDX-FileCopyrightText: Copyright (c) vis.gl contributors -->

# Camera rig

Four simulated cameras watch two carts pass a central partition. The views use distinct clock offsets, jitter and outages. The scene opens in deterministic replay with exact GPU-generated axial depth and instance IDs. It needs WebGPU and the repository dependencies. Replay starts without media permissions or model weights.

## Run

From the repository root with the repository's Node version selected and dependencies already installed:

```sh
node node_modules/vite/bin/vite.js examples/perception/camera-rig \
  --config examples/perception/camera-rig/vite.config.ts --configLoader runner --host localhost
```

Open the printed URL in a WebGPU-enabled Chromium browser. The individual example scripts work once the folder is included in the root Yarn workspace.

## Explore replay

Calibration uses CPU-projected target marks with deterministic pixel noise. The GPU solves the PnP and rig poses from those observations. The synthetic detector projects the scripted cart centres and checks visibility against the rendered instance raster. GPU association assigns global IDs from the resulting box records. The count tool reads the association count, while the track tool reads a host history of the sparse GPU track publications. TSDF fusion, bird’s-eye fusion, routing, and cross-view projection run on the GPU.

- Pause or advance one frame at a time. **Scene**, **Exact depth** and **Instance IDs** show the same four camera acquisitions. The readout reports corrected skew and each simulated clock offset. Dropped or out-of-tolerance views are excluded from that step.
- At replay ordinals 18 and 19 (display frames 19 and 20), only South and then West deliver a frame. The cart on the south side keeps its global ID as its camera membership changes. The detector's local slots are deliberately permuted across cameras. Both carts have the same semantic class. Their instance slots are 0 and 1, with 0xffffffff for background. Floor and wall returns keep their depth and use a separate surface raster for semantics. Visible cart detections publish full v1 boxes with per-camera pixel support. Display frame 31 drops all four cameras to demonstrate retained markers and gaps in the measured trails.
- Compare camera-to-world translations and rotation errors in **Rig calibration**. The example simulates a non-coplanar target capture with fixed subpixel noise. A second independent capture supplies a redundant North–South edge. GPU PnP supplies target-to-camera estimates after successful refinement within its 24-round budget. The table shows the incident translation residual before and after rig refinement. Camera North anchors the rig. Association and BEV bind the refined camera-to-rig buffer and rectified intrinsics directly. BEV also binds the rig-to-world transform for its Z-up height band. Reconstruction and cross-view queries use the same calibration in world coordinates.
- Switch the surround map among occupancy, semantics and camera coverage. The brighter frusta use estimated poses. The fainter frusta use ground truth. Click a map cell to request a least-cost route from the blue marker. Unknown cells and cells with obstacle evidence are barriers. Each BEV slot has separate capture availability and input completeness. Its input certificate requires a valid camera calibration and a complete whole-rig solve. A dropped slot can leave the other cameras' map usable. An incomplete admitted input blocks routing for that map. A complete outage withdraws the route immediately, including while paused, and the first recovered frame requests a new map. The route follows the D8 solver's diagonal convention and represents a point path.
- Click a source feed and choose a different destination camera. **Locate pixel** projects the source surface into the destination and reports visibility against its exact raster. The query result uses integer pixel centres. Molmo serialization converts to image-edge coordinates. At discontinuities the nearest destination depth can change the classification. **Count carts** reports retained global tracks. **Track selected cart** reports history through the selected snapshot and leaves unmeasured positions empty. Queries pause playback at the presented snapshot. Query instances expire when replay advances or resets.
- **Static reconstruction** shows the tallest near-zero TSDF voxel per XY column. The four camera updates share one voxel volume. The command graph sequences writes to that volume in camera declaration order. Moving instance pixels are excluded from the static volume and included in the current BEV.

The rig uses metres in a local Z-up world and OpenCV camera axes. Images are 64 × 48 with integer pixel centres. The BEV uses 16 × 16 cells of 0.75 m. The TSDF uses 32 × 32 × 12 voxels of 0.375 m, a 0.65 m truncation distance and a weight cap of 24. At the configured 12 Hz replay clock the scheduler requests mapping on the first frame and every two replay frames thereafter. A shared rig stamp advances track age by elapsed replay frames and identifies BEV history. Each camera's original capture stamp is kept separately. Geometry, labels, semantics, costs and reconstruction remain on the GPU between analysis and rendering. UI readback covers startup calibration, sparse tracks and route rows, requested answers and certificates. When both selected captures are fresh and their certificates pass, **Locate pixel** also reads the resident camera poses and pinholes (256 bytes) to validate and compose the current calibration. The room has four fixed cameras. A chain that estimates extrinsics with the rig calibrator can use at most six.

## Live inputs

Select **Live sources** to use four local video files or four distinct camera devices. Camera access requires HTTPS or localhost and permission. Devices use browser presentation timestamps, so alignment is bounded by browser and driver delivery. Recorded files use their media timestamps and share the shortest file’s timeline. All four files rewind together at that file’s end. Files must have finite positive durations and a common recording time origin. The example ships no clip.

RGB preview works without weights. To enable the per-camera MoGe-2 Small depth view, enter the URL, exact byte count and SHA-256 of a compatible caller-supplied safetensors checkpoint. The shared Walkaround loader checks the checkpoint size and GPU shard limits before fetching. The perception cache verifies the file before weights are packed. One completion fence covers each live batch and its canvas draw. Ticks during that batch skip submission and the next batch selects current frames. A depth request becomes due one second after the previous depth submission. GPU admission, fresh footage, and the in-flight fence determine when it runs. Fresh inputs use packed source stamps, and each depth view shows its source frame ID and age in frames. A checkpoint is fetched only when the caller starts sources with a URL. Camera and file frames remain local. Live input has no known common camera pose or object detector, so the surround map and scene queries describe replay only.

## Specs

The example owns a standalone Vitest configuration. From the repository root:

```sh
node_modules/.bin/vitest run --config examples/perception/camera-rig/vitest.config.ts --project node
node_modules/.bin/vitest run --config examples/perception/camera-rig/vitest.config.ts --project headless
```

The GPU suite compares the fixed scene against CPU oracles and checks a six-camera fixture with exact free and occupied cells. Replay cases exercise a failed admitted certificate, an independent camera dropout, retained history, elapsed track gaps, handovers, routing and saturated TSDF ordering. Node tests also simulate a pending camera permission request and unequal file durations. Browser and driver configuration must expose a usable WebGPU device.
