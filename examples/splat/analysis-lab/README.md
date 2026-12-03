# Gaussian Splat Analysis Lab

Gaussian Spatial Analysis compares GPU products for the same synthetic Gaussian splat scene. Use the divider to compare the orbit RGB image with a registered raster or point cloud. North-up maps, sections, and LiDAR occupy the right pane with their full extent visible. Drag to orbit, scroll to zoom, and Shift-drag or right-drag to pan. Hover over the orbit image to probe expected depth, median depth, opacity, and standard deviation.

## Start

Use the Node version in the root `.nvmrc` (22.23.4). With dependencies already installed, run this from the repository root.

```sh
node node_modules/vite/bin/vite.js examples/splat/analysis-lab \
  --config examples/splat/analysis-lab/vite.config.ts --configLoader runner --host localhost
```

Open the address printed by Vite in a WebGPU-enabled Chromium browser. After the example has been added to the root Yarn workspace and lockfile, `yarn start` within the example runs Vite. The example also has `build`, `serve`, and `typecheck` scripts.

Try `?scene=small&lens=lidar&size=320` for the scanner or `?scene=worked&lens=difference&split=0.46&size=161` for the three-splat ray.

Open `/resident-scene-scenario/` relative to the Lab server root to compare stored water and
virtual camera depth after one runoff step with and without rain. Expand **Packed GPU readback**
to inspect the fields and byte offsets in the 248-byte report. See the
[resident scene-to-scenario worked composition](../../../docs/api/splat-analysis.md#resident-scene-to-scenario).

## Lenses

| Lens ID | What it measures | Contributors |
| --- | --- | --- |
| `rgb` | Premultiplied RGB composited in camera-depth order | `GPUSplatAttributeRaster` |
| `expected` | Blending-weighted mean camera z | `GPUSplatDepth` |
| `median` | Camera z of the first splat where accumulated opacity reaches 50% | `GPUSplatDepth` |
| `difference` | Median minus expected depth, in metres | `GPUSplatDepth` |
| `first-surface` | Camera z of the first splat to reach the chosen opacity | `GPUSplatDepth` |
| `normals` | Shortest covariance axes blended and oriented toward the camera, in east/north/up coordinates | `GPUSplatNormals` |
| `ambiguity` | Blending-weighted population standard deviation of depth, modulated by opacity | `GPUSplatDepthVariance`, `GPUSplatCoverage` |
| `anisotropy` | Blending-weighted linearity `(largest scale − middle scale) / largest scale` | `GPUSplatShapeStatistics`, `GPUSplatAttributeRaster` |
| `points` | Expected-depth positions with gathered RGB | `GPUSplatDepthToPointCloud` |
| `elevation` | North-up elevation at the first surface, coloured by elevation and modulated by terrain hillshade | `GPUSplatToDSM`, `GPUTerrainDerivatives` |
| `section` | Gaussian occupancy within the vertical cutting plane, plus an elevation profile along its trace | `GPUSplatCrossSection`, `GPUSplatElevationProfile` |
| `viewshed` | Ground-target transmittance classifications from an adjustable observer | `GPUSplatViewshed` |
| `lidar` | First returns from a 12-channel spinning scanner, coloured by range over north-up relief | `GPUSplatRayGrid`, `GPUSplatSimulateLiDAR`, `GPUSplatToDSM`, `GPUTerrainDerivatives` |

The point cloud uses depth unprojection so each point traces back to the same pixel as the depth lens. Amber points have usable positions and unavailable colour. The LiDAR rays sample the original Gaussians through the 3D grid. Return points share the DSM hillshade’s north-up extent. Use the minimum-range control to exclude geometry around the scanner. The mountain starts at 36 m to clear the tower, and the status strip reports beams fired, first returns and no returns. Scanner yaw and tilt update the scan on demand.

## Synthetic survey and limits

The seeded mountain scenes have 20,451 and 150,063 splats. Terrain discs follow the procedural heightfield normal. The semi-transparent crowns form layers above the terrain, and the cliff has elongated splats. The summit tower places the default observer and scanner. The survey uses a fictional east/north/up frame in metres. Add the false origin (500,000 E, 200,000 N, 100 H) to express a local point in fictional survey coordinates. The frame has no assigned CRS or real-world location.

The three-splat scene puts centres at camera depths 3, 6, and 10 m. The centred weights are 0.3000, 0.5250, and 0.0875. The table compares GPU readback against the analytic mean 5.40 m, median 6 m, opacity 91.3%, and population standard deviation 2.03 m. After an orbit change, reset the camera to align the centre ray again. Depths in the orbit products are camera z. LiDAR returns are ranges along beams.

The lab caps the longest analysis raster axis at 960 pixels, scales down for the device’s storage binding limit, and sizes the presentation separately for device pixel ratio. Continuous views use bilinear display sampling with validity masks. Viewshed classes and the raw probe use nearest-pixel sampling. Above 448 pixels, larger tiles maintain the original pair budgets of up to 12 slots per row for the default mountain and 24 for the small mountain. The three-splat scene reserves one slot per row per tile. Ray-grid budgets are 24, 72, and 96 slots per row for default, small, and worked scenes. Close or grazing views can exhaust a budget. The strip under the stage shows the frame and active-lens results and labels them incomplete when a contributor signals loss. The side panel lists all GPU diagnostics.

The viewshed uses one observer camera covering a 170-degree downward field. It evaluates each ground target 1.5 m above the procedural terrain and displays outside-camera cells and occluded cells separately. The observer frame uses geometric projected opacity with zero screen-space low pass. It includes splat centres at positive normal float32 camera depths, including nearby tower components. When the frame or query loses candidates, the map marks in-frame cells unresolved and keeps outside-camera cells distinct. The mountain is the intended scene for maps, scanning, and terrain profiles. The worked scene is intended to validate its centred orbit ray.

The lab keeps the current lens-group graph live. RGB, camera depth, coverage and dispersion run together for the split and the probe. Each other lens runs its own additional branch. The graph is reused for camera, thresholds, section, observer, sun and scanner changes. Changing scene, raster size or group rebuilds that graph. If the full scene exceeds the startup memory budget, the lab retries once with the small scene and a cap of at most 448 pixels. Status, probe and profile transfers are asynchronous and happen after submission.

## Browser smoke-test interface

- `scene=small|default|worked` selects the initial scene. The default is the full mountain.
- `lens=<id>` selects an initial lens from the table. The default is `ambiguity`.
- `split=0..1` gives the fraction of the stage reserved for orbit RGB.
- `size=<pixels>` caps the longest analysis axis. The presentation preserves the stage aspect ratio.
- `window.splatAnalysisLab.ready` resolves after the first requested frame is submitted, its readback has completed, and the status is visible.
- `window.splatAnalysisLab.lensIds` lists all available IDs. Await `setLens(id)` for a fresh presentation and status.
- `getStatus()` returns the latest scalar values per presented lens. The scan reports `LiDAR.beamsFired`, `LiDAR.firstReturnCount` and `LiDAR.noReturnCount`.
- `getProbe(column, row)` is asynchronous. Use zero-based orbit raster coordinates, with row zero at the top. Read the raster dimensions from `#view` attributes `data-raster-width` and `data-raster-height`. Invalid depths and dispersion are `null`. The probe keeps raw accumulated `opacity` and provides its separate `opacityValid` flag. Hover samples the last pixel in a move and refreshes when a new frame is presented.
- `debug` enables the luma.gl WebGPU debug scopes.
- `errors` contains luma.gl, native WebGPU, and page errors. The page shows these in its message area.
