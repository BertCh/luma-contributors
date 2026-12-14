# Project and slice Gaussian splats

`useSplatRaster` binds packed Gaussian columns on the WebGPU device owned by the host
or Deck. It runs `GPUSplatFrame` and either `GPUSplatCoverage` for orthographic and
perspective cameras or `GPUSplatCrossSection` for slice cameras. All outputs remain
on that device. The same pipeline handles camera motion, mask edits and threshold changes.

## A horizontal section

Mount this component inside `AnalysisDeckGL` with a Cartesian orthographic view. The
example covers a 64 × 64 scene-unit square. Increasing the elevation moves the plane.
Increasing the alpha cutoff changes which Gaussians contribute. Switching bands only
changes the displayed buffer.

```tsx
import {getSplatSliceCamera} from '@luma-contributors/analysis/splat-analysis';
import {useSplatRaster, type SplatScene} from '@luma-contributors/react/splat';
import {RasterMap} from '@luma-contributors/react/terrain';

function Section({scene, elevation, cutoff, band}: {
  scene: SplatScene;
  elevation: number;
  cutoff: number;
  band: 'opacity' | 'density';
}) {
  const camera = getSplatSliceCamera({
    origin: [-32, 32, elevation],
    columnDirection: [1, 0, 0],
    rowDirection: [0, -1, 0],
    pixelSize: 0.125
  });
  const {result, error} = useSplatRaster({
    scene, camera, width: 512, height: 512, minimumAlpha: cutoff
  });
  if (error) throw error;
  if (!result) return null;
  return (
    <RasterMap
      width={result.width} height={result.height}
      bounds={[-32, -32, 32, 32]} imageCoordinateSystem="cartesian"
      values={result[band]} domain={band === 'density' ? [0, 4] : [0, 1]}
      retain={result.retain}
    />
  );
}
```

## Data and controls

Supply a positive `scene.rowCount` and same-device luma buffers with `Buffer.STORAGE`
usage. Columns start at byte zero. Keep them alive through submission. Use local
Cartesian coordinates and one common length unit.

| Scene field | Packed row | Meaning |
| --- | --- | --- |
| `positions` | float32 × 3 | Center |
| `scales` | float32 × 3 | Positive one-sigma lengths |
| `rotations` | float32 × 4 | Nonzero quaternion in w, x, y, z order |
| `opacities` | float32 | Linear opacity in [0, 1] |
| `mask` (optional) | uint32 | Zero skips the row |

Inline camera values are compared by component. Camera kind, image dimensions,
tile size, pair capacity, per-tile walk limit, mask presence and row count determine
the compiled session. A new column binding, camera pose, `supportSigma` or
`lowPassVariance` updates the frame. Increment `revision` after in-place GPU writes.
Changing just `minimumAlpha` or `minimumOpacity` reuses the projected records,
sorted tile pairs and offsets. `frameRevision` tracks projections and `revision`
tracks raster evaluations. Use `mode: 'manual'` to compute only on request.

`opacity` and `density` are float32. Projected density sums capped alpha along the
bounded front-to-back walk. Slice density sums uncapped Gaussian values at the plane.
Density can exceed one. `count` and `validity` are uint32. All bands have one row
per pixel with the top row first. Invalid slice pixels have zero-valued bands.
A projection reports validity separately from its continuous measurements.

## Check for partial results

The default frame capacity from `getGPUSplatFrameCapacityPlan` budgets up to
16 tile pairs per row. The tile walk defaults to 4096 candidates. Inspect the
resident `result.status` buffers in downstream work. Before accepting quantitative
results, check for truncation, projection precision loss and invalid input rows.
For an explicit UI check, `await result.readStatus()` maps six words (24 bytes).
Requests share one frozen report per result. A failed read can be retried without
recomputing the raster. A newer result or session teardown invalidates pending
reads even when storage is retained. Check `result.isCurrent()` before displaying
the response.

- `pairOverflow` indicates dropped pairs. Increase `pairCapacity` to `requiredPairs`
  when device and contributor limits allow it.
- `candidateOverflow` indicates a potentially partial raster. Check pair capacity
  and `precisionCullCount`, then increase `maximumTileSplats` if needed.
- `precisionCullCount` counts numerically unusable projections. Recenter distant
  scenes to reduce float32 error. `invalidCount` counts invalid unmasked rows.

## Direct encoding

For a custom loop, create a session once with
`await createSplatRasterSession(device, {rowCount, width, height, cameraKind, masked})`.
Call `session.run({scene, camera})` to project and composite in one submission, or
`session.encode(commandEncoder, {scene, camera})` inside `useAnalysisFrame`.
The latter always records projection and leaves submission to Deck. Submit once
before reusing the session, inspecting a result or freeing inputs. Call
`session.destroy()` on teardown. Retention protects the allocations across Deck
layer replacement. A later run can overwrite their contents.
