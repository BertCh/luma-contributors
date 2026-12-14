# From sample columns to raster layers

Use `useIDW` for inverse-distance weighting or `useKriging` for local ordinary kriging.
Both pass storage buffers directly to the spatial analysis contributors on the WebGPU
device borrowed from `<Analysis>`. Mount the following component under
`<AnalysisDeckGL>` and supply observations on that same device.

```tsx
import type {Buffer} from '@luma.gl/core/api';
import {RasterMap, useIDW} from '@luma-contributors/react';

const surface = {
  bounds: [-122.53, 37.69, -122.35, 37.84],
  width: 512,
  height: 512,
  sampleCount: 640,
  maximumNeighborCount: 16,
  geographic: true
} as const;

function Temperature({positions, values, radius, power, revision}: {
  positions: Buffer;
  values: Buffer;
  radius: number;
  power: number;
  revision: number;
}) {
  const {result, error} = useIDW(surface, {
    positions, values, revision,
    settings: {searchRadius: radius, power, neighborCount: 12, minimumNeighborCount: 3}
  });
  if (error) throw error;
  return result && (
    <RasterMap {...result} imageCoordinateSystem="lnglat" domain={[8, 28]} />
  );
}
```

Positions are packed float32 pairs and observations are packed float32 scalars,
both starting at byte zero. A sample mask requires `masked: true` and a packed
uint32 `mask` buffer where zero excludes a sample. All inputs require `Buffer.STORAGE`.
The caller owns them. Nonfinite positions, samples outside the inclusive index
extent and NaN values are ignored. By default the index covers the output bounds.
Give `indexBounds` a wider extent to include surrounding observations near edges.

The output covers the outer cell edges `[west, south, east, north]`, predicts at
cell centers and starts with the northernmost row. Native planar units are the
default. For `geographic: true`, positions and bounds are longitude/latitude in
degrees, the search radius and variogram range are meters and the neighbor search
wraps across the antimeridian. Use ordered extents within the world bounds.
For submeter work prefer local planar coordinates to absolute float32 degrees.

## Controls and diagnostics

Keep setup stable across renders. The setup key includes grid dimensions and placement,
sample count, index extent and resolution, metric, mask presence and neighbor capacity.
The graph compiles once per active setup and reuses its allocations. Each run rebuilds
the sample index on the GPU so in-place changes to positions are respected. The
default index aims for four samples per cell. Set `indexGridSize: [columns, rows]`
for a different distribution. A finite radius usually avoids scanning the whole domain.

Change numeric settings directly from React. A new buffer identity, a new input
`revision` or the hook's `run()` will refresh the output. Use `{mode: 'manual'}`
as the third argument to run only on request. Changing a map palette or opacity
does not invalidate the interpolation. Mounted hooks under one provider share a
result when setup, input buffers, revision and control values match. Inline
settings objects and a new variogram object with identical fields are safe.

- IDW returns float32 `values` and uint32 `counts`. The radius-only default includes
  every eligible neighbor. For a bounded nearest-neighbor query, configure
  `maximumNeighborCount` and choose a positive `neighborCount` within it. Set
  `power: 0` for equal weights or `taper: 'modified-shepard'` for a finite-radius taper.
- Kriging returns float32 `values` and float32 `variance` in squared observation units.
  Set the capacity between 1 and 16. The default is 16. Supply an appropriate fitted
  variogram. For example, these illustrative parameters use an effective range of 3 km.

```tsx
const prediction = useKriging(surface, {
  positions, values, revision,
  settings: {
    searchRadius: 5000,
    neighborCount: 12,
    minimumNeighborCount: 4,
    variogram: {model: 'exponential', nugget: 0.1, sill: 1.8, range: 3000}
  }
});
```

An exact sample hit takes precedence over the minimum count. Missing predictions,
including unreliable kriging solves, are NaN. The raster layer hides them.
Kriging with `diagnostics: true` exposes separate uint32 counters for invalid or
unsupported cells and for numerically unresolved cells. Result grid metadata
is immutable.
To visualize uncertainty, supply `values={result.variance}` after `{...result}`
with its own domain. To derive terrain from interpolated elevation, pass
`grid: result.grid`, `elevation: result.values`, `retainElevation: result.retain`
and `revision: result.revision` to `useTerrainDerivatives` in a child component.
Select `cellSizeMode: 'geographic'` for a longitude/latitude grid.

## Command submission and ownership

`idwPipeline` and `krigingPipeline` are reusable definitions. Outside React, await
`createIDWSession(device, setup)` or `createKrigingSession(device, setup)`.
Call `session.run(input)` to submit immediately, or call
`session.encode(commandEncoder, input)` to record into a borrowed frame encoder
before downstream GPU work. Submit that encoder before encoding the same session
again. Settings and output buffers are shared across runs. Only changed settings
are uploaded, 36 bytes for IDW or 48 bytes for kriging. No prediction data returns
to the CPU. A result describes queued GPU work, so subsequent consumers must use
the same queue in order.

Always call `session.destroy()` when finished. The next run overwrites the same
outputs. A consumer can hold `const release = result.retain()` until it has
submitted its last use, then call `release()`. This extends allocation lifetime
while later runs can overwrite the raster. Check `result.isCurrent()` before
using a delayed read. Use separate sessions for simultaneously
visible predictions from different inputs.
