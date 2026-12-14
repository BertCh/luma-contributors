# Point clouds to elevation and canopy rasters

`usePointCloudSurfaces` turns a classified XYZ cloud into three aligned raster bands on
Deck's WebGPU device. Select a band or change the color domain in React. Neither
interaction updates the point index or initiates a buffer read.

## Map a local tile

Mount this component inside `AnalysisDeckGL` under an `Analysis` provider. Use a
Cartesian view with the same coordinate system as the point cloud. The example
covers a 256 by 256 metre tile using half-metre cells.

```tsx
import type {Buffer} from '@luma.gl/core/api';
import {usePointCloudSurfaces} from '@luma-contributors/react/pointcloud';
import {RasterMap} from '@luma-contributors/react/terrain';

type TileProps = {
  positions: Buffer;
  classifications: Buffer;
  pointCount: number;
  origin: readonly [number, number];
  groundClass: number;
  revision: number;
  band: 'terrain' | 'surface' | 'canopy';
};

function Tile({origin, band, ...input}: TileProps) {
  const {result, error} = usePointCloudSurfaces({
    ...input,
    grid: {origin, cellSize: 0.5, width: 512, height: 512}
  });
  if (error) throw error;
  if (!result) return null;
  return (
    <RasterMap
      {...result}
      imageCoordinateSystem="cartesian"
      values={result[band]}
      domain={band === 'canopy' ? [0, 30] : [40, 180]}
    />
  );
}
```

For a render-prop subscription, wrap linked views in `PointCloudSurfaces` with
the same options as the hook. Its children receive `{status, result, error, run}`.
Consumers with equal input buffers, revision, grid and settings share one execution.

The input buffers are borrowed, start at byte zero and require `Buffer.STORAGE`.
Supply tightly packed float32 XYZ and one uint32 classification per point. Reuse
buffers from a GPU producer directly or upload arrays once when loading a tile.
Use local coordinates to preserve precision. The origin denotes the minimum X
and Y in that local frame. Bounds are in those units, without reprojection.
Rows run south from maximum Y by default. For grids with `rowDirection: 'north'`,
`result.flipY` tells `RasterMap` to invert the display rows.

| Field | Stored values |
| --- | --- |
| `terrain` | Minimum elevation among ground points, class 2 by default |
| `surface` | Maximum elevation among finite points |
| `canopy` | Surface minus terrain where ground exists and the difference fits float32 |
| `coverage` | uint32 bit flags for any point (1), ground (2) and canopy overflow (4) |
| `samples` | With `sampleHeights: true`, one relative height and one status word per point |

The default `surfaceNoData: 'nan'` derives a validity mask for each band from
`coverage`. A GPU conditional pass per band writes NaN to unsupported cells
and preserves valid zeros. Use `surfaceNoData: 'coverage'` to skip those
passes and keep the raw bands. Use the coverage bits to distinguish absent
values from valid zeros. Sampling uses the terrain cell beneath each point
and has its own validity status. Read a sampled height only where
`samples.status` is zero.

## Update and compose

Check `result.isCurrent()` before using delayed inspection data. A lease keeps
storage allocated while later runs may overwrite its contents.

- Change the lower-left origin, cell size or ground class without recompilation.
  The hook passes them as scalar controls. Changing the dimensions, row direction,
  membership mode, point count or sample selection requires a different graph.
- Replace a buffer to rebind it. After in-place writes, increment `revision` or call
  `run()`. For deferred work set `mode: 'manual'` and call `run()` when ready.
- `result.grid` is raster metadata. Feed `result.terrain` directly to
  `useTerrainDerivatives` as `elevation`, passing `result.retain` as
  `retainElevation` and `result.revision` as `revision`. A consumer that needs
  several bands can use a single result.

For one GPU submission, compile the sessions once and keep a shared, fixed grid.
The example uses the same device for both passes.

```ts
import {getRasterMetadataFromPointCloudGrid} from '@luma-contributors/analysis/pointcloud-analysis';
import {createPointCloudSurfacesSession, createTerrainSession} from '@luma-contributors/react';

const surfaces = await createPointCloudSurfacesSession(device, {pointCount, grid});
const terrain = await createTerrainSession(device, {grid: getRasterMetadataFromPointCloudGrid(grid)});

// Once per update, before drawing the result
const encoder = device.createCommandEncoder();
const tile = surfaces.encode(encoder, {positions, classifications, groundClass});
const relief = terrain.encode(encoder, {
  elevation: tile.terrain,
  retainElevation: tile.retain,
  azimuthDegrees: 270
});
device.submit(encoder.finish());
```

Inside `useAnalysisFrame`, borrow its encoder and leave submission to Deck. When
only lighting changes, run the terrain pass alone using the retained tile. For
standalone surface rendering, `surfaces.run(input)` handles submission. To move a
standalone tile, override `input.window` with `{origin, cellSize}`. Keep downstream
raster metadata synchronized with that window.

Submit before reusing the same session or releasing its inputs. The next run
overwrites previous outputs. On teardown call `terrain.destroy()` and
`surfaces.destroy()`. A layer holding a result through `retain()` must call its
release callback on detach. `RasterMap` handles that automatically.
