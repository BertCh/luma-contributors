# Terrain and raster layers

Use one `useTerrainDerivatives` call for a DEM. Pass the same result to as many
`TerrainMap` layers as needed. This example expects a north-up 512 × 512 elevation
grid in metres, sampled at regular longitude and latitude intervals.

```tsx
import {Analysis, AnalysisDeckGL, TerrainMap, useTerrainDerivatives} from '@luma-contributors/react';

const grid = {
  width: 512,
  height: 512,
  affine: [0.001, 0, -123, 0, -0.001, 38],
  pixelInterpretation: 'area'
} as const;
const bounds = [-123, 37.488, -122.488, 38] as const;

function Relief({elevation, azimuth}: {elevation: Float32Array; azimuth: number}) {
  const {result, error} = useTerrainDerivatives({
    grid, elevation, cellSizeMode: 'geographic', azimuthDegrees: azimuth, altitudeDegrees: 45
  });
  if (error) throw error;
  if (!result) return null;
  return (
    <>
      <TerrainMap result={result} band="elevation" bounds={bounds} domain={[0, 1200]} />
      <TerrainMap result={result} band="hillshade" bounds={bounds} opacity={0.55} />
    </>
  );
}

export function MapView({elevation, azimuth}: {elevation: Float32Array; azimuth: number}) {
  return (
    <Analysis>
      <AnalysisDeckGL initialViewState={{longitude: -122.744, latitude: 37.744, zoom: 9}}>
        <Relief elevation={elevation} azimuth={azimuth} />
      </AnalysisDeckGL>
    </Analysis>
  );
}
```

- Keep `grid` and `elevation` stable. Live CPU arrays share one upload per device. Replace
  it on edits. A WebGPU storage buffer on Deck's device binds directly. Both inputs
  require one packed float32 per cell in row-major order. For an upstream GPU result,
  pass its `retain` as `retainElevation` and change `revision` or call `run()` after
  writing into the same buffer.
- Changing `azimuthDegrees`, `altitudeDegrees` or `zFactor` updates eight floats and
  resubmits the compiled terrain graph. The Sobel passes and fused derivative kernel
  reuse storage. Outside React, await `createTerrainSession(device, {grid})`,
  call `session.run({elevation, ...settings})` and finish with `session.destroy()`. Each run overwrites
  the previous bands. No pass reads them back.
- `TerrainMap` draws `slope` in degrees, `aspect` clockwise from north with flat areas
  in gray, `hillshade` in [0, 1], or `elevation` with a caller-supplied domain. Changing
  the band, palette, domain or opacity only affects drawing. Missing cells are
  transparent. Set `noDataValue` for an elevation sentinel.
- Use `cellSizeMode="uniform"` for constant ground units, `"web-mercator"` for
  EPSG:3857 metres or `"geographic"` for degrees. The renderer expects axis-aligned
  grids with columns increasing east for compass aspect. Supply outer cell edges
  in Deck layer coordinates.
  Reproject other grids before mapping. For tiled derivatives supply neighboring
  samples and crop to the core separately to avoid border artifacts.
- To display another GPU raster directly use
  `<RasterMap values={buffer} width={512} height={512} bounds={bounds} imageCoordinateSystem="lnglat" domain={[0, 1]} />`.
  Pass `retain` from the buffer owner when available. Deck samples the nearest cell
  directly in the fragment shader. Use `flipY` for south-first rows.

For delayed inspection, check `result.isCurrent()`. When calling
`readRasterProfile`, pass the result’s `isCurrent` callback so it checks before
the copy and after mapping. A lease keeps storage alive between runs that can
overwrite it.

## One submission for interpolation and derivatives

Prepare `interpolation` and `terrain` once with matching grid edges, dimensions and
coordinate units. Use the same device as Deck. Write new sample values before
recording the next frame. This path only uploads scalar controls when they change.

```ts
const encoder = device.createCommandEncoder();
const predicted = interpolation.encode(encoder, samples);
const relief = terrain.encode(encoder, {
  elevation: predicted.values,
  retainElevation: predicted.retain,
  azimuthDegrees: 270
});
device.submit(encoder.finish());
```

Submit before reusing either session or releasing the inputs. The same pattern works
inside an analysis frame callback using its encoder. The callback's owner submits it.
