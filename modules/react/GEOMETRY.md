# Point-in-polygon joins and zonal statistics

Use `usePointInPolygon` for observations assigned to a fixed polygon coverage. The join
writes a polygon row for each input point and a count for each polygon feature. Pass
a measurement per observation to also compute the finite-value count, sum, mean,
minimum and maximum. Select a band in the map without running the join again.

## Map counts and measurements

Supply a stable `PolygonDataset` and packed point coordinates. The following component
can be mounted inside `AnalysisDeckGL` under an `Analysis` provider. The parent chooses
`band` and an appropriate display domain for that band.

```tsx
import type {Buffer} from '@luma.gl/core/api';
import {Choropleth, type PolygonDataset, usePointInPolygon} from '@luma-contributors/react';

type CoverageProps = {
  data: PolygonDataset;
  positions: Float32Array | Buffer;
  values: Float32Array | Buffer;
  pointCount: number;
  band: 'count' | 'mean' | 'maximum';
  domain: readonly [number, number];
  positionRevision: number;
  valueRevision: number;
};

function Coverage({band, domain, ...input}: CoverageProps) {
  const {result, error} = usePointInPolygon({...input, geographic: true, verify: true});
  if (error) throw error;
  if (!result?.statistics) return null;
  return (
    <Choropleth
      data={input.data}
      values={band === 'count' ? result.counts : result.statistics[band]}
      valueFormat={band === 'count' ? 'uint32' : 'float32'}
      domain={domain}
      retainAnalysis={result.retain}
    />
  );
}
```

- Positions are contiguous float32 XY pairs. Measurements are contiguous float32
  scalars. Both begin at byte zero. GPU inputs require STORAGE usage and the analysis
  device. Keep them alive until the session releases them. Host arrays share the
  [resident column cache](README.md#local-moran-data-and-lifetime).
- Omit `values` for a counts-only workflow. The session then skips allocation,
  compilation and execution of the reduction graph. `pointFeatureRows` contains
  uint32 polygon feature rows, with `0xffffffff` for unassigned points. All count
  fields are uint32. A feature with no finite observations has a sum of zero
  and NaN for its mean and extrema.
- The polygon layout is [the same as the map](README.md#local-moran-data-and-lifetime).
  Replace the dataset after edits. Use planar coordinates by default, or set
  `geographic: true` for longitude and latitude with straight edges in degrees.
  Prepare crossing or polar rings before supplying geographic data.
- `boundaryRule` defaults to `'half-open'` so an interior shared edge has a single
  owner. Use `'open'` to exclude boundaries or `'closed'` to include them. The lowest
  polygon row wins multiple qualifying matches. The point counts measure assignments.
- The session uploads geometry once and compiles two independent graphs when values
  are supplied. The first submission encodes membership and reduction on one encoder.
  A change of values or `valueRevision` only runs the reduction. Replace positions or
  advance `positionRevision` to recompute membership. Advance the corresponding revision
  for in-place writes. Calling `run()` with unchanged inputs forces a complete refresh.
- `result.readRow(featureIndex)` gathers just one feature. The payload is 4 bytes
  for counts alone and 24 bytes with summaries. All output buffers are reused.
  Use the result's `revision` for downstream in-place updates or `joinRevision` for
  consumers that only need membership.

## Completeness and capacity

The default candidate budget is eight bounding-box matches per point on average,
capped by the number of possible pairs. Set `candidateCapacity` for denser or
overlapping coverages. Without verification, partial results are possible. Check
the GPU `status` scalars in a downstream pass or call `await result.readStatus()`
and require `complete` before reporting the statistics. On overflow,
`candidateCount` of `0xffffffff` is a lower bound. Retry with an exact count
when it fits contributor limits, device storage-binding limits and available
memory. Larger retries can enable edge-slab scratch. If a retry cannot fit,
batch points, partition the coverage or reduce overlap.

As in the example, `verify: true` rejects incomplete joins before showing the result.
It reads one 12-byte status block per assignment or 20 bytes in geographic mode.
The report is frozen and shared across value changes. If a status read fails,
the next request retries it. With the default `verify: false`, submission and
rendering perform no status readback.

Each new run invalidates the previous result's `readRow` and `readStatus` methods,
even if it reuses the join. Check `result.isCurrent()` before displaying an
asynchronous response. Retaining buffers keeps them allocated after teardown,
but the result can no longer be inspected.

Outside React, call `await createPointInPolygonSession(device, {data, pointCount,
statistics: true, verify: true})`, then `await session.run({positions, values})`.
Call `session.destroy()` after use. Release each custom consumer with the callback
returned by `result.retain()`.

## Join resident GeoArrow polygons

Pass the result of [`useGeoArrowGeometry`](GEOSPATIAL.md) directly as `data`
to bind polygon or multipolygon buffers without uploading geometry again. The
session pins the upload and preserves its feature order, including empty rows.
Point coordinates must use the same units, axes and stored origin as the polygons.
Use zero local origin for geographic checks. For a local projected frame, apply
the same local origin to points and polygons and leave `geographic` false.

```tsx
import {usePointInPolygon, type PointInPolygonOptions} from '@luma-contributors/react/geometry';

export function useVerifiedJoin(
  residentPolygons: PointInPolygonOptions['data'],
  projectedPoints: PointInPolygonOptions['positions'],
  pointCount: number
) {
  return usePointInPolygon({
    data: residentPolygons,
    positions: projectedPoints,
    pointCount,
    verify: true
  });
}
```

For a Deck choropleth supply a corresponding display `PolygonDataset` in the
same feature order. The join's status covers containment and candidate capacity.
Check the producer's own CRS, precision and upstream status at ingestion.
