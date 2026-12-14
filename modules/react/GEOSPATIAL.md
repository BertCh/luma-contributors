# GeoArrow input and A5 cell statistics

The `@luma-contributors/react/geospatial` entry point connects Apache Arrow tables
to GPU geometry ports and aggregates WGS84 point observations on an A5 grid.
Both hooks use the device supplied by [Analysis](README.md). The input table
can be replaced independently of display settings.

## From a point table to occupied cells

The following example expects a nonempty native `geoarrow.point` column with
unshifted WGS84 longitude and latitude in degrees. It shows the number of occupied
cells only when the reader requests it. A layer or a downstream graph can use the
cell and count buffers directly.

```tsx
import type {Table} from 'apache-arrow';
import * as React from 'react';
import {
  readA5Status, useA5Aggregation, useGeoArrowGeometry,
  type A5AggregationResult, type ResidentGeoArrowGeometry
} from '@luma-contributors/react/geospatial';

export function Observations({table, resolution}: {table: Table; resolution: number}) {
  const {result, error} = useGeoArrowGeometry(table, {encoding: 'geoarrow.point'});
  if (error) throw error;
  if (!result || !result.featureCount) return null;
  return <Cells points={result} resolution={resolution} />;
}

function Cells({points, resolution}: {points: ResidentGeoArrowGeometry; resolution: number}) {
  const {result, error} = useA5Aggregation({
    count: points.featureCount,
    positions: points.positions,
    mask: points.validity,
    retainInput: points.retain,
    resolution
  });
  if (error) throw error;
  return result && <Inspect result={result} />;
}

function Inspect({result}: {result: A5AggregationResult}) {
  const [message, setMessage] = React.useState('');
  async function inspect() {
    try {
      const status = await readA5Status(result);
      if (!result.isCurrent()) return;
      setMessage(
        status.lookupComplete && status.aggregationComplete
          ? `${status.count} cells, ${status.excludedRows} excluded observations`
          : 'Incomplete coverage. Inspect unresolved points and cell capacity.'
      );
    } catch (error) {
      if (result.isCurrent()) setMessage(String(error));
    }
  }
  return <button onClick={inspect}>{message || 'Inspect cell count'}</button>;
}
```

- The table is packed on the host once at ingestion, then uploaded once per
  live subscription key. Identical subscribers share the upload. Keep the table,
  frame descriptor and optional `sourceIds` stable. Use an immutable replacement
  table for edits or call the source hook's `run()` to refresh it.
- Changing the resolution (0 through 29) creates another cell graph while the
  geometry stays resident. Equal settings and buffers share a graph and its output.
  Supply an optional packed float32 `values` storage buffer on the same device for
  per-cell `sum`, `minimum` and `maximum`. Nonfinite values exclude a row.
  After in-place edits to input buffers, increment `revision` or call `run()`.
- `result.outputs.cells` contains native A5 0.8 keys, each a low and high uint32 word.
  `rowCount` counts accepted observations per cell. The live prefix is given by
  `result.outputs.status.count`, a one-word GPU buffer. Never infer live cells from
  a nonzero key. Each run can overwrite the same output buffers.
- `count` and `cellCapacity` must be positive and at most 1,048,576, within device
  storage limits. The default capacity is one cell per input point. With a smaller
  capacity, check `overflow` and `requiredCount` before using a truncated table.
  `lookupComplete` covers unresolved in-domain points. `invalidPositions` counts
  selected positions outside the coordinate domain. `excludedRows` counts all
  rows omitted by aggregation, including masked points and failed lookups.
  `aggregationComplete` covers capacity. All status values remain on the GPU
  until `readA5Status` gathers eight words in one mapping.

## Other geometry layouts and composition

`useGeoArrowGeometry(table, options)` handles point, line string, polygon and their
multi forms through the public GeoArrow adapter. Choose a column with
`geometryColumn`. For WKT or WKB, provide the native target `encoding`.
The adapter preserves Arrow validity, source feature rows, optional IDs, CRS,
precision evidence and any declared producer status. Null and empty features are
distinct. A multipart feature can contain several XY positions. Use
`featureCount` for feature-aligned attributes and `positionCount` for XY storage.
Only single-point rows map directly to the A5 input in the example.

Stored positions are float32 XY relative to `localOrigin` (zero by default).
For projected inputs, choose a nearby origin and optionally set
`maximumAbsoluteError` or `precision: 'reject-loss'`. The adapter carries the
coordinate frame through ingestion. Reproject before A5 if your data uses other
axes, units or a projected CRS.

In a [command pipeline](COMMAND-GRAPHS.md) build function, pin the upload for the
consumer graph and import the geometry's packed buffers without copying them.

```ts
own({destroy: source.retain()});
const {geometry, validity, sourceFeatureRows} = source.importToGraph(graph, 'parcels');
if (geometry.kind !== 'polygons') throw new Error('Expected parcels');
const {positions, featureOffsets, polygonOffsets, ringOffsets} = geometry;
```

Include the source identity in the setup key for graphs that bind it at construction.
Use a distinct prefix for each geometry in the same graph. Retain borrowed storage
through submission and release it on detach. `isCurrent()` becomes false after
another upload replaces the result, the session retires or the device is lost.
While the device is live, a retained upload can still be imported after replacement
or retirement. The session borrows the input table and any external GPU buffers.

For imperative use call `createGeoArrowGeometrySession(device, options)`, then
`session.run(table)`. Use `await a5AggregationPipeline.create(device, setup)`
with `count`, `resolution`, optional `cellCapacity`, `masked` and `withValues`
matching the input buffers. Use `run(input)` for immediate submission or
`encode(encoder, input)` inside a synchronous analysis frame. Submit before
reusing the session or releasing inputs. Destroy each session on teardown.
