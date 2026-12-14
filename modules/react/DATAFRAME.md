# GPU dataframes and grouped maps

Use `useDataframe` for numeric column profiles, dense group statistics, selection masks
and sliding time windows. A single command graph filters source rows and feeds the
same mask to both profile and group contributors. It exposes the resulting buffers
for GPU visualization and downstream analysis. The render-prop component
`<Dataframe setup={setup} input={input}>{state => …}</Dataframe>` shares the
same subscription contract.

For a Parquet or Arrow source, supply a source-aligned SQL projection as
`selectionQuery`. Set `selectionField` to the projected measurement name to
exclude null observations using the Arrow validity vector. This keeps a missing
measurement distinct from a measured zero even when their physical values match.
With SQL selection alone, the dataframe result exposes the GPU mask as
`result.selectionMask`. Enabling `timeWindow` and supplying `timestamps` and
`window` also exposes `result.selection` for paging. To page a SQL selection
on its own, use `createMapRangeSession` from `@luma-contributors/react/workspace`.

## Filtering resident data with SQL

Bind a luma.gl `GPUSQLQuery` once as `setup.selectionQuery`. For a
`PartitionedTableScan` upload, create the query with
`new GPUSQLContext({active: uploaded.dataFrame}).query('SELECT measurement FROM active WHERE measurement >= :minimum', {parameters: {minimum: 0}})`.
Keep the upload alive and reuse the query object. Set `input.parameters` on each run
to change thresholds without rebuilding the graph. This uses the selection of a
source-aligned projection. Sorting, paging, grouping and joining change row semantics
and are rejected as selection inputs.

Match input buffers to the original physical row order, including null rows. SQL
can use multiple batches while the analysis columns remain packed. The session
intersects SQL with the optional incoming mask and time window before running
profiles and grouped statistics. `result.selectionMask` exposes the combined GPU
mask when SQL or time filtering is enabled. A time window also supplies
`result.selection.readCount()` and `readPage(offset, limit)` for compact row positions.
In a scan, resolve those positions through the scan's chunk and file lineage.
Keep reads within the same result generation.

For a SQL-only page, pass the source row count and read directly from the map
range result. Keep the upload and the session alive while reading. You can reuse
the session for additional pages or new predicate parameters.

```ts
import type {Device} from '@luma.gl/core/api';
import type {GPUSQLQuery} from '@luma.gl/graph/gpu-sql';
import {createMapRangeSession} from '@luma-contributors/react/workspace';

export async function readSqlSelectionPage(
  device: Device,
  selectionQuery: GPUSQLQuery,
  rowCount: number,
  offset: number,
  limit: number
) {
  const session = await createMapRangeSession(device, {selectionQuery, rowCount});
  try {
    const result = session.run({});
    return await result.readPage(offset, limit);
  } finally {
    session.destroy();
  }
}
```

Pass `selectionField` if the page should exclude nulls in a projected column.
The same selection query can drive `useResidentInterpolation`.
See the [shared scan test](test/atlas-sql-selection.spec.ts) for a combined submission.

## Map observations by feature

The following component expects a table with many observations per polygon. Each
`groups` entry is the zero-based row of a feature in `data`. Keep the buffers alive
on the WebGPU device provided to `Analysis`. Mount the component inside
`AnalysisDeckGL` and update `end` from a React control outside the Deck renderer.

```tsx
import type {Buffer} from '@luma.gl/core/api';
import {Choropleth, useDataframe, type PolygonDataset} from '@luma-contributors/react';

type Observations = {
  data: PolygonDataset;
  rowCount: number;
  readings: Buffer;
  groups: Buffer;
  timestamps: Buffer;
  end: number;
  measure: 'mean' | 'maximum';
};

function SensorMap({data, rowCount, readings, groups, timestamps, end, measure}: Observations) {
  const {result, error} = useDataframe(
    {
      rowCount,
      columnCount: 1,
      groupCount: data.count,
      statistics: ['mean', 'maximum'],
      timeWindow: true
    },
    {columns: [readings], groups, timestamps, window: [end - 24, end]}
  );
  if (error) throw error;
  const values = result?.groups?.columns[0][measure];
  if (!result || !values) return null;
  return (
    <Choropleth
      data={data}
      values={values}
      domain={[0, 50]}
      retainAnalysis={result.retain}
    />
  );
}
```

Moving the window updates eight float32 control words and reuses the compiled
graph and its outputs. Switching `measure` changes only the map binding. For a
time slider that should run on release, use `{mode: 'manual'}` as the third
argument and call `run()` on the committed subscription. Use `enabled: false`
to release a subscription. Input comparison uses individual buffer identities
and control values. Increment `revision` or call `run()` after an in-place write.

## Data contract

- Supply same-device `Buffer.STORAGE` buffers packed from byte zero with at least
  `rowCount` rows. Each column and `timestamps` contain float32 values. Group
  identifiers and the optional `mask` are uint32. The caller owns all inputs.
- With `timeWindow: true`, supply `timestamps` and `window: [start, end]` in the same
  relative time units. Comparisons include both endpoints against the packed
  float32 timestamps. When a bound falls between representable values, it rounds
  inward. An interval containing no representable timestamp selects no rows.
  Use relative timestamps for float32 precision. With `masked: true`, provide a
  mask where zero excludes a row.
  The time and mask predicates are combined. `result.selection` holds the combined
  mask, compact source row indices and accepted count when time filtering is enabled.
- An ungrouped table profiles up to 16 numeric columns with 32 histogram bins by
  default. Set `histogramBinCount` to change this or to opt into profiles alongside
  groups. Each histogram spans its column's finite extent unless overridden by
  `domains`. Outputs are column-major. Profiles count NaN values as nulls. Infinities
  enter the count and extrema, and are excluded from moments and histograms.
- Dense grouping accepts up to four numeric columns. Invalid group IDs are skipped
  by grouping and have no effect on a separate table profile. Empty groups keep
  their map row and have zero counts and NaN means. The grouped default is
  `['mean']`. Request only the statistics used by the application. Supported names
  are `count`, `sum`, `mean`, `minimum`, `maximum`, `variance`, `standardDeviation`,
  `skewness`, `kurtosis`, `median`, `percentiles`, `mode`, `uniqueCount` and `zScore`.
  Group moments use sample variance by default. Set `variance: 'population'` for
  population variance. `rowCount` counts selected rows with valid keys and `count`
  counts finite observations per column.
- Group statistics are float32 except `count` and `uniqueCount` which are uint32.
  `zScore` is aligned to the source rows. For `percentiles`, specify a structural
  `percentileCount` and supply a probability between zero and one at every
  configured position in `probabilities`. Outputs are group-major in probability order.

## Inspect only the requested numbers

A successful run submits work without mapping any buffers. Use
`await result.readProfile(columnIndex)` for a cached 52-byte summary with exact
counts. Use `await result.readGroup(groupIndex, columnIndex)` for the group's
row count and requested group-level statistics, including percentiles. This
copies one word per returned number in one mapping. Concurrent profile reads for
the same column share one mapping. If it fails, call `readProfile` again to retry.
Both inspectors reject stale results after another run or teardown. Check
`result.isCurrent()` before displaying an asynchronous response. Retaining storage
does not extend the inspection window. Keep source-aligned scores and histogram
buffers on the device for rendering.

Outside React call `await createDataframeSession(device, setup)`. Use
`session.run(input)` or append work to a borrowed command encoder with
`session.encode(encoder, input)`. Submit that encoder before inspection, reuse or
destruction. Each run overwrites the same output buffers. A layer can pin storage
across teardown with `result.retain()` and invoke the returned function on
finalization. Call `session.destroy()` when the session is no longer needed.
