# Linked statistics and spatial exploration

Use `@luma-contributors/react/statistics` for host calculations on numeric
`ArrayLike` columns. These functions leave inputs unchanged and require no device,
React provider or GPU readback. The [GPU workflows](README.md#local-and-global-tests)
cover contiguity construction, Local Moran, Gi* and global Moran and Geary tests.

## Start with a column and its neighbors

```ts
import {
  getQuantiles, getSpatialLag, rankValues, standardizeValues,
  summarizeBoxPlot, summarizeRelationship, type HostSpatialWeights
} from '@luma-contributors/react/statistics';

const values = Float64Array.of(4, 10, NaN, 16);
const topology: HostSpatialWeights = {
  offsets: [0, 2, 4, 5, 6],
  neighbors: [1, 2, 0, 3, 1, 1],
  weights: [1, 2, 1, 3, 1, 1]
};

const lag = getSpatialLag(values, topology); // [10, 13, NaN, 10]
const paired = summarizeRelationship(values, lag); // 3 complete pairs
const scores = standardizeValues(values);
const lagOfScores = getSpatialLag(scores, topology);
const ranks = rankValues(values); // [1, 2, NaN, 3]
const limits = getQuantiles(values, [0.25, 0.75]); // [7, 13]
const box = summarizeBoxPlot(values);
```

`HostSpatialWeights` represents directed edges in compressed sparse row order.
For N rows, supply N + 1 nondecreasing integer offsets starting at zero and ending
at the number of edges. Each neighbor is an original zero-based row ID.
Optional weights must be finite, nonnegative and parallel to the neighbors.
Invalid topology throws `RangeError`. Omitted weights give each edge unit weight.
Repeated and self edges count exactly as supplied.

`getSpatialLag` returns the weighted mean of finite, positive-weight neighbors,
renormalizing each row after omissions. A missing focal value, an island or no
remaining weight gives `NaN`. Masking hidden rows with `NaN` therefore excludes
them as both focal rows and neighbors. Standardizing before computing lag uses
the distribution of all finite focal values, including islands. The resulting
scatterplot describes a relationship. Its slope need not equal global Moran’s I,
and it provides no significance test.

## Numerical conventions

All calculations omit NaN, infinities and absent entries without coercion.
Empty summaries have zero valid observations and undefined statistics use
`NaN`. Transforms return new `Float64Array` columns with the original row
positions. Supply new array identities after edits to refresh memoized views.

| Function | Result |
| --- | --- |
| `summarizeDistribution(values)` | `DistributionSummary` with `count`, `min`, `max`, `mean`, `median` and population `standardDeviation`. Also available from `/charts` with its original shape. |
| `getQuantiles(values, probabilities)` | Linear interpolation at zero-based position `(count - 1) * probability`. Preserves order and ties. Probabilities outside [0, 1] or nonfinite probabilities throw `RangeError`. |
| `summarizeBoxPlot(values)` | `BoxPlotSummary` extends the distribution with `missingCount`, `firstQuartile`, `thirdQuartile`, `interquartileRange`, `lowerWhisker`, `upperWhisker`, `lowerOutlierCount`, `upperOutlierCount` and inclusive observed tail ranges `lowerOutliers` and `upperOutliers` (null for empty tails). |
| `standardizeValues(values)` | Population z-scores. A constant or singleton column has zero deviation and undefined scores. |
| `rankValues(values)` | One-based ranks with ties assigned their average rank. Missing observations consume no rank. |
| `summarizeRelationship(xValues, yValues)` | `RelationshipSummary` with `count`, `missingCount`, `pearson`, `spearman`, `slope`, `intercept` and `rSquared`. |

Whiskers end at the most extreme observations within 1.5 interquartile
ranges of the box. Values on a fence are included. When the IQR is zero,
all observations different from the common quartile fall in the tails.
Tukey fences and IQR are computed before the absolute quartiles round. The
reported IQR can differ from the difference between the displayed quartiles.

Relationships use only rows finite on both axes, **before** ranking or
computing either domain. Missing count includes any unmatched suffix of the
longer column. Spearman’s ρ is Pearson’s r on paired midranks. Ordinary
least squares predicts y from x in original units. A constant predictor
has no unique line. A constant response with varying x has slope zero and
intercept equal to that constant. Correlations and R² require both axes
to vary. The chart suppresses the trend when correlation is undefined.

Moments use power-of-two scaling, centered differences and compensated sums.
In extreme cases the host mean uses exact accumulation to recover contributions
that underflow. Host spatial lag centers tightly clustered measurements before
averaging. Chart endpoints are computed in scaled coordinates. A coefficient that
overflows binary64 is reported as `NaN`. Subnormal results may round to zero,
and the difference between finite quartiles can exceed the largest finite number.

## Link the inspector to the map

```tsx
import * as React from 'react';
import {LinkedInspector} from '@luma-contributors/react/inspection';
import type {DistributionRange} from '@luma-contributors/react/charts';

// Reuse values, ranks and topology from the example above.
const columns = [{key: 'Rate', values}, {key: 'Rank', values: ranks}];
const labels = ['North', 'East', 'South', 'West'];
const allRows = [0, 1, 2, 3];

function RateInspector({onSelect, onHover, selected}: {
  onSelect: (row: number | null) => void;
  onHover: (row: number | null) => void;
  selected: number | null;
}) {
  const [range, setRange] = React.useState<DistributionRange | null>(null);
  const rows = React.useMemo(() => range
    ? allRows.filter(row => values[row] >= range[0] && values[row] <= range[1])
    : allRows, [range]);

  return (
    <LinkedInspector
      columns={columns} field="Rate" labels={labels} rows={rows} rowsWithoutRange={allRows}
      colors={['#84b6ed', '#17407a']} breaks={[10]}
      range={range} onRangeChange={setRange}
      selected={selected} onSelect={onSelect} onHover={onHover}
      spatialWeights={topology}
    />
  );
}
```

Share the visible `rows`, selection and hover state with the map. Pass full
columns, labels and topology even when rows are filtered. The summary describes
the visible field. The relationship panel reports its own complete-pair count
using those rows. Pass `rowsWithoutRange` to set the histogram and quartile
population after all other filters, before applying the active numeric range.
With `spatialWeights`, choose **Spatial lag (neighbor mean)** under **Compare
with**. This also works with just one numeric field. No topology is inferred.

For eligible graphs, the inspector shows **WebGPU sums · CPU float64 means**.
WebGPU accumulates weighted values and weights. The CPU divides those sums to
produce the means. Small graphs and unavailable or withdrawn devices use CPU.
If another GPU setup or read fails, the inspector shows **CPU fallback** with
the diagnostic and can retry WebGPU on the next selection update. It keeps the
last complete plot for the same dataset while a new GPU read is pending.

- Left and Right move between tabs. Home and End jump to the first and last.
- **Distribution** supports dragging, arrow navigation, Shift to extend,
  Enter or Space to toggle and Escape to clear.
- **Relationship** supports arrow navigation, Home, End, Enter or Space to
  select, and Escape to clear. Focus and selection send original row IDs.
- **Quartiles** shows a box plot with labeled buttons for all four percentile
  ranges and each nonempty tail. Adjacent ranges share endpoints and ties can
  repeat ranges. Activating an already selected range clears it. Circles show
  the most extreme observation in each nonempty tail.

For independent views, import `BoxPlot` and `RelationshipPlot` from `/charts`.
Pass `summary={box}`, `label`, `range` and `onRangeChange` to `BoxPlot`.
`RelationshipPlot` accepts optional `labels` and `showStatistics` for named
points, Spearman’s ρ, R² and slope. Pass a stable `datasetKey` to preserve the
keyboard position across updates to the same dataset and change it when the
dataset changes. The default plot skips rank sorting.

For Fisher–Jenks breaks, the algorithm budgets 160 million search operations
and 128 MiB. Catch `NaturalBreaksError` and read its `reason` of `budget` or
`precision`. Use the exact reported endpoints for brush bounds. The observed
minimum and maximum belong to the first and last classes.

## Contributor result charts

`ContributorCharts` accepts a catalog descriptor and one or more named series.
Use the same component with CPU results, recorded values or an explicit GPU
snapshot. It requires no map, device or analysis provider.

```tsx
import {getGPUAnalysisOperator} from '@luma-contributors/analysis/catalog';
import {ContributorCharts} from '@luma-contributors/react/charts';

const operator = getGPUAnalysisOperator({
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPULocalMoran'
})!;

export function Association({quadrants, values, lag}: {
  quadrants: Uint32Array;
  values: Float32Array;
  lag: Float32Array;
}) {
  return (
    <ContributorCharts
      operator={operator}
      series={[
        {label: 'Quadrant', values: quadrants, categories: {
          0: 'Not significant', 1: 'High–high', 2: 'Low–high', 3: 'Low–low', 4: 'High–low'
        }},
        {label: 'Spatial lag', values: lag, view: 'scatter', xLabel: 'Value', xValues: values},
        {label: 'Lag distribution', values: lag, view: 'box'}
      ]}
    />
  );
}
```

`getContributorChartPlan(operator)` returns a suggested `measure` and `view`.
For geometry, supply a derived measure such as the area of each triangle.
For preparation handles, supply measurements across runs. For acoustics, pass
the public package path and export name, for example
`{package: '@luma-contributors/acoustics/signal-processing', exportName: 'GPUSpectrogram'}`.
Use a profile for one spectrum or a frame-major matrix for several.

| View | Data and behavior |
| --- | --- |
| `histogram`, `box` | Brush a numeric range. `onRangeChange(series, range)` reports inclusive limits or `null`. |
| `categories` | Supply numeric codes and optional `categories` names. The eight largest groups appear separately, with remaining codes pooled. |
| `rank` | Compare the ten largest absolute values with signs and optional row `labels`. |
| `profile` | Inspect rows in order. Long traces show the minimum and maximum per bin. |
| `cumulative` | Inspect sorted observations by rank. The curve uses up to 640 steps. |
| `scatter` | Supply aligned `xValues` and `xLabel`. `onSelect(series, index)` reports the original row or `null`. |
| `matrix` | Supply `columns` and complete rows in row-major order. Inspect cells by pointer or keyboard. |

Give each series an optional stable, unique `id` to preserve selection across
reordering. Use new value, coordinate or shape data when a result changes.
The chart uses those references to reset inspection for the new data revision.
In pasted scatter and matrix data, use an explicit `NaN` for a missing cell.
An interior blank row or cell is rejected so the remaining rows stay aligned.
Matrix pointer hover updates the visible cell readout. Keyboard inspection
and selection update the accessible status.

Convert invalid rows to `NaN` and trim capacity padding using the producer’s
`validCount`. Numeric summaries use finite observations and
population standard deviation. Scatterplots use complete pairs. Supply up to
4,096 pairs or matrix cells for these two interactive views. Each series represents
one measure in a common `unit`. Use `totalCount` to flag a prefix of a longer output.

### Explore a contributor's outputs

`getContributorChartOptions(operator)` lists the default suggestion first,
followed by named fields, comparisons, logical output kinds and status measures.
The workbench groups these options in **Plot a column**. A named field can be
optional, specific to an overload, or part of a nested recipe. Check which
fields your run produced. Each path identifies a potential measure. The host
selects one component, decodes packed data, and applies validity and units.
For a status scalar, collect the same quantity across runs to inspect a trend.

```tsx
import {getGPUAnalysisOperator} from '@luma-contributors/analysis/catalog';
import {ContributorCharts} from '@luma-contributors/react/charts';
import {getContributorChartOptions} from '@luma-contributors/react/charts/catalog';

const regression = getGPUAnalysisOperator({
  package: '@luma-contributors/analysis/gpu-spatial-analysis',
  exportName: 'GPUOrdinaryLeastSquares'
})!;
export const options = getContributorChartOptions(regression);

export function Diagnostics({fitted, residuals}: {
  fitted: Float32Array;
  residuals: Float32Array;
}) {
  return (
    <ContributorCharts
      operator={regression}
      series={[
        {label: 'Residuals', field: 'residuals', values: residuals, rowGroup: 'samples'},
        {label: 'Fitted values', field: 'fitted', values: fitted, rowGroup: 'samples'}
      ]}
    />
  );
}
```

The residuals open in a box plot. Select **Relationship** to compare them
against the fitted values. A shared `rowGroup` (string or symbol) certifies
that rows have the same identities and order. Only equal-length members
of that group appear on the X axis. Keep missing entries in place with `NaN`.
For a matrix, supply `columns` explicitly. You can set a different initial
`view` and still switch to **Matrix**. An explicit view overrides the
field recommendation. `CONTRIBUTOR_CHART_TYPES` provides the eight display
names and `getContributorColumnView(operator, field)` returns a view for
a single column when you have no pairing or shape metadata.

| Contributor | Example choices |
| --- | --- |
| Local Moran | Quadrant shares, local I histogram, adjusted p-value distribution |
| Kriging | Prediction histogram, variance box plot, prediction against variance |
| Variogram | Semivariance profile, pair counts, semivariance against mean distance |
| Transition matrix | Counts and probabilities by state pair, ranked row totals |
| Network centrality | Ranked closeness, betweenness against closeness |
| Optical flow | Horizontal against vertical flow, validity shares |
| Spectrogram | Magnitude profile for one frame, matrix for multiple frames |

To refresh the field index after changing contributor declarations, regenerate
the [website inventory](../../website/scripts/extract-inventory.ts) and run
`node scripts/generate-contributor-chart-fields.mjs` from the repository root.
Use `--check` to verify the generated index. The React runtime uses only
the compact field names. It does not load TypeScript, the inventory or a device.

### Inspect a GPU column

Call `readContributorSeries` from a user action with a retained result and a
readable buffer. For example, a workbench frame displaying a network result
can expose the following callback.

```ts
import {readContributorSeries} from '@luma-contributors/react/charts';
import type {NetworkReachabilityResult} from '@luma-contributors/react/network';

export function networkCharts(result: NetworkReachabilityResult) {
  return async () => [
    await readContributorSeries(result, {
      label: 'Travel cost', buffer: result.costs, count: result.count,
      format: 'float32', view: 'cumulative'
    })
  ];
}
```

The caller checks status and supplies the live count, format (`float32`, `uint32`
or `sint32`), optional `noDataValue`, byte offset and byte stride. The helper
retains storage through the read, checks `isCurrent()` when available and returns
an independent snapshot of at most 4,096 rows and 64 KiB of source bytes. For
owners without revision checks, keep the buffer unchanged until the read resolves.
The local gate checks catalog field freshness against the generated API
inventory. The reader checks currency before and after the read when the
producer supplies `isCurrent`.

The React example’s snapshot button reads measures from supported live demos
and numeric output layers from shared scenes. It reads shared scene layers
in batches of four.
Context, highlight and text layers are excluded.
These can be derived display quantities. For instance, line lengths use display
coordinates. Each series includes at most the first 4,096 rows. A prefix can
miss features elsewhere in a raster or a sorted table. Refresh explicitly after
adjusting the scene. Pasted values and previews require no GPU reads.

In the Helene rainfall example, stations can have a finite observation but no
test statistic or p-value. These stations remain in the source data and appear
as untested in the analysis inspector.
