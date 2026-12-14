// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addPreparedRecipe} from './prepared-recipe';

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {captureWritableStatusFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUClassBreaks, GPUColorScale} from '../../dataframe-analysis/column-classification/index';
import {GPUCellAggregation} from '../cell-aggregation/index';
import type {GPUCellAggregationFamily, GPUCellTable} from '../cell-aggregation/index';
import {GPUCellTableCompare} from '../cell-table-compare/index';
import type {
  GPUCellTableCompareMeasure,
  GPUCellTableCompareOutput,
  GPUCellTableCompareZScore
} from '../cell-table-compare/index';
import {
  assertRecipe,
  getOrCreateView,
  RecipeBuilder,
  resolveRecipeDestinations,
  type GPURecipeOverrides,
  type GPURecipeResult,
  type ProvidedCellTable
} from './recipe-utils';

/** Rows of one period: longitude/latitude points (Quadbin) or pre-keyed 64-bit cells. */
export type GPUPeriodRows = {
  /** Longitude/latitude degrees per row. Quadbin only; exclusive with `cells`. */
  positions?: GraphDataView<'float32x2'>;
  /** One 64-bit cell key per row as two little-endian `uint32` words. Exclusive with `positions`. */
  cells?: GraphDataView<'uint32x2'>;
  /** Per-row value summed per cell (required for `measure: 'sum'`). */
  values?: GraphDataView<'float32'>;
  /** Per-row mask. */
  mask?: GraphDataView<'uint32'>;
};

/**
 * Column of the comparison that is classified and colored. `'ratio'` and `'percentChange'` are
 * NaN where the earlier period is 0 (undefined, not 0); NaN rows are skipped by the class breaks
 * and get the palette's no-data color. `'zScore'` is descriptive, not a significance test.
 */
export type GPUPeriodComparisonVariable = 'delta' | 'ratio' | 'percentChange' | 'zScore';

/** Properties for {@link addPeriodComparisonRecipe}. */
export type GPUPeriodComparisonRecipeProps = GPURecipeOverrides<
  Record<never, never>,
  {
    comparison?: Omit<Partial<GPUCellTableCompareOutput>, 'status'> & {
      status?: Partial<GPUCellTableCompareOutput['status']>;
    };
    breaks?: GraphDataView<'float32'>;
    classCount?: GraphDataView<'uint32'>;
    colors?: GraphDataView<'uint32'>;
    classIndices?: GraphDataView<'uint32'>;
  },
  {
    before?: ProvidedCellTable;
    after?: ProvidedCellTable;
  }
> & {
  /** Prefix for every node and transient ID. Defaults to `'period-comparison'`. */
  id?: string;
  /** Grid family shared by both periods. */
  family: GPUCellAggregationFamily;
  /** Cell resolution shared by both periods. */
  resolution: number;
  /** Rows of each period's cell table. */
  tableCapacity: number;
  /** Rows of the union table (cells present in either period). Defaults to `2 * tableCapacity`. */
  unionCapacity?: number;
  /** Earlier period. */
  before: GPUPeriodRows;
  /** Later period. */
  after: GPUPeriodRows;
  /** Compared column. Defaults to `'count'`. */
  measure?: GPUCellTableCompareMeasure;
  /** Fixed-point scale shared by both aggregations and the comparison. Defaults to 65536. */
  sumScale?: number;
  /**
   * Score written to `zScore`. Both choices are descriptive scores of the change, not hypothesis
   * tests: `'poisson'` is `delta / sqrt(before + after)`, a Poisson-difference score, and
   * `'standardized'` centers the deltas on their mean over the union rows. No multiple-testing
   * correction applies and a threshold on them is not a significance level; use
   * `addHotSpotAnalysisRecipe` or `addRateClusterMapRecipe` for inference.
   */
  zScore?: GPUCellTableCompareZScore;
  /**
   * Classified column. Defaults to `'delta'`, which is always defined. `'ratio'` and
   * `'percentChange'` are NaN for cells with a zero earlier value; `'zScore'` is the descriptive
   * score of `zScore`, not a p-value.
   */
  classify?: GPUPeriodComparisonVariable;
  /**
   * `getGPUClassBreaksParameterValues` view. A diverging scheme uses edges symmetric about zero
   * (`method: 'custom'`) or `'standard-deviation'`, whose classes are centred on the mean.
   */
  classBreaksParameters: GraphDataView<'float32'>;
  /** Compile-time class capacity. */
  maximumClassCount: number;
  /** Compiled class-break methods. */
  methods?: readonly (
    | 'equal-interval'
    | 'quantile'
    | 'standard-deviation'
    | 'head-tail'
    | 'box-plot'
    | 'maximum-breaks'
    | 'natural-breaks'
    | 'custom'
  )[];
  /** Packed rgba8 palette, typically a diverging ramp. */
  palette: GraphDataView<'uint32'>;
  /** `getGPUColorScaleParameterValues` view (`'threshold'` or `'quantile'` scale reads the breaks). */
  colorScaleParameters: GraphDataView<'float32'>;
  /** Compile-time palette bound. */
  maximumPaletteCount: number;
};

/** Named outputs of {@link addPeriodComparisonRecipe}. */
export type GPUPeriodComparisonRecipeOutputs = Pick<
  GPUPeriodComparisonRecipeViews,
  'comparison' | 'breaks' | 'classCount' | 'colors' | 'classIndices'
>;

/** Ports between period-comparison stages. */
export type GPUPeriodComparisonRecipeIntermediates = Pick<
  GPUPeriodComparisonRecipeViews,
  'before' | 'after' | 'mask'
>;

/** Period-comparison outputs, intermediates and top-level convenience fields. */
export type GPUPeriodComparisonRecipeResult = Omit<
  GPURecipeResult<GPUPeriodComparisonRecipeOutputs, GPUPeriodComparisonRecipeIntermediates>,
  'status'
> &
  GPUPeriodComparisonRecipeViews & {
    /** Per-stage saturation and cardinality ports, retaining each stage's actual view identities. */
    status: {
      stages: readonly (
        | {stage: 'before-aggregation' | 'after-aggregation'; status: GPUCellTable['status']}
        | {stage: 'comparison'; status: GPUCellTableCompareOutput['status']}
      )[];
    };
  };

type GPUPeriodComparisonRecipeViews = {
  unionCapacity: number;
  before: GPUCellTable;
  after: GPUCellTable;
  /** Union table: cells ascending, then the compare columns; `status.count` rows are occupied. */
  comparison: GPUCellTableCompareOutput;
  /** 1 for occupied union rows, 0 for the empty tail. */
  mask: GraphDataView<'uint32'>;
  breaks: GraphDataView<'float32'>;
  classCount: GraphDataView<'uint32'>;
  colors: GraphDataView<'uint32'>;
  classIndices: GraphDataView<'uint32'>;
};

const PERIOD_COMPARISON_STATUS_FIELDS = [
  'count',
  'sumOverflow',
  'candidateOverflow',
  'overflow',
  'requiredCount'
] as const;

const RETIRED_CELL_TABLE_COLUMNS = [
  ['counts', 'rowCount'],
  ['sums', 'fixedPointSum'],
  ['fixedPointSums', 'fixedPointSum'],
  ['sumValues', 'sum'],
  ['minimums', 'minimum'],
  ['maximums', 'maximum']
] as const;

/**
 * Period comparison recipe: two periods of events to a classified, colored change map.
 *
 * Chain: two `GPUCellAggregation` tables -> `GPUCellTableCompare` (outer join with delta, ratio,
 * percent change and z-score) -> `GPUClassBreaks` of the chosen column -> `GPUColorScale`. The
 * compare node's `mask` output marks the unused tail of the capacity-bounded union table so it
 * never reaches the classification (the compare columns of the tail are undefined).
 *
 * Undefined values: `ratio` and `percentChange` are NaN where the earlier value is 0. The
 * `zScore` column is a descriptive Poisson-difference (or standardized-delta) score with no null
 * distribution or multiple-testing correction; it ranks change magnitude and must not be read as
 * significance. A zero score for a zero denominator is written by `GPUCellTableCompare` (see its
 * documentation); with `measure: 'count'` every union cell has `before + after > 0`, so the
 * Poisson denominator is never zero.
 *
 * Status: stages `before-aggregation`, `after-aggregation` and `comparison`, each with count,
 * overflow, sumOverflow and the unclamped required count. Sum saturation suppresses numeric
 * comparisons (NaN), so those rows receive the no-data color.
 */
export function addPeriodComparisonRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPeriodComparisonRecipeProps
): GPUPeriodComparisonRecipeResult {
  return addPreparedRecipe(graph, props, declarePeriodComparisonRecipe);
}

function declarePeriodComparisonRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUPeriodComparisonRecipeProps
): GPUPeriodComparisonRecipeResult {
  const id = props.id ?? 'period-comparison';
  const destinations = resolveRecipeDestinations(id, props);
  const builder = new RecipeBuilder(graph);
  const outputs = destinations ?? {};
  const scratch = props.scratch ?? {};
  const {tableCapacity} = props;
  const unionCapacity = props.unionCapacity ?? 2 * tableCapacity;
  const measure = props.measure ?? 'count';
  const classify = props.classify ?? 'delta';
  assertRecipe(id, tableCapacity >= 1, 'tableCapacity must be positive');

  const periods = ['before', 'after'] as const;
  const [before, after] = periods.map((period): GPUCellTable => {
    const rows = props[period];
    assertRecipe(
      id,
      Boolean(rows.positions) !== Boolean(rows.cells),
      `${period} needs exactly one of positions or cells`
    );
    assertRecipe(
      id,
      measure === 'count' || Boolean(rows.values),
      `${period} needs values for the 'sum' measure`
    );
    const provided = scratch[period] ?? {};
    const columns = provided as Readonly<Record<string, unknown>>;
    for (const [retired, current] of RETIRED_CELL_TABLE_COLUMNS) {
      const destination = columns[retired];
      validateRequirement(
        id,
        destination === undefined && !(retired in columns),
        `scratch.${period}.${retired} was renamed to ${current}`
      );
    }
    const givenStatus = provided.status;
    const status =
      givenStatus &&
      captureWritableStatusFields(
        id,
        givenStatus,
        ['candidateOverflow', 'count', 'sumOverflow', 'overflow', 'requiredCount'],
        `scratch.${period}.status`
      );
    const candidateOverflow = status?.candidateOverflow;
    for (const column of ['sum', 'minimum', 'maximum'] as const) {
      validateRequirement(
        id,
        !provided[column] || Boolean(rows.values),
        `scratch.${period}.${column} requires ${period}.values`
      );
    }
    return {
      cells: getOrCreateView(
        graph,
        `${id}-${period}-cells`,
        'uint32x2',
        tableCapacity,
        provided.cells
      ),
      rowCount: getOrCreateView(
        graph,
        `${id}-${period}-counts`,
        'uint32',
        tableCapacity,
        provided.rowCount
      ),
      fixedPointSum: rows.values
        ? getOrCreateView(
            graph,
            `${id}-${period}-sums`,
            'uint32x2',
            tableCapacity,
            provided.fixedPointSum
          )
        : provided.fixedPointSum,
      sum: provided.sum,
      minimum: provided.minimum,
      maximum: provided.maximum,
      status: {
        count: getOrCreateView(graph, `${id}-${period}-count`, 'uint32', 1, status?.count),
        sumOverflow: getOrCreateView(
          graph,
          `${id}-${period}-sum-overflow`,
          'uint32',
          1,
          status?.sumOverflow
        ),
        ...(candidateOverflow ? {candidateOverflow} : {}),
        overflow: getOrCreateView(graph, `${id}-${period}-overflow`, 'uint32', 1, status?.overflow),
        requiredCount: getOrCreateView(
          graph,
          `${id}-${period}-required-count`,
          'uint32',
          1,
          status?.requiredCount
        )
      }
    };
  });

  const given = props.output?.comparison ?? {};
  const givenComparisonStatus = given.status;
  const comparisonStatus =
    givenComparisonStatus &&
    captureWritableStatusFields(
      id,
      givenComparisonStatus,
      PERIOD_COMPARISON_STATUS_FIELDS,
      'output.comparison.status'
    );
  const mask = getOrCreateView(graph, `${id}-union-mask`, 'uint32', unionCapacity, given.mask);
  const comparison: GPUCellTableCompareOutput = {
    cells: getOrCreateView(graph, `${id}-union-cells`, 'uint32x2', unionCapacity, given.cells),
    presence: given.presence,
    before: given.before,
    after: given.after,
    delta: getOrCreateView(graph, `${id}-delta`, 'float32', unionCapacity, given.delta),
    ratio: given.ratio,
    percentChange: given.percentChange,
    zScore: given.zScore,
    mask,
    status: {
      count: getOrCreateView(graph, `${id}-union-count`, 'uint32', 1, comparisonStatus?.count),
      sumOverflow: getOrCreateView(
        graph,
        `${id}-union-sum-overflow`,
        'uint32',
        1,
        comparisonStatus?.sumOverflow
      ),
      candidateOverflow: getOrCreateView(
        graph,
        `${id}-union-candidate-overflow`,
        'uint32',
        1,
        comparisonStatus?.candidateOverflow
      ),
      overflow: getOrCreateView(
        graph,
        `${id}-union-overflow`,
        'uint32',
        1,
        comparisonStatus?.overflow
      ),
      requiredCount: getOrCreateView(
        graph,
        `${id}-union-required-count`,
        'uint32',
        1,
        comparisonStatus?.requiredCount
      )
    }
  };
  if (classify === 'ratio') {
    comparison.ratio = getOrCreateView(graph, `${id}-ratio`, 'float32', unionCapacity, given.ratio);
  } else if (classify === 'percentChange') {
    comparison.percentChange = getOrCreateView(
      graph,
      `${id}-percent-change`,
      'float32',
      unionCapacity,
      given.percentChange
    );
  } else if (classify === 'zScore') {
    comparison.zScore = getOrCreateView(
      graph,
      `${id}-z-score`,
      'float32',
      unionCapacity,
      given.zScore
    );
  }
  const classified = comparison[classify]!;
  const breaks = getOrCreateView(
    graph,
    `${id}-breaks`,
    'float32',
    props.maximumClassCount + 1,
    outputs.breaks
  );
  const classCount = getOrCreateView(graph, `${id}-class-count`, 'uint32', 1, outputs.classCount);
  const colors = getOrCreateView(graph, `${id}-colors`, 'uint32', unionCapacity, outputs.colors);
  const classIndices = getOrCreateView(
    graph,
    `${id}-class-indices`,
    'uint32',
    unionCapacity,
    outputs.classIndices
  );

  // Every returned column must survive later stages, and caller inputs must survive resubmission.
  // The convenience mask refers to comparison.mask, which is already included in these ranges.
  const writableViews = {
    ...getTableDestinations('scratch.before', before),
    ...getTableDestinations('scratch.after', after),
    ...getTableDestinations('output.comparison', comparison),
    'output.breaks': breaks,
    'output.classCount': classCount,
    'output.colors': colors,
    'output.classIndices': classIndices
  };
  validateDisjointWritableViews(id, writableViews, {separateDispatches: true});
  validateInputRanges(id, writableViews, {
    'before.positions': props.before.positions,
    'before.cells': props.before.cells,
    'before.values': props.before.values,
    'before.mask': props.before.mask,
    'after.positions': props.after.positions,
    'after.cells': props.after.cells,
    'after.values': props.after.values,
    'after.mask': props.after.mask,
    palette: props.palette,
    colorScaleParameters: props.colorScaleParameters,
    classBreaksParameters: props.classBreaksParameters
  });

  for (const period of periods) {
    const {positions, cells, values, mask: rowMask} = props[period];
    builder.add(
      new GPUCellAggregation({
        id: `${id}-${period}`,
        family: props.family,
        resolution: props.resolution,
        positions,
        cells,
        values,
        mask: rowMask,
        sumScale: props.sumScale,
        output: period === 'before' ? before : after
      })
    );
  }
  builder.add(
    new GPUCellTableCompare({
      id: `${id}-compare`,
      before,
      after,
      measure,
      sumScale: props.sumScale,
      zScore: props.zScore,
      output: comparison
    })
  );
  builder.add(
    new GPUClassBreaks({
      id: `${id}-class-breaks`,
      values: classified,
      mask,
      parameters: props.classBreaksParameters,
      maximumClassCount: props.maximumClassCount,
      methods: props.methods,
      output: {breaks, classCount}
    })
  );
  builder.add(
    new GPUColorScale({
      id: `${id}-color-scale`,
      values: classified,
      mask,
      domain: breaks,
      classCount,
      palette: props.palette,
      parameters: props.colorScaleParameters,
      maximumDomainCount: props.maximumClassCount + 1,
      maximumPaletteCount: props.maximumPaletteCount,
      output: {colors, classIndices}
    })
  );

  return {
    contributors: builder.contributors,
    unionCapacity,
    before,
    after,
    comparison,
    mask,
    breaks,
    classCount,
    colors,
    classIndices,
    outputs: {comparison, breaks, classCount, colors, classIndices},
    intermediates: {before, after, mask},
    status: {
      stages: [
        {
          stage: 'before-aggregation',
          status: before.status
        },
        {
          stage: 'after-aggregation',
          status: after.status
        },
        {
          stage: 'comparison',
          status: comparison.status
        }
      ]
    }
  };
}

function getTableDestinations(
  path: string,
  {status, ...columns}: GPUCellTable | GPUCellTableCompareOutput
): Record<string, GraphDataView | undefined> {
  return Object.fromEntries([
    ...Object.entries(columns).map(([name, view]) => [`${path}.${name}`, view]),
    ...Object.entries(status).map(([name, view]) => [`${path}.status.${name}`, view])
  ]);
}

function validateInputRanges(
  id: string,
  destinations: Record<string, GraphDataView | undefined>,
  inputs: Record<string, GraphDataView | undefined>
): void {
  // Read-only inputs may alias each other. Compare them one at a time using logical byte ranges.
  for (const [name, view] of Object.entries(inputs)) {
    if (view) {
      validateDisjointWritableViews(
        id,
        {...destinations, [name]: view},
        {separateDispatches: true}
      );
    }
  }
}
