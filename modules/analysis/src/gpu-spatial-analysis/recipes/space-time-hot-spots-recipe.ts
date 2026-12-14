// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addPreparedRecipe, writeRecipeParameters} from './prepared-recipe';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUCalendarBuckets,
  type GPUCalendarBucketsTimeZone
} from '../../dataframe-analysis/calendar-buckets/index';
import {GPUColorScale} from '../../dataframe-analysis/column-classification/index';
import {
  getGPUPeriodIndexCalendarPeriod,
  getGPUPeriodIndexDaysFromCivil,
  getGPUPeriodIndexStepIndex,
  GPU_PERIOD_INDEX_OUT_OF_RANGE,
  GPUPeriodIndex
} from '../../dataframe-analysis/period-index/index';
import {GPUGroupStatistics} from '../../dataframe-analysis/group-statistics/index';
import type {
  GPUInferenceMetadata,
  GPUMultipleTestingMethod
} from '../../analysis-core/contracts/inference';
import {
  GPU_EMERGING_HOT_SPOTS_CATEGORIES,
  GPUEmergingHotSpots,
  type GPUEmergingHotSpotsSettings
} from '../emerging-hot-spots/index';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  GPUParameterBuffer,
  validateGPUStorageBindingByteLength,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSpatialWeights} from '../spatial-weights/index';
import {snapshotEmergingHotSpotSettings} from '../emerging-hot-spots/emerging-hot-spot-parameters';
import {
  validateSpaceTimeHotSpotsRecipe,
  snapshotSpaceTimeHotSpotsRecipe
} from './space-time-hot-spots-preflight';
import {
  assertRecipe,
  getOrCreateView,
  RecipeBuilder,
  type GPURecipeOverrides,
  type GPURecipeResult
} from './recipe-utils';

const ID = 'addSpaceTimeHotSpotsRecipe';

/** Calendar unit of one time step of the cube. */
export type GPUSpaceTimeStep = 'year' | 'quarter' | 'month' | 'week' | 'day' | 'hour';

/**
 * First instant of slice 0 in the local calendar (the same UTC-offset semantics as
 * `GPUCalendarBuckets`). Unset fields default to the start of the step: month 1, day 1, hour 0.
 */
export type GPUSpaceTimeOrigin = {
  year: number;
  /** 1 to 12. Used by every step finer than `'year'`. */
  month?: number;
  /** Day of the month, 1 to 31. Used by `'week'`, `'day'` and `'hour'`; a week starts on this day. */
  day?: number;
  /** 0 to 23. Used by `'hour'`. */
  hour?: number;
};

/**
 * Absolute time-step slicing of the cube (ESRI "time step interval"). Slice
 * `floor((stepIndex(t) - stepIndex(origin)) / (interval * stepsPerUnit))` holds the events at local
 * time `t`, where `stepIndex` counts whole calendar steps (`year`, `year * 4 + quarter - 1`,
 * `year * 12 + month - 1`, days since the epoch for `'day'` and `'week'`, hours since the epoch for
 * `'hour'`) and a `'week'` is 7 days anchored to the origin day. Events before the origin or past
 * the last slice are skipped and counted in the `slice-range` `invalidCount` status.
 *
 * Cyclic calendar fields (month of year, weekday, hour of day, day of year) are not accepted:
 * `month = 1` would pool every January of a multi-year range, and a Mann-Kendall trend over hour
 * or weekday is meaningless. Cyclic profiles belong in a non-trend summary such as the
 * `hourWeekdayCounts` of `GPUCalendarBuckets`.
 */
export type GPUSpaceTimeSlices = {
  /** Calendar unit of one step. */
  step: GPUSpaceTimeStep;
  /** Steps per slice, a positive integer. Defaults to 1. */
  interval?: number;
  /** Start of slice 0. */
  origin: GPUSpaceTimeOrigin;
  /** Number of slices (compile-time, at most 256). */
  count: number;
};

/**
 * Days since 1970-01-01 of a proleptic Gregorian date (Hinnant's `days_from_civil`), in integer
 * arithmetic with truncating division, the same formula the period index kernel evaluates.
 */
export function getSpaceTimeDaysFromCivil(year: number, month: number, day: number): number {
  return getGPUPeriodIndexDaysFromCivil(year, month, day);
}

/** Whole-step index of a local calendar time for `step` (see {@link GPUSpaceTimeSlices}). */
export function getSpaceTimeStepIndex(
  step: GPUSpaceTimeStep,
  fields: {year: number; month?: number; day?: number; hour?: number}
): number {
  return getGPUPeriodIndexStepIndex(step, fields);
}

/**
 * Slice index of a local calendar time, or `-1` when it falls before the origin or past the last
 * slice. The CPU twin of the `GPUPeriodIndex` calendar kernel, used by tests and by callers that
 * bin on the CPU.
 */
export function getSpaceTimeSliceIndex(
  slices: GPUSpaceTimeSlices,
  fields: {year: number; month?: number; day?: number; hour?: number}
): number {
  return getGPUPeriodIndexCalendarPeriod(
    {calendarUnit: slices.step, interval: slices.interval},
    slices.origin,
    slices.count,
    fields
  );
}

/** Cells given as a precomputed index per event. Spatial neighbors then come from `weights`. */
export type GPUSpaceTimeCellIds = {
  kind: 'ids';
  /** Packed cell index per timestamp, with equal row count (`0xffffffff` or `>= cellCount` skips the event). */
  cellIds: GraphDataView<'uint32'>;
  /** Number of cells (rows of `weights`). */
  cellCount: number;
  /** Square weights over the cells, used as given (Gi* neighborhoods). */
  weights: GPUSpatialWeights;
  /** Weight of the focal cell. Defaults to 1. */
  selfWeight?: number;
};

/** Cells given as a regular lattice over planar event positions (lattice neighborhood). */
export type GPUSpaceTimeLattice = {
  kind: 'lattice';
  /** Packed planar position per timestamp, with equal row count, in the coordinates of `spatialContext`. */
  positions: GraphDataView<'float32x2'>;
  /** Planar context of positions and bounds. Omitted means native planar. */
  spatialContext?: GPUSpatialContext;
  /** Lattice columns. */
  width: number;
  /** Lattice rows. */
  height: number;
  /** `[minX, minY, maxX, maxY]` covered by the lattice; events outside are skipped. */
  bounds: readonly [number, number, number, number];
  /** Largest per-frame radius in cells (compile-time, default 4). */
  maximumRadius?: number;
};

/**
 * Per-frame settings of {@link addSpaceTimeHotSpotsRecipe}: the `GPUEmergingHotSpots` settings
 * without `multipleTesting`, which the recipe takes as a compile-time prop.
 */
export type GPUSpaceTimeHotSpotsRecipeSettings = Omit<
  GPUEmergingHotSpotsSettings,
  'multipleTesting'
>;

/** Properties for {@link addSpaceTimeHotSpotsRecipe}. */
export type GPUSpaceTimeHotSpotsRecipeProps = GPURecipeOverrides<
  Record<never, never>,
  {
    cube?: GraphDataView<'uint32'>;
    giZScores?: GraphDataView<'float32'>;
    trendZ?: GraphDataView<'float32'>;
    trendP?: GraphDataView<'float32'>;
    trendS?: GraphDataView<'sint32'>;
    category?: GraphDataView<'uint32'>;
    hotSliceCount?: GraphDataView<'uint32'>;
    coldSliceCount?: GraphDataView<'uint32'>;
    /** Per-bin two-sided Gi* p-values, cube layout. */
    pValues?: GraphDataView<'float32'>;
    /** Per-bin `multipleTesting`-adjusted p-values, cube layout. */
    adjustedPValues?: GraphDataView<'float32'>;
    /** Per-cell last finite slice index (`0xffffffff` for none). */
    lastValidSlice?: GraphDataView<'uint32'>;
    colors?: GraphDataView<'uint32'>;
    /** Status words of the `slice-range` and `cube-counts` stages. */
    status?: {
      /**
       * One-row count of events that have a valid cell and time but fall before `slices.origin` or
       * past the last slice. It is the `invalidCount` of the `slice-range` status stage.
       */
      skippedEventCount?: GPUStatusScalar;
      /** Group-statistics overflow flag; setting it selects the sorted counting path. */
      groupOverflow?: GPUStatusScalar;
      /**
       * Group-statistics unclamped distinct key count (stage `cube-counts`).
       * Setting it selects the sorted counting path.
       */
      groupRequiredCount?: GPUStatusScalar;
    };
  },
  {
    /** Calendar columns the step needs (year always; month, day of month and hour as needed). */
    calendarYear?: GraphDataView<'sint32'>;
    calendarMonth?: GraphDataView<'uint32'>;
    calendarDayOfMonth?: GraphDataView<'uint32'>;
    calendarHour?: GraphDataView<'uint32'>;
    /**
     * Per-event slice (`GPUPeriodIndex` output): the slice, `0xfffffffe` for a valid time outside
     * the slices, `0xffffffff` for an invalid time.
     */
    periods?: GraphDataView<'uint32'>;
    /** Per-event cube key; setting it selects the sorted counting path. */
    keys?: GraphDataView<'uint32'>;
    /** Per-event key validity; setting it selects the sorted counting path. */
    keyMask?: GraphDataView<'uint32'>;
    /** Distinct keys in sorted order; setting it selects the sorted counting path. */
    groupKeys?: GraphDataView<'uint32'>;
    /** Event count per distinct key; setting it selects the sorted counting path. */
    groupCounts?: GraphDataView<'uint32'>;
    /** Number of distinct keys; setting it selects the sorted counting path. */
    groupCount?: GraphDataView<'uint32'>;
    colorDomain?: GraphDataView<'float32'>;
  }
> & {
  /** Prefix for every node and transient ID. Defaults to `'space-time-hot-spots'`. */
  id?: string;
  /** Epoch-millisecond event times as little-endian Int64 words. */
  timestamps: GraphDataView<'uint32x2'>;
  /** Optional per-event mask. */
  mask?: GraphDataView<'uint32'>;
  /** Optional per-event UTC offset in minutes. */
  utcOffsets?: GraphDataView<'sint32'>;
  /**
   * Time zone transition table, mutually exclusive with `utcOffsets`. With an `'hour'` step,
   * local-time slices on transition days are 0 h or 2 h long, so use UTC for hourly cubes.
   */
  timeZone?: GPUCalendarBucketsTimeZone;
  /** `getGPUCalendarBucketsParameterValues` view (`sint32`). */
  calendarParameters: GraphDataView<'sint32'>;
  /** Time slices of the cube. */
  slices: GPUSpaceTimeSlices;
  /** Spatial cells and neighborhood. */
  cells: GPUSpaceTimeCellIds | GPUSpaceTimeLattice;
  /** Optional per-cell mask (one row per cell). */
  cellMask?: GraphDataView<'uint32'>;
  /**
   * Restrict inference to cells with at least one eligible event across all slices, intersected
   * with `cellMask`. Defaults to true for a lattice without a `cellMask`, and false for a
   * caller-supplied mask or cell IDs. Set false to retain the full caller domain. Zero-count bins
   * in an occupied cell remain eligible. The occupancy mask is rebuilt on every submission.
   */
  occupiedCellsOnly?: boolean;
  /**
   * Per-frame emerging hot spot settings (`temporalWindow`, `radius`, `confidenceLevel` or
   * `criticalZ`, `trendSignificanceLevel`). The recipe packs them into `parameters` and derives
   * `result.inference` from the same object; change them per frame with `result.setSettings`.
   * `multipleTesting` is the recipe's compile-time prop, so it is not part of the settings.
   */
  settings: GPUSpaceTimeHotSpotsRecipeSettings;
  /**
   * A `GPUParameterBuffer` of at least `GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH` float32 values
   * that the recipe fills from `settings` after successful scheduling. Rejected construction does
   * not write this buffer.
   */
  parameters: GPUParameterBuffer<'float32'>;
  /**
   * Multiple-testing correction of the hot and cold decision, passed to `GPUEmergingHotSpots`.
   * Defaults to `'benjamini-hochberg'`; `'benjamini-yekutieli'` is valid under the dependence of
   * overlapping temporal windows and neighboring cells.
   */
  multipleTesting?: GPUMultipleTestingMethod;
  /** Final-slice rule passed to `GPUEmergingHotSpots`. Defaults to `'require'`. */
  finalSlice?: 'require' | 'last-valid';
  /** Mann-Kendall autocorrelation correction, see `GPUEmergingHotSpotsProps.trendAutocorrelationCorrection`. */
  trendAutocorrelationCorrection?: 'none' | 'hamed-rao' | 'yue-wang';
  /** Largest autocorrelation lag of the correction, see `GPUEmergingHotSpotsProps.trendCorrectionMaximumLag`. */
  trendCorrectionMaximumLag?: number;
  /** Hamed-Rao lag filter, see `GPUEmergingHotSpotsProps.trendCorrectionCriticalZ`. */
  trendCorrectionCriticalZ?: number;
  /** Category colors; skipped when absent. */
  color?: {
    /** Packed rgba8 palette indexed by category code, at least 18 entries (0 to 17). */
    palette: GraphDataView<'uint32'>;
    /** `getGPUColorScaleParameterValues({scale: 'ordinal', ...})` view. */
    parameters: GraphDataView<'float32'>;
    /** Compile-time palette bound. Defaults to the 18 category codes. */
    maximumPaletteCount?: number;
  };
};

/** Named outputs of {@link addSpaceTimeHotSpotsRecipe}. */
export type GPUSpaceTimeHotSpotsRecipeOutputs = Pick<
  GPUSpaceTimeHotSpotsRecipeViews,
  | 'cube'
  | 'giZScores'
  | 'trendZ'
  | 'trendP'
  | 'trendS'
  | 'category'
  | 'hotSliceCount'
  | 'coldSliceCount'
  | 'pValues'
  | 'adjustedPValues'
  | 'lastValidSlice'
  | 'colors'
>;

/** Calendar and optional sorted-counting ports between space-time stages. */
export type GPUSpaceTimeHotSpotsRecipeIntermediates = {
  calendarYear: GraphDataView<'sint32'>;
  calendarMonth?: GraphDataView<'uint32'>;
  calendarDayOfMonth?: GraphDataView<'uint32'>;
  calendarHour?: GraphDataView<'uint32'>;
  periods: GraphDataView<'uint32'>;
  /** Effective ever-occupied mask, intersected with the caller mask; present with occupiedCellsOnly. */
  cellMask?: GraphDataView<'uint32'>;
  keys?: GraphDataView<'uint32'>;
  keyMask?: GraphDataView<'uint32'>;
  groupKeys?: GraphDataView<'uint32'>;
  groupCounts?: GraphDataView<'uint32'>;
  groupCount?: GraphDataView<'uint32'>;
};

/** Space-time outputs, intermediates and top-level convenience fields. */
export type GPUSpaceTimeHotSpotsRecipeResult = GPURecipeResult<
  GPUSpaceTimeHotSpotsRecipeOutputs,
  GPUSpaceTimeHotSpotsRecipeIntermediates
> &
  GPUSpaceTimeHotSpotsRecipeViews;

type GPUSpaceTimeHotSpotsRecipeViews = {
  /** Resolved lattice context, or the supplied weights context when it is declared. */
  spatialContext?: GPUSpatialContext;
  cellCount: number;
  sliceCount: number;
  cube: GraphDataView<'uint32'>;
  giZScores: GraphDataView<'float32'>;
  trendZ: GraphDataView<'float32'>;
  trendP: GraphDataView<'float32'>;
  trendS: GraphDataView<'sint32'>;
  category: GraphDataView<'uint32'>;
  hotSliceCount: GraphDataView<'uint32'>;
  coldSliceCount: GraphDataView<'uint32'>;
  /** Present when the matching output override was given. */
  pValues?: GraphDataView<'float32'>;
  adjustedPValues?: GraphDataView<'float32'>;
  lastValidSlice?: GraphDataView<'uint32'>;
  /** Present when `color` was requested. */
  colors?: GraphDataView<'uint32'>;
  /**
   * How the hot and cold bins were decided, for building a legend (a plain object), derived from
   * the packed `settings`.
   */
  inference: GPUInferenceMetadata;
  /**
   * Writes `settings` into `parameters` for the next submitted encoding and updates `inference`
   * from the same object. Throws, writing nothing, on invalid settings.
   */
  setSettings: (settings: GPUSpaceTimeHotSpotsRecipeSettings) => void;
};

/**
 * Space-time hot spot recipe: timestamped events to an ArcGIS-style emerging hot spot map.
 *
 * Chain: `GPUCalendarBuckets` decodes event times, `GPUPeriodIndex` turns the calendar columns into
 * a slice per event, an adapter kernel bins every event into
 * `cell * sliceCount + slice` of a zeroed dense `cell x slice` cube (`uint32`, the layout
 * `GPUEmergingHotSpots` reads) with an integer `atomicAdd`, `GPUEmergingHotSpots` classifies every
 * cell, and `GPUColorScale` (ordinal) colors the categories.
 *
 * Slices are absolute time steps (`slices.step`, `slices.interval`, `slices.origin`), so the
 * Mann-Kendall trend runs over a monotone time axis. Events outside the slice range are skipped
 * and counted in the `slice-range` stage `invalidCount`. `multipleTesting`, `finalSlice` and the
 * other options of `GPUEmergingHotSpots` apply as documented there, and the result carries a plain
 * `inference` object (`GPUInferenceMetadata`).
 *
 * Passing any of `scratch.keys`, `scratch.keyMask`, `scratch.groupKeys`, `scratch.groupCounts`,
 * `scratch.groupCount`, `output.status.groupOverflow` or `output.status.groupRequiredCount` selects
 * the sorted path. An adapter writes the key per event, `GPUGroupStatistics` counts the events
 * per key, and an adapter scatters the sparse counts into the cube. The sorted path fills those
 * views, adds the `GPUGroupStatistics` contributor and reports `cube-counts`. Both paths produce
 * the same cube, bit for bit, when the sorted groups fit. A lattice without a `cellMask` defaults
 * to `occupiedCellsOnly: true`. Cell IDs and lattices with a `cellMask` retain the supplied domain
 * by default, and explicit `false` also retains that domain.
 *
 * With occupancy enabled, parallel event and cell passes rebuild the mask each submission from
 * eligible events across all slices, intersect it with any caller mask, and expose it as
 * `intermediates.cellMask`. All slices of included cells, including zero bins, enter the inference
 * population, neighborhoods and multiple-testing family. Sorted group truncation remains visible
 * in `cube-counts` and excludes all cells from inference until a complete submission. The
 * event-derived occupancy mask still describes all eligible events.
 *
 * The roadmap chain names `GPUCellAggregation` for the per-slice counts. Its keys must be valid
 * Quadbin, H3 or S2 cells and cannot carry a slice index, so the recipe counts with
 * `GPUGroupStatistics` over a lattice or caller-supplied cell index instead; the
 * `GPUPointToCell` + `GPUCellAggregation` route to a cube would need a cell-key to row lookup.
 */
export function addSpaceTimeHotSpotsRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUSpaceTimeHotSpotsRecipeProps
): GPUSpaceTimeHotSpotsRecipeResult {
  return addPreparedRecipe(graph, props, declareSpaceTimeHotSpotsRecipe, 'declared');
}

function declareSpaceTimeHotSpotsRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUSpaceTimeHotSpotsRecipeProps
): GPUSpaceTimeHotSpotsRecipeResult {
  props = snapshotSpaceTimeHotSpotsRecipe(props);
  props = {...props, settings: snapshotEmergingHotSpotSettings(props.settings)};
  const {slices, cells, occupiedCellsOnly: requestedOccupiedCellsOnly} = props;
  validateRequirement(
    ID,
    requestedOccupiedCellsOnly === undefined || typeof requestedOccupiedCellsOnly === 'boolean',
    'occupiedCellsOnly must be a boolean'
  );
  const occupiedCellsOnly =
    requestedOccupiedCellsOnly ?? (cells.kind === 'lattice' && props.cellMask === undefined);
  assertRecipe(
    ID,
    props.utcOffsets === undefined || props.timeZone === undefined,
    'pass utcOffsets or timeZone, not both'
  );
  const id = props.id ?? 'space-time-hot-spots';
  const builder = new RecipeBuilder(graph, true);
  const outputOverrides = props.output ?? {};
  const scratch = props.scratch ?? {};
  const spatialContext =
    cells.kind === 'lattice'
      ? resolveGPUSpatialContext(id, cells.spatialContext)
      : cells.weights.spatialContext;
  const eventCount = props.timestamps.length;
  const sliceCount = slices.count;
  assertRecipe(
    ID,
    Number.isInteger(sliceCount) && sliceCount >= 1,
    'slices.count must be a positive integer'
  );
  const interval = slices.interval ?? 1;
  assertRecipe(
    ID,
    Number.isInteger(interval) && interval >= 1,
    'slices.interval must be a positive integer'
  );
  assertRecipe(
    ID,
    ['year', 'quarter', 'month', 'week', 'day', 'hour'].includes(slices.step),
    'slices.step must be year, quarter, month, week, day or hour'
  );
  const {origin} = slices;
  for (const [name, value, minimum, maximum] of [
    ['year', origin.year, -1_000_000, 1_000_000],
    ['month', origin.month ?? 1, 1, 12],
    ['day', origin.day ?? 1, 1, 31],
    ['hour', origin.hour ?? 0, 0, 23]
  ] as const) {
    assertRecipe(
      ID,
      Number.isInteger(value) && value >= minimum && value <= maximum,
      `slices.origin.${name} must be an integer in ${minimum}..${maximum}`
    );
  }
  const cellCount = cells.kind === 'ids' ? cells.cellCount : cells.width * cells.height;
  const cubeLength = cellCount * sliceCount;
  assertRecipe(ID, cubeLength < 0xfffffffe, 'cellCount * sliceCount is too large for a u32 key');
  // The contributors check their own bindings as they are added. Checking the Int64 event times
  // (8 bytes a row) and the dense cube (4 bytes a bin) here fails before the graph holds a partial
  // recipe.
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'timestamps',
    eventCount * props.timestamps.rowByteLength,
    'reduce timestamps.length'
  );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'cube',
    cubeLength * 4,
    'reduce cells or slices.count'
  );
  const initialParameterValues = validateSpaceTimeHotSpotsRecipe(graph, id, props);

  // 1. Calendar columns of the event times: only the ones the step needs.
  const needsMonth = slices.step !== 'year';
  const needsDay = slices.step === 'week' || slices.step === 'day' || slices.step === 'hour';
  const needsHour = slices.step === 'hour';
  const calendarYear = getOrCreateView(
    graph,
    `${id}-calendar-year`,
    'sint32',
    eventCount,
    scratch.calendarYear
  );
  const calendarMonth = needsMonth
    ? getOrCreateView(graph, `${id}-calendar-month`, 'uint32', eventCount, scratch.calendarMonth)
    : undefined;
  const calendarDay = needsDay
    ? getOrCreateView(
        graph,
        `${id}-calendar-day-of-month`,
        'uint32',
        eventCount,
        scratch.calendarDayOfMonth
      )
    : undefined;
  const calendarHour = needsHour
    ? getOrCreateView(graph, `${id}-calendar-hour`, 'uint32', eventCount, scratch.calendarHour)
    : undefined;
  builder.add(
    new GPUCalendarBuckets({
      id: `${id}-calendar`,
      timestamps: props.timestamps,
      mask: props.mask,
      utcOffsets: props.utcOffsets,
      timeZone: props.timeZone,
      parameters: props.calendarParameters,
      output: {
        year: calendarYear,
        ...(calendarMonth ? {month: calendarMonth} : {}),
        ...(calendarDay ? {dayOfMonth: calendarDay} : {}),
        ...(calendarHour ? {hour: calendarHour} : {})
      }
    })
  );

  // 2. Event -> (cell, slice) and validity, shared by both counting paths so they bin every event
  // identically.
  const cellBindings =
    cells.kind === 'ids'
      ? [{name: 'cellIds', view: cells.cellIds, type: 'u32', access: 'read'} as const]
      : [{name: 'eventPositions', view: cells.positions, type: 'f32', access: 'read'} as const];
  const cellSource =
    cells.kind === 'ids'
      ? `let cell = cellIds[cellIdsOffset + index];
  let cellValid = cell < ${cellCount}u;`
      : `let px = eventPositions[eventPositionsOffset + 2u * index];
  let py = eventPositions[eventPositionsOffset + 2u * index + 1u];
  let fx = floor((px - ${getWGSLFloatLiteral(cells.bounds[0])}) / ${getWGSLFloatLiteral((cells.bounds[2] - cells.bounds[0]) / cells.width)});
  let fy = floor((py - ${getWGSLFloatLiteral(cells.bounds[1])}) / ${getWGSLFloatLiteral((cells.bounds[3] - cells.bounds[1]) / cells.height)});
  let cellValid = fx >= 0.0 && fy >= 0.0 && fx < ${cells.width}.0 && fy < ${cells.height}.0;
  let cell = select(0u, u32(fy) * ${cells.width}u + u32(fx), cellValid);`;
  // Slice per event from the calendar columns (`GPUPeriodIndex`), an integer or a sentinel.
  const periods = getOrCreateView(graph, `${id}-periods`, 'uint32', eventCount, scratch.periods);
  builder.add(
    new GPUPeriodIndex({
      id: `${id}-period-index`,
      temporalContext: {
        unit: 'millisecond',
        epoch: 'unix',
        encoding: 'int64-words',
        axis: {kind: 'irregular'}
      },
      columns: {
        year: calendarYear,
        ...(calendarMonth ? {month: calendarMonth} : {}),
        ...(calendarDay ? {dayOfMonth: calendarDay} : {}),
        ...(calendarHour ? {hour: calendarHour} : {})
      },
      periods: {
        kind: 'calendar',
        step: {calendarUnit: slices.step, interval},
        origin,
        count: sliceCount
      },
      output: {periods}
    })
  );
  const periodBindings = [{name: 'periods', view: periods, type: 'u32', access: 'read'} as const];
  const eventBinSource = `${cellSource}
  let period = periods[periodsOffset + index];
  let sliceValid = period < ${sliceCount}u;
  let valid = cellValid && sliceValid;`;

  // Events with a valid cell and time that fall before the origin or past the last slice.
  const skippedCount = getOrCreateView(
    graph,
    `${id}-skipped-count`,
    'uint32',
    1,
    outputOverrides.status?.skippedEventCount
  );
  builder.addGlue(
    'skipped-count-clear',
    createFillNode<Parameters>(graph, {
      id: `${id}-skipped-count-clear`,
      operation: 'GPUSpaceTimeHotSpotsCube',
      view: skippedCount,
      type: 'u32',
      value: '0u'
    })
  );
  builder.addGlue(
    'skipped-count',
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-skipped-count`,
      operation: 'GPUSpaceTimeHotSpotsCube',
      variant: 'slice-range',
      bindings: [
        ...periodBindings,
        ...cellBindings,
        {name: 'skippedOutput', view: skippedCount, type: 'atomic<u32>', access: 'read_write'}
      ],
      invocationCount: eventCount,
      body: `${eventBinSource}
  if (cellValid && period == ${GPU_PERIOD_INDEX_OUT_OF_RANGE}u) {
    atomicAdd(&skippedOutput[skippedOutputOffset], 1u);
  }`
    })
  );

  // 3. Dense cube of event counts, zeroed first: both paths only write bins that hold events.
  const cube = getOrCreateView(graph, `${id}-cube`, 'uint32', cubeLength, outputOverrides.cube);
  builder.addGlue(
    'cube-clear',
    createFillNode<Parameters>(graph, {
      id: `${id}-cube-clear`,
      operation: 'GPUSpaceTimeHotSpotsCube',
      view: cube,
      type: 'u32',
      value: '0u'
    })
  );

  // Every cube value is an integer count, so a `u32` atomic increment per event builds the cube
  // exactly and deterministically (integer addition commutes), with no sort. The sorted
  // `GPUGroupStatistics` path runs only when the caller asks for its intermediates (keys, key
  // mask, group keys, counts or count) or either group status word. Both paths write identical
  // cubes when the sorted groups fit. Counts never exceed `eventCount`, which is far below 2^32.
  // `GPUEmergingHotSpots` reads a count as `f32(count)`, exact below 2^24 events per bin.
  const useGroupStatistics =
    scratch.keys !== undefined ||
    scratch.keyMask !== undefined ||
    scratch.groupKeys !== undefined ||
    scratch.groupCounts !== undefined ||
    scratch.groupCount !== undefined ||
    outputOverrides.status?.groupOverflow !== undefined ||
    outputOverrides.status?.groupRequiredCount !== undefined;
  let intermediates: GPUSpaceTimeHotSpotsRecipeResult['intermediates'] = {
    calendarYear,
    periods,
    ...(calendarMonth ? {calendarMonth} : {}),
    ...(calendarDay ? {calendarDayOfMonth: calendarDay} : {}),
    ...(calendarHour ? {calendarHour} : {})
  };
  let status: GPUSpaceTimeHotSpotsRecipeResult['status'] = {
    stages: [
      {stage: 'slice-range', status: {invalidCount: skippedCount}},
      ...(cells.kind === 'ids' && cells.weights.status
        ? [{stage: 'weights', status: cells.weights.status}]
        : [])
    ]
  };
  let groupLoss: GPUStatusScalar | undefined;
  if (!useGroupStatistics) {
    builder.addGlue(
      'cube-count',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-cube-count`,
        operation: 'GPUSpaceTimeHotSpotsCube',
        variant: 'atomic-count',
        bindings: [
          ...periodBindings,
          ...cellBindings,
          {name: 'cubeOutput', view: cube, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: eventCount,
        body: `${eventBinSource}
  if (valid) {
    atomicAdd(&cubeOutput[cubeOutputOffset + cell * ${sliceCount}u + period], 1u);
  }`
      })
    );
  } else {
    // Sorted path: key `cell * sliceCount + slice` per event, sparse counts per key, scatter.
    const keys = getOrCreateView(graph, `${id}-keys`, 'uint32', eventCount, scratch.keys);
    const keyMask = getOrCreateView(graph, `${id}-key-mask`, 'uint32', eventCount, scratch.keyMask);
    builder.addGlue(
      'cube-keys',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-keys`,
        operation: 'GPUSpaceTimeHotSpotsKeys',
        bindings: [
          ...periodBindings,
          ...cellBindings,
          {name: 'keyOutput', view: keys, type: 'u32', access: 'read_write'},
          {name: 'keyMaskOutput', view: keyMask, type: 'u32', access: 'read_write'}
        ],
        invocationCount: eventCount,
        body: `${eventBinSource}
  keyOutput[keyOutputOffset + index] = select(0xffffffffu, cell * ${sliceCount}u + period, valid);
  keyMaskOutput[keyMaskOutputOffset + index] = select(0u, 1u, valid);`
      })
    );
    const groupKeys = getOrCreateView(
      graph,
      `${id}-group-keys`,
      'uint32',
      cubeLength,
      scratch.groupKeys
    );
    const groupCounts = getOrCreateView(
      graph,
      `${id}-group-counts`,
      'uint32',
      cubeLength,
      scratch.groupCounts
    );
    // Caller status words may sit inside a larger scratch buffer: bind exactly the first word at
    // the caller's offset, because group statistics status scalars are one row, and leave the
    // spare words untouched.
    const getFirstWord = (view: GraphDataView<'uint32'>): GraphDataView<'uint32'> =>
      view.length === 1
        ? view
        : graph.createDataView(view.buffer, {
            format: 'uint32',
            length: 1,
            byteOffset: view.byteOffset
          });
    const groupCount = getFirstWord(
      getOrCreateView(graph, `${id}-group-count`, 'uint32', 1, scratch.groupCount)
    );
    const groupOverflow = getFirstWord(
      getOrCreateView(
        graph,
        `${id}-group-overflow`,
        'uint32',
        1,
        outputOverrides.status?.groupOverflow
      )
    );
    groupLoss = groupOverflow;
    const groupRequiredCount = getFirstWord(
      getOrCreateView(
        graph,
        `${id}-group-required-count`,
        'uint32',
        1,
        outputOverrides.status?.groupRequiredCount
      )
    );
    builder.add(
      new GPUGroupStatistics({
        id: `${id}-counts`,
        keys,
        mask: keyMask,
        columns: [],
        output: {
          keys: groupKeys,
          rowCount: groupCounts,
          status: {count: groupCount, overflow: groupOverflow, requiredCount: groupRequiredCount}
        }
      })
    );
    builder.addGlue(
      'cube-scatter',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-cube-scatter`,
        operation: 'GPUSpaceTimeHotSpotsCube',
        variant: 'scatter',
        bindings: [
          {name: 'groupKeys', view: groupKeys, type: 'u32', access: 'read'},
          {name: 'groupCounts', view: groupCounts, type: 'u32', access: 'read'},
          {name: 'groupCountScalar', view: groupCount, type: 'u32', access: 'read'},
          {name: 'cubeOutput', view: cube, type: 'u32', access: 'read_write'}
        ],
        // Distinct groups never outnumber the events, so the scatter needs no more threads.
        invocationCount: Math.min(cubeLength, eventCount),
        body: `if (index < groupCountScalar[groupCountScalarOffset]) {
    let key = groupKeys[groupKeysOffset + index];
    if (key < ${cubeLength}u) {
      cubeOutput[cubeOutputOffset + key] = groupCounts[groupCountsOffset + index];
    }
  }`
      })
    );
    intermediates = {...intermediates, keys, keyMask, groupKeys, groupCounts, groupCount};
    status = {
      stages: [
        ...status.stages,
        {
          stage: 'cube-counts',
          status: {count: groupCount, overflow: groupOverflow, requiredCount: groupRequiredCount}
        }
      ]
    };
  }

  let cellMask = props.cellMask;
  if (occupiedCellsOnly) {
    const occupied = createTransientView(graph, `${id}-occupied`, 'uint32', cellCount);
    builder.addGlue(
      'occupied-clear',
      createFillNode<Parameters>(graph, {
        id: `${id}-occupied-clear`,
        operation: 'GPUSpaceTimeHotSpotsCube',
        view: occupied,
        type: 'u32',
        value: '0u'
      })
    );
    builder.addGlue(
      'occupied-events',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-occupied-events`,
        operation: 'GPUSpaceTimeHotSpotsCube',
        invocationCount: eventCount,
        bindings: [
          ...periodBindings,
          ...cellBindings,
          {name: 'occupied', view: occupied, type: 'atomic<u32>', access: 'read_write'}
        ],
        body: `${eventBinSource}
  if (valid) { atomicOr(&occupied[occupiedOffset + cell], 1u); }`
      })
    );
    cellMask = createTransientView(graph, `${id}-occupied-cell-mask`, 'uint32', cellCount);
    builder.addGlue(
      'occupied-cell-mask',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-occupied-cell-mask`,
        operation: 'GPUSpaceTimeHotSpotsCube',
        invocationCount: cellCount,
        bindings: [
          {name: 'occupied', view: occupied, type: 'u32', access: 'read'},
          ...(props.cellMask
            ? [{name: 'callerMask', view: props.cellMask, type: 'u32', access: 'read'} as const]
            : []),
          {name: 'cellMask', view: cellMask, type: 'u32', access: 'read_write'}
        ],
        body: `cellMask[cellMaskOffset + index] = select(0u, 1u, occupied[occupiedOffset + index] != 0u${props.cellMask ? ' && callerMask[callerMaskOffset + index] != 0u' : ''});`
      })
    );
    intermediates = {...intermediates, cellMask};
  }
  let inferenceMask = cellMask;
  if (groupLoss) {
    inferenceMask = createTransientView(graph, `${id}-inference-mask`, 'uint32', cellCount);
    builder.addGlue(
      'inference-mask',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-inference-mask`,
        operation: 'GPUSpaceTimeHotSpotsCube',
        invocationCount: cellCount,
        bindings: [
          {name: 'groupLoss', view: groupLoss, type: 'u32', access: 'read'},
          ...(cellMask
            ? [{name: 'cellMask', view: cellMask, type: 'u32', access: 'read'} as const]
            : []),
          {name: 'inferenceMask', view: inferenceMask, type: 'u32', access: 'read_write'}
        ],
        body: `inferenceMask[inferenceMaskOffset + index] = select(0u, ${cellMask ? 'cellMask[cellMaskOffset + index]' : '1u'}, groupLoss[groupLossOffset] == 0u);`
      })
    );
  }

  // 4. Emerging hot spots.
  const parameterView = props.parameters.importToGraph(graph, `${id}-parameters`);
  const outputs = {
    giZScores: getOrCreateView(
      graph,
      `${id}-gi-z`,
      'float32',
      cubeLength,
      outputOverrides.giZScores
    ),
    trendZ: getOrCreateView(graph, `${id}-trend-z`, 'float32', cellCount, outputOverrides.trendZ),
    trendP: getOrCreateView(graph, `${id}-trend-p`, 'float32', cellCount, outputOverrides.trendP),
    trendS: getOrCreateView(graph, `${id}-trend-s`, 'sint32', cellCount, outputOverrides.trendS),
    category: getOrCreateView(
      graph,
      `${id}-category`,
      'uint32',
      cellCount,
      outputOverrides.category
    ),
    hotSliceCount: getOrCreateView(
      graph,
      `${id}-hot-slices`,
      'uint32',
      cellCount,
      outputOverrides.hotSliceCount
    ),
    coldSliceCount: getOrCreateView(
      graph,
      `${id}-cold-slices`,
      'uint32',
      cellCount,
      outputOverrides.coldSliceCount
    )
  };
  const optionalOutputs = {
    ...(outputOverrides.pValues ? {pValues: outputOverrides.pValues} : {}),
    ...(outputOverrides.adjustedPValues ? {adjustedPValues: outputOverrides.adjustedPValues} : {}),
    ...(outputOverrides.lastValidSlice ? {lastValidSlice: outputOverrides.lastValidSlice} : {})
  };
  const emerging = builder.add(
    new GPUEmergingHotSpots({
      id: `${id}-emerging`,
      values: cube,
      ...(cells.kind === 'ids'
        ? {weights: cells.weights, selfWeight: cells.selfWeight}
        : {
            gridWidth: cells.width,
            gridHeight: cells.height,
            maximumRadius: cells.maximumRadius
          }),
      sliceCount,
      mask: inferenceMask,
      parameters: parameterView,
      multipleTesting: props.multipleTesting,
      finalSlice: props.finalSlice,
      trendAutocorrelationCorrection: props.trendAutocorrelationCorrection,
      trendCorrectionMaximumLag: props.trendCorrectionMaximumLag,
      trendCorrectionCriticalZ: props.trendCorrectionCriticalZ,
      output: {...outputs, ...optionalOutputs}
    })
  );
  // One source of truth (rule 19): the recipe packs `settings` and derives the metadata from the
  // same object; both validate before anything is written.
  const writeSettings = (settings: GPUSpaceTimeHotSpotsRecipeSettings): GPUInferenceMetadata => {
    const capturedSettings = snapshotEmergingHotSpotSettings(settings);
    const values = emerging.getParameterValues(capturedSettings);
    const metadata = emerging.getInferenceMetadata(capturedSettings);
    writeRecipeParameters(graph, props.parameters, values);
    return metadata;
  };

  const result: GPUSpaceTimeHotSpotsRecipeResult = {
    contributors: builder.contributors,
    spatialContext,
    cellCount,
    sliceCount,
    cube,
    ...outputs,
    ...optionalOutputs,
    outputs: {cube, ...outputs, ...optionalOutputs},
    intermediates,
    status,
    inference: emerging.getInferenceMetadata(props.settings),
    setSettings: settings => {
      result.inference = writeSettings(settings);
    }
  };

  // 5. Category colors (ordinal scale).
  if (props.color) {
    const {color} = props;
    const maximumPaletteCount =
      color.maximumPaletteCount ?? Object.keys(GPU_EMERGING_HOT_SPOTS_CATEGORIES).length;
    const colors = getOrCreateView(
      graph,
      `${id}-colors`,
      'uint32',
      cellCount,
      outputOverrides.colors
    );
    builder.add(
      new GPUColorScale({
        id: `${id}-color-scale`,
        values: outputs.category,
        domain: getOrCreateView(graph, `${id}-color-domain`, 'float32', 2, scratch.colorDomain),
        palette: color.palette,
        parameters: color.parameters,
        maximumDomainCount: 2,
        maximumPaletteCount,
        output: {colors}
      })
    );
    result.colors = colors;
    result.outputs['colors'] = colors;
  }
  builder.addDeferredStages();
  writeRecipeParameters(graph, props.parameters, initialParameterValues);
  return result;
}
