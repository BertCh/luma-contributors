// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addPreparedRecipe} from './prepared-recipe';

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {GPUGroupStatistics} from '../../dataframe-analysis/group-statistics/index';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGraphViewChunks,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {resolveGPUTrajectoryTemporalContext} from '../trajectory-analysis/trajectory-common';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import type {GraphChunkDispatchViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUPackedGeometryPort,
  GPUPolygonGeometryPort,
  GPURecipeStatusPort,
  GPUStatusScalar,
  GPUTrajectoryGeometryPort
} from '../../analysis-core/contracts/index';
import {GPUPointInPolygonJoin} from '../spatial-join/index';
import {GPUTrajectoryMetrics} from '../trajectory-analysis/index';
import {GPUZoneEvents} from '../trajectory-zones/index';
import type {
  GPUZoneEventOutput,
  GPUZoneEventsStatus,
  GPUZoneVisitTableOutput
} from '../trajectory-zones/index';
import {
  assertRecipe,
  getOrCreateView,
  RecipeBuilder,
  type GPURecipeOverrides,
  type GPURecipeResult
} from './recipe-utils';

const ID = 'GPUFleetDwellRecipe';

/** Native planar distances for the recipe's radius-based stages. */
const SPATIAL_CONTEXT_SUPPORT = Object.freeze({
  ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
} as const);

/**
 * Caller-owned per-zone statistics table of the fleet dwell recipes. Every view is optional.
 * Each supplied column has exactly one row per zone slot (`zoneCapacity` if set, otherwise
 * the zone count).
 *
 * The table is dense: `GPUGroupStatistics` runs with `keyCount` equal to the table rows, so row `k`
 * is zone `k` for every zone, including zones nothing visited (`rowCount` 0, `sum` 0, NaN for
 * `mean` and `maximum`). It can be drawn per zone without an expansion step.
 */
export type GPUFleetDwellZoneTable = {
  /** Zone keys: row `k` holds `k`. */
  keys?: GraphDataView<'uint32'>;
  /** Rows per zone: stops (stops variant) or visiting tracks (zone events variant). */
  rowCount?: GraphDataView<'uint32'>;
  /** Optional one-row status words of the zone statistics stage. */
  status?: {
    /** Number of table rows (the zone count). */
    count?: GPUStatusScalar;
    /** Overflow flag (always 0 in dense mode). */
    overflow?: GPUStatusScalar;
    /** Unclamped group count (equals the row count in dense mode). */
    requiredCount?: GPUStatusScalar;
  };
  /** Total dwell time per zone. */
  sum?: GraphDataView<'float32'>;
  /** Mean dwell per stop (stops variant) or per visiting track (zone events variant). */
  mean?: GraphDataView<'float32'>;
  /** Longest dwell per zone. */
  maximum?: GraphDataView<'float32'>;
};

/** Named per-zone table of the fleet dwell recipes. */
export type GPUFleetDwellZoneTableViews = {
  keys: GraphDataView<'uint32'>;
  /** Rows per zone: stops or visiting tracks, depending on the recipe. */
  rowCount: GraphDataView<'uint32'>;
  /** One-row status words of the zone statistics stage. */
  status: {
    count: GPUStatusScalar;
    overflow: GPUStatusScalar;
    /** Unclamped group count (equals the row count in dense mode). */
    requiredCount: GPUStatusScalar;
  };
  sum: GraphDataView<'float32'>;
  mean: GraphDataView<'float32'>;
  maximum: GraphDataView<'float32'>;
};

function createZoneTable<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  capacity: number,
  provided: GPUFleetDwellZoneTable = {}
): GPUFleetDwellZoneTableViews {
  for (const [legacy, current] of [
    ['counts', 'rowCount'],
    ['sumValues', 'sum'],
    ['means', 'mean'],
    ['maximums', 'maximum']
  ] as const) {
    validateRequirement(
      id,
      !(legacy in provided),
      `output.table.${legacy} was renamed to output.table.${current}`
    );
  }
  const {status: givenStatus, ...columns} = captureConstructionFields(provided, [
    'status',
    'keys',
    'rowCount',
    'sum',
    'mean',
    'maximum'
  ]);
  const status =
    givenStatus &&
    captureWritableStatusFields(
      id,
      givenStatus,
      ['count', 'overflow', 'requiredCount'],
      'output.table.status'
    );
  for (const [name, view] of Object.entries(columns)) {
    if (view) {
      validateRequirement(
        id,
        view.length === capacity,
        `output.table.${name} must have exactly ${capacity} rows (zone capacity)`
      );
    }
  }
  return {
    keys: getOrCreateView(graph, `${id}-zone-keys`, 'uint32', capacity, columns.keys),
    rowCount: getOrCreateView(graph, `${id}-zone-counts`, 'uint32', capacity, columns.rowCount),
    status: {
      count: getOrCreateView(graph, `${id}-zone-count`, 'uint32', 1, status?.count),
      overflow: getOrCreateView(graph, `${id}-zone-overflow`, 'uint32', 1, status?.overflow),
      requiredCount: getOrCreateView(
        graph,
        `${id}-zone-required-count`,
        'uint32',
        1,
        status?.requiredCount
      )
    },
    sum: getOrCreateView(graph, `${id}-zone-sums`, 'float32', capacity, columns.sum),
    mean: getOrCreateView(graph, `${id}-zone-means`, 'float32', capacity, columns.mean),
    maximum: getOrCreateView(graph, `${id}-zone-maximums`, 'float32', capacity, columns.maximum)
  };
}

function getZoneTableWrites(table: GPUFleetDwellZoneTableViews): GraphChunkDispatchViews {
  return {
    'output.table.keys': table.keys,
    'output.table.rowCount': table.rowCount,
    'output.table.sum': table.sum,
    'output.table.mean': table.mean,
    'output.table.maximum': table.maximum,
    'output.table.status.count': table.status.count,
    'output.table.status.overflow': table.status.overflow,
    'output.table.status.requiredCount': table.status.requiredCount
  };
}

function getFleetInputViews(
  trajectories: GPUFleetDwellTrajectories,
  zones: GPUPackedGeometryPort<GPUPolygonGeometryPort>
) {
  return {
    trajectoryInputs: {
      'trajectories.positions': trajectories.positions,
      'trajectories.timestamps': trajectories.timestamps,
      'trajectories.timestampsLow': trajectories.timestampsLow,
      'trajectories.trackOffsets': trajectories.trackOffsets
    },
    zoneInputs: {
      'zones.positions': zones.positions,
      'zones.featureOffsets': zones.featureOffsets,
      'zones.polygonOffsets': zones.polygonOffsets,
      'zones.ringOffsets': zones.ringOffsets
    },
    sourceIds: {
      'trajectories.sourceIds': trajectories.sourceIds,
      'zones.sourceIds': zones.sourceIds
    }
  };
}

/** Rows a view chunk touches: `length` elements of `rowBytes` bytes, `stride` bytes apart. */
type FleetStorageRun = {
  name: string;
  offset: number;
  stride: number;
  rowBytes: number;
  length: number;
};

/** Strided runs with more rows than this on both sides fall back to their bounding spans. */
const MAXIMUM_EXACT_STRIDED_ROWS = 65536;

function getFleetStorageRuns(
  views: GraphChunkDispatchViews
): Map<ReturnType<typeof getGraphViewBufferIdentity>, FleetStorageRun[]> {
  const runsByBuffer = new Map<ReturnType<typeof getGraphViewBufferIdentity>, FleetStorageRun[]>();
  for (const [name, view] of Object.entries(views)) {
    for (const [chunkIndex, chunk] of view ? getGraphViewChunks(view).entries() : []) {
      if (chunk.length === 0) {
        continue;
      }
      const buffer = getGraphViewBufferIdentity(chunk);
      const runs = runsByBuffer.get(buffer) ?? [];
      // A dense run (one row, or rows packed back to back) is one interval.
      const isDense = chunk.length === 1 || chunk.byteStride === chunk.rowByteLength;
      runs.push({
        name: `${name} chunk ${chunkIndex}`,
        offset: chunk.byteOffset,
        stride: isDense ? 0 : chunk.byteStride,
        rowBytes: isDense
          ? (chunk.length - 1) * chunk.byteStride + chunk.rowByteLength
          : chunk.rowByteLength,
        length: isDense ? 1 : chunk.length
      });
      runsByBuffer.set(buffer, runs);
    }
  }
  return runsByBuffer;
}

function getRunEnd(run: FleetStorageRun): number {
  return run.offset + (run.length - 1) * run.stride + run.rowBytes;
}

/** Whether some row of a strided run intersects `[start, end)`; O(1). */
function doesRunTouchInterval(run: FleetStorageRun, start: number, end: number): boolean {
  if (run.length === 1) {
    return run.offset < end && start < run.offset + run.rowBytes;
  }
  const firstRow = Math.max(0, Math.floor((start - run.rowBytes - run.offset) / run.stride) + 1);
  return firstRow < run.length && run.offset + firstRow * run.stride < end;
}

/** Whether two runs share a byte the rows actually touch (not the gaps between strided rows). */
function doRunsOverlap(first: FleetStorageRun, second: FleetStorageRun): boolean {
  if (getRunEnd(first) <= second.offset || getRunEnd(second) <= first.offset) {
    return false;
  }
  if (first.length === 1) {
    return doesRunTouchInterval(second, first.offset, first.offset + first.rowBytes);
  }
  if (second.length === 1) {
    return doesRunTouchInterval(first, second.offset, second.offset + second.rowBytes);
  }
  const [shorter, longer] = first.length <= second.length ? [first, second] : [second, first];
  if (shorter.length > MAXIMUM_EXACT_STRIDED_ROWS) {
    return true;
  }
  for (let row = 0; row < shorter.length; row++) {
    const start = shorter.offset + row * shorter.stride;
    if (doesRunTouchInterval(longer, start, start + shorter.rowBytes)) {
      return true;
    }
  }
  return false;
}

function validateRunsDisjoint(id: string, first: FleetStorageRun, second: FleetStorageRun): void {
  const [lower, upper] = first.offset <= second.offset ? [first, second] : [second, first];
  validateRequirement(
    id,
    !doRunsOverlap(lower, upper),
    `${lower.name} and ${upper.name} logical byte ranges must not overlap`
  );
}

/**
 * Logical separation of every caller write from every other write and from every input, by the
 * bytes each row actually touches: a scalar may sit in the gap between strided rows, as at base.
 * Inputs may overlap one another. Same-dispatch whole-buffer rules are checked separately.
 */
function validateFleetStorage(
  id: string,
  writes: GraphChunkDispatchViews,
  inputs: GraphChunkDispatchViews
): void {
  const writeRuns = getFleetStorageRuns(writes);
  const inputRuns = getFleetStorageRuns(inputs);
  for (const [buffer, runs] of writeRuns) {
    for (let index = 0; index < runs.length; index++) {
      for (let other = index + 1; other < runs.length; other++) {
        validateRunsDisjoint(id, runs[index], runs[other]);
      }
      for (const input of inputRuns.get(buffer) ?? []) {
        validateRunsDisjoint(id, runs[index], input);
      }
    }
  }
}

function addZoneStatistics<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  keys: GraphDataView<'uint32'>,
  mask: GraphDataView<'uint32'>,
  values: GraphDataView<'float32'>,
  table: GPUFleetDwellZoneTableViews
): void {
  const capacity = table.keys.length;
  builder.add(
    new GPUGroupStatistics({
      id: `${id}-zone-statistics`,
      keys,
      keyCount: capacity,
      mask,
      columns: [
        {
          values,
          statistics: ['sum', 'mean', 'maximum'],
          output: {
            fixedPointSum: getOrCreateView(
              builder.graph,
              `${id}-zone-sum-words`,
              'uint32x2',
              capacity
            ),
            sum: table.sum,
            mean: table.mean,
            maximum: table.maximum
          }
        }
      ],
      output: {
        keys: table.keys,
        rowCount: table.rowCount,
        status: table.status
      }
    })
  );
}

/**
 * Polygon zones in the four-level `GPUPolygonGeometryPort` layout (one packed `positions` view),
 * one zone per feature. Optional `sourceIds` are stable zone IDs used as the table rows instead of
 * feature rows; each must be below `zoneCapacity`.
 */
export type GPUFleetDwellPolygonZones = GPUPackedGeometryPort<GPUPolygonGeometryPort> & {
  /** Maximum `(stop, zone)` bounding-box candidates per encoding. */
  candidateCapacity: number;
};

/**
 * Tracks as the movement contributors take them (`GPUPackedGeometryPort<GPUTrajectoryGeometryPort>`: packed `positions`
 * sorted by track then time, `trackOffsets` with `trackCount + 1` entries, float32 or Int64
 * `uint32x2` `timestamps`).
 */
export type GPUFleetDwellTrajectories = GPUPackedGeometryPort<GPUTrajectoryGeometryPort> & {
  /** Low parts of double-single `float32` timestamps (stops variant only). */
  timestampsLow?: GraphDataView<'float32'>;
};

/** Zone events support single float32 or Int64 time columns; double-single needs the stops variant. */
export type GPUFleetDwellZoneEventsTrajectories = Omit<
  GPUFleetDwellTrajectories,
  'timestampsLow' | 'temporalContext'
> & {
  timestampsLow?: never;
  temporalContext?: Omit<GPUTemporalContext, 'encoding'> & {
    encoding: 'float32-relative' | 'int64-words';
  };
};

/** Properties for {@link addFleetDwellRecipe}. */
export type GPUFleetDwellRecipeProps = GPURecipeOverrides<
  Record<never, never>,
  {
    stops?: {
      ids?: GraphDataView<'uint32'>;
      status?: {
        count?: GPUStatusScalar;
        overflow?: GPUStatusScalar;
        requiredCount?: GPUStatusScalar;
      };
      centroids?: GraphDataView<'float32x2'>;
      durations?: GraphDataView<'float32'>;
      startRows?: GraphDataView<'uint32'>;
      endRows?: GraphDataView<'uint32'>;
    };
    table?: GPUFleetDwellZoneTable;
    /** Mirrors `result.status`. */
    status?: {
      joinOverflow?: GPUStatusScalar;
      joinUncertainCount?: GPUStatusScalar;
    };
  },
  {stopZones?: GraphDataView<'uint32'>; stopMask?: GraphDataView<'uint32'>}
> & {
  /** Prefix for every node and transient ID. Defaults to `'fleet-dwell'`. */
  id?: string;
  /**
   * Coordinate space of the positions, stop centroids and zone polygons. The stops variant is planar only: the stop-to-zone join and the zone edges are straight lines in the coordinate plane,
   * so degrees would give wrong containment near the antimeridian and poles, even though dwell is
   * topological. A
   * longitude-latitude context throws; project first with `createGPULocalFrame` and pass its
   * `spatialContext` (planar, meters). Omitted means native planar. The resolved context is
   * returned as `result.spatialContext`.
   */
  spatialContext?: GPUSpatialContext;
  /** Planar tracks. */
  trajectories: GPUFleetDwellTrajectories;
  /** `getGPUTrajectoryMetricsParameterValues` view (stop speed threshold and minimum duration). */
  parameters: GraphDataView<'float32'>;
  /** Stop capacity of the bounded stop list. */
  stopCapacity: number;
  /** Zones joined to the stop centroids. */
  zones: GPUFleetDwellPolygonZones;
  /** Rows of the per-zone table; defaults to the zone count. */
  zoneCapacity?: number;
};

/** Named outputs of {@link addFleetDwellRecipe}. */
export type GPUFleetDwellRecipeOutputs = Pick<GPUFleetDwellRecipeViews, 'stops' | 'table'>;

/** Ports between the fleet stop stages. */
export type GPUFleetDwellRecipeIntermediates = Pick<GPUFleetDwellRecipeViews, 'stopZones'>;

/** Fleet stop outputs, intermediates and top-level convenience fields. */
export type GPUFleetDwellRecipeResult = GPURecipeResult<
  GPUFleetDwellRecipeOutputs,
  GPUFleetDwellRecipeIntermediates
> &
  GPUFleetDwellRecipeViews;

type GPUFleetDwellRecipeViews = {
  /** Resolved coordinate context shared by the metrics, join and zone stages. */
  spatialContext: GPUSpatialContext;
  stops: {
    ids: GraphDataView<'uint32'>;
    centroids: GraphDataView<'float32x2'>;
    durations: GraphDataView<'float32'>;
    /** One-row status words of the stop list (stage `metrics`). */
    status: {
      count: GPUStatusScalar;
      overflow: GPUStatusScalar;
      /** Unclamped stop count, for sizing `stopCapacity`. */
      requiredCount: GPUStatusScalar;
    };
  };
  stopZones: GraphDataView<'uint32'>;
  /** Per-zone stop count (`rowCount`), total, mean and longest dwell. */
  table: GPUFleetDwellZoneTableViews;
  /** Status words next to the per-stage `stages`. */
  status: {
    /** One-row flag: 1 when the stop-to-zone join was incomplete (stage `zone-join`). */
    joinOverflow: GPUStatusScalar;
    /**
     * One-row count of stop-to-zone classifications resolved as uncertain (those stops get no
     * zone), stage `zone-join`.
     */
    joinUncertainCount: GPUStatusScalar;
  } & GPURecipeStatusPort;
};

/**
 * Fleet dwell recipe (stops variant): where do vehicles stop and for how long, per zone.
 *
 * Chain: `GPUTrajectoryMetrics` stops -> adapter (mask and join positions restricted to the
 * GPU-written stop count) -> `GPUPointInPolygonJoin` of the active stop centroids against the zones ->
 * dense `GPUGroupStatistics` (`keyCount` = zone rows) of stop duration keyed by zone, one row per
 * zone. Stops outside every zone carry the reserved no-zone key and are skipped.
 *
 * Spatial context: the recipe resolves one planar `spatialContext` (default native planar; a
 * `createGPULocalFrame` context for meters) and passes the same object to the metrics, join and
 * zone stages. Previously it always emitted a native planar context to the metrics stage regardless
 * of the caller's data. Stop durations use the timestamps' unit; the metrics stage speed threshold
 * uses context length units per time unit. Longitude-latitude throws.
 */
export function addFleetDwellRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUFleetDwellRecipeProps
): GPUFleetDwellRecipeResult {
  return addPreparedRecipe(graph, props, declareFleetDwellRecipe);
}

function declareFleetDwellRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUFleetDwellRecipeProps
): GPUFleetDwellRecipeResult {
  const id = props.id ?? 'fleet-dwell';
  const spatialContext = resolveGPUSpatialContext(
    id,
    props.spatialContext,
    SPATIAL_CONTEXT_SUPPORT
  );
  const builder = new RecipeBuilder(graph);
  const outputs = captureConstructionFields(props.output ?? {}, ['stops', 'table', 'status']);
  const scratch = captureConstructionFields(props.scratch ?? {}, ['stopMask', 'stopZones']);
  const capacity = props.stopCapacity;
  const zoneCount = props.zones.featureOffsets.length - 1;
  const {trajectories} = props;
  resolveGPUTrajectoryTemporalContext(
    id,
    trajectories.timestamps,
    trajectories.temporalContext,
    trajectories.timestampsLow
  );
  assertRecipe(ID, capacity >= 1, 'stopCapacity must be positive');
  assertRecipe(ID, zoneCount >= 1, 'needs at least one zone');
  const table = createZoneTable(graph, id, props.zoneCapacity ?? zoneCount, outputs.table);
  const status =
    outputs.status &&
    captureWritableStatusFields(id, outputs.status, ['joinOverflow', 'joinUncertainCount']);
  const capturedStops = captureConstructionFields(outputs.stops ?? {}, [
    'ids',
    'centroids',
    'durations',
    'startRows',
    'endRows',
    'status'
  ]);
  const provided = {
    ...capturedStops,
    status:
      capturedStops.status &&
      captureWritableStatusFields(
        id,
        capturedStops.status,
        ['count', 'overflow', 'requiredCount'],
        'output.stops.status'
      )
  };
  const stops = {
    ids: getOrCreateView(graph, `${id}-stop-ids`, 'uint32', capacity, provided.ids),
    status: {
      count: getOrCreateView(graph, `${id}-stop-count`, 'uint32', 1, provided.status?.count),
      overflow: getOrCreateView(
        graph,
        `${id}-stop-overflow`,
        'uint32',
        1,
        provided.status?.overflow
      ),
      requiredCount: getOrCreateView(
        graph,
        `${id}-stop-required-count`,
        'uint32',
        1,
        provided.status?.requiredCount
      )
    },
    centroids: getOrCreateView(
      graph,
      `${id}-stop-centroids`,
      'float32x2',
      capacity,
      provided.centroids
    ),
    durations: getOrCreateView(
      graph,
      `${id}-stop-durations`,
      'float32',
      capacity,
      provided.durations
    )
  };
  const stopZones = getOrCreateView(
    graph,
    `${id}-stop-zones`,
    'uint32',
    capacity,
    scratch.stopZones
  );
  const joinOverflow = getOrCreateView(
    graph,
    `${id}-join-overflow`,
    'uint32',
    1,
    status?.joinOverflow
  );
  const joinUncertainCount = getOrCreateView(
    graph,
    `${id}-join-uncertain-count`,
    'uint32',
    1,
    status?.joinUncertainCount
  );
  // The join rejects nonfinite coordinates before counting candidates. Hide padding in a private
  // positions view, preserving the metrics output's zero-filled centroids for callers.
  const mask = getOrCreateView(graph, `${id}-stop-mask`, 'uint32', capacity, scratch.stopMask);
  const joinPositions = getOrCreateView(graph, `${id}-join-positions`, 'float32x2', capacity);
  const stopWrites = {
    'output.stops.ids': stops.ids,
    'output.stops.centroids': stops.centroids,
    'output.stops.durations': stops.durations,
    'output.stops.startRows': provided.startRows,
    'output.stops.endRows': provided.endRows,
    'output.stops.status.count': stops.status.count,
    'output.stops.status.overflow': stops.status.overflow,
    'output.stops.status.requiredCount': stops.status.requiredCount
  };
  const tableWrites = getZoneTableWrites(table);
  const {trajectoryInputs, zoneInputs, sourceIds} = getFleetInputViews(trajectories, props.zones);
  const metricsInputs = {...trajectoryInputs, parameters: props.parameters};
  validateFleetStorage(
    id,
    {
      ...stopWrites,
      ...tableWrites,
      'output.status.joinOverflow': joinOverflow,
      'output.status.joinUncertainCount': joinUncertainCount,
      'scratch.stopZones': stopZones,
      'scratch.stopMask': mask
    },
    {...metricsInputs, ...zoneInputs, ...sourceIds}
  );
  // Preserve the metrics and statistics contributors' whole-buffer input checks with recipe paths.
  validateGraphOutputsDisjointFromInputs(id, stopWrites, metricsInputs);
  validateGraphOutputsDisjointFromInputs(id, tableWrites, {
    'scratch.stopZones': stopZones,
    'scratch.stopMask': mask,
    'output.stops.durations': stops.durations
  });
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'scratch.stopZones': stopZones},
    {'zones.sourceIds': props.zones.sourceIds}
  );
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'scratch.stopMask': mask},
    {'output.stops.status.count': stops.status.count}
  );
  // Keep the adjacent centroid/mask layout legal by binding them in separate dispatches.
  const splitAdapter =
    getGraphViewBufferIdentity(stops.centroids) === getGraphViewBufferIdentity(mask);
  builder.add(
    new GPUTrajectoryMetrics({
      spatialContext,
      id: `${id}-metrics`,
      positions: trajectories.positions,
      timestamps: trajectories.timestamps,
      timestampsLow: trajectories.timestampsLow,
      temporalContext: trajectories.temporalContext,
      trackOffsets: trajectories.trackOffsets,
      parameters: props.parameters,
      output: {
        stops: {
          ids: stops.ids,
          status: stops.status,
          centroids: stops.centroids,
          durations: stops.durations,
          startRows: provided.startRows,
          endRows: provided.endRows
        }
      }
    })
  );

  builder.addGlue(
    splitAdapter ? 'join-positions' : 'stop-mask',
    createWGSLKernelNode<Parameters>(graph, {
      id: splitAdapter ? `${id}-join-positions-kernel` : `${id}-stop-mask-kernel`,
      operation: 'GPURecipeFleetDwell',
      variant: 'stop-mask',
      bindings: [
        {name: 'stopCount', view: stops.status.count, type: 'u32', access: 'read'},
        {name: 'centroids', view: stops.centroids, type: 'f32', access: 'read'},
        ...(!splitAdapter
          ? [{name: 'stopMask', view: mask, type: 'u32', access: 'read_write'} as const]
          : []),
        {name: 'joinPositions', view: joinPositions, type: 'f32', access: 'read_write'}
      ],
      invocationCount: capacity,
      body: `let isStop = index < stopCount[stopCountOffset];
  ${!splitAdapter ? 'stopMask[stopMaskOffset + index] = select(0u, 1u, isStop);' : ''}
  // Nonfinite floats cannot be WGSL constant expressions; construct this NaN at runtime.
  let excluded = bitcast<f32>(0x7fc00000u | (index & 0u));
  joinPositions[joinPositionsOffset + 2u * index] = select(excluded, centroids[centroidsOffset + 2u * index], isStop);
  joinPositions[joinPositionsOffset + 2u * index + 1u] = select(excluded, centroids[centroidsOffset + 2u * index + 1u], isStop);`
    })
  );
  if (splitAdapter) {
    builder.addGlue(
      'stop-mask',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-stop-mask-kernel`,
        operation: 'GPURecipeFleetDwell',
        variant: 'stop-mask',
        bindings: [
          {name: 'stopCount', view: stops.status.count, type: 'u32', access: 'read'},
          {name: 'stopMask', view: mask, type: 'u32', access: 'read_write'}
        ],
        invocationCount: capacity,
        body: 'stopMask[stopMaskOffset + index] = select(0u, 1u, index < stopCount[stopCountOffset]);'
      })
    );
  }
  builder.add(
    new GPUPointInPolygonJoin({
      id: `${id}-join`,
      spatialContext,
      points: {kind: 'points', positions: joinPositions},
      polygons: props.zones,
      candidateCapacity: props.zones.candidateCapacity,
      output: {
        pointFeatureIds: stopZones,
        status: {overflow: joinOverflow, uncertainCount: joinUncertainCount}
      }
    })
  );

  addZoneStatistics(builder, id, stopZones, mask, stops.durations, table);
  return {
    spatialContext,
    contributors: builder.contributors,
    stops,
    stopZones,
    table,
    outputs: {stops, table},
    intermediates: {stopZones},
    status: {
      joinOverflow,
      joinUncertainCount,
      stages: [
        {
          stage: 'metrics',
          status: stops.status
        },
        {
          stage: 'zone-join',
          status: {overflow: joinOverflow, uncertainCount: joinUncertainCount}
        },
        {
          stage: 'zone-statistics',
          status: table.status
        }
      ]
    }
  };
}

/** Properties for {@link addFleetDwellZoneEventsRecipe}. */
export type GPUFleetDwellZoneEventsRecipeProps = GPURecipeOverrides<
  Record<never, never>,
  {
    events?: Omit<Partial<GPUZoneEventOutput>, 'status'> & {
      status?: Partial<GPUZoneEventOutput['status']>;
    };
    dwellTimes?: GraphDataView<'float32'>;
    visitCounts?: GraphDataView<'uint32'>;
    trackEventCounts?: GraphDataView<'uint32'>;
    /** Mirrors `result.status`. */
    status?: GPUZoneEventsStatus;
    table?: GPUFleetDwellZoneTable;
  },
  {
    visitTable?: GPUZoneVisitTableOutput;
    cellZones?: GraphDataView<'uint32'>;
    cellMask?: GraphDataView<'uint32'>;
  }
> & {
  /** Prefix for every node and transient ID. Defaults to `'fleet-dwell-zone-events'`. */
  id?: string;
  /**
   * Coordinate space of the positions and zone edges. The zone events variant is planar only: zone edges and track segments are straight lines in the coordinate plane,
   * which is not the geometry of degrees. A
   * longitude-latitude context throws; project first with `createGPULocalFrame` and pass its
   * `spatialContext` (planar, meters). Omitted means native planar. The resolved context is
   * returned as `result.spatialContext`.
   */
  spatialContext?: GPUSpatialContext;
  /** Planar tracks with float32-relative or Int64 timestamps; double-single is rejected. */
  trajectories: GPUFleetDwellZoneEventsTrajectories;
  /**
   * Zones in the four-level `GPUPolygonGeometryPort` layout (one packed `positions` view), one zone
   * per feature; holes and extra parts share the zone index.
   */
  zones: GPUPackedGeometryPort<GPUPolygonGeometryPort>;
  /** Segment-edge candidate scratch rows. */
  candidateCapacity: number;
  /** Compile-time number of events kept per track. */
  trackEventCapacity: number;
  /**
   * Event capacity (`events.ids` rows) when `outputs.events.ids` is not given. Defaults to
   * `trackCount * trackEventCapacity`.
   */
  eventCapacity?: number;
};

/** Named outputs of {@link addFleetDwellZoneEventsRecipe}. */
export type GPUFleetDwellZoneEventsRecipeOutputs = Pick<
  GPUFleetDwellZoneEventsRecipeViews,
  'events' | 'dwellTimes' | 'visitCounts' | 'trackEventCounts' | 'table'
>;

/** Ports between the fleet zone-event stages. */
export type GPUFleetDwellZoneEventsRecipeIntermediates = {
  visitTable?: GPUZoneVisitTableOutput;
  cellZones: GraphDataView<'uint32'>;
  cellMask: GraphDataView<'uint32'>;
};

/** Fleet zone-event outputs, intermediates and top-level convenience fields. */
export type GPUFleetDwellZoneEventsRecipeResult = GPURecipeResult<
  GPUFleetDwellZoneEventsRecipeOutputs,
  GPUFleetDwellZoneEventsRecipeIntermediates
> &
  GPUFleetDwellZoneEventsRecipeViews;

type GPUFleetDwellZoneEventsRecipeViews = {
  /** Resolved coordinate context of the zone events stage. */
  spatialContext: GPUSpatialContext;
  events: {
    ids: GraphDataView<'uint32'>;
    /** One-row status words of the event list (stage `zone-events`). */
    status: {
      count: GPUStatusScalar;
      overflow: GPUStatusScalar;
      /** Candidate scratch or per-track event loss; distinct from final event capacity. */
      candidateOverflow: GPUStatusScalar;
      /** Unclamped event count, for sizing `eventCapacity`. */
      requiredCount: GPUStatusScalar;
    };
    zones: GraphDataView<'uint32'>;
    types: GraphDataView<'uint32'>;
    times: GraphDataView<'float32'>;
    rows: GraphDataView<'uint32'>;
    /** Crossing position per event; present only when `props.events.eventPositions` was given. */
    positions?: GraphDataView<'float32x2'>;
  };
  /** The caller's sparse visit table, when `props.visitTable` was given. */
  visitTable?: GPUZoneVisitTableOutput;
  dwellTimes: GraphDataView<'float32'>;
  visitCounts: GraphDataView<'uint32'>;
  trackEventCounts: GraphDataView<'uint32'>;
  /** Per-zone count of visiting tracks and their total, mean and longest dwell. */
  table: GPUFleetDwellZoneTableViews;
  /**
   * One-row `GPUZoneEvents` status words next to the per-stage `stages`: `candidateCount` is the
   * unclamped candidate count (the `candidateCapacity` needed), and `candidateOverflow`,
   * `trackOverflow` and `eventOverflow` identify candidate scratch, per-track bound and final
   * event-list loss. The zone-events stage uses the compact combined candidate flag.
   */
  status: {
    candidateCount: GPUStatusScalar;
    candidateOverflow: GPUStatusScalar;
    trackOverflow: GPUStatusScalar;
    eventOverflow: GPUStatusScalar;
  } & GPURecipeStatusPort;
};

/**
 * Fleet dwell recipe (zone events variant): enter and exit events of tracks against zones, dwell
 * per (track, zone) and a per-zone roll-up.
 *
 * Chain: `GPUZoneEvents` -> adapter (zone key and visited mask per `(track, zone)` cell) ->
 * dense `GPUGroupStatistics` of dwell time keyed by zone, one row per zone. Unlike the stops variant this counts any time
 * spent inside a zone, moving or not, and needs no point-in-polygon join. `table.rowCount` is the
 * number of tracks that visited the zone. `events.eventPositions` and `visitTable` are optional
 * pass-through outputs of `GPUZoneEvents` (crossing positions and a sparse `(track, zone)` table).
 *
 * Status: stages `zone-events` (event count, unclamped `requiredCount`, event overflow and
 * `candidateOverflow`; the unclamped candidate count is `status.candidateCount`),
 * `visit-table` (with `scratch.visitTable`) and `zone-statistics`. The statistics stage's
 * `candidateOverflow` reports candidate scratch loss only: its dwell statistics are incomplete
 * then. Per-track and final event-list truncation leave dwell statistics exact.
 * The optional visit-table stage publishes its supplied candidate-loss flag, or the same scratch
 * flag when omitted, independently of visit-table output capacity.
 */
export function addFleetDwellZoneEventsRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUFleetDwellZoneEventsRecipeProps
): GPUFleetDwellZoneEventsRecipeResult {
  return addPreparedRecipe(graph, props, declareFleetDwellZoneEventsRecipe);
}

function declareFleetDwellZoneEventsRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUFleetDwellZoneEventsRecipeProps
): GPUFleetDwellZoneEventsRecipeResult {
  const id = props.id ?? 'fleet-dwell-zone-events';
  const spatialContext = resolveGPUSpatialContext(
    id,
    props.spatialContext,
    SPATIAL_CONTEXT_SUPPORT
  );
  const builder = new RecipeBuilder(graph);
  const outputs = captureConstructionFields(props.output ?? {}, [
    'events',
    'dwellTimes',
    'visitCounts',
    'trackEventCounts',
    'status',
    'table'
  ]);
  const scratch = props.scratch ?? {};
  const {trajectories, zones} = props;
  validateRequirement(
    id,
    trajectories.timestampsLow === undefined,
    'trajectories.timestampsLow is unsupported; use the stops variant for double-single times'
  );
  resolveGPUTrajectoryTemporalContext(id, trajectories.timestamps, trajectories.temporalContext);
  const trackCount = trajectories.trackOffsets.length - 1;
  const zoneCount = zones.featureOffsets.length - 1;
  assertRecipe(ID, trackCount >= 1 && zoneCount >= 1, 'needs tracks and zones');
  const cellCount = trackCount * zoneCount;
  const eventCapacity = props.eventCapacity ?? trackCount * props.trackEventCapacity;
  const table = createZoneTable(graph, id, zoneCount, outputs.table);
  const given = outputs.events ?? {};
  const givenStatus = given.status;
  const eventStatus =
    givenStatus &&
    captureWritableStatusFields(
      id,
      givenStatus,
      ['count', 'overflow', 'candidateOverflow', 'requiredCount'],
      'output.events.status'
    );
  const givenDiagnostics = captureWritableStatusFields(id, outputs.status ?? {}, [
    'candidateCount',
    'candidateOverflow',
    'trackOverflow',
    'eventOverflow'
  ]);
  const events = {
    ids: getOrCreateView(graph, `${id}-event-ids`, 'uint32', eventCapacity, given.ids),
    status: {
      count: getOrCreateView(graph, `${id}-event-count`, 'uint32', 1, eventStatus?.count),
      overflow: getOrCreateView(graph, `${id}-event-overflow`, 'uint32', 1, eventStatus?.overflow),
      candidateOverflow: getOrCreateView(
        graph,
        `${id}-event-candidate-overflow`,
        'uint32',
        1,
        eventStatus?.candidateOverflow
      ),
      requiredCount: getOrCreateView(
        graph,
        `${id}-event-required-count`,
        'uint32',
        1,
        eventStatus?.requiredCount
      )
    },
    zones: getOrCreateView(graph, `${id}-event-zones`, 'uint32', eventCapacity, given.eventZones),
    types: getOrCreateView(graph, `${id}-event-types`, 'uint32', eventCapacity, given.eventTypes),
    times: getOrCreateView(graph, `${id}-event-times`, 'float32', eventCapacity, given.eventTimes),
    rows: getOrCreateView(graph, `${id}-event-rows`, 'uint32', eventCapacity, given.eventRows),
    positions: given.eventPositions
  };
  const dwellTimes = getOrCreateView(
    graph,
    `${id}-dwell-times`,
    'float32',
    cellCount,
    outputs.dwellTimes
  );
  const visitCounts = getOrCreateView(
    graph,
    `${id}-visit-counts`,
    'uint32',
    cellCount,
    outputs.visitCounts
  );
  const trackEventCounts = getOrCreateView(
    graph,
    `${id}-track-event-counts`,
    'uint32',
    trackCount,
    outputs.trackEventCounts
  );
  const diagnostics = {
    candidateCount: getOrCreateView(
      graph,
      `${id}-candidate-count`,
      'uint32',
      1,
      givenDiagnostics.candidateCount
    ),
    candidateOverflow: getOrCreateView(
      graph,
      `${id}-candidate-overflow`,
      'uint32',
      1,
      givenDiagnostics.candidateOverflow
    ),
    trackOverflow: getOrCreateView(
      graph,
      `${id}-track-overflow`,
      'uint32',
      1,
      givenDiagnostics.trackOverflow
    ),
    eventOverflow: getOrCreateView(
      graph,
      `${id}-event-overflow-flag`,
      'uint32',
      1,
      givenDiagnostics.eventOverflow
    )
  };
  // Adapter: one group row per (track, zone) cell, keyed by zone, masked to visited cells.
  const cellZones = getOrCreateView(
    graph,
    `${id}-cell-zones`,
    'uint32',
    cellCount,
    scratch.cellZones
  );
  const cellMask = getOrCreateView(graph, `${id}-cell-mask`, 'uint32', cellCount, scratch.cellMask);
  let visitTable: GPUZoneVisitTableOutput | undefined;
  const providedVisitTable = scratch.visitTable;
  if (providedVisitTable) {
    const status = providedVisitTable.status;
    const capturedStatus =
      status &&
      captureWritableStatusFields(
        id,
        status,
        ['count', 'overflow', 'candidateOverflow', 'requiredCount'],
        'scratch.visitTable.status'
      );
    visitTable = {
      ...captureConstructionFields(providedVisitTable, [
        'ids',
        'zones',
        'visits',
        'dwellTimes',
        'firstEnterTimes',
        'lastExitTimes'
      ]),
      status: capturedStatus
    };
  }
  const visitStatus = visitTable?.status;
  const visitStatusWrites = {
    'scratch.visitTable.status.count': visitStatus?.count,
    'scratch.visitTable.status.overflow': visitStatus?.overflow,
    'scratch.visitTable.status.candidateOverflow': visitStatus?.candidateOverflow,
    'scratch.visitTable.status.requiredCount': visitStatus?.requiredCount
  };
  const eventWrites = {
    'output.events.ids': events.ids,
    'output.events.eventZones': events.zones,
    'output.events.eventTypes': events.types,
    'output.events.eventTimes': events.times,
    'output.events.eventRows': events.rows,
    'output.events.eventPositions': events.positions,
    'output.events.status.count': events.status.count,
    'output.events.status.overflow': events.status.overflow,
    'output.events.status.candidateOverflow': events.status.candidateOverflow,
    'output.events.status.requiredCount': events.status.requiredCount,
    'output.dwellTimes': dwellTimes,
    'output.visitCounts': visitCounts,
    'output.trackEventCounts': trackEventCounts,
    'output.status.candidateCount': diagnostics.candidateCount,
    'output.status.candidateOverflow': diagnostics.candidateOverflow,
    'output.status.trackOverflow': diagnostics.trackOverflow,
    'output.status.eventOverflow': diagnostics.eventOverflow,
    'scratch.visitTable.ids': visitTable?.ids,
    'scratch.visitTable.zones': visitTable?.zones,
    'scratch.visitTable.visits': visitTable?.visits,
    'scratch.visitTable.dwellTimes': visitTable?.dwellTimes,
    'scratch.visitTable.firstEnterTimes': visitTable?.firstEnterTimes,
    'scratch.visitTable.lastExitTimes': visitTable?.lastExitTimes,
    ...visitStatusWrites
  };
  const tableWrites = getZoneTableWrites(table);
  const {trajectoryInputs, zoneInputs, sourceIds} = getFleetInputViews(trajectories, zones);
  const eventInputs = {...trajectoryInputs, ...zoneInputs};
  const cellWrites = {'scratch.cellZones': cellZones, 'scratch.cellMask': cellMask};
  validateFleetStorage(
    id,
    {...eventWrites, ...tableWrites, ...cellWrites},
    {...eventInputs, ...sourceIds}
  );
  validateGraphOutputsDisjointFromInputs(id, eventWrites, eventInputs);
  validateGraphOutputsDisjointFromInputs(id, tableWrites, {
    ...cellWrites,
    'output.dwellTimes': dwellTimes
  });
  validateWritableBuffersDisjointFromReadOnly(id, cellWrites, {
    'output.visitCounts': visitCounts
  });
  if (visitStatus?.candidateOverflow) {
    validateWritableBuffersDisjointFromReadOnly(id, visitStatusWrites, {
      'output.status.candidateOverflow': diagnostics.candidateOverflow
    });
  }
  builder.add(
    new GPUZoneEvents({
      id: `${id}-events`,
      spatialContext,
      tracks: {
        kind: 'trajectories',
        positions: trajectories.positions,
        timestamps: trajectories.timestamps,
        temporalContext: trajectories.temporalContext,
        trackOffsets: trajectories.trackOffsets
      },
      zones,
      candidateCapacity: props.candidateCapacity,
      trackEventCapacity: props.trackEventCapacity,
      output: {
        events: {
          ids: events.ids,
          status: events.status,
          eventZones: events.zones,
          eventTypes: events.types,
          eventTimes: events.times,
          eventRows: events.rows,
          eventPositions: events.positions
        },
        visitTable,
        dwellTimes,
        visitCounts,
        trackEventCounts,
        status: diagnostics
      }
    })
  );

  builder.addGlue(
    'cell-keys',
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-cell-keys-kernel`,
      operation: 'GPURecipeFleetDwell',
      variant: 'cell-keys',
      bindings: [
        {name: 'visitCounts', view: visitCounts, type: 'u32', access: 'read'},
        {name: 'cellZones', view: cellZones, type: 'u32', access: 'read_write'},
        {name: 'cellMask', view: cellMask, type: 'u32', access: 'read_write'}
      ],
      invocationCount: cellCount,
      declarations: `const ZONE_COUNT: u32 = ${zoneCount}u;`,
      body: `cellZones[cellZonesOffset + index] = index % ZONE_COUNT;
  cellMask[cellMaskOffset + index] = select(0u, 1u, visitCounts[visitCountsOffset + index] > 0u);`
    })
  );
  addZoneStatistics(builder, id, cellZones, cellMask, dwellTimes, table);
  return {
    spatialContext,
    contributors: builder.contributors,
    events,
    visitTable,
    dwellTimes,
    visitCounts,
    trackEventCounts,
    table,
    outputs: {events, dwellTimes, visitCounts, trackEventCounts, table},
    intermediates: {visitTable, cellZones, cellMask},
    status: {
      ...diagnostics,
      stages: [
        {
          stage: 'zone-events',
          status: events.status
        },
        ...(visitTable
          ? [
              {
                stage: 'visit-table',
                status: {
                  ...visitTable.status,
                  candidateOverflow:
                    visitTable.status.candidateOverflow ?? diagnostics.candidateOverflow
                }
              }
            ]
          : []),
        {
          stage: 'zone-statistics',
          status: {...table.status, candidateOverflow: diagnostics.candidateOverflow}
        }
      ]
    }
  };
}
