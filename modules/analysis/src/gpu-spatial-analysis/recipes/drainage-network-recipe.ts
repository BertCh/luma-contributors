// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addPreparedRecipe} from './prepared-recipe';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid} from '../../raster-analysis/raster-grid/raster-construction-snapshot';
import {snapshotRasterBand} from '../../raster-analysis/raster-band-utils';
import type {GPUVerticalDatumMetadata} from '../../analysis-core/contracts/vertical-datum';

import {getRecipeView as getOrCreateView} from './recipe-utils';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUTerrainFlow,
  type GPUTerrainFlowProps
} from '../../gpu-terrain/hydrology/gpu-terrain-flow';
import {GPUTerrainStreamOrder} from '../../gpu-terrain/hydrology/gpu-terrain-stream-order';
import {GPUTerrainWatersheds} from '../../gpu-terrain/hydrology/gpu-terrain-watersheds';
import {
  GPUTerrainFlowDistance,
  type GPUTerrainFlowDistanceProps
} from '../../gpu-terrain/hydrology/gpu-terrain-flow-distance';
import {
  GPUTerrainStreamNetwork,
  type GPUTerrainStreamNetworkProps
} from '../../gpu-terrain/hydrology/gpu-terrain-stream-network';
import {GPUGroupStatistics} from '../../dataframe-analysis/group-statistics/index';
import {addRecipeCountNodes, RecipeBuilder} from './recipe-utils';

export type GPUDrainageNetworkRecipeProps = {
  id?: string;
  flow: Omit<GPUTerrainFlowProps, 'id' | 'output' | 'flowRouting' | 'elevation'> & {
    /** Elevation band, including any declared vertical datum. */
    elevation: GPUTerrainFlowProps['elevation'] & GPUVerticalDatumMetadata;
  };
  pourPoints?: GraphDataView<'uint32'>;
  maximumSteps?: number;
  /** Capacities default to cellCount reaches and twice cellCount vertices. */
  reachCapacity?: number;
  vertexCapacity?: number;
};

type GPUDrainageNetworkCatchmentSummary = {
  catchmentIds: GraphDataView<'uint32'>;
  cellCounts: GraphDataView<'uint32'>;
  /** Mean downstream distance per catchment, in affine units by default or ground metres in geographic and Web Mercator modes. */
  meanDownstreamDistance: GraphDataView<'float32'>;
  count: GraphDataView<'uint32'>;
  overflow: GraphDataView<'uint32'>;
};

/**
 * Builds a drainage network on one complete D8 domain. Downstream distances, reach lengths and
 * mean downstream distances use affine units by default and ground metres when `flow.cellSizeMode`
 * is `'geographic'` or `'web-mercator'`. Graph-owned outputs can feed rendering or explicit readback
 * copies.
 */
export function addDrainageNetworkRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUDrainageNetworkRecipeProps
) {
  return addPreparedRecipe(graph, props, declareDrainageNetworkRecipe);
}

function declareDrainageNetworkRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUDrainageNetworkRecipeProps
) {
  const id = props.id ?? 'drainage-network-recipe';
  const builder = new RecipeBuilder(graph);
  const capturedFlow = captureConstructionFields(props.flow, [
    'grid',
    'elevation',
    'parameters',
    'cellSizeMode',
    'fillDepressions',
    'resolveFlats',
    'accumulationUnits',
    'maximumFillIterations',
    'maximumFlatIterations',
    'maximumAccumulationIterations',
    'runoff',
    'flatContinuation'
  ]);
  const grid = snapshotRasterGrid(capturedFlow.grid);
  const continuation =
    capturedFlow.flatContinuation &&
    captureConstructionFields(capturedFlow.flatContinuation, ['lower', 'higher', 'maximum']);
  const flow = {
    ...capturedFlow,
    grid,
    elevation: snapshotRasterBand(capturedFlow.elevation),
    flatContinuation: continuation && {
      lower: captureConstructionFields(continuation.lower, ['state', 'values']),
      higher: captureConstructionFields(continuation.higher, ['state', 'values']),
      maximum: captureConstructionFields(continuation.maximum, ['state', 'values'])
    }
  };
  const count = grid.width * grid.height;
  const flowDirections = getOrCreateView(graph, `${id}-directions`, 'uint32', count);
  const streams = getOrCreateView(graph, `${id}-streams`, 'uint32', count);
  const accumulation = getOrCreateView(graph, `${id}-accumulation`, 'float32', count);
  const flowStatus = {
    fillConverged: flow.fillDepressions
      ? getOrCreateView(graph, `${id}-fill-converged`, 'uint32', 1)
      : undefined,
    accumulationConverged: getOrCreateView(graph, `${id}-accumulation-converged`, 'uint32', 1),
    flatsConverged: flow.resolveFlats
      ? getOrCreateView(graph, `${id}-flats-converged`, 'uint32', 1)
      : undefined
  };
  builder.add(
    new GPUTerrainFlow({
      ...flow,
      id: `${id}-flow`,
      flowRouting: 'd8',
      output: {flowDirections, accumulation, streams, status: flowStatus}
    })
  );
  const streamOrder = getOrCreateView(graph, `${id}-order`, 'uint32', count);
  const orderStatus = {converged: getOrCreateView(graph, `${id}-order-converged`, 'uint32', 1)};
  builder.add(
    new GPUTerrainStreamOrder({
      id: `${id}-order`,
      grid,
      flowDirections,
      streams,
      output: {streamOrder, status: orderStatus}
    })
  );
  const catchments = getOrCreateView(graph, `${id}-catchments`, 'uint32', count);
  const catchmentStatus = {
    converged: getOrCreateView(graph, `${id}-catchment-converged`, 'uint32', 1)
  };
  builder.add(
    new GPUTerrainWatersheds({
      id: `${id}-catchments`,
      grid,
      flowDirections,
      pourPoints: props.pourPoints,
      output: {labels: catchments, status: catchmentStatus}
    })
  );
  const distance: GPUTerrainFlowDistanceProps['output'] = {
    distance: getOrCreateView(graph, `${id}-distance`, 'float32', count),
    validity: getOrCreateView(graph, `${id}-distance-validity`, 'uint32', count),
    terminalCells: getOrCreateView(graph, `${id}-terminals`, 'uint32', count)
  };
  builder.add(
    new GPUTerrainFlowDistance({
      id: `${id}-distance`,
      grid,
      flowDirections,
      cellSizeMode: flow.cellSizeMode,
      maximumSteps: props.maximumSteps,
      output: distance
    })
  );
  const unresolvedDistanceCount = getOrCreateView(graph, `${id}-distance-unresolved`, 'uint32', 1);
  addRecipeCountNodes(builder, {
    id: `${id}-distance-status`,
    operation: id,
    rowCount: count,
    bindings: [{name: 'terminals', view: distance.terminalCells, type: 'u32', access: 'read'}],
    counts: [
      {
        name: 'unresolved',
        output: unresolvedDistanceCount,
        value: 'u32(terminals[terminalsOffset + index] == 0xfffffffeu)'
      }
    ]
  });
  const reachCapacity = props.reachCapacity ?? count;
  const vertexCapacity = props.vertexCapacity ?? 2 * count;
  const network: GPUTerrainStreamNetworkProps['output'] = {
    sourceCells: getOrCreateView(graph, `${id}-sources`, 'uint32', reachCapacity),
    targetCells: getOrCreateView(graph, `${id}-targets`, 'uint32', reachCapacity),
    vertexOffsets: getOrCreateView(graph, `${id}-offsets`, 'uint32', reachCapacity + 1),
    positions: getOrCreateView(graph, `${id}-positions`, 'float32x2', vertexCapacity),
    lengths: getOrCreateView(graph, `${id}-lengths`, 'float32', reachCapacity),
    reachCount: getOrCreateView(graph, `${id}-reach-count`, 'uint32', 1),
    vertexCount: getOrCreateView(graph, `${id}-vertex-count`, 'uint32', 1),
    status: {overflow: getOrCreateView(graph, `${id}-overflow`, 'uint32', 1)},
    unresolvedCount: getOrCreateView(graph, `${id}-unresolved`, 'uint32', 1)
  };
  builder.add(
    new GPUTerrainStreamNetwork({
      id: `${id}-network`,
      grid,
      flowDirections,
      streams,
      cellSizeMode: flow.cellSizeMode,
      maximumSteps: props.maximumSteps,
      output: network
    })
  );
  const summary: GPUDrainageNetworkCatchmentSummary = {
    catchmentIds: getOrCreateView(graph, `${id}-summary-ids`, 'uint32', count),
    cellCounts: getOrCreateView(graph, `${id}-summary-counts`, 'uint32', count),
    meanDownstreamDistance: getOrCreateView(graph, `${id}-summary-distance`, 'float32', count),
    count: getOrCreateView(graph, `${id}-summary-count`, 'uint32', 1),
    overflow: getOrCreateView(graph, `${id}-summary-overflow`, 'uint32', 1)
  };
  builder.add(
    new GPUGroupStatistics({
      id: `${id}-summary`,
      keys: catchments,
      mask: distance.validity,
      columns: [
        {
          values: distance.distance,
          statistics: ['mean'],
          output: {mean: summary.meanDownstreamDistance}
        }
      ],
      output: {
        keys: summary.catchmentIds,
        rowCount: summary.cellCounts,
        status: {count: summary.count, overflow: summary.overflow}
      }
    })
  );
  return {
    contributors: builder.contributors,
    outputs: {
      flowDirections,
      streams,
      accumulation,
      streamOrder,
      catchments,
      distance,
      network,
      summary
    },
    intermediates: {grid, flowStatus},
    status: {
      stages: [
        ...(flowStatus.fillConverged
          ? [{stage: 'depression-fill', status: {converged: flowStatus.fillConverged}}]
          : []),
        ...(flowStatus.flatsConverged
          ? [{stage: 'flat-routing', status: {converged: flowStatus.flatsConverged}}]
          : []),
        {stage: 'accumulation', status: {converged: flowStatus.accumulationConverged}},
        {stage: 'stream-order', status: orderStatus},
        {stage: 'catchments', status: catchmentStatus},
        {
          stage: 'downstream-distance',
          status: {
            unresolvedCount: unresolvedDistanceCount
          }
        },
        {
          stage: 'stream-network',
          status: {
            count: network.reachCount,
            overflow: network.status.overflow,
            unresolvedCount: network.unresolvedCount
          }
        },
        {stage: 'catchment-summary', status: {count: summary.count, overflow: summary.overflow}}
      ]
    }
  };
}
