// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import type {RecipeBuilder} from '../../analysis-core/graph-support/recipe-builder';
import {ITERATION_GATE_INTERVAL} from '../../analysis-core/kernels/iteration-gate/index';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_QUIET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  GPU_TERRAIN_FLOW_NONE,
  GPU_TERRAIN_FLOW_STREAM_UNRESOLVED,
  GPU_TERRAIN_FLOW_UNRESOLVED
} from '../hydrology/gpu-terrain-flow';
import {
  GPUTerrainWatersheds,
  GPU_TERRAIN_WATERSHED_UNRESOLVED
} from '../hydrology/gpu-terrain-watersheds';
import type {GPUTerrainFlowDirectionEncoding} from '../hydrology/terrain-flow-tracing';
import type {StaticInundationElevation} from './static-inundation-elevation';

const OPERATION = 'GPUTerrainStaticInundation';

/** Adapts D8 stream tracing to the existing watershed producer. @internal */
export function addStaticInundationD8Stages<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  builder: RecipeBuilder<Parameters>,
  props: {
    id: string;
    grid: GPURasterMetadata;
    elevation: StaticInundationElevation['band'];
    flowDirections: GraphDataView<'uint32'>;
    streams: GraphDataView<'uint32'>;
    maximumIterations?: number;
    directionEncoding?: GPUTerrainFlowDirectionEncoding;
    heightAboveDrainage: GraphDataView<'float32'>;
    status: Required<GPUIterationStatusPort>;
  }
): number {
  const {id, grid, elevation, flowDirections, streams, heightAboveDrainage} = props;
  const cellCount = grid.width * grid.height;
  const directions = createTransientView(
    graph,
    `${id}-internal-d8-directions`,
    'uint32',
    cellCount
  );
  const terminals = createTransientView(graph, `${id}-internal-d8-terminals`, 'uint32', cellCount);
  builder.addGlue(
    'd8-drainage-directions',
    createWGSLKernelNode(graph, {
      id: `${id}-d8-drainage-directions`,
      operation: OPERATION,
      variant: 'd8-drainage-directions',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('elevation', elevation.storage.values),
        getWGSLKernelBinding('elevationValidity', elevation.validity),
        getWGSLKernelBinding('flowDirections', flowDirections),
        getWGSLKernelBinding('streams', streams),
        getWGSLKernelBinding('directions', directions, 'read_write')
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      // Preserve invalid cells before making known streams watershed terminals.
      body: /* wgsl */ `
  let stream = streams[streamsOffset + index];
  var direction = flowDirections[flowDirectionsOffset + index];
  if (direction == ${GPU_TERRAIN_FLOW_NONE}u ||
      elevationValidity[elevationValidityOffset + index] == 0u ||
      !isFiniteValue(elevation[elevationOffset + index])) {
    direction = ${GPU_TERRAIN_FLOW_NONE}u;
  } else if (stream == ${GPU_TERRAIN_FLOW_STREAM_UNRESOLVED}u) {
    direction = ${GPU_TERRAIN_FLOW_UNRESOLVED}u;
  } else if (stream != 0u) {
    direction = 0u;
  }
  directions[directionsOffset + index] = direction;`
    })
  );
  builder.add(
    new GPUTerrainWatersheds({
      id: `${id}-internal-watersheds`,
      grid,
      flowDirections: directions,
      directionEncoding: props.directionEncoding,
      maximumIterations: props.maximumIterations,
      output: {labels: terminals, status: props.status}
    })
  );
  builder.addGlue(
    'd8-height-above-drainage',
    createWGSLKernelNode(graph, {
      id: `${id}-d8-height-above-drainage`,
      operation: OPERATION,
      variant: 'd8-height-above-drainage',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('elevation', elevation.storage.values),
        getWGSLKernelBinding('streams', streams),
        getWGSLKernelBinding('terminals', terminals),
        getWGSLKernelBinding('heightAboveDrainage', heightAboveDrainage, 'read_write')
      ],
      declarations: GET_QUIET_NAN_WGSL,
      body: /* wgsl */ `
  let terminal = terminals[terminalsOffset + index];
  var height = getQuietNaN();
  if (terminal < ${GPU_TERRAIN_WATERSHED_UNRESOLVED}u && streams[streamsOffset + terminal] != 0u) {
    height = elevation[elevationOffset + index] - elevation[elevationOffset + terminal];
  }
  heightAboveDrainage[heightAboveDrainageOffset + index] = height;`
    })
  );
  const rounds = props.maximumIterations ?? 32;
  // Two adapters and six fixed watershed passes, then an update and optional snapshot per round.
  return (
    8 +
    rounds * (props.maximumIterations === undefined ? 1 : 2) +
    Math.ceil(rounds / ITERATION_GATE_INTERVAL)
  );
}
