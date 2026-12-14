// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPURasterSkeletonNetwork,
  type GPURasterSkeletonNetworkOutput
} from '../../skeleton-network/index';
import {
  SKELETON_NETWORK_COMPONENT_ROUNDS,
  SKELETON_NETWORK_SCAN_NODE_ALLOWANCE
} from '../../skeleton-network/skeleton-network-kernels';
import {
  SKELETON_NETWORK_ABSOLUTE_NORTHING_SLOT,
  SKELETON_NETWORK_PARAMETER_LENGTH
} from '../../skeleton-network/skeleton-network-parameters';
import type {GPURoadEndpointStitchingProps} from './gpu-road-endpoint-stitching';
import {
  ROAD_ENDPOINT_STITCHING_OPERATION as OPERATION,
  type RoadRetraceGroup,
  type RoadStitchingTilePlan
} from './road-endpoint-stitching-layout';

export type RoadRetraceOptions = Required<
  Pick<
    GPURoadEndpointStitchingProps,
    'cellSizeMode' | 'maximumIterations' | 'maximumThinningIterations'
  >
> &
  Pick<GPURoadEndpointStitchingProps, 'localOrigin' | 'spatialContext'>;

export function getRoadRetraceGrid(
  grid: GPURasterMetadata,
  group: RoadRetraceGroup
): GPURasterMetadata {
  const [column, row] = group.pixelBounds;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  return {
    ...grid,
    width: group.width,
    height: group.height,
    affine: [
      columnX,
      rowX,
      originX + column * columnX + row * rowX,
      columnY,
      rowY,
      originY + column * columnY + row * rowY
    ]
  };
}

/** Same unrolled bounds as GPURasterSkeletonNetwork plus mask, parameter and status glue. */
export function getRoadRetraceCommandNodeEstimate(
  group: RoadRetraceGroup,
  options: RoadRetraceOptions
): number {
  return (
    40 +
    2 * (4 * SKELETON_NETWORK_COMPONENT_ROUNDS + 4) +
    3 * SKELETON_NETWORK_SCAN_NODE_ALLOWANCE +
    3 * (options.maximumThinningIterations + 1) +
    4 * options.maximumIterations +
    Math.ceil(Math.log2(group.width * group.height)) +
    2 * group.tiles.length
  );
}

export function getRoadRetraceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  group: RoadRetraceGroup,
  grid: GPURasterMetadata,
  options: RoadRetraceOptions,
  parameters: GraphDataView<'float32'>
): {
  nodes: GPUCommandNode<Parameters>[];
  tile: RoadStitchingTilePlan;
  iterationLimitReached: GraphDataView<'uint32'>;
} {
  const groupId = `${id}-retrace-${group.tileIndex}`;
  const cellCount = group.width * group.height;
  const edgeCapacity = 4 * cellCount;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${groupId}-${name}`, 'uint32', length);
  const word = (name: string) => words(name, 1);
  const compactStatus = (name: string) => ({
    count: word(`${name}-count`),
    requiredCount: word(`${name}-required`),
    overflow: word(`${name}-overflow`)
  });
  const output: GPURasterSkeletonNetworkOutput = {
    nodes: {
      positions: createTransientView(graph, `${groupId}-positions`, 'float32x2', cellCount),
      status: compactStatus('nodes')
    },
    edges: {
      endpoints: createTransientView(graph, `${groupId}-endpoints`, 'uint32x2', edgeCapacity),
      lengths: createTransientView(graph, `${groupId}-lengths`, 'float32', edgeCapacity),
      polylineOffsets: words('polyline-offsets', edgeCapacity + 1),
      vertices: createTransientView(graph, `${groupId}-vertices`, 'float32x2', 8 * cellCount),
      sourceFeatureRows: words('start-attachments', edgeCapacity),
      endAttachmentCells: words('end-attachments', edgeCapacity),
      status: {
        ...compactStatus('edges'),
        vertexCount: word('vertex-count'),
        requiredVertexCount: word('required-vertex-count')
      }
    },
    status: {
      complete: word('complete'),
      approximation: word('approximation'),
      converged: word('converged'),
      iterationCount: word('iteration-count'),
      iterationLimitReached: word('iteration-limit-reached')
    }
  };
  const raster = words('joined-cells', cellCount);
  const groupParameters = createTransientView(
    graph,
    `${groupId}-window-affine`,
    'float32',
    SKELETON_NETWORK_PARAMETER_LENGTH
  );
  const overflow = word('overflow');
  const [startColumn, startRow] = group.pixelBounds;
  const skeleton = new GPURasterSkeletonNetwork({
    ...options,
    id: groupId,
    grid: getRoadRetraceGrid(grid, group),
    input: {id: groupId, format: 'uint32', storage: {kind: 'buffer', values: raster}},
    parameters: groupParameters,
    output
  });

  const nodes = [
    createFillNode(graph, {
      id: `${groupId}-clear`,
      operation: OPERATION,
      view: raster,
      type: 'u32',
      value: '0u'
    }),
    ...group.tiles.map(tile => {
      const mask = tile.network.stitchingMask!;
      return createWGSLKernelNode(graph, {
        id: `${groupId}-copy-tile-${tile.tileIndex}`,
        operation: OPERATION,
        invocationCount: tile.width * tile.height,
        bindings: [
          getWGSLKernelBinding('tileCells', mask.values),
          ...(mask.validity ? [getWGSLKernelBinding('tileValidity', mask.validity)] : []),
          getWGSLKernelBinding('raster', raster, 'read_write')
        ],
        body: `let column = index % ${tile.width}u + ${tile.pixelBounds[0] - startColumn}u;
  let row = index / ${tile.width}u + ${tile.pixelBounds[1] - startRow}u;
  let keep = tileCells[tileCellsOffset + index] != 0u${mask.validity ? ' && tileValidity[tileValidityOffset + index] != 0u' : ''};
  raster[rasterOffset + row * ${group.width}u + column] = u32(keep);`
      });
    }),
    createWGSLKernelNode(graph, {
      id: `${groupId}-shift-affine`,
      operation: OPERATION,
      invocationCount: SKELETON_NETWORK_PARAMETER_LENGTH,
      bindings: [
        getWGSLKernelBinding('parameters', parameters),
        getWGSLKernelBinding('groupParameters', groupParameters, 'read_write')
      ],
      body: `var value = parameters[parametersOffset + index];
  if (index < 2u) {
    value += f32(${startColumn}u) * parameters[parametersOffset + 2u + 2u * index] +
      f32(${startRow}u) * parameters[parametersOffset + 3u + 2u * index];
  }
  if (index == ${SKELETON_NETWORK_ABSOLUTE_NORTHING_SLOT}u) {
    value += f32(${startRow}u) * parameters[parametersOffset + 5u];
  }
  groupParameters[groupParametersOffset + index] = value;`
    }),
    ...skeleton.getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${groupId}-retrace-overflow`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('nodeOverflow', output.nodes.status.overflow),
        getWGSLKernelBinding('edgeOverflow', output.edges.status.overflow),
        getWGSLKernelBinding('overflow', overflow, 'read_write')
      ],
      body: 'overflow[overflowOffset] = nodeOverflow[nodeOverflowOffset] | edgeOverflow[edgeOverflowOffset];'
    })
  ];
  return {
    nodes,
    iterationLimitReached: output.status.iterationLimitReached,
    tile: {
      tileIndex: group.tileIndex,
      pixelBounds: group.pixelBounds,
      width: group.width,
      height: group.height,
      cellOffset: 0,
      edgeOffset: group.edgeOffset,
      network: {skeleton: output, status: {complete: output.status.complete, overflow}}
    }
  };
}
