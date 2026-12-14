// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  getSkeletonStepLengthWGSL,
  SKELETON_ARC_WGSL
} from '../../skeleton-network/skeleton-network-kernels';
import {getRoadCSRNodes} from '../road-extraction-kernels';
import type {
  GPURoadEndpointStitchingOutput,
  GPURoadEndpointStitchingProps
} from './gpu-road-endpoint-stitching';
import {
  ROAD_ENDPOINT_STITCHING_OPERATION as OPERATION,
  type RoadEndpointStitchingLayout,
  type RoadStitchingTilePlan
} from './road-endpoint-stitching-layout';
import {getRoadRetraceNodes, type RoadRetraceOptions} from './road-endpoint-stitching-retrace';

type Word = GraphDataView<'uint32'>;
type StitchingScratch = {
  nodeCounts: Word;
  nodeOffsets: Word;
  loss: Word;
  endpoints: GraphDataView<'uint32x2'>;
  lengths: GraphDataView<'float32'>;
};

const ATTACHMENT_COVERAGE_INCOMPLETE = 8;
const LOSS_CONSTANTS = /* wgsl */ `
const INCOMPLETE_INPUT: u32 = 1u;
const INPUT_OVERFLOW: u32 = 2u;
const INVALID_INPUT: u32 = 4u;
const INCOMPLETE_ATTACHMENTS: u32 = ${ATTACHMENT_COVERAGE_INCOMPLETE}u;
const RETRACE_LIMIT: u32 = 16u;
const INCOMPLETE_RETRACE: u32 = 32u;
const RETRACE_OVERFLOW: u32 = 64u;
`;

const BORDER_LOOKUP = /* wgsl */ `
override TILE_WIDTH: u32;
override TILE_HEIGHT: u32;
override TILE_CELL_OFFSET: u32;
const MISSING: u32 = 0xffffffffu;

fn isBorder(cell: u32) -> bool {
  let column = cell % TILE_WIDTH;
  let row = cell / TILE_WIDTH;
  return column == 0u || column + 1u == TILE_WIDTH || row == 0u || row + 1u == TILE_HEIGHT;
}
`;

export function getRoadEndpointStitchingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  layout: RoadEndpointStitchingLayout,
  grid: GPURoadEndpointStitchingProps['grid'],
  options: RoadRetraceOptions,
  parameters: GraphDataView<'float32'>,
  output: GPURoadEndpointStitchingOutput
): GPUCommandNode<Parameters>[] {
  const {tiles, seams, cellCount, edgeCapacity, nodeCapacity, sourceTileCount} = layout;
  const {cellSizeMode} = options;
  const words = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const {topology, nodes, pieces, status} = output;
  const scratch = {
    nodeCounts: words('tile-node-counts', sourceTileCount + 1),
    nodeOffsets: words('tile-node-offsets', sourceTileCount + 1),
    loss: words('loss', 1),
    endpoints: createTransientView(graph, `${id}-endpoints`, 'uint32x2', edgeCapacity),
    lengths: createTransientView(graph, `${id}-lengths`, 'float32', edgeCapacity)
  };
  const attachments = seams.length ? words('cell-attachments', cellCount) : undefined;
  const tilesWithSeams = new Set(
    seams.flatMap(({firstTile, secondTile}) => [firstTile, secondTile])
  );
  const edgeFlags = words('edge-flags', edgeCapacity);
  const retraced = layout.retraceGroups.map(group =>
    getRoadRetraceNodes(graph, id, group, grid, options, parameters)
  );
  const commands = [
    createFillNode(graph, {
      id: `${id}-clear-loss`,
      operation: OPERATION,
      view: scratch.loss,
      type: 'u32',
      value: `${layout.inputAttachmentCoverageIncomplete ? ATTACHMENT_COVERAGE_INCOMPLETE : 0}u`
    }),
    createFillNode(graph, {
      id: `${id}-clear-node-counts`,
      operation: OPERATION,
      view: scratch.nodeCounts,
      type: 'u32',
      value: '0u'
    }),
    ...layout.retraceGroups.flatMap(group =>
      group.tiles.map(tile => getRoadSourceLossNode(graph, id, tile, scratch.loss))
    ),
    ...retraced.flatMap(result => result.nodes),
    ...tiles.map(tile => getRoadTileCountNode(graph, id, tile, scratch)),
    ...retraced.map(result =>
      getRoadTileCountNode(graph, id, result.tile, scratch, result.iterationLimitReached)
    ),
    ...new GPUScan({
      id: `${id}-scan-tile-counts`,
      input: scratch.nodeCounts,
      output: scratch.nodeOffsets
    }).getCommandNodes(graph)
  ];
  if (attachments) {
    commands.push(
      createFillNode(graph, {
        id: `${id}-clear-attachments`,
        operation: OPERATION,
        view: attachments,
        type: 'u32',
        value: '0xffffffffu'
      })
    );
  }
  for (const tile of [...tiles, ...retraced.map(result => result.tile)]) {
    commands.push(
      getRoadTilePositionNode(graph, id, tile, scratch, topology.nodePositions),
      getRoadTileEdgeNode(graph, id, tile, scratch, nodeCapacity)
    );
    if (attachments && tilesWithSeams.has(tile)) {
      commands.push(getRoadAttachmentNode(graph, id, tile, scratch, attachments, nodeCapacity));
    }
  }
  if (attachments) {
    for (const [seamIndex, seam] of seams.entries()) {
      const {firstTile} = seam;
      commands.push(
        createWGSLKernelNode(graph, {
          id: `${id}-seam-${seamIndex}`,
          operation: OPERATION,
          invocationCount: seam.length,
          constants: {
            WIDTH: grid.width,
            ...(cellSizeMode === 'uniform'
              ? {}
              : {PIXEL_SHIFT: grid.pixelInterpretation === 'area' ? 0.5 : 0}),
            FIRST_CELL: seam.firstCell,
            SECOND_CELL: seam.secondCell,
            FIRST_STRIDE: seam.firstStride,
            SECOND_STRIDE: seam.secondStride,
            FIRST_TILE_CELL_OFFSET: firstTile.cellOffset,
            FIRST_TILE_WIDTH: firstTile.width,
            FIRST_TILE_COLUMN: firstTile.pixelBounds[0],
            FIRST_TILE_ROW: firstTile.pixelBounds[1],
            EDGE_OFFSET: seam.pairOffset,
            SIDE: seam.side,
            NODE_CAPACITY: nodeCapacity
          },
          bindings: [
            getWGSLKernelBinding('attachments', attachments),
            getWGSLKernelBinding('parameters', parameters),
            getWGSLKernelBinding('outputEndpoints', scratch.endpoints, 'read_write'),
            getWGSLKernelBinding('outputLengths', scratch.lengths, 'read_write'),
            getWGSLKernelBinding('loss', scratch.loss, 'atomic')
          ],
          declarations: `override WIDTH: u32;
  ${cellSizeMode === 'uniform' ? '' : 'override PIXEL_SHIFT: f32;'}
  override FIRST_CELL: u32;
  override SECOND_CELL: u32;
  override FIRST_STRIDE: u32;
  override SECOND_STRIDE: u32;
  override FIRST_TILE_CELL_OFFSET: u32;
  override FIRST_TILE_WIDTH: u32;
  override FIRST_TILE_COLUMN: u32;
  override FIRST_TILE_ROW: u32;
  override EDGE_OFFSET: u32;
  override SIDE: u32;
  override NODE_CAPACITY: u32;
  ${SKELETON_ARC_WGSL}
  ${getSkeletonStepLengthWGSL(cellSizeMode)}
  ${IS_FINITE_VALUE_WGSL}
  ${LOSS_CONSTANTS}`,
          body: `let firstCell = FIRST_CELL + index * FIRST_STRIDE;
  let secondCell = SECOND_CELL + index * SECOND_STRIDE;
  let firstNode = attachments[attachmentsOffset + firstCell];
  let secondNode = attachments[attachmentsOffset + secondCell];
  let edge = EDGE_OFFSET + index;
  var nodes = vec2u(NODE_CAPACITY);
  var distance = 0.0;
  if (firstNode != MISSING && secondNode != MISSING) {
    let localCell = firstCell - FIRST_TILE_CELL_OFFSET;
    let column = FIRST_TILE_COLUMN + localCell % FIRST_TILE_WIDTH;
    let row = FIRST_TILE_ROW + localCell / FIRST_TILE_WIDTH;
    distance = stepLength(row * WIDTH + column, SIDE);
    if (isFiniteValue(distance) && distance >= 0.0) {
      nodes = vec2u(firstNode, secondNode);
    } else {
      atomicOr(&loss[lossOffset], INVALID_INPUT);
    }
  }
  outputEndpoints[outputEndpointsOffset + 2u * edge] = nodes.x;
  outputEndpoints[outputEndpointsOffset + 2u * edge + 1u] = nodes.y;
  outputLengths[outputLengthsOffset + edge] = distance;`
        })
      );
    }
  }
  commands.push(
    ...getRoadCSRNodes(graph, id, scratch, topology, undefined, OPERATION),
    createWGSLKernelNode(graph, {
      id: `${id}-flag-live-edges`,
      operation: OPERATION,
      invocationCount: edgeCapacity,
      constants: {NODE_CAPACITY: nodeCapacity},
      bindings: [
        getWGSLKernelBinding('endpoints', scratch.endpoints),
        getWGSLKernelBinding('edgeFlags', edgeFlags, 'read_write')
      ],
      declarations: 'override NODE_CAPACITY: u32;',
      body: 'edgeFlags[edgeFlagsOffset + index] = u32(endpoints[endpointsOffset + 2u * index] < NODE_CAPACITY);'
    }),
    ...new GPUReduction({
      id: `${id}-count-edges`,
      input: edgeFlags,
      output: pieces.status.count,
      operation: 'sum'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-node-count`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('nodeOffsets', scratch.nodeOffsets),
        getWGSLKernelBinding('count', nodes.status.count, 'read_write')
      ],
      body: `count[countOffset] = nodeOffsets[nodeOffsetsOffset + ${sourceTileCount}u];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      invocationCount: 1,
      declarations: LOSS_CONSTANTS,
      bindings: [
        getWGSLKernelBinding('rowOffsets', topology.offsets),
        getWGSLKernelBinding('loss', scratch.loss),
        getWGSLKernelBinding('count', status.count, 'read_write'),
        getWGSLKernelBinding('complete', status.complete, 'read_write'),
        getWGSLKernelBinding('overflow', status.overflow, 'read_write'),
        getWGSLKernelBinding('inputIncomplete', status.inputIncomplete, 'read_write'),
        getWGSLKernelBinding('uncertainCount', status.uncertainCount, 'read_write'),
        getWGSLKernelBinding('approximation', status.approximation, 'read_write')
      ],
      body: `let lossBits = loss[lossOffset];
  count[countOffset] = rowOffsets[rowOffsetsOffset + ${nodeCapacity}u];
  complete[completeOffset] = u32(lossBits == 0u);
  overflow[overflowOffset] = u32((lossBits & (INPUT_OVERFLOW | RETRACE_OVERFLOW)) != 0u);
  inputIncomplete[inputIncompleteOffset] =
    u32((lossBits & (INCOMPLETE_INPUT | INPUT_OVERFLOW | INVALID_INPUT | INCOMPLETE_ATTACHMENTS)) != 0u);
  uncertainCount[uncertainCountOffset] = 0u;
  approximation[approximationOffset] = ${cellSizeMode === 'uniform' ? '0u' : '1u'};`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-retrace-status`,
      operation: OPERATION,
      invocationCount: 1,
      declarations: LOSS_CONSTANTS,
      bindings: [
        getWGSLKernelBinding('loss', scratch.loss),
        getWGSLKernelBinding('converged', status.converged, 'read_write'),
        getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write')
      ],
      body: `let stoppedEarly = (loss[lossOffset] & RETRACE_LIMIT) != 0u;
  converged[convergedOffset] = u32(!stoppedEarly);
  iterationLimitReached[iterationLimitReachedOffset] = u32(stoppedEarly);`
    })
  );
  return commands;
}

function getRoadSourceLossNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  tile: RoadStitchingTilePlan,
  loss: Word
) {
  const {status} = tile.network;
  return createWGSLKernelNode(graph, {
    id: `${id}-tile-${tile.tileIndex}-source-loss`,
    operation: OPERATION,
    invocationCount: 1,
    declarations: LOSS_CONSTANTS,
    bindings: [
      getWGSLKernelBinding('tileComplete', status.complete),
      getWGSLKernelBinding('tileOverflow', status.overflow),
      getWGSLKernelBinding('loss', loss, 'atomic')
    ],
    body: `let lossBits = select(0u, INCOMPLETE_INPUT, tileComplete[tileCompleteOffset] != 1u) |
    select(0u, INPUT_OVERFLOW, tileOverflow[tileOverflowOffset] != 0u);
  if (lossBits != 0u) { atomicOr(&loss[lossOffset], lossBits); }`
  });
}

function getRoadTileCountNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  tile: RoadStitchingTilePlan,
  scratch: StitchingScratch,
  retraceLimit?: Word
) {
  const {
    skeleton: {nodes, edges},
    status
  } = tile.network;
  return createWGSLKernelNode(graph, {
    id: `${id}-tile-${tile.tileIndex}-read-count`,
    operation: OPERATION,
    invocationCount: 1,
    declarations: LOSS_CONSTANTS,
    bindings: [
      getWGSLKernelBinding('nodeCount', nodes.status.count),
      getWGSLKernelBinding('edgeCount', edges.status.count),
      getWGSLKernelBinding('tileComplete', status.complete),
      getWGSLKernelBinding('tileOverflow', status.overflow),
      ...(retraceLimit ? [getWGSLKernelBinding('retraceLimit', retraceLimit)] : []),
      getWGSLKernelBinding('nodeCounts', scratch.nodeCounts, 'read_write'),
      getWGSLKernelBinding('loss', scratch.loss, 'atomic')
    ],
    body: `let nextCount = nodeCount[nodeCountOffset];
  let nodeCapacity = ${nodes.positions.length}u;
  let edgeCapacity = ${edges.endpoints.length}u;
  nodeCounts[nodeCountsOffset + ${tile.tileIndex}u] = min(nextCount, nodeCapacity);
  let lossBits = select(0u, ${retraceLimit ? 'INCOMPLETE_RETRACE' : 'INCOMPLETE_INPUT'}, tileComplete[tileCompleteOffset] != 1u) |
    select(0u, ${retraceLimit ? 'RETRACE_OVERFLOW' : 'INPUT_OVERFLOW'}, tileOverflow[tileOverflowOffset] != 0u) |
    select(0u, INVALID_INPUT, nextCount > nodeCapacity || edgeCount[edgeCountOffset] > edgeCapacity)
    ${retraceLimit ? '| select(0u, RETRACE_LIMIT, retraceLimit[retraceLimitOffset] != 0u)' : ''};
  if (lossBits != 0u) { atomicOr(&loss[lossOffset], lossBits); }`
  });
}

function getRoadTilePositionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {tileIndex, network}: RoadStitchingTilePlan,
  scratch: StitchingScratch,
  outputPositions: GraphDataView<'float32x2'>
) {
  const {positions} = network.skeleton.nodes;
  return createWGSLKernelNode(graph, {
    id: `${id}-tile-${tileIndex}-pack-positions`,
    operation: OPERATION,
    invocationCount: positions.length,
    bindings: [
      getWGSLKernelBinding('tilePositions', positions),
      getWGSLKernelBinding('nodeCounts', scratch.nodeCounts),
      getWGSLKernelBinding('nodeOffsets', scratch.nodeOffsets),
      getWGSLKernelBinding('outputPositions', outputPositions, 'read_write')
    ],
    body: `if (index >= nodeCounts[nodeCountsOffset + ${tileIndex}u]) { return; }
  let destination = outputPositionsOffset + 2u * (nodeOffsets[nodeOffsetsOffset + ${tileIndex}u] + index);
  let source = tilePositionsOffset + 2u * index;
  outputPositions[destination] = tilePositions[source];
  outputPositions[destination + 1u] = tilePositions[source + 1u];`
  });
}

function getRoadTileEdgeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {tileIndex, edgeOffset, network}: RoadStitchingTilePlan,
  scratch: StitchingScratch,
  nodeCapacity: number
) {
  const {edges} = network.skeleton;
  return createWGSLKernelNode(graph, {
    id: `${id}-tile-${tileIndex}-pack-edges`,
    operation: OPERATION,
    invocationCount: edges.endpoints.length,
    declarations: `${IS_FINITE_VALUE_WGSL}\n${LOSS_CONSTANTS}`,
    bindings: [
      getWGSLKernelBinding('tileEndpoints', edges.endpoints),
      getWGSLKernelBinding('tileLengths', edges.lengths),
      getWGSLKernelBinding('edgeCount', edges.status.count),
      getWGSLKernelBinding('nodeCounts', scratch.nodeCounts),
      getWGSLKernelBinding('nodeOffsets', scratch.nodeOffsets),
      getWGSLKernelBinding('outputEndpoints', scratch.endpoints, 'read_write'),
      getWGSLKernelBinding('outputLengths', scratch.lengths, 'read_write'),
      getWGSLKernelBinding('loss', scratch.loss, 'atomic')
    ],
    body: `var nodes = vec2u(${nodeCapacity}u);
  var distance = 0.0;
  if (index < edgeCount[edgeCountOffset]) {
    let first = tileEndpoints[tileEndpointsOffset + 2u * index];
    let second = tileEndpoints[tileEndpointsOffset + 2u * index + 1u];
    let liveNodes = nodeCounts[nodeCountsOffset + ${tileIndex}u];
    distance = tileLengths[tileLengthsOffset + index];
    if (first < liveNodes && second < liveNodes && isFiniteValue(distance) && distance >= 0.0) {
      nodes = vec2u(first, second) + vec2u(nodeOffsets[nodeOffsetsOffset + ${tileIndex}u]);
    } else {
      atomicOr(&loss[lossOffset], INVALID_INPUT);
    }
  }
  let edge = ${edgeOffset}u + index;
  outputEndpoints[outputEndpointsOffset + 2u * edge] = nodes.x;
  outputEndpoints[outputEndpointsOffset + 2u * edge + 1u] = nodes.y;
  outputLengths[outputLengthsOffset + edge] = distance;`
  });
}

function getRoadAttachmentNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  tile: RoadStitchingTilePlan,
  scratch: StitchingScratch,
  attachments: Word,
  nodeCapacity: number
) {
  const {tileIndex, width, height, cellOffset, edgeOffset, attachmentNodes, network} = tile;
  const {edges} = network.skeleton;
  const hasExplicitAttachments = attachmentNodes !== undefined;
  return createWGSLKernelNode(graph, {
    id: `${id}-tile-${tileIndex}-index-attachments`,
    operation: OPERATION,
    invocationCount: attachmentNodes?.length ?? edges.endpoints.length,
    declarations: `${BORDER_LOOKUP}
  ${LOSS_CONSTANTS}
  fn indexAttachment(cell: u32, globalNode: u32) {
    if (cell >= TILE_WIDTH * TILE_HEIGHT) {
      atomicOr(&loss[lossOffset], INVALID_INPUT);
      return;
    }
    if (!isBorder(cell)) { return; }
    let previous = atomicMin(&attachments[attachmentsOffset + TILE_CELL_OFFSET + cell], globalNode);
    if (previous != MISSING && previous != globalNode) {
      atomicOr(&loss[lossOffset], INVALID_INPUT);
    }
  }`,
    constants: {TILE_WIDTH: width, TILE_HEIGHT: height, TILE_CELL_OFFSET: cellOffset},
    bindings: [
      getWGSLKernelBinding('attachments', attachments, 'atomic'),
      getWGSLKernelBinding('loss', scratch.loss, 'atomic'),
      ...(attachmentNodes
        ? [
            getWGSLKernelBinding('explicitNodes', attachmentNodes),
            getWGSLKernelBinding('nodeCounts', scratch.nodeCounts),
            getWGSLKernelBinding('nodeOffsets', scratch.nodeOffsets)
          ]
        : [
            getWGSLKernelBinding('endpoints', scratch.endpoints),
            getWGSLKernelBinding('startCells', edges.sourceFeatureRows),
            getWGSLKernelBinding('endCells', edges.endAttachmentCells)
          ])
    ],
    body: hasExplicitAttachments
      ? `if (!isBorder(index)) { return; }
  let localNode = explicitNodes[explicitNodesOffset + index];
  if (localNode == MISSING) { return; }
  if (localNode >= nodeCounts[nodeCountsOffset + ${tileIndex}u]) {
    atomicOr(&loss[lossOffset], INVALID_INPUT);
    return;
  }
  indexAttachment(index, nodeOffsets[nodeOffsetsOffset + ${tileIndex}u] + localNode);`
      : `let edge = ${edgeOffset}u + index;
  let firstNode = endpoints[endpointsOffset + 2u * edge];
  if (firstNode >= ${nodeCapacity}u) { return; }
  let secondNode = endpoints[endpointsOffset + 2u * edge + 1u];
  indexAttachment(startCells[startCellsOffset + index], firstNode);
  indexAttachment(endCells[endCellsOffset + index], secondNode);`
  });
}
