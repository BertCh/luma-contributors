// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createSortedEdgeOffsets} from '../../analysis-core/kernels/sorted-edge-offsets';
import {GPUReduction, GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getSubView} from '../network-view-utils';
import type {GPURiverReachesProps} from './gpu-river-reaches';
import {
  RIVER_REACH_ATTRIBUTE_NAMES,
  RIVER_REACHES_OPERATION as OPERATION
} from './river-reaches-parameters';

export function getRiverReachesCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURiverReachesProps
): GPUCommandNode<Parameters>[] {
  const {reaches, output} = props;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const reachCapacity = reaches.sourceCells.length;
  const nodeCapacity = output.nodes.cellIds.length;
  const slotCount = Math.min(reachCapacity, output.topology.neighbors.length);
  let endpointRanks: GraphDataView<'uint32'> | undefined;

  if (reachCapacity > 0) {
    const endpoints = getEndpointNodes(graph, id, props);
    nodes.push(...endpoints.nodes);
    endpointRanks = endpoints.ranks;
    if (nodeCapacity > 0) {
      nodes.push(...getCSRNodes(graph, id, props, endpoints.mapped, slotCount));
    }
  } else {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-invalid-count`,
        operation: OPERATION,
        view: output.status.invalidCount,
        type: 'u32',
        value: '0u'
      })
    );
  }

  if (reachCapacity === 0 || nodeCapacity === 0) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-required-count`,
        operation: OPERATION,
        view: output.status.requiredCount,
        type: 'u32',
        value: '0u'
      })
    );
  }
  if (nodeCapacity === 0 || slotCount === 0) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-clear-offsets`,
        operation: OPERATION,
        view: output.topology.offsets,
        type: 'u32',
        value: '0u'
      })
    );
  }
  nodes.push(...getStatusNodes(graph, id, props, endpointRanks));
  return nodes;
}

function getEndpointNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {cellCount, reaches, output}: GPURiverReachesProps
) {
  const reachCapacity = reaches.sourceCells.length;
  const endpointCapacity = 2 * reachCapacity;
  const nodeCapacity = output.nodes.cellIds.length;
  const invalidFlags = createTransientView(
    graph,
    `${id}-internal-invalid-flags`,
    'uint32',
    reachCapacity
  );
  const keys = createTransientView(
    graph,
    `${id}-internal-endpoint-keys`,
    'uint32',
    endpointCapacity
  );
  const slots = createTransientView(
    graph,
    `${id}-internal-endpoint-slots`,
    'uint32',
    endpointCapacity
  );
  const sortedKeys = createTransientView(
    graph,
    `${id}-internal-sorted-endpoint-keys`,
    'uint32',
    endpointCapacity
  );
  const sortedSlots = createTransientView(
    graph,
    `${id}-internal-sorted-endpoint-slots`,
    'uint32',
    endpointCapacity
  );
  const firstFlags = createTransientView(
    graph,
    `${id}-internal-first-endpoint-flags`,
    'uint32',
    endpointCapacity
  );
  const ranks = createTransientView(
    graph,
    `${id}-internal-endpoint-ranks`,
    'uint32',
    endpointCapacity
  );
  const mapped = createTransientView(
    graph,
    `${id}-internal-mapped-endpoints`,
    'uint32',
    endpointCapacity
  );

  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-endpoints`,
      operation: OPERATION,
      invocationCount: reachCapacity,
      declarations: `const NO_CELL = ${cellCount}u;`,
      bindings: [
        binding('sourceCells', reaches.sourceCells),
        binding('targetCells', reaches.targetCells),
        {name: 'lengthWords', view: reaches.lengths, type: 'u32', access: 'read'},
        binding('reachCount', reaches.reachCount),
        binding('endpointKeys', keys, 'read_write'),
        binding('endpointSlots', slots, 'read_write'),
        binding('invalidFlags', invalidFlags, 'read_write')
      ],
      body: `
  var sourceCell = NO_CELL;
  var targetCell = NO_CELL;
  var invalid = 0u;
  if (index < reachCount[reachCountOffset]) {
    let incomingSource = sourceCells[sourceCellsOffset + index];
    let incomingTarget = targetCells[targetCellsOffset + index];
    // Classify the stored binary32 word before any floating-point denormal flush.
    let lengthWord = lengthWords[lengthWordsOffset + index];
    let magnitude = lengthWord & 0x7fffffffu;
    let finite = magnitude < 0x7f800000u;
    let nonnegative = (lengthWord & 0x80000000u) == 0u || magnitude == 0u;
    if (incomingSource < NO_CELL && incomingTarget < NO_CELL && finite && nonnegative) {
      sourceCell = incomingSource;
      targetCell = incomingTarget;
    } else {
      invalid = 1u;
    }
  }
  let firstSlot = 2u * index;
  endpointKeys[endpointKeysOffset + firstSlot] = sourceCell;
  endpointKeys[endpointKeysOffset + firstSlot + 1u] = targetCell;
  endpointSlots[endpointSlotsOffset + firstSlot] = firstSlot;
  endpointSlots[endpointSlotsOffset + firstSlot + 1u] = firstSlot + 1u;
  invalidFlags[invalidFlagsOffset + index] = invalid;`
    }),
    ...new GPUSort({
      id: `${id}-internal-sort-endpoints`,
      keys,
      values: slots,
      outputKeys: sortedKeys,
      outputValues: sortedSlots,
      keyBits: Math.floor(Math.log2(cellCount)) + 1
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-flag-first-endpoints`,
      operation: OPERATION,
      invocationCount: endpointCapacity,
      bindings: [
        binding('sortedKeys', sortedKeys),
        binding('firstFlags', firstFlags, 'read_write')
      ],
      body: `
  let cell = sortedKeys[sortedKeysOffset + index];
  var first = cell < ${cellCount}u;
  if (index > 0u) {
    first = first && cell != sortedKeys[sortedKeysOffset + index - 1u];
  }
  firstFlags[firstFlagsOffset + index] = u32(first);`
    }),
    ...new GPUScan({
      id: `${id}-internal-rank-endpoints`,
      input: firstFlags,
      output: ranks,
      mode: 'inclusive'
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-map-endpoints`,
      operation: OPERATION,
      invocationCount: endpointCapacity,
      bindings: [
        binding('sortedKeys', sortedKeys),
        binding('sortedSlots', sortedSlots),
        binding('nodeRanks', ranks),
        binding('mapped', mapped, 'read_write'),
        ...(nodeCapacity > 0
          ? [
              binding('firstFlags', firstFlags),
              binding('cellIds', output.nodes.cellIds, 'read_write')
            ]
          : [])
      ],
      body: `
  let cell = sortedKeys[sortedKeysOffset + index];
  var node = ${nodeCapacity}u;
  if (cell < ${cellCount}u) {
    node = min(nodeRanks[nodeRanksOffset + index] - 1u, ${nodeCapacity}u);
    ${
      nodeCapacity > 0
        ? `
    if (node < ${nodeCapacity}u && firstFlags[firstFlagsOffset + index] != 0u) {
      cellIds[cellIdsOffset + node] = cell;
    }`
        : ''
    }
  }
  let slot = sortedSlots[sortedSlotsOffset + index];
  mapped[mappedOffset + slot] = node;`
    }),
    ...new GPUReduction({
      id: `${id}-internal-count-invalid-reaches`,
      input: invalidFlags,
      output: output.status.invalidCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
  return {nodes, ranks, mapped};
}

function getCSRNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {reaches, attributes, output}: GPURiverReachesProps,
  mapped: GraphDataView<'uint32'>,
  slotCount: number
): GPUCommandNode<Parameters>[] {
  const reachCapacity = reaches.sourceCells.length;
  const nodeCapacity = output.nodes.cellIds.length;
  const survivingFlags = createTransientView(
    graph,
    `${id}-internal-surviving-reaches`,
    'uint32',
    reachCapacity
  );
  const sorting =
    slotCount > 0
      ? {
          keys: createTransientView(graph, `${id}-internal-source-keys`, 'uint32', reachCapacity),
          reachRows: createTransientView(
            graph,
            `${id}-internal-reach-rows`,
            'uint32',
            reachCapacity
          )
        }
      : undefined;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-source-keys`,
      operation: OPERATION,
      invocationCount: reachCapacity,
      bindings: [
        binding('mapped', mapped),
        binding('survivingFlags', survivingFlags, 'read_write'),
        ...(sorting
          ? [
              binding('sourceKeys', sorting.keys, 'read_write'),
              binding('reachRows', sorting.reachRows, 'read_write')
            ]
          : [])
      ],
      body: `
  let sourceNode = mapped[mappedOffset + 2u * index];
  let targetNode = mapped[mappedOffset + 2u * index + 1u];
  let survives = sourceNode < ${nodeCapacity}u && targetNode < ${nodeCapacity}u;
  survivingFlags[survivingFlagsOffset + index] = u32(survives);
  ${
    sorting
      ? `
  sourceKeys[sourceKeysOffset + index] = select(${nodeCapacity}u, sourceNode, survives);
  reachRows[reachRowsOffset + index] = index;`
      : ''
  }`
    }),
    ...new GPUReduction({
      id: `${id}-internal-count-surviving-reaches`,
      input: survivingFlags,
      output: output.status.requiredCount,
      operation: 'sum'
    }).getCommandNodes(graph)
  ];
  if (!sorting) return nodes;

  const sortedKeys = createTransientView(
    graph,
    `${id}-internal-sorted-source-keys`,
    'uint32',
    reachCapacity
  );
  const sortedRows = createTransientView(
    graph,
    `${id}-internal-sorted-reach-rows`,
    'uint32',
    reachCapacity
  );
  const columns = createTransientView(graph, `${id}-internal-columns`, 'uint32', slotCount);
  const lengths = createTransientView(graph, `${id}-internal-lengths`, 'float32', slotCount);
  const privateOffsets = createTransientView(
    graph,
    `${id}-internal-csr-offsets`,
    'uint32',
    nodeCapacity + 2
  );
  const {topology, reachIds} = output;
  nodes.push(
    ...new GPUSort({
      id: `${id}-internal-sort-reaches`,
      keys: sorting.keys,
      values: sorting.reachRows,
      outputKeys: sortedKeys,
      outputValues: sortedRows,
      keyBits: Math.floor(Math.log2(nodeCapacity)) + 1
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-gather-reaches`,
      operation: OPERATION,
      invocationCount: slotCount,
      bindings: [
        binding('sortedKeys', sortedKeys),
        binding('sortedRows', sortedRows),
        binding('mapped', mapped),
        binding('inputLengths', reaches.lengths),
        binding('columns', columns, 'read_write'),
        binding('outputLengths', lengths, 'read_write'),
        binding('reachIds', reachIds, 'read_write')
      ],
      body: `
  var column = ${nodeCapacity}u;
  var reachLength = 0.0;
  if (sortedKeys[sortedKeysOffset + index] < ${nodeCapacity}u) {
    let reachRow = sortedRows[sortedRowsOffset + index];
    column = mapped[mappedOffset + 2u * reachRow + 1u];
    reachLength = inputLengths[inputLengthsOffset + reachRow];
    reachIds[reachIdsOffset + index] = reachRow;
  }
  columns[columnsOffset + index] = column;
  outputLengths[outputLengthsOffset + index] = reachLength;`
    }),
    // Padding belongs to the extra private row and column. The start of that row is the
    // caller's terminal offset, even if the converter writes nnz at its own terminal offset.
    ...createSortedEdgeOffsets({
      id: `${id}-csr`,
      rows: nodeCapacity + 1,
      rowIndices: getSubView(graph, sortedKeys, 0, slotCount),
      columnIndices: columns,
      values: lengths,
      rowOffsets: privateOffsets,
      outputColumnIndices: getSubView(graph, topology.neighbors, 0, slotCount),
      outputValues: getSubView(graph, topology.weights, 0, slotCount)
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-offsets`,
      operation: OPERATION,
      invocationCount: topology.offsets.length,
      bindings: [
        binding('privateOffsets', privateOffsets),
        binding('offsets', topology.offsets, 'read_write')
      ],
      body: 'offsets[offsetsOffset + index] = privateOffsets[privateOffsetsOffset + index];'
    })
  );
  for (const name of RIVER_REACH_ATTRIBUTE_NAMES) {
    const attribute = attributes?.[name];
    const destination = output.attributes?.[name];
    if (!attribute || !destination) continue;
    const cells = attribute.indexBy === 'source-cell' ? reaches.sourceCells : reaches.targetCells;
    const usesCells = attribute.indexBy !== 'reach';
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-gather-${name}`,
        operation: OPERATION,
        invocationCount: slotCount,
        bindings: [
          binding('offsets', topology.offsets),
          binding('reachIds', reachIds),
          ...(usesCells ? [binding('cells', cells)] : []),
          binding('attributeValues', attribute.values),
          binding('destination', destination, 'read_write')
        ],
        body: `
  if (index >= offsets[offsetsOffset + ${nodeCapacity}u]) { return; }
  let reachRow = reachIds[reachIdsOffset + index];
  let attributeRow = ${usesCells ? 'cells[cellsOffset + reachRow]' : 'reachRow'};
  destination[destinationOffset + index] = attributeValues[attributeValuesOffset + attributeRow];`
      })
    );
  }
  return nodes;
}

function getStatusNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {reaches, output}: GPURiverReachesProps,
  endpointRanks: GraphDataView<'uint32'> | undefined
) {
  const nodeCapacity = output.nodes.cellIds.length;
  const reachCapacity = reaches.sourceCells.length;
  const {nodes, status, topology} = output;
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-publish-node-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        ...(endpointRanks ? [binding('nodeRanks', endpointRanks)] : []),
        binding('nodeCount', nodes.status.count, 'read_write'),
        binding('requiredNodeCount', nodes.status.requiredCount, 'read_write'),
        binding('nodeOverflow', nodes.status.overflow, 'read_write')
      ],
      body: `
  let total = ${endpointRanks ? `nodeRanks[nodeRanksOffset + ${endpointRanks.length - 1}u]` : '0u'};
  nodeCount[nodeCountOffset] = min(total, ${nodeCapacity}u);
  requiredNodeCount[requiredNodeCountOffset] = total;
  nodeOverflow[nodeOverflowOffset] = u32(total > ${nodeCapacity}u);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-input-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('reachCount', reaches.reachCount),
        binding('inputOverflow', reaches.status.overflow),
        binding('inputUnresolvedCount', reaches.unresolvedCount),
        binding('nodeOverflow', nodes.status.overflow),
        binding('candidateOverflow', status.candidateOverflow, 'read_write'),
        binding('unresolvedCount', status.unresolvedCount, 'read_write')
      ],
      body: `
  let declaredCount = reachCount[reachCountOffset];
  candidateOverflow[candidateOverflowOffset] = u32(
    inputOverflow[inputOverflowOffset] != 0u || declaredCount > ${reachCapacity}u ||
    nodeOverflow[nodeOverflowOffset] != 0u
  );
  unresolvedCount[unresolvedCountOffset] = inputUnresolvedCount[inputUnresolvedCountOffset];`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-csr-status`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('offsets', topology.offsets),
        binding('requiredCount', status.requiredCount),
        binding('edgeCount', status.count, 'read_write'),
        binding('overflow', status.overflow, 'read_write')
      ],
      body: `
  let count = offsets[offsetsOffset + ${nodeCapacity}u];
  edgeCount[edgeCountOffset] = count;
  overflow[overflowOffset] = u32(count < requiredCount[requiredCountOffset]);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-completeness`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        binding('overflow', status.overflow),
        binding('candidateOverflow', status.candidateOverflow),
        binding('unresolvedCount', status.unresolvedCount),
        binding('invalidCount', status.invalidCount),
        ...(reaches.status.complete ? [binding('inputComplete', reaches.status.complete)] : []),
        binding('complete', status.complete, 'read_write')
      ],
      body: `
  let upstreamComplete = ${reaches.status.complete ? 'inputComplete[inputCompleteOffset] == 1u' : 'true'};
  complete[completeOffset] = u32(upstreamComplete && overflow[overflowOffset] == 0u &&
    candidateOverflow[candidateOverflowOffset] == 0u &&
    unresolvedCount[unresolvedCountOffset] == 0u && invalidCount[invalidCountOffset] == 0u);`
    })
  ];
}
