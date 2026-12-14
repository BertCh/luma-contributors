// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as getBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {FLOAT_TIME_BITS_AT_LEAST_WGSL} from '../time-window-filter/time-window-classify-node';
import type {GPUPartitionWindowsProps} from './gpu-partition-windows';
import {
  getWindowObservationWGSL,
  WINDOW_PREFIX_INITIALIZE_WGSL,
  WINDOW_PREFIX_MERGE_WGSL,
  WINDOW_TOTAL_PUBLISH_WGSL
} from './partition-window-kernels';
import {PARTITION_WINDOW_PREFIX_WORD_COUNT} from './partition-window-parameters';

const OPERATION = 'GPUPartitionWindows';

// Keep values off the float ALU so lag, lead and the exact total preserve subnormals.
function getWordBinding(
  name: string,
  view: GraphDataView,
  access: 'read' | 'read_write' = 'read'
): WGSLKernelBinding {
  return {name, view, type: 'u32', access};
}

/** Declares the sort, partition scans, exact prefix tree and original-row writes. @internal */
export function getPartitionWindowNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Omit<GPUPartitionWindowsProps, 'id' | 'temporalContext'>
): readonly GPUCommandNode<Parameters>[] {
  const {
    timestamps,
    timestampValidity,
    partitionIds,
    values,
    observationValidity,
    parameters,
    output
  } = props;
  const rowCount = timestamps.length;
  const countNode = () =>
    createWGSLKernelNode(graph, {
      id: `${id}-count`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [getBinding('countOutput', output.status.count, 'read_write')],
      declarations: 'override ROW_COUNT: u32;',
      constants: {ROW_COUNT: rowCount},
      body: 'countOutput[countOutputOffset] = ROW_COUNT;'
    });
  if (rowCount === 0) return [countNode()];

  const scratch = (name: string, length = rowCount) =>
    createTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
  const wordMode = timestamps.format === 'uint32x2';
  const originalRows = scratch('original-rows');
  const timeLow = scratch('time-low');
  const timeHigh = wordMode ? scratch('time-high') : undefined;
  // The greatest signed Int64 uses both maximum biased words. A distinct null bit
  // preserves that value and orders nulls last.
  const timeNull = wordMode && timestampValidity ? scratch('time-null') : undefined;
  const nodes = [
    createWGSLKernelNode(graph, {
      id: `${id}-keys`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getWordBinding('timeWords', timestamps),
        ...(timestampValidity ? [getBinding('timestampValidity', timestampValidity)] : []),
        getBinding('originalRows', originalRows, 'read_write'),
        getBinding('timeLow', timeLow, 'read_write'),
        ...(timeHigh ? [getBinding('timeHigh', timeHigh, 'read_write')] : []),
        ...(timeNull ? [getBinding('timeNull', timeNull, 'read_write')] : [])
      ],
      declarations: wordMode ? '' : IS_FINITE_VALUE_BITS_WGSL + FLOAT_TIME_BITS_AT_LEAST_WGSL,
      body: /* wgsl */ `
  originalRows[originalRowsOffset + index] = index;
  let isPresent = ${
    timestampValidity ? 'timestampValidity[timestampValidityOffset + index] != 0u' : 'true'
  };
  ${
    wordMode
      ? /* wgsl */ `
  let timeOffset = timeWordsOffset + 2u * index;
  timeLow[timeLowOffset + index] = select(0u, timeWords[timeOffset], isPresent);
  timeHigh[timeHighOffset + index] = select(0u, timeWords[timeOffset + 1u] ^ 0x80000000u, isPresent);
  ${timeNull ? 'timeNull[timeNullOffset + index] = u32(!isPresent);' : ''}
  `
      : /* wgsl */ `
  let timeBits = timeWords[timeWordsOffset + index];
  timeLow[timeLowOffset + index] =
    select(0xffffffffu, getTimeLaneOrderKey(timeBits), isPresent && isFiniteValueBits(timeBits));
  `
  }
`
    })
  ];
  const {
    nodes: sortNodes,
    sortedIndices: sortedRows,
    sortedPrimaryKeys: sortedPartitions
  } = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-internal-order`,
    operation: OPERATION,
    indices: originalRows,
    indicesAreIdentity: true,
    keys: [
      {view: partitionIds},
      ...(timeNull ? [{view: timeNull, keyBits: 1}] : []),
      ...(timeHigh ? [{view: timeHigh}] : []),
      {view: timeLow}
    ]
  });
  nodes.push(...sortNodes);

  const ones = scratch('ones');
  const partitionStarts = scratch('partition-starts');
  const peerStarts = scratch('peer-starts');
  const partitionPositions = scratch('partition-positions');
  const peerPositions = scratch('peer-positions');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-boundaries`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getBinding('sortedPartitions', sortedPartitions),
        getBinding('sortedRows', sortedRows),
        getBinding('timeLow', timeLow),
        ...(timeHigh ? [getBinding('timeHigh', timeHigh)] : []),
        ...(timeNull ? [getBinding('timeNull', timeNull)] : []),
        getBinding('ones', ones, 'read_write'),
        getBinding('partitionStarts', partitionStarts, 'read_write'),
        getBinding('peerStarts', peerStarts, 'read_write')
      ],
      body: /* wgsl */ `
  var startsPartition = true;
  var startsPeerGroup = true;
  if (index > 0u) {
    startsPartition = sortedPartitions[sortedPartitionsOffset + index] !=
      sortedPartitions[sortedPartitionsOffset + index - 1u];
    let sourceRow = sortedRows[sortedRowsOffset + index];
    let previousRow = sortedRows[sortedRowsOffset + index - 1u];
    startsPeerGroup = startsPartition ||
      timeLow[timeLowOffset + sourceRow] != timeLow[timeLowOffset + previousRow]
      ${timeHigh ? '|| timeHigh[timeHighOffset + sourceRow] != timeHigh[timeHighOffset + previousRow]' : ''}
      ${timeNull ? '|| timeNull[timeNullOffset + sourceRow] != timeNull[timeNullOffset + previousRow]' : ''};
  }
  ones[onesOffset + index] = 1u;
  partitionStarts[partitionStartsOffset + index] = u32(startsPartition);
  peerStarts[peerStartsOffset + index] = u32(startsPeerGroup);
`
    }),
    ...new GPUScan({
      id: `${id}-internal-partition-positions`,
      input: ones,
      segmentFlags: partitionStarts,
      output: partitionPositions,
      mode: 'exclusive'
    }).getCommandNodes(graph),
    ...new GPUScan({
      id: `${id}-internal-peer-positions`,
      input: ones,
      segmentFlags: peerStarts,
      output: peerPositions,
      mode: 'exclusive'
    }).getCommandNodes(graph)
  );

  const prefixLength = rowCount * PARTITION_WINDOW_PREFIX_WORD_COUNT;
  const firstPrefixes = scratch('prefix-first', prefixLength);
  const secondPrefixes = rowCount > 1 ? scratch('prefix-second', prefixLength) : firstPrefixes;
  const observationBindings = [
    getWordBinding('observations', values),
    ...(observationValidity ? [getBinding('observationValidity', observationValidity)] : [])
  ];
  const observationWGSL = getWindowObservationWGSL(Boolean(observationValidity));
  let prefixInput = firstPrefixes;
  let prefixOutput = secondPrefixes;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-prefix-initialize`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getBinding('sortedRows', sortedRows),
        ...observationBindings,
        getBinding('prefixOutput', firstPrefixes, 'read_write')
      ],
      ...WINDOW_PREFIX_INITIALIZE_WGSL,
      declarations: WINDOW_PREFIX_INITIALIZE_WGSL.declarations + observationWGSL
    })
  );
  for (let stride = 1; stride < rowCount; stride *= 2) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-prefix-stride-${stride}`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          getBinding('partitionPositions', partitionPositions),
          getBinding('prefixInput', prefixInput),
          getBinding('prefixOutput', prefixOutput, 'read_write')
        ],
        constants: {WINDOW_STRIDE: stride},
        ...WINDOW_PREFIX_MERGE_WGSL
      })
    );
    [prefixInput, prefixOutput] = [prefixOutput, prefixInput];
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-neighbors`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getBinding('sortedRows', sortedRows),
        getBinding('sortedPartitions', sortedPartitions),
        ...observationBindings,
        ...(parameters ? [getBinding('offsetParameters', parameters)] : []),
        getWordBinding('lagOutput', output.lag, 'read_write'),
        getWordBinding('leadOutput', output.lead, 'read_write'),
        getBinding('validityOutput', output.validity, 'read_write')
      ],
      declarations: /* wgsl */ `
${observationWGSL}

fn readNeighborValue(neighborIndex: u32, partitionId: u32) -> u32 {
  if (sortedPartitions[sortedPartitionsOffset + neighborIndex] != partitionId) {
    return NULL_VALUE_BITS;
  }
  return readObservationBits(sortedRows[sortedRowsOffset + neighborIndex]);
}
`,
      body: /* wgsl */ `
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let partitionId = sortedPartitions[sortedPartitionsOffset + index];
  let lagDistance = ${parameters ? 'offsetParameters[offsetParametersOffset]' : '1u'};
  let leadDistance = ${parameters ? 'offsetParameters[offsetParametersOffset + 1u]' : '1u'};
  var lagBits = NULL_VALUE_BITS;
  var leadBits = NULL_VALUE_BITS;
  if (lagDistance <= index) {
    lagBits = readNeighborValue(index - lagDistance, partitionId);
  }
  // Check the distance before adding so even the largest uint32 offset cannot wrap.
  if (leadDistance < INVOCATION_COUNT - index) {
    leadBits = readNeighborValue(index + leadDistance, partitionId);
  }
  lagOutput[lagOutputOffset + sourceRow] = lagBits;
  leadOutput[leadOutputOffset + sourceRow] = leadBits;
  let validityRow = validityOutputOffset + 3u * sourceRow;
  validityOutput[validityRow] = u32(isFiniteValueBits(lagBits));
  validityOutput[validityRow + 1u] = u32(isFiniteValueBits(leadBits));
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-rank-and-total`,
      operation: OPERATION,
      invocationCount: rowCount,
      bindings: [
        getBinding('sortedRows', sortedRows),
        getBinding('partitionPositions', partitionPositions),
        getBinding('peerPositions', peerPositions),
        getBinding('prefixInput', prefixInput),
        getBinding('rankOutput', output.rank, 'read_write'),
        getWordBinding('sumOutput', output.sum, 'read_write'),
        getBinding('validityOutput', output.validity, 'read_write')
      ],
      ...WINDOW_TOTAL_PUBLISH_WGSL
    }),
    countNode()
  );
  return nodes;
}
