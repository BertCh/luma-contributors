// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding as getBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {FLOAT_TIME_BITS_AT_LEAST_WGSL} from '../time-window-filter/time-window-classify-node';
import {AS_OF_JOIN_FLOAT_TOLERANCE_WGSL} from './asof-join-float-tolerance';
import type {GPUAsOfJoinProps} from './gpu-asof-join';

const OPERATION = 'GPUAsOfJoin';

// The sign-bit flip biases signed Int64 into monotonically increasing unsigned Int64.
// It adds the same bias to both operands, so it also preserves their difference.
const WORD_TIME_KEY_WGSL = /* wgsl */ `
fn getWordTimeKey(low: u32, high: u32) -> vec2<u32> {
  return vec2<u32>(high ^ 0x80000000u, low);
}
`;

const FINITE_TIME_BITS_WGSL = /* wgsl */ `
fn isFiniteTimeBits(bits: u32) -> bool {
  return (bits & 0x7fffffffu) < 0x7f800000u;
}
`;

// A raw storage binding keeps binary32 payload bits, including subnormals, off the float ALU.
function getTimeWordBinding(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read'};
}

/** Declares all passes after construction and device preflight. @internal */
export function getAsOfJoinNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Omit<GPUAsOfJoinProps, 'id' | 'temporalContext'>
): readonly GPUCommandNode<Parameters>[] {
  const {leftTimestamps, rightTimestamps, rightGroupIds, rightMask, output} = props;
  const leftCount = leftTimestamps.length;
  const rightCount = rightTimestamps.length;
  const wordMode = rightTimestamps.format === 'uint32x2';
  const nodes: GPUCommandNode<Parameters>[] = [];
  let candidates: GraphDataView<'uint32'> | undefined;
  let compactRows: GraphDataView<'uint32'> | undefined;

  if (leftCount > 0 && rightCount > 0) {
    // Ungrouped: flags + scan prefixes. Grouped: group keys + original row payloads.
    const selectionKeys = createTransientView(graph, `${id}-selection-keys`, 'uint32', rightCount);
    const indexValues = createTransientView(graph, `${id}-index-values`, 'uint32', rightCount);
    const compactTimes = createTransientView(
      graph,
      `${id}-compact-times`,
      wordMode ? 'uint32x2' : 'uint32',
      rightCount
    );
    const compactGroups = rightGroupIds
      ? createTransientView(graph, `${id}-compact-groups`, 'uint32', rightCount)
      : undefined;
    compactRows = createTransientView(graph, `${id}-compact-rows`, 'uint32', rightCount);
    candidates = createTransientView(graph, `${id}-candidates`, 'uint32', leftCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-classify-right`,
        operation: OPERATION,
        invocationCount: rightCount,
        bindings: [
          ...(!wordMode ? [getTimeWordBinding('rightTimes', rightTimestamps)] : []),
          ...(rightMask ? [getBinding('rightMask', rightMask)] : []),
          ...(rightGroupIds ? [getBinding('rightGroups', rightGroupIds)] : []),
          getBinding('selectionKeys', selectionKeys, 'read_write'),
          ...(rightGroupIds ? [getBinding('sourceRows', indexValues, 'read_write')] : [])
        ],
        declarations: wordMode ? '' : FINITE_TIME_BITS_WGSL,
        body: /* wgsl */ `
  let eligible = true
    ${!wordMode ? '&& isFiniteTimeBits(rightTimes[rightTimesOffset + index])' : ''}
    ${rightMask ? '&& rightMask[rightMaskOffset + index] != 0u' : ''};
  ${
    rightGroupIds
      ? /* wgsl */ `
  let groupId = rightGroups[rightGroupsOffset + index];
  selectionKeys[selectionKeysOffset + index] = select(0xffffffffu, groupId, eligible);
  sourceRows[sourceRowsOffset + index] = index;
  `
      : /* wgsl */ `
  selectionKeys[selectionKeysOffset + index] = select(0u, 1u, eligible);
  `
  }
`
      })
    );
    if (compactGroups) {
      // The stable sort preserves time order and duplicate tie order within every group.
      nodes.push(
        ...new GPUSort({
          id: `${id}-sort-groups`,
          keys: selectionKeys,
          values: indexValues,
          outputKeys: compactGroups,
          outputValues: compactRows
        }).getCommandNodes(graph)
      );
    } else {
      nodes.push(
        ...new GPUScan({
          id: `${id}-scan-right`,
          input: selectionKeys,
          output: indexValues,
          mode: 'inclusive'
        }).getCommandNodes(graph)
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-index-right-times`,
        operation: OPERATION,
        invocationCount: rightCount,
        bindings: [
          getTimeWordBinding('rightTimes', rightTimestamps),
          getBinding('compactTimes', compactTimes, 'read_write'),
          ...(compactGroups
            ? [getBinding('compactGroups', compactGroups), getBinding('compactRows', compactRows)]
            : [
                getBinding('flags', selectionKeys),
                getBinding('prefixes', indexValues),
                getBinding('compactRows', compactRows, 'read_write')
              ])
        ],
        declarations: wordMode ? WORD_TIME_KEY_WGSL : FLOAT_TIME_BITS_AT_LEAST_WGSL,
        body: /* wgsl */ `
  ${
    compactGroups
      ? /* wgsl */ `
  if (compactGroups[compactGroupsOffset + index] == 0xffffffffu) { return; }
  let slot = index;
  let sourceRow = compactRows[compactRowsOffset + slot];
  `
      : /* wgsl */ `
  if (flags[flagsOffset + index] == 0u) { return; }
  let slot = prefixes[prefixesOffset + index] - 1u;
  let sourceRow = index;
  compactRows[compactRowsOffset + slot] = sourceRow;
  `
  }
  ${
    wordMode
      ? /* wgsl */ `
  let timeOffset = rightTimesOffset + 2u * sourceRow;
  let key = getWordTimeKey(rightTimes[timeOffset], rightTimes[timeOffset + 1u]);
  let keyOffset = compactTimesOffset + 2u * slot;
  compactTimes[keyOffset] = key.y;
  compactTimes[keyOffset + 1u] = key.x;
  `
      : /* wgsl */ `
  let timeBits = rightTimes[rightTimesOffset + sourceRow];
  compactTimes[compactTimesOffset + slot] = getTimeLaneOrderKey(timeBits);
  `
  }
`
      }),
      createLookupNode(
        graph,
        id,
        props,
        compactGroups ? undefined : indexValues,
        compactTimes,
        compactGroups,
        candidates
      )
    );
  }

  if (leftCount > 0) nodes.push(createPublishRowsNode(graph, id, props, candidates, compactRows));
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-count`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [getBinding('rowCount', output.status.count, 'read_write')],
      declarations: 'override LEFT_ROW_COUNT: u32;',
      constants: {LEFT_ROW_COUNT: leftCount},
      body: 'rowCount[rowCountOffset + index] = LEFT_ROW_COUNT;'
    })
  );
  return nodes;
}

/** Three budgeted-by-size searches at most: two group bounds and one timestamp upper bound. */
function createLookupNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Omit<GPUAsOfJoinProps, 'id' | 'temporalContext'>,
  prefixes: GraphDataView<'uint32'> | undefined,
  compactTimes: GraphDataView<'uint32' | 'uint32x2'>,
  compactGroups: GraphDataView<'uint32'> | undefined,
  candidates: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {leftTimestamps, rightTimestamps, leftGroupIds, leftMask, parameters} = props;
  const wordMode = leftTimestamps.format === 'uint32x2';
  return createWGSLKernelNode(graph, {
    id: `${id}-lookup`,
    operation: OPERATION,
    invocationCount: leftTimestamps.length,
    bindings: [
      getTimeWordBinding('leftTimes', leftTimestamps),
      ...(prefixes ? [getBinding('prefixes', prefixes)] : []),
      getBinding('compactTimes', compactTimes),
      ...(leftMask ? [getBinding('leftMask', leftMask)] : []),
      ...(leftGroupIds ? [getBinding('leftGroups', leftGroupIds)] : []),
      ...(compactGroups ? [getBinding('compactGroups', compactGroups)] : []),
      ...(parameters ? [getTimeWordBinding('toleranceWords', parameters)] : []),
      getBinding('candidates', candidates, 'read_write')
    ],
    constants: {RIGHT_ROW_COUNT: rightTimestamps.length},
    declarations: /* wgsl */ `
override RIGHT_ROW_COUNT: u32;
${wordMode ? WORD_TIME_KEY_WGSL : FINITE_TIME_BITS_WGSL + FLOAT_TIME_BITS_AT_LEAST_WGSL}
${parameters ? (wordMode ? UINT64_WGSL : AS_OF_JOIN_FLOAT_TOLERANCE_WGSL) : ''}
${getBinarySearchWGSL('compactTimes', wordMode ? 'u64' : 'u32')}
${compactGroups ? getBinarySearchWGSL('compactGroups') : ''}
`,
    body: /* wgsl */ `
  candidates[candidatesOffset + index] = 0xffffffffu;
  ${leftMask ? 'if (leftMask[leftMaskOffset + index] == 0u) { return; }' : ''}
  ${
    compactGroups
      ? /* wgsl */ `
  let groupId = leftGroups[leftGroupsOffset + index];
  if (groupId == 0xffffffffu) { return; }
  let first = lowerBoundCompactGroups(0u, RIGHT_ROW_COUNT, groupId);
  let last = upperBoundCompactGroups(first, RIGHT_ROW_COUNT, groupId);
  `
      : /* wgsl */ `
  let first = 0u;
  let last = prefixes[prefixesOffset + RIGHT_ROW_COUNT - 1u];
  `
  }
  if (first == last) { return; }
  ${
    wordMode
      ? /* wgsl */ `
  let timeOffset = leftTimesOffset + 2u * index;
  let timeKey = getWordTimeKey(leftTimes[timeOffset], leftTimes[timeOffset + 1u]);
  `
      : /* wgsl */ `
  let timeBits = leftTimes[leftTimesOffset + index];
  if (!isFiniteTimeBits(timeBits)) { return; }
  let timeKey = getTimeLaneOrderKey(timeBits);
  `
  }
  let upper = upperBoundCompactTimes(first, last, timeKey);
  if (upper == first) { return; }
  let candidateIndex = upper - 1u;
  ${
    parameters && wordMode
      ? /* wgsl */ `
  let keyOffset = compactTimesOffset + 2u * candidateIndex;
  let candidateKey = vec2<u32>(compactTimes[keyOffset + 1u], compactTimes[keyOffset]);
  let tolerance = vec2<u32>(
    toleranceWords[toleranceWordsOffset + 1u], toleranceWords[toleranceWordsOffset]
  );
  if (!isLessOrEqualUint64(subtractUint64(timeKey, candidateKey), tolerance)) { return; }
  `
      : parameters
        ? /* wgsl */ `
  let candidateKey = compactTimes[compactTimesOffset + candidateIndex];
  if (!withinTolerance(timeBits, timeKey, candidateKey, toleranceWords[toleranceWordsOffset])) {
    return;
  }
  `
        : ''
  }
  candidates[candidatesOffset + index] = candidateIndex;
`
  });
}

function createPublishRowsNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {leftTimestamps, leftSourceIds, rightSourceIds, output}: GPUAsOfJoinProps,
  candidates?: GraphDataView<'uint32'>,
  compactRows?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {rightRows, validity, leftIds, rightIds} = output;
  return createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: OPERATION,
    invocationCount: leftTimestamps.length,
    bindings: [
      ...(candidates ? [getBinding('candidates', candidates)] : []),
      ...(compactRows ? [getBinding('compactRows', compactRows)] : []),
      ...(leftSourceIds ? [getBinding('leftSourceIds', leftSourceIds)] : []),
      ...(rightSourceIds && candidates ? [getBinding('rightSourceIds', rightSourceIds)] : []),
      getBinding('rightRows', rightRows, 'read_write'),
      getBinding('validity', validity, 'read_write'),
      ...(leftIds ? [getBinding('leftIds', leftIds, 'read_write')] : []),
      ...(rightIds ? [getBinding('rightIds', rightIds, 'read_write')] : [])
    ],
    body: /* wgsl */ `
  var rightRow = 0xffffffffu;
  ${rightIds ? 'var rightId = 0xffffffffu;' : ''}
  ${
    candidates
      ? /* wgsl */ `
  let candidateIndex = candidates[candidatesOffset + index];
  if (candidateIndex != 0xffffffffu) {
    rightRow = compactRows[compactRowsOffset + candidateIndex];
    ${rightIds ? 'rightId = rightSourceIds[rightSourceIdsOffset + rightRow];' : ''}
  }
  `
      : ''
  }
  rightRows[rightRowsOffset + index] = rightRow;
  validity[validityOffset + index] = select(0u, 1u, rightRow != 0xffffffffu);
  ${leftIds ? 'leftIds[leftIdsOffset + index] = leftSourceIds[leftSourceIdsOffset + index];' : ''}
  ${rightIds ? 'rightIds[rightIdsOffset + index] = rightId;' : ''}
`
  });
}
