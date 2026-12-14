// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPUGroupAggregation,
  GPUScan,
  GPUSort,
  GPUUint32Gather
} from '@luma.gl/graph/gpu-primitives';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createGroupStatisticsKernelNode} from './group-statistics-kernel';
import {ORDERED_KEY_WGSL} from '../../analysis-core/kernels/cell-key-wgsl';
import {
  atomicBinding,
  GROUP_VALUE_KEY_WGSL,
  readBinding,
  writeBinding
} from './group-statistics-common';
import {getKeyOrderNodes, type GroupStructure} from './group-statistics-sort';
import {ORDER_STATISTIC_WGSL} from '../column-classification/order-statistic-wgsl';

/** Output views of one column written by the order statistics. @internal */
export type GroupColumnOrderOutput = {
  median?: GraphDataView<'float32'>;
  quantiles?: GraphDataView<'float32'>;
  modes?: GraphDataView<'float32'>;
  uniqueCount?: GraphDataView<'uint32'>;
};

/**
 * Linear-interpolation quantile of the first `n` sorted keys of a group (numpy `linear`,
 * `d3.quantile`, R-7) under the shared order-statistic policy of `ORDER_STATISTIC_WGSL`: finite
 * values only, NaN for a probability that is NaN or outside `[0, 1]`, and the same f32 arithmetic
 * as `GPUColumnQuantiles` for interior probabilities. Endpoints use exact integer indices.
 */
const QUANTILE_WGSL = /* wgsl */ `
${ORDER_STATISTIC_WGSL}

fn getQuantile(begin: u32, count: u32, p: f32) -> f32 {
  if (count == 0u || !isOrderStatisticProbability(p)) {
    return getNaN();
  }
  if (p == 0.0) {
    return decodeOrderedKey(sortedKeys[sortedKeysOffset + begin]);
  }
  if (p == 1.0) {
    return decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + count - 1u]);
  }
  // Counts stay below 2^31, so this is a runtime zero that blocks multiply-add fusion.
  let zero = count >> 31u;
  let h = roundOrderStatisticStep(f32(count - 1u) * p, zero);
  let floorH = floor(h);
  let lowIndex = min(u32(floorH), count - 1u);
  let low = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + lowIndex]);
  if (lowIndex + 1u >= count) {
    return low;
  }
  let high = decodeOrderedKey(sortedKeys[sortedKeysOffset + begin + lowIndex + 1u]);
  return interpolateOrderStatistic(low, high, h - floorH, zero);
}
`;

/**
 * Order statistics of one column: stable LSD sort by (value key, then group key words), so each
 * group's finite values are ascending at the front of the group's range, then quantiles by direct
 * lookup, and modes / unique counts from run heads, a scan and integer-atomic run reductions.
 *
 * `probabilities` is read from a parameter view at encode time; a fraction that is NaN or outside
 * `[0, 1]` gives NaN.
 *
 * @internal
 */
export function getColumnOrderNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    structure: GroupStructure;
    valueBits: GraphDataView<'uint32'>;
    finiteCounts: GraphDataView<'uint32'>;
    probabilities?: GraphDataView<'float32'>;
    output: GroupColumnOrderOutput;
  }
): GPUCommandNode<Parameters>[] {
  const {id, operation, structure, valueBits, finiteCounts, output} = props;
  const {rowCount, capacity} = structure;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const u32 = (name: string, length: number = rowCount) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);

  // 1. Sort rows by value (ascending, non-finite last), then by key words (stable).
  const valueKeys = u32('value-keys');
  nodes.push(
    createGroupStatisticsKernelNode<Parameters>(graph, {
      id: `${id}-value-keys`,
      operation,
      variant: 'value-keys',
      bindings: [readBinding('valueBits', valueBits), writeBinding('valueKeys', valueKeys)],
      invocationCount: rowCount,
      declarations: GROUP_VALUE_KEY_WGSL,
      body: 'valueKeys[valueKeysOffset + index] = getValueKey(valueBits[valueBitsOffset + index]);'
    })
  );
  const byValue = u32('rows-by-value');
  nodes.push(
    ...new GPUSort({
      id: `${id}-sort-value`,
      keys: valueKeys,
      values: structure.rowIds,
      outputKeys: u32('sorted-value-scratch'),
      outputValues: byValue,
      keyBits: 32
    }).getCommandNodes(graph)
  );
  const order = getKeyOrderNodes<Parameters>(graph, {
    id: `${id}-order`,
    keyLow: structure.keyLow,
    keyHigh: structure.keyHigh,
    rowIds: structure.rowIds,
    initialRows: byValue,
    lowKeyBits: structure.lowKeyBits
  });
  nodes.push(...order.nodes);
  const sortedKeys = u32('sorted-keys');
  nodes.push(
    ...new GPUUint32Gather({
      id: `${id}-gather-sorted-keys`,
      source: valueKeys,
      indices: order.permutation,
      output: sortedKeys
    }).getCommandNodes(graph)
  );

  // 2. Quantiles.
  const quantileDeclarations = `${ORDERED_KEY_WGSL}
${GROUP_VALUE_KEY_WGSL}
${QUANTILE_WGSL}`;
  if (output.median) {
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-medians`,
        operation,
        variant: 'medians',
        bindings: [
          readBinding('finiteCounts', finiteCounts),
          readBinding('offsets', structure.offsets),
          readBinding('sortedKeys', sortedKeys),
          writeBinding('mediansOut', output.median, 'f32')
        ],
        invocationCount: capacity,
        declarations: quantileDeclarations,
        body: `let count = finiteCounts[finiteCountsOffset + index];
  var begin = 0u;
  if (count > 0u) {
    begin = offsets[offsetsOffset + index];
  }
  mediansOut[mediansOutOffset + index] = getQuantile(begin, count, 0.5);`
      })
    );
  }
  if (output.quantiles && props.probabilities) {
    const percentileCount = props.probabilities.length;
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-percentiles`,
        operation,
        variant: 'percentiles',
        bindings: [
          readBinding('finiteCounts', finiteCounts),
          readBinding('offsets', structure.offsets),
          readBinding('sortedKeys', sortedKeys),
          readBinding('fractions', props.probabilities, 'f32'),
          writeBinding('percentilesOut', output.quantiles, 'f32')
        ],
        invocationCount: capacity * percentileCount,
        declarations: `${quantileDeclarations}
const PERCENTILE_COUNT: u32 = ${percentileCount}u;`,
        body: `let group = index / PERCENTILE_COUNT;
  let count = finiteCounts[finiteCountsOffset + group];
  var begin = 0u;
  if (count > 0u) {
    begin = offsets[offsetsOffset + group];
  }
  percentilesOut[percentilesOutOffset + index] =
    getQuantile(begin, count, fractions[fractionsOffset + index % PERCENTILE_COUNT]);`
      })
    );
  }

  // 3. Modes and unique counts from runs of equal values.
  const wantsMode = Boolean(output.modes);
  if (!wantsMode && !output.uniqueCount) {
    return nodes;
  }
  const heads = u32('run-heads');
  nodes.push(
    createGroupStatisticsKernelNode<Parameters>(graph, {
      id: `${id}-run-heads`,
      operation,
      variant: 'run-heads',
      bindings: [
        readBinding('sortedKeys', sortedKeys),
        readBinding('positionGroups', structure.positionGroups),
        readBinding('offsets', structure.offsets),
        writeBinding('heads', heads)
      ],
      invocationCount: rowCount,
      body: `let group = positionGroups[positionGroupsOffset + index];
  let key = sortedKeys[sortedKeysOffset + index];
  var isHead = group != 0xffffffffu && key != 0xffffffffu;
  if (isHead && index != offsets[offsetsOffset + group]) {
    isHead = key != sortedKeys[sortedKeysOffset + index - 1u];
  }
  heads[headsOffset + index] = select(0u, 1u, isHead);`
    })
  );
  // Private counts keep caller outputs untouched until finish-unique, even when callers
  // schedule reads of a disjoint range of the output buffer after run-clear.
  const uniqueCounts = output.uniqueCount ? u32('unique-counts', capacity) : undefined;
  if (!wantsMode && uniqueCounts) {
    // positionGroups already uses dense output indices, with dropped rows marked GROUP_NONE.
    // The head mask includes exactly one row per distinct finite value in a retained group.
    const passes = new GPUGroupAggregation({
      id: `${id}-run`,
      operation: 'count',
      keys: structure.positionGroups,
      mask: heads,
      output: uniqueCounts
    }).getCommandNodes(graph);
    // One packed chunk gives one clear and one accumulation. Keep graph dependency IDs
    // stable and retain the primitive's workload bounds, including padded invocations.
    validateRequirement(id, passes.length === 2, 'packed run count requires exactly two passes');
    for (const [index, pass] of passes.entries()) {
      const variant = index === 0 ? 'run-clear' : 'count-runs';
      nodes.push({
        ...pass,
        id: `${id}-${variant}`,
        workload: {...pass.workload, operation, variant}
      });
    }
  } else if (output.modes) {
    // When mode is requested, count the heads during the required run-length reduction.
    const maximumLengths = u32('maximum-run-lengths', capacity);
    const modeRuns = u32('mode-runs', capacity);
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-run-clear`,
        operation,
        variant: 'run-clear',
        bindings: [
          ...(uniqueCounts ? [writeBinding('uniqueCounts', uniqueCounts)] : []),
          writeBinding('maximumLengths', maximumLengths),
          writeBinding('modeRuns', modeRuns)
        ],
        invocationCount: capacity,
        body: `${uniqueCounts ? 'uniqueCounts[uniqueCountsOffset + index] = 0u;' : ''}
  maximumLengths[maximumLengthsOffset + index] = 0u;
  modeRuns[modeRunsOffset + index] = 0xffffffffu;`
      })
    );
    const runIndices = u32('run-indices');
    nodes.push(
      ...new GPUScan({
        id: `${id}-run-scan`,
        input: heads,
        output: runIndices,
        mode: 'exclusive'
      }).getCommandNodes(graph)
    );
    const runStarts = u32('run-starts');
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-run-starts`,
        operation,
        variant: 'run-starts',
        bindings: [
          readBinding('heads', heads),
          readBinding('runIndices', runIndices),
          writeBinding('runStarts', runStarts)
        ],
        invocationCount: rowCount,
        body: `if (heads[headsOffset + index] != 0u) {
    runStarts[runStartsOffset + runIndices[runIndicesOffset + index]] = index;
  }`
      })
    );
    const runBindings = () => [
      readBinding('heads', heads),
      readBinding('runIndices', runIndices),
      readBinding('runStarts', runStarts),
      readBinding('positionGroups', structure.positionGroups),
      readBinding('offsets', structure.offsets),
      readBinding('finiteCounts', finiteCounts)
    ];
    const runDeclarations = `const ROW_COUNT: u32 = ${rowCount}u;`;
    const runLengthSource = `let run = runIndices[runIndicesOffset + index];
  let group = positionGroups[positionGroupsOffset + index];
  let totalRuns = runIndices[runIndicesOffset + ROW_COUNT - 1u] + heads[headsOffset + ROW_COUNT - 1u];
  var nextStart = ROW_COUNT;
  if (run + 1u < totalRuns) {
    nextStart = runStarts[runStartsOffset + run + 1u];
  }
  let runEnd = min(nextStart, offsets[offsetsOffset + group] + finiteCounts[finiteCountsOffset + group]);
  let runLength = runEnd - index;`;
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-run-lengths`,
        operation,
        variant: 'run-lengths',
        bindings: [
          ...runBindings(),
          atomicBinding('maximumLengths', maximumLengths),
          ...(uniqueCounts ? [atomicBinding('uniqueCounts', uniqueCounts)] : [])
        ],
        invocationCount: rowCount,
        declarations: runDeclarations,
        body: `if (heads[headsOffset + index] == 0u) {
    return;
  }
  ${runLengthSource}
  atomicMax(&maximumLengths[maximumLengthsOffset + group], runLength);
  ${uniqueCounts ? 'atomicAdd(&uniqueCounts[uniqueCountsOffset + group], 1u);' : ''}`
      })
    );
    // Ties in length resolve to the smallest run, which holds the smallest value.
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-mode-runs`,
        operation,
        variant: 'mode-runs',
        bindings: [
          ...runBindings(),
          atomicBinding('maximumLengths', maximumLengths),
          atomicBinding('modeRuns', modeRuns)
        ],
        invocationCount: rowCount,
        declarations: runDeclarations,
        body: `if (heads[headsOffset + index] == 0u) {
    return;
  }
  ${runLengthSource}
  if (runLength == atomicLoad(&maximumLengths[maximumLengthsOffset + group])) {
    atomicMin(&modeRuns[modeRunsOffset + group], run);
  }`
      })
    );
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-finish-modes`,
        operation,
        variant: 'finish-modes',
        bindings: [
          readBinding('finiteCounts', finiteCounts),
          readBinding('modeRuns', modeRuns),
          readBinding('runStarts', runStarts),
          readBinding('sortedKeys', sortedKeys),
          writeBinding('modesOut', output.modes, 'f32')
        ],
        invocationCount: capacity,
        declarations: ORDERED_KEY_WGSL,
        body: `var mode = getNaN();
  if (finiteCounts[finiteCountsOffset + index] > 0u) {
    mode = decodeOrderedKey(
      sortedKeys[sortedKeysOffset + runStarts[runStartsOffset + modeRuns[modeRunsOffset + index]]]
    );
  }
  modesOut[modesOutOffset + index] = mode;`
      })
    );
  }
  if (output.uniqueCount && uniqueCounts) {
    nodes.push(
      createGroupStatisticsKernelNode<Parameters>(graph, {
        id: `${id}-finish-unique`,
        operation,
        variant: 'finish-unique',
        bindings: [
          readBinding('uniqueCounts', uniqueCounts),
          writeBinding('uniqueOut', output.uniqueCount)
        ],
        invocationCount: capacity,
        body: 'uniqueOut[uniqueOutOffset + index] = uniqueCounts[uniqueCountsOffset + index];'
      })
    );
  }
  return nodes;
}
