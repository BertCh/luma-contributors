// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUGroupAggregation} from '@luma.gl/graph/gpu-primitives';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {DECODE_ORDERED_KEY_WGSL, GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUProgressiveAggregationProps} from './gpu-progressive-aggregation';
import {
  PROGRESSIVE_SUM_ADD_WGSL,
  PROGRESSIVE_SUM_PUBLISH_WGSL
} from './progressive-aggregation-sum';

const OPERATION = 'GPUProgressiveAggregation';

const RANGE_WGSL = /* wgsl */ `
override BIN_COUNT: u32;
fn getMinimumEdgeKey() -> u32 { return parameters[parametersOffset + 1u]; }
fn getMaximumEdgeKey() -> u32 { return parameters[parametersOffset + BIN_COUNT + 1u]; }
`;

const BATCH_OFFSET_WGSL = /* wgsl */ `
override MAXIMUM_ROW_OFFSET: u32;
fn isNextBatch(prefixCount: u32) -> bool {
  let offset = batchOffset[batchOffsetOffset];
  return offset <= MAXIMUM_ROW_OFFSET && offset == prefixCount;
}
`;

const ESTIMATE_WGSL = /* wgsl */ `
override POPULATION_ROW_COUNT: u32;
fn getCountEstimate(observed: u32, prefixCount: u32) -> f32 {
  if (prefixCount == 0u || prefixCount == POPULATION_ROW_COUNT) { return f32(observed); }
  return min(f32(POPULATION_ROW_COUNT), f32(observed) * (f32(POPULATION_ROW_COUNT) / f32(prefixCount)));
}
`;

const BOUND_WGSL = /* wgsl */ `
override HALF_LOG_CLAIM_COUNT: f32;

// Two-sided Hoeffding–Serfling. Conditional on the observed group count, the group
// values are themselves a uniform sample. Global N upper-bounds that group's population
// size and is conservative in the finite-population correction.
fn getSerflingFraction(observed: u32) -> f32 {
  let correction = f32(POPULATION_ROW_COUNT - observed + 1u) / f32(POPULATION_ROW_COUNT);
  let logTail = HALF_LOG_CLAIM_COUNT + bitcast<f32>(parameters[parametersOffset]);
  return sqrt(logTail * (correction / f32(observed)));
}
fn getTotalRadiusInRows(prefixCount: u32) -> f32 {
  let remaining = f32(POPULATION_ROW_COUNT - prefixCount);
  if (prefixCount == 0u) { return remaining; }
  return min(remaining, f32(POPULATION_ROW_COUNT) * getSerflingFraction(prefixCount));
}
fn getMeanRadiusFraction(prefixCount: u32, observed: u32) -> f32 {
  if (observed == 0u) { return 1.0; }
  let remaining = f32(POPULATION_ROW_COUNT - prefixCount);
  return min(1.0, min(remaining / f32(observed), getSerflingFraction(observed)));
}
// 32 binary32 epsilons cover parameter/dispatch arithmetic and rounding of both the
// estimate and exact float32 target, even when the sampling radius is very small.
fn getPaddedRadius(radius: f32, referenceMagnitude: f32) -> f32 {
  return radius * 1.000003814697265625 + referenceMagnitude * 0.000003814697265625;
}
`;

export function createProgressiveAggregationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUProgressiveAggregationProps
): readonly GPUCommandNode<Parameters>[] {
  const {
    keys,
    values,
    parameters,
    state,
    output,
    rowOffset,
    populationRowCount,
    groupCount,
    binCount
  } = props;
  const rowCount = keys.length;
  const histogramCount = groupCount * binCount;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const populationConstants = {POPULATION_ROW_COUNT: populationRowCount};
  const batchConstants = {MAXIMUM_ROW_OFFSET: populationRowCount - rowCount};
  // Budget one two-sided claim per statistic/bin/group/nonempty prefix, including a slot
  // for each mean. The mean interval applies only once its group has an observation.
  const boundConstants = {
    ...populationConstants,
    HALF_LOG_CLAIM_COUNT:
      Math.log(Math.max(1, populationRowCount) * groupCount * (3 + binCount)) / 2
  };

  const batchOffset = {name: 'batchOffset', view: rowOffset, type: 'u32', access: 'read'} as const;
  if (rowCount > 0) {
    const groupKeys = createTransientView(graph, `${id}-batch-group-keys`, 'uint32', rowCount);
    const binKeys = createTransientView(graph, `${id}-batch-bin-keys`, 'uint32', rowCount);
    const batchCount = createTransientView(graph, `${id}-batch-count`, 'uint32', groupCount);
    const batchHistogram = createTransientView(
      graph,
      `${id}-batch-histogram`,
      'uint32',
      histogramCount
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-classify`,
        operation: OPERATION,
        invocationCount: rowCount,
        bindings: [
          {name: 'keys', view: keys, type: 'u32', access: 'read'},
          {name: 'values', view: values, type: 'u32', access: 'read'},
          batchOffset,
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'progress', view: state.progress, type: 'atomic<u32>', access: 'read_write'},
          {name: 'sumWords', view: state.fixedPointSum, type: 'atomic<u32>', access: 'read_write'},
          {name: 'groupKeys', view: groupKeys, type: 'u32', access: 'read_write'},
          {name: 'binKeys', view: binKeys, type: 'u32', access: 'read_write'}
        ],
        constants: {...batchConstants, BIN_COUNT: binCount, GROUP_COUNT: groupCount},
        declarations: /* wgsl */ `
override GROUP_COUNT: u32;
${BATCH_OFFSET_WGSL}
${RANGE_WGSL}
${PROGRESSIVE_SUM_ADD_WGSL}
${getBinarySearchWGSL('parameters', 'u32', 'HistogramEdges')}
`,
        body: /* wgsl */ `
  groupKeys[groupKeysOffset + index] = 0xffffffffu;
  binKeys[binKeysOffset + index] = 0xffffffffu;
  if (!isNextBatch(atomicLoad(&progress[progressOffset]))) { return; }
  let groupIndex = keys[keysOffset + index];
  let valueBits = values[valuesOffset + index];
  let magnitudeBits = valueBits & 0x7fffffffu;
  // Use integer ordering and canonicalize both zero signs. This keeps subnormal inputs exact.
  let orderKey = select(valueBits ^ 0x80000000u, ~valueBits, (valueBits >> 31u) != 0u);
  let valueKey = select(orderKey, 0x80000000u, magnitudeBits == 0u);
  if (groupIndex >= GROUP_COUNT || magnitudeBits >= 0x7f800000u ||
      valueKey < getMinimumEdgeKey() || valueKey > getMaximumEdgeKey()) {
    atomicAdd(&progress[progressOffset + 1u], 1u);
    return;
  }
  addProgressiveValue(groupIndex, valueBits);
  // Search interior edges only. The inclusive maximum stays in the last bin.
  let bin = upperBoundHistogramEdges(2u, BIN_COUNT + 1u, valueKey) - 2u;
  groupKeys[groupKeysOffset + index] = groupIndex;
  binKeys[binKeysOffset + index] = groupIndex * BIN_COUNT + bin;
`
      }),
      ...new GPUGroupAggregation({
        id: `${id}-count`,
        keys: groupKeys,
        output: batchCount
      }).getCommandNodes(graph),
      ...new GPUGroupAggregation({
        id: `${id}-histogram`,
        keys: binKeys,
        output: batchHistogram
      }).getCommandNodes(graph),
      createWGSLKernelNode(graph, {
        id: `${id}-merge`,
        operation: OPERATION,
        invocationCount: histogramCount,
        bindings: [
          {name: 'batchCount', view: batchCount, type: 'u32', access: 'read'},
          {name: 'batchHistogram', view: batchHistogram, type: 'u32', access: 'read'},
          {name: 'runningCount', view: state.count, type: 'u32', access: 'read_write'},
          {name: 'runningHistogram', view: state.histogram, type: 'u32', access: 'read_write'}
        ],
        constants: {GROUP_COUNT: groupCount},
        declarations: 'override GROUP_COUNT: u32;',
        body: /* wgsl */ `
  if (index < GROUP_COUNT) { runningCount[runningCountOffset + index] += batchCount[batchCountOffset + index]; }
  runningHistogram[runningHistogramOffset + index] += batchHistogram[batchHistogramOffset + index];
`
      })
    );
  }

  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-progress`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [
        {
          name: 'progress',
          view: state.progress,
          type: 'u32',
          access: rowCount > 0 ? 'read_write' : 'read'
        },
        ...(rowCount > 0 ? [batchOffset] : []),
        {name: 'countedRows', view: output.rowCount, type: 'u32', access: 'read_write'},
        {name: 'coverage', view: output.coverage, type: 'f32', access: 'read_write'},
        {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'},
        {
          name: 'approximation',
          view: output.status.approximation,
          type: 'u32',
          access: 'read_write'
        },
        {name: 'invalidCount', view: output.status.invalidCount, type: 'u32', access: 'read_write'}
      ],
      constants:
        rowCount > 0
          ? {...populationConstants, ...batchConstants, BATCH_ROW_COUNT: rowCount}
          : populationConstants,
      declarations: /* wgsl */ `
override POPULATION_ROW_COUNT: u32;
${rowCount > 0 ? `override BATCH_ROW_COUNT: u32; ${BATCH_OFFSET_WGSL}` : ''}
`,
      body: /* wgsl */ `
  var prefixCount = progress[progressOffset];
  ${
    rowCount > 0
      ? `
  if (isNextBatch(prefixCount)) {
    prefixCount += BATCH_ROW_COUNT;
    progress[progressOffset] = prefixCount;
  }
  `
      : ''
  }
  let rejected = progress[progressOffset + 1u];
  let accepted = prefixCount - rejected;
  invalidCount[invalidCountOffset] = rejected;
  countedRows[countedRowsOffset] = accepted;
  coverage[coverageOffset] = f32(accepted) / f32(max(1u, POPULATION_ROW_COUNT));
  if (POPULATION_ROW_COUNT == 0u) { coverage[coverageOffset] = 1.0; }
  complete[completeOffset] = u32(accepted == POPULATION_ROW_COUNT);
  approximation[approximationOffset] = u32(rejected == 0u && prefixCount < POPULATION_ROW_COUNT);
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-group-estimates`,
      operation: OPERATION,
      invocationCount: groupCount,
      bindings: [
        {name: 'progress', view: state.progress, type: 'u32', access: 'read'},
        {name: 'runningCount', view: state.count, type: 'u32', access: 'read'},
        {name: 'sumWords', view: state.fixedPointSum, type: 'u32', access: 'read'},
        {name: 'countEstimate', view: output.count, type: 'f32', access: 'read_write'},
        {name: 'sumEstimate', view: output.sum, type: 'u32', access: 'read_write'},
        {name: 'meanEstimate', view: output.mean, type: 'u32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
      ],
      constants: populationConstants,
      declarations: /* wgsl */ `
${GET_NAN_WGSL}
${PROGRESSIVE_SUM_PUBLISH_WGSL}
${ESTIMATE_WGSL}
`,
      body: /* wgsl */ `
  if (progress[progressOffset + 1u] != 0u) {
    countEstimate[countEstimateOffset + index] = getNaN();
    sumEstimate[sumEstimateOffset + index] = bitcast<u32>(getNaN());
    meanEstimate[meanEstimateOffset + index] = bitcast<u32>(getNaN());
    validity[validityOffset + index] = 0u;
    return;
  }
  let prefixCount = progress[progressOffset];
  let observed = runningCount[runningCountOffset + index];
  countEstimate[countEstimateOffset + index] = getCountEstimate(observed, prefixCount);
  if (observed == 0u) {
    sumEstimate[sumEstimateOffset + index] = 0u;
    meanEstimate[meanEstimateOffset + index] = bitcast<u32>(getNaN());
    validity[validityOffset + index] = 0u;
    return;
  }
  let magnitude = getProgressiveMagnitude(index);
  let partial = prefixCount < POPULATION_ROW_COUNT;
  sumEstimate[sumEstimateOffset + index] = roundProgressiveTotal(
    magnitude, select(1u, POPULATION_ROW_COUNT, partial), select(1u, prefixCount, partial)
  );
  meanEstimate[meanEstimateOffset + index] = roundProgressiveTotal(magnitude, 1u, observed);
  validity[validityOffset + index] = 1u;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-group-bounds`,
      operation: OPERATION,
      invocationCount: groupCount,
      bindings: [
        {name: 'progress', view: state.progress, type: 'u32', access: 'read'},
        {name: 'runningCount', view: state.count, type: 'u32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'countBound', view: output.countErrorBound, type: 'f32', access: 'read_write'},
        {name: 'sumBound', view: output.sumErrorBound, type: 'f32', access: 'read_write'},
        {name: 'meanBound', view: output.meanErrorBound, type: 'f32', access: 'read_write'}
      ],
      constants: {...boundConstants, BIN_COUNT: binCount},
      declarations: /* wgsl */ `
${GET_NAN_WGSL}
override POPULATION_ROW_COUNT: u32;
${RANGE_WGSL}
${DECODE_ORDERED_KEY_WGSL}
${BOUND_WGSL}
`,
      body: /* wgsl */ `
  let prefixCount = progress[progressOffset];
  var countRadius = 0.0;
  var sumRadius = 0.0;
  var meanRadius = 0.0;
  if (progress[progressOffset + 1u] != 0u) {
    countRadius = getNaN();
    sumRadius = getNaN();
    meanRadius = getNaN();
  } else if (prefixCount < POPULATION_ROW_COUNT) {
    let observed = runningCount[runningCountOffset + index];
    let minimumKey = getMinimumEdgeKey();
    let maximumKey = getMaximumEdgeKey();
    let minimum = decodeOrderedKey(minimumKey);
    let maximum = decodeOrderedKey(maximumKey);
    let valueMagnitude = max(abs(minimum), abs(maximum));
    let sumSpan = max(0.0, maximum) - min(0.0, minimum);
    let totalRadius = getTotalRadiusInRows(prefixCount);
    let population = f32(POPULATION_ROW_COUNT);
    countRadius = getPaddedRadius(totalRadius, population);
    sumRadius = getPaddedRadius(sumSpan * totalRadius, valueMagnitude * population);
    meanRadius = getPaddedRadius((maximum - minimum) * getMeanRadiusFraction(prefixCount, observed), valueMagnitude);
    // WGSL arithmetic may flush subnormals. Cover a few minimum-normal units, scaled
    // by the maximum population for totals, even if the endpoints flush to zero here.
    if (minimumKey != 0x80000000u || maximumKey != 0x80000000u) {
      sumRadius += 0x1p-100;
      meanRadius += 0x1p-124;
    }
  }
  countBound[countBoundOffset + index] = countRadius;
  sumBound[sumBoundOffset + index] = sumRadius;
  meanBound[meanBoundOffset + index] = meanRadius;
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-histogram-estimates`,
      operation: OPERATION,
      invocationCount: histogramCount,
      bindings: [
        {name: 'progress', view: state.progress, type: 'u32', access: 'read'},
        {name: 'runningHistogram', view: state.histogram, type: 'u32', access: 'read'},
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'histogramEstimate', view: output.histogram, type: 'f32', access: 'read_write'},
        {
          name: 'histogramBound',
          view: output.histogramErrorBound,
          type: 'f32',
          access: 'read_write'
        }
      ],
      constants: boundConstants,
      declarations: /* wgsl */ `
${GET_NAN_WGSL}
${ESTIMATE_WGSL}
${BOUND_WGSL}
`,
      body: /* wgsl */ `
  let prefixCount = progress[progressOffset];
  var estimate = getCountEstimate(runningHistogram[runningHistogramOffset + index], prefixCount);
  var radius = 0.0;
  if (progress[progressOffset + 1u] != 0u) {
    estimate = getNaN();
    radius = getNaN();
  } else if (prefixCount < POPULATION_ROW_COUNT) {
    radius = getPaddedRadius(getTotalRadiusInRows(prefixCount), f32(POPULATION_ROW_COUNT));
  }
  histogramEstimate[histogramEstimateOffset + index] = estimate;
  histogramBound[histogramBoundOffset + index] = radius;
`
    })
  );
  return nodes;
}
