// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createClassificationKernelNode as createWGSLKernelNode} from './classification-kernel-node';
import {clamp} from '@math.gl/core/matrix';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {WGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getGraphViewChunks} from '../../analysis-core/kernels/gpu-contributor-utils';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {COLUMN_ORDERED_KEY_WGSL} from './column-classification-shared';
import {GPU_COLUMN_QUANTILES_PARAMETER_HEADER_LENGTH} from './column-quantiles-parameters';
import {
  CLASS_BREAKS_INTEGER_QUANTILE_RANK_WGSL,
  CLASSIFICATION_MAXIMUM_FLOAT_RANK_ROWS,
  DYADIC_ORDER_STATISTIC_RANK_WGSL,
  ORDER_STATISTIC_WGSL,
  RATIONAL_ORDER_STATISTIC_RANK_WGSL
} from './order-statistic-wgsl';

import {
  type ClassificationRows,
  type ClassificationRowView,
  validateClassificationScratch,
  validateClassificationBindings
} from './column-classification-rows';

/** Caller-owned outputs of the column quantile nodes. */
export type GPUColumnQuantilesOutput<
  Rows extends ClassificationRows<'float32'> = GraphDataView<'float32'>
> = {
  /** `quantileCount` rows; NaN when no valid rows exist or the probability is NaN or outside `[0, 1]`. */
  quantiles: GraphDataView<'float32'>;
  /** One row: rows that are unmasked and finite (NaN and +-Infinity are missing). */
  validCount: GraphDataView<'uint32'>;
  /** `values.length` rows: 1 when the row is valid (finite, unmasked) and inside the filter bounds, else 0. */
  outputMask?: ClassificationRowView<'uint32', Rows>;
  /** Two rows: `[filterLowerValue, filterUpperValue]`; NaN when no valid rows exist. */
  filterBounds?: GraphDataView<'float32'>;
};

/** Properties of {@link getColumnQuantileNodes}. @internal */
export type ColumnQuantileNodesProps = {
  /** Prefix of node and transient IDs. */
  id: string;
  /** Operation name reported in workload estimates. */
  operation: string;
  /** Packed float32 column. */
  values: ClassificationRows<'float32'>;
  /** Optional row mask; zero skips the row. */
  mask?: ClassificationRows<'uint32'>;
  /** Float32 parameters in the `getGPUColumnQuantilesParameterValues` layout. */
  parameters: GraphDataView<'float32'>;
  /** Compile-time probability count, 1 to 64. */
  quantileCount: number;
  /**
   * Optional probabilities as exact ratios, `[numerator, denominator]` uint32 pairs per slot. When
   * present they replace the float32 probabilities of `parameters`, and the ranks and the
   * interpolation fraction come from the integer WGSL of `RATIONAL_ORDER_STATISTIC_RANK_WGSL`.
   * If a filter is requested, its packed float32 bounds use integer rank arithmetic above
   * 2^24 valid rows.
   */
  rationalProbabilities?: GraphDataView<'uint32'>;
  /** Large quantile-only class breaks. Parameter header word 3 holds the per-frame class count. */
  largeClassBreaksRanks?: boolean;
  /** Caller-owned outputs. */
  output: GPUColumnQuantilesOutput<ClassificationRows<'float32'>>;
  /**
   * Optional per-frame gate: every kernel does nothing unless `gate.view[0] == gate.value`.
   * Outputs of a gated-off frame are left untouched.
   */
  gate?: {view: GraphDataView<'uint32'>; value: number};
};

const WORKGROUP_SIZE = 256;
const BIN_COUNT = 256;
/** Digit passes of 8 bits each over the 32-bit ordered key. */
const PASS_COUNT = 4;
/** Slots whose histogram lives in workgroup memory (8 slots x 256 bins x 4 bytes = 8 KB). */
const LOCAL_SLOT_COUNT = 8;
const ROWS_PER_THREAD = 16;
const MAXIMUM_HISTOGRAM_WORKGROUPS = 256;

/**
 * Builds the radix-select nodes shared by `GPUColumnQuantiles` and `GPUClassBreaks`.
 *
 * The sample and interpolation follow the shared order-statistic policy of
 * `ORDER_STATISTIC_WGSL`: finite unmasked values only, `-0` equal to `+0`, NaN for a probability
 * outside `[0, 1]`.
 *
 * Targets are the order-statistic ranks needed: two per probability (the lower and upper
 * neighbor, equal for lower/higher/nearest) plus two for the percentile filter. Four passes of
 * 8-bit digits run MSB first. In each pass one histogram kernel counts the digits of rows whose
 * higher digits equal a target's prefix, and one single-workgroup select kernel scans each
 * target's 256 bins, picks the bucket holding the remaining rank, and narrows `(prefix, rank)`.
 * Histograms are kept per DISTINCT active prefix (targets that share a prefix share a slot); the
 * select kernel publishes the sorted distinct prefixes and each row finds its slot by binary
 * search. Counts are integer atomics (workgroup-local for the first 8 slots, global above), so
 * the result is independent of thread order. After the fourth pass each target holds the exact
 * ordered key of its order statistic. A finish kernel decodes keys, interpolates, and writes the
 * outputs; an optional mask kernel writes the percentile filter mask. Histogram row counts come
 * from each aligned binding range, allowing uneven chunks to share shader modules.
 *
 * Returns init, `histogram-p` and `select-p` for p in 0..3, `finish`, and optionally `filter-mask`.
 *
 * @internal
 */
export function getColumnQuantileNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ColumnQuantileNodesProps
): GPUCommandNode<Parameters>[] {
  const {id, operation, values, mask, parameters, quantileCount, output, gate} = props;
  const {rationalProbabilities, largeClassBreaksRanks} = props;
  validateClassificationBindings(id, graph, {
    values,
    mask,
    parameters,
    rationalProbabilities,
    gate: gate?.view,
    'output.quantiles': output.quantiles,
    'output.validCount': output.validCount,
    'output.outputMask': output.outputMask,
    'output.filterBounds': output.filterBounds
  });
  const valueChunks = getGraphViewChunks(values);
  const maskChunks = mask ? getGraphViewChunks(mask) : undefined;
  const hasFilter = Boolean(output.outputMask || output.filterBounds);
  const largeFilterRanks =
    Boolean(rationalProbabilities) &&
    hasFilter &&
    values.length > CLASSIFICATION_MAXIMUM_FLOAT_RANK_ROWS;
  const largeRankCondition = `validCount > ${CLASSIFICATION_MAXIMUM_FLOAT_RANK_ROWS}u`;
  const targetCount = 2 * quantileCount + (hasFilter ? 2 : 0);
  validateClassificationScratch(graph, id, {
    histogram: targetCount * BIN_COUNT,
    state: 4 * targetCount + 2
  });
  const histogram = createTransientView(
    graph,
    `${id}-histogram`,
    'uint32',
    targetCount * BIN_COUNT
  );
  const stateLength = 4 * targetCount + 2;
  const state = createTransientView(graph, `${id}-state`, 'uint32', stateLength);

  const read = (name: string, view: GraphDataView, type: 'u32' | 'f32'): WGSLKernelBinding => ({
    name,
    view,
    type,
    access: 'read'
  });
  const write = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' | 'atomic<u32>' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
  const gateBindings = gate ? [read('gate', gate.view, 'u32')] : [];
  const rationalBindings = rationalProbabilities
    ? [read('rationalProbabilities', rationalProbabilities, 'u32')]
    : [];
  const enabledExpression = gate ? `gate[gateOffset] == ${gate.value >>> 0}u` : 'true';

  const declarations = /* wgsl */ `
const QUANTILE_COUNT: u32 = ${quantileCount}u;
const TARGET_COUNT: u32 = ${targetCount}u;
const HEADER_LENGTH: u32 = ${GPU_COLUMN_QUANTILES_PARAMETER_HEADER_LENGTH}u;
const STATE_PREFIX: u32 = 0u;
const STATE_RANK: u32 = ${targetCount}u;
const STATE_SLOT: u32 = ${2 * targetCount}u;
const STATE_ACTIVE_PREFIX: u32 = ${3 * targetCount}u;
const STATE_ACTIVE_COUNT: u32 = ${4 * targetCount}u;
const STATE_VALID_COUNT: u32 = ${4 * targetCount + 1}u;
${COLUMN_ORDERED_KEY_WGSL}
${ORDER_STATISTIC_WGSL}

fn isMissingValue(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) == 0x7f800000u;
}
`;
  const rankDeclarations = /* wgsl */ `
${rationalProbabilities || largeClassBreaksRanks ? `${UINT64_WGSL}\n${RATIONAL_ORDER_STATISTIC_RANK_WGSL}` : ''}
${largeFilterRanks || largeClassBreaksRanks ? DYADIC_ORDER_STATISTIC_RANK_WGSL : ''}
${largeClassBreaksRanks ? CLASS_BREAKS_INTEGER_QUANTILE_RANK_WGSL : ''}

// Round half to even; the fraction h - floor(h) is exact in f32.
fn roundHalfEven(h: f32) -> f32 {
  let whole = floor(h);
  let fraction = h - whole;
  if (fraction < 0.5) {
    return whole;
  }
  if (fraction > 0.5) {
    return whole + 1.0;
  }
  return select(whole, whole + 1.0, (u32(whole) & 1u) == 1u);
}

// The product is correctly rounded in WGSL, so the CPU oracle matches it with Math.fround.
fn getQuantileHeight(validCount: u32, p: f32) -> f32 {
  return f32(validCount - 1u) * p;
}

fn getQuantileRanks(validCount: u32, p: f32) -> vec2<u32> {
  let h = getQuantileHeight(validCount, p);
  let lower = floor(h);
  let upper = ceil(h);
  let code = u32(params[paramsOffset]);
  var first = lower;
  var second = lower;
  if (code == 1u) {
    first = upper;
    second = upper;
  } else if (code == 2u) {
    first = roundHalfEven(h);
    second = first;
  } else if (code == 3u) {
    second = min(lower + 1.0, f32(validCount - 1u));
  } else if (code == 4u) {
    second = upper;
  }
  return vec2<u32>(u32(first), u32(second));
}${
    rationalProbabilities
      ? `

// The ranks of a probability numerator / denominator, exact at any row count.
fn getRationalQuantileRanks(validCount: u32, numerator: u32, denominator: u32) -> vec2<u32> {
  let rank = getRationalOrderStatisticRank(validCount, numerator, denominator);
  let upper = getRationalOrderStatisticUpperRank(rank);
  let code = u32(params[paramsOffset]);
  var first = rank.lower;
  var second = rank.lower;
  if (code == 1u) {
    first = upper;
    second = upper;
  } else if (code == 2u) {
    first = getRationalOrderStatisticNearestRank(rank, denominator);
    second = first;
  } else if (code == 3u) {
    second = min(rank.lower + 1u, validCount - 1u);
  } else if (code == 4u) {
    second = upper;
  }
  return vec2<u32>(first, second);
}`
      : ''
  }

fn getTargetRank(targetIndex: u32, validCount: u32) -> u32 {
  if (validCount == 0u) {
    return 0u;
  }
  if (targetIndex < 2u * QUANTILE_COUNT) {
    ${
      rationalProbabilities
        ? `let slot = rationalProbabilitiesOffset + 2u * (targetIndex / 2u);
    let numerator = rationalProbabilities[slot];
    let denominator = rationalProbabilities[slot + 1u];
    if (!isRationalOrderStatisticProbability(numerator, denominator)) {
      return 0u;
    }
    let ranks = getRationalQuantileRanks(validCount, numerator, denominator);`
        : `let p = params[paramsOffset + HEADER_LENGTH + targetIndex / 2u];
    if (!isOrderStatisticProbability(p)) {
      return 0u;
    }
    ${
      largeClassBreaksRanks
        ? `if (${largeRankCondition}) {
      let rank = getClassBreaksIntegerQuantileRank(validCount, targetIndex / 2u + 1u, u32(params[paramsOffset + 3u]), p);
      let upper = min(rank.lower + 1u, validCount - 1u);
      return select(rank.lower, upper, (targetIndex & 1u) == 1u);
    }`
        : ''
    }
    let ranks = getQuantileRanks(validCount, p);`
    }
    return select(ranks.x, ranks.y, (targetIndex & 1u) == 1u);
  }
  let lastIndex = f32(validCount - 1u);
  if (targetIndex == 2u * QUANTILE_COUNT) {
    let lowerFraction = params[paramsOffset + 1u];
    let fraction = select(clamp(lowerFraction, 0.0, 1.0), 0.0, isNanBits(lowerFraction));
    ${largeFilterRanks ? `if (${largeRankCondition}) { return getExactPercentileFilterRank(validCount, fraction, false); }` : ''}
    return u32(clamp(floor(f32(validCount) * fraction), 0.0, lastIndex));
  }
  let upperFraction = params[paramsOffset + 2u];
  let fraction = select(clamp(upperFraction, 0.0, 1.0), 1.0, isNanBits(upperFraction));
  ${largeFilterRanks ? `if (${largeRankCondition}) { return getExactPercentileFilterRank(validCount, fraction, true); }` : ''}
  return u32(clamp(ceil(f32(validCount) * fraction) - 1.0, 0.0, lastIndex));
}
`;
  const nodes: GPUCommandNode<Parameters>[] = [];

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-init`,
      operation,
      variant: 'quantile-init',
      bindings: [write('histogram', histogram), ...gateBindings],
      invocationCount: histogram.length,
      body: `if (${enabledExpression}) {
    histogram[histogramOffset + index] = 0u;
  }`
    })
  );

  for (let pass = 0; pass < PASS_COUNT; pass++) {
    const localBinCount = LOCAL_SLOT_COUNT * BIN_COUNT;
    const slotSource = `var slot = 0u;
      if (phase > 0u) {
        let prefixValue = key >> (shift + 8u);
        var low = 0u;
        var high = activeCount;
        while (low < high) {
          let middle = (low + high) / 2u;
          if (state[stateOffset + STATE_ACTIVE_PREFIX + middle] < prefixValue) { low = middle + 1u; }
          else { high = middle; }
        }
        if (low >= activeCount || state[stateOffset + STATE_ACTIVE_PREFIX + low] != prefixValue) { continue; }
        slot = low;
      }`;
    for (let chunkIndex = 0; chunkIndex < valueChunks.length; chunkIndex++) {
      const values = valueChunks[chunkIndex];
      const mask = maskChunks?.[chunkIndex];
      const rows = values.length;
      if (rows === 0) continue;
      const histogramWorkgroups = clamp(
        Math.ceil(rows / (WORKGROUP_SIZE * ROWS_PER_THREAD)),
        1,
        MAXIMUM_HISTOGRAM_WORKGROUPS
      );
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id:
            valueChunks.length === 1
              ? `${id}-histogram-${pass}`
              : `${id}-histogram-${pass}-chunk-${chunkIndex}`,
          operation,
          variant: `quantile-histogram-${pass}`,
          parameterValues: [pass],
          bindings: [
            read('values', values, 'f32'),
            ...(mask ? [read('rowMask', mask, 'u32')] : []),
            read('state', state, 'u32'),
            write('histogram', histogram, 'atomic<u32>'),
            ...gateBindings
          ],
          invocationCount: histogramWorkgroups * WORKGROUP_SIZE,
          workgroupSize: WORKGROUP_SIZE,
          workgroupCollective: true,
          declarations: `${declarations}
const LOCAL_SLOT_COUNT: u32 = ${LOCAL_SLOT_COUNT}u;
const LOCAL_BIN_COUNT: u32 = ${localBinCount}u;
var<workgroup> localHistogram: array<atomic<u32>, ${localBinCount}>;`,
          body: `for (var bin = localInvocationIndex; bin < LOCAL_BIN_COUNT; bin = bin + ${WORKGROUP_SIZE}u) {
    atomicStore(&localHistogram[bin], 0u);
  }
  workgroupBarrier();
  let isEnabled = ${enabledExpression};
  if (isEnabled) {
    let phase = getChunkParameter(36u);
    let shift = 24u - 8u * phase;
    let activeCount = select(1u, state[stateOffset + STATE_ACTIVE_COUNT], phase > 0u);
    let rowCount = arrayLength(&values) - valuesOffset;
    for (var row = index; row < rowCount; row = row + getChunkParameter(1u)) {
      let value = values[valuesOffset + row];
      if (isMissingValue(value)) {
        continue;
      }
      ${mask ? 'if (rowMask[rowMaskOffset + row] == 0u) {\n        continue;\n      }' : ''}
      let key = getOrderStatisticKey(value);
      ${slotSource}
      let digit = (key >> shift) & 255u;
      if (slot < LOCAL_SLOT_COUNT) {
        atomicAdd(&localHistogram[slot * 256u + digit], 1u);
      } else {
        atomicAdd(&histogram[histogramOffset + slot * 256u + digit], 1u);
      }
    }
  }
  workgroupBarrier();
  if (isEnabled) {
    for (var bin = localInvocationIndex; bin < LOCAL_BIN_COUNT; bin = bin + ${WORKGROUP_SIZE}u) {
      let count = atomicLoad(&localHistogram[bin]);
      if (count != 0u && bin < ${targetCount * BIN_COUNT}u) {
        atomicAdd(&histogram[histogramOffset + bin], count);
      }
    }
  }`
        })
      );
    }

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-select-${pass}`,
        operation,
        variant: `quantile-select-${pass}${rationalProbabilities ? '-rational' : ''}`,
        parameterValues: [pass],
        bindings: [
          write('histogram', histogram),
          write('state', state),
          read('params', parameters, 'f32'),
          ...rationalBindings,
          ...gateBindings
        ],
        invocationCount: WORKGROUP_SIZE,
        workgroupSize: WORKGROUP_SIZE,
        workgroupCollective: true,
        declarations: `${declarations}
${rankDeclarations}
var<workgroup> sharedPrefix: array<u32, ${targetCount}>;
var<workgroup> sharedFirst: array<u32, ${targetCount}>;
var<workgroup> sharedValidCount: u32;`,
        body: `let isEnabled = ${enabledExpression};
  let phase = getChunkParameter(36u);
  let targetIndex = localInvocationIndex;
  if (phase == 0u && targetIndex == 0u) {
    var total = 0u;
    if (isEnabled) {
      for (var bin = 0u; bin < 256u; bin++) { total += histogram[histogramOffset + bin]; }
      state[stateOffset + STATE_VALID_COUNT] = total;
    }
    sharedValidCount = total;
  }
  workgroupBarrier();
  if (isEnabled && targetIndex < TARGET_COUNT) {
    var prefix = 0u;
    var remaining = 0u;
    var slot = 0u;
    if (phase == 0u) { remaining = getTargetRank(targetIndex, sharedValidCount); }
    else {
      prefix = state[stateOffset + STATE_PREFIX + targetIndex];
      remaining = state[stateOffset + STATE_RANK + targetIndex];
      slot = state[stateOffset + STATE_SLOT + targetIndex];
    }
    var digit = 255u;
    for (var bin = 0u; bin < 256u; bin++) {
      let count = histogram[histogramOffset + slot * 256u + bin];
      if (remaining < count) { digit = bin; break; }
      remaining -= count;
    }
    prefix = (prefix << 8u) | digit;
    sharedPrefix[targetIndex] = prefix;
    state[stateOffset + STATE_PREFIX + targetIndex] = prefix;
    state[stateOffset + STATE_RANK + targetIndex] = remaining;
  }
  workgroupBarrier();
  // Every lane must finish reading storage bins before their owners clear them.
  storageBarrier();
  if (isEnabled) {
    for (var cell = targetIndex; cell < ${targetCount * BIN_COUNT}u; cell += ${WORKGROUP_SIZE}u) {
      histogram[histogramOffset + cell] = 0u;
    }
  }
  if (phase < 3u && isEnabled && targetIndex < TARGET_COUNT) {
    var first = 1u;
    for (var other = 0u; other < targetIndex; other++) {
      if (sharedPrefix[other] == sharedPrefix[targetIndex]) { first = 0u; break; }
    }
    sharedFirst[targetIndex] = first;
  }
  workgroupBarrier();
  if (phase < 3u && isEnabled && targetIndex < TARGET_COUNT) {
    let prefix = sharedPrefix[targetIndex];
    var slot = 0u;
    for (var other = 0u; other < TARGET_COUNT; other++) {
      if (sharedFirst[other] == 1u && sharedPrefix[other] < prefix) { slot++; }
    }
    state[stateOffset + STATE_SLOT + targetIndex] = slot;
    if (sharedFirst[targetIndex] == 1u) { state[stateOffset + STATE_ACTIVE_PREFIX + slot] = prefix; }
    if (targetIndex == 0u) {
      var distinct = 0u;
      for (var other = 0u; other < TARGET_COUNT; other++) { distinct += sharedFirst[other]; }
      state[stateOffset + STATE_ACTIVE_COUNT] = distinct;
    }
  }`
      })
    );
  }

  const finishBindings: WGSLKernelBinding[] = [
    read('state', state, 'u32'),
    read('params', parameters, 'f32'),
    ...rationalBindings,
    write('quantilesOut', output.quantiles, 'f32'),
    write('validCountOut', output.validCount, 'u32'),
    ...(output.filterBounds ? [write('filterBoundsOut', output.filterBounds, 'f32')] : []),
    ...gateBindings
  ];
  const interpolateFloatRank = `let h = getQuantileHeight(validCount, p);
        result = interpolateOrderStatistic(first, second, h - floor(h), zero);`;
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-finish`,
      operation,
      variant: rationalProbabilities ? 'quantile-finish-rational' : 'quantile-finish',
      bindings: finishBindings,
      invocationCount: quantileCount + 1,
      declarations: `${declarations}
${rankDeclarations}`,
      body: `if (!(${enabledExpression})) {
    return;
  }
  let validCount = state[stateOffset + STATE_VALID_COUNT];
  if (index < QUANTILE_COUNT) {
    var result = getNaN();
    ${
      rationalProbabilities
        ? `let numerator = rationalProbabilities[rationalProbabilitiesOffset + 2u * index];
    let denominator = rationalProbabilities[rationalProbabilitiesOffset + 2u * index + 1u];
    if (validCount > 0u && isRationalOrderStatisticProbability(numerator, denominator)) {`
        : `let p = params[paramsOffset + HEADER_LENGTH + index];
    if (validCount > 0u && isOrderStatisticProbability(p)) {`
    }
      let first = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * index]);
      let second = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * index + 1u]);
      result = first;
      let code = u32(params[paramsOffset]);
      // validCount is below 2^31, so this is a runtime zero that blocks multiply-add fusion.
      let zero = validCount >> 31u;
      if (code == 3u) {
        ${
          rationalProbabilities
            ? `let rank = getRationalOrderStatisticRank(validCount, numerator, denominator);
        result = interpolateOrderStatistic(first, second, getRationalOrderStatisticFraction(rank.remainder, denominator), zero);`
            : largeClassBreaksRanks
              ? `if (${largeRankCondition}) {
          let rank = getClassBreaksIntegerQuantileRank(validCount, index + 1u, u32(params[paramsOffset + 3u]), p);
          result = interpolateOrderStatistic(first, second, rank.fraction, zero);
        } else {
          ${interpolateFloatRank}
        }`
              : interpolateFloatRank
        }
      } else if (code == 4u) {
        result = getOrderStatisticMidpoint(first, second, zero);
      }
    }
    quantilesOut[quantilesOutOffset + index] = result;
  } else {
    validCountOut[validCountOutOffset] = validCount;
    ${
      output.filterBounds
        ? `let hasRows = validCount > 0u;
    let lowerBound = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT]);
    let upperBound = decodeOrderedKey(state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT + 1u]);
    filterBoundsOut[filterBoundsOutOffset] = select(getNaN(), lowerBound, hasRows);
    filterBoundsOut[filterBoundsOutOffset + 1u] = select(getNaN(), upperBound, hasRows);`
        : ''
    }
  }`
    })
  );

  if (output.outputMask) {
    const outputChunks = getGraphViewChunks(output.outputMask);
    for (let chunkIndex = 0; chunkIndex < valueChunks.length; chunkIndex++) {
      const values = valueChunks[chunkIndex];
      const mask = maskChunks?.[chunkIndex];
      const rows = values.length;
      if (rows === 0) continue;
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id:
            valueChunks.length === 1
              ? `${id}-filter-mask`
              : `${id}-filter-mask-chunk-${chunkIndex}`,
          operation,
          variant: 'quantile-filter-mask',
          bindings: [
            read('values', values, 'f32'),
            ...(mask ? [read('rowMask', mask, 'u32')] : []),
            read('state', state, 'u32'),
            write('filterMaskOut', outputChunks[chunkIndex], 'u32'),
            ...gateBindings
          ],
          invocationCount: rows,
          declarations,
          body: `if (!(${enabledExpression})) {
    return;
  }
  var inside = 0u;
  let value = values[valuesOffset + index];
  if (state[stateOffset + STATE_VALID_COUNT] > 0u && !isMissingValue(value)) {
    ${mask ? 'if (rowMask[rowMaskOffset + index] != 0u) {' : '{'}
      let key = getOrderStatisticKey(value);
      let lowerKey = state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT];
      let upperKey = state[stateOffset + STATE_PREFIX + 2u * QUANTILE_COUNT + 1u];
      inside = select(0u, 1u, key >= lowerKey && key <= upperKey);
    }
  }
  filterMaskOut[filterMaskOutOffset + index] = inside;`
        })
      );
    }
  }
  return nodes;
}
