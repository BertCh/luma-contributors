// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  captureRankMarkovOperationProps,
  GPURankMarkovOperation,
  type RankMarkovOperationProps
} from './gpu-rank-markov-operation';
import {computeTransitionDiagnosticsOnCPU} from './cpu-transition-diagnostics-operation';
import {getRankMarkovStateCount, validateRankMarkovOptions} from './rank-markov-routes';

/** Largest population whose dense square transition matrix fits a uint32 element count. */
export const CPU_RANK_MARKOV_MAXIMUM_ROW_COUNT = 65535;
/** Average ties use 2 * rowCount - 1 dense states within the same uint32 layout. */
const CPU_RANK_MARKOV_AVERAGE_MAXIMUM_ROWS = Math.floor(
  (CPU_RANK_MARKOV_MAXIMUM_ROW_COUNT + 1) / 2
);

/** Rank vectors and the total opportunities counted by ignored must fit uint32. */
export const CPU_RANK_MARKOV_MAXIMUM_VALUE_COUNT = 0xffffffff;

/** Options of computeRankMarkovOnCPU. GPU-only population and period caps are dropped. */
export type CPURankMarkovOptions = Pick<
  RankMarkovOperationProps,
  'periodCount' | 'mode' | 'tieOrder' | 'missingPanel'
>;

/** Every supported output, in the contributor's layouts. */
export type CPURankMarkovResult = {
  ranks: Uint32Array;
  counts: Uint32Array;
  probabilities: Float32Array;
  rowTotals: Uint32Array;
  ignored: Uint32Array;
  mobility: Float32Array;
  steadyStates: Float32Array;
  stateSparsity: Uint32Array;
  converged: Uint32Array;
};

function validateRankMarkovLimits(
  id: string,
  rowCount: number,
  options: CPURankMarkovOptions
): void {
  // The dense output and exact transition counters must fit their uint32 layouts.
  validateCapacity(
    id,
    'rowCount',
    rowCount,
    1,
    options.tieOrder === 'average'
      ? CPU_RANK_MARKOV_AVERAGE_MAXIMUM_ROWS
      : CPU_RANK_MARKOV_MAXIMUM_ROW_COUNT
  );
  validateCapacity(id, 'periodCount', options.periodCount, 2);
  validateMaximumCount(
    id,
    'rowCount * periodCount',
    rowCount * options.periodCount,
    CPU_RANK_MARKOV_MAXIMUM_VALUE_COUNT
  );
  validateRequirement(
    id,
    rowCount * (options.periodCount - 1) <= CPU_RANK_MARKOV_MAXIMUM_VALUE_COUNT,
    'rowCount * (periodCount - 1) must not exceed uint32'
  );
}

/** The caller has already checked the endpoints, so every gap terminates at a finite value. */
function interpolateRankMarkovRow(
  panel: Float32Array,
  row: number,
  rowCount: number,
  periodCount: number
): void {
  let left = 0;
  for (let right = 1; right < periodCount; right++) {
    const second = panel[right * rowCount + row];
    if (!Number.isFinite(second)) continue;
    const first = panel[left * rowCount + row];
    for (let period = left + 1; period < right; period++) {
      // Form the weighted sum before rounding either fractional weight. Float64 has ample range
      // for the product of a finite float32 endpoint and a period distance.
      const numerator = (right - period) * first + (period - left) * second;
      panel[period * rowCount + row] = numerator / (right - left);
    }
    left = right;
  }
}

/**
 * Rank Markov transitions with the selected tie and missing-panel policies and unconditional diagnostics.
 *
 * What differs from the GPU contributor:
 * - Mobility and diagnostics use float64 arithmetic before rounding the outputs. Use 2e-6
 *   relative tolerance for float outputs from the same ranked panel.
 * - The GPU pairwise 64-row and 65,536-period caps, dense device binding limits and diagnostic
 *   command-node budget do not apply. The CPU retains
 *   its 65,535-state dense-square bound. Dense output sizes and total
 *   transition opportunities must fit uint32.
 * - Sorting replaces pairwise ranking. The tie and missing-data rules are the same. Interpolated
 *   values round to float32 before ranking on both paths; values near ties may order differently
 *   because the CPU evaluates interpolation in float64. CPU ranking preserves subnormal float32
 *   observations, which a GPU may flush to zero.
 * - Diagnostics call the public float64 computeTransitionDiagnosticsOnCPU, including its
 *   rescaled GTH stationary solver. Empty chains keep converged=1 and NaN steady states.
 *
 * @throws If values is not a balanced panel or mask does not have exactly one word per location.
 */
export function computeRankMarkovOnCPU(
  values: Float32Array,
  inputOptions: CPURankMarkovOptions,
  mask?: Uint32Array
): CPURankMarkovResult {
  const options = captureConstructionFields(inputOptions, [
    'periodCount',
    'mode',
    'tieOrder',
    'missingPanel'
  ]);
  const rowCount = values.length / options.periodCount;
  if (!Number.isInteger(rowCount) || rowCount < 1)
    throw new Error('values must be a nonempty balanced panel');
  if (mask && mask.length !== rowCount)
    throw new Error('mask length must equal the location count');
  validateRankMarkovOptions('rank-markov', options);
  validateRankMarkovLimits('rank-markov', rowCount, options);
  const averageTies = options.tieOrder === 'average';
  const rankScale = averageTies ? 2 : 1;
  const stateCount = getRankMarkovStateCount(rowCount, options.tieOrder);
  const interpolate = options.missingPanel === 'interpolate';
  const panel = interpolate ? new Float32Array(values) : values;
  const included: number[] = [];
  for (let row = 0; row < rowCount; row++) {
    if (mask !== undefined && mask[row] === 0) continue;
    if (interpolate) {
      if (!Number.isFinite(panel[row]) || !Number.isFinite(panel[panel.length - rowCount + row]))
        continue;
      interpolateRankMarkovRow(panel, row, rowCount, options.periodCount);
      included.push(row);
      continue;
    }
    let complete = true;
    for (let period = 0; period < options.periodCount; period++) {
      if (!Number.isFinite(values[period * rowCount + row])) {
        complete = false;
        break;
      }
    }
    if (complete) included.push(row);
  }
  const result: CPURankMarkovResult = {
    ranks: new Uint32Array(values.length).fill(0xffffffff),
    counts: new Uint32Array(stateCount ** 2),
    probabilities: new Float32Array(stateCount ** 2),
    rowTotals: new Uint32Array(stateCount),
    ignored: Uint32Array.of((rowCount - included.length) * (options.periodCount - 1)),
    mobility: new Float32Array(options.periodCount - 1).fill(NaN),
    steadyStates: new Float32Array(stateCount).fill(NaN),
    stateSparsity: new Uint32Array(2),
    converged: Uint32Array.of(1)
  };
  const occupants =
    options.mode === 'geographic-rank'
      ? new Uint32Array(values.length).fill(0xffffffff)
      : undefined;
  for (let period = 0; period < options.periodCount; period++) {
    const base = period * rowCount;
    const order = [...included].sort(
      (first, second) =>
        panel[base + second] - panel[base + first] ||
        (options.tieOrder === 'row-id' ? first - second : second - first)
    );
    if (averageTies) {
      let first = 0;
      while (first < order.length) {
        const value = panel[base + order[first]];
        let end = first + 1;
        while (end < order.length && panel[base + order[end]] === value) end++;
        for (let rank = first; rank < end; rank++) {
          result.ranks[base + order[rank]] = first + end - 1;
        }
        first = end;
      }
    } else {
      order.forEach((row, rank) => {
        result.ranks[base + row] = rank;
        if (occupants) occupants[base + rank] = row;
      });
    }
  }
  const classes = occupants ?? result.ranks;
  for (let period = 0; period + 1 < options.periodCount; period++) {
    let displacement = 0;
    for (let row = 0; row < rowCount; row++) {
      const source = classes[period * rowCount + row];
      const target = classes[(period + 1) * rowCount + row];
      if (source < stateCount && target < stateCount) result.counts[source * stateCount + target]++;
    }
    for (const row of included)
      displacement += Math.abs(
        result.ranks[period * rowCount + row] - result.ranks[(period + 1) * rowCount + row]
      );
    if (included.length > 1) result.mobility[period] = displacement / (included.length * rankScale);
  }
  for (let source = 0; source < stateCount; source++) {
    let total = 0;
    for (let target = 0; target < stateCount; target++)
      total += result.counts[source * stateCount + target];
    result.rowTotals[source] = total;
    for (let target = 0; target < stateCount; target++)
      result.probabilities[source * stateCount + target] =
        total === 0 ? 0 : result.counts[source * stateCount + target] / total;
  }
  const diagnostics = computeTransitionDiagnosticsOnCPU(result.counts, {classCount: stateCount});
  result.steadyStates = diagnostics.steadyStates;
  result.stateSparsity = diagnostics.stateSparsity;
  result.converged = diagnostics.converged;
  return result;
}

/** CPU twin, retaining uint32 layout limits and dropping GPU-only size caps. */
export class CPURankMarkovOperation extends CPUAnalysisOperation {
  constructor(inputProps: RankMarkovOperationProps) {
    const props = captureRankMarkovOperationProps(inputProps);
    const operation = new GPURankMarkovOperation(props);
    const {id} = operation;
    validateRankMarkovLimits(id, props.rowCount, props);
    validateRequirement(
      id,
      props.output.status === undefined || props.output.steadyStates !== undefined,
      'output.status.converged needs output.steadyStates'
    );
    super({
      id,
      inputs: operation.inputs,
      outputs: getContributorOutputDeclarations(operation.outputs),
      execute({inputs}) {
        const values = getCPUOperationFloat32Rows(id, inputs, 'values');
        if (values.length !== props.rowCount * props.periodCount)
          throw new Error(`${id} values length must match rowCount * periodCount`);
        const result = computeRankMarkovOnCPU(
          values,
          props,
          props.mask === undefined ? undefined : getCPUOperationUint32Rows(id, inputs, 'mask')
        );
        return Object.fromEntries(
          Object.entries(operation.outputs).map(([port, output]) => [
            output.value,
            result[port as keyof CPURankMarkovResult]
          ])
        );
      }
    });
  }
}
