// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getCPUOperationFloat32Rows} from '../../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../../analysis-core/operations/gpu-contributor-operation';
import type {SegregationCounterfactualOperationProps} from './gpu-segregation-counterfactual-operation';
import {
  validateSegregationCounterfactualMethod,
  type SegregationCounterfactualMethod
} from './segregation-counterfactual-parameters';

export type CPUSegregationCounterfactualInput = {
  baseline: Float32Array;
  final: Float32Array;
  method: SegregationCounterfactualMethod;
};

export type CPUSegregationCounterfactualResult = {
  compositionOnly: Float32Array;
  spatialOnly: Float32Array;
  /** In table order. One if every count in that table is finite and nonnegative. */
  validity: Uint32Array;
};

function getGroupTotals(populations: Float32Array): [number, number] {
  const totals: [number, number] = [0, 0];
  for (let component = 0; component < populations.length; component++) {
    const value = populations[component];
    if (!Number.isFinite(value) || value < 0) return [NaN, NaN];
    totals[component % 2] += value;
  }
  return totals;
}

/** Maps one group by sorting once per distribution and visiting each tied rank as a run. */
function mapGroupQuantiles(own: Float64Array, comparison: Float64Array): Float64Array {
  const count = own.length;
  const order = Array.from(own.keys()).sort((first, second) => own[first] - own[second]);
  comparison.sort();
  const result = new Float64Array(count);
  for (let start = 0; start < count; ) {
    let end = start + 1;
    while (end < count && own[order[start]] === own[order[end]]) end++;
    const position = ((start + end + 1) / (2 * count)) * (count - 1);
    const lower = Math.floor(position);
    const upper = Math.min(lower + 1, count - 1);
    const fraction = position - lower;
    const value = comparison[lower] + fraction * (comparison[upper] - comparison[lower]);
    for (let index = start; index < end; index++) result[order[index]] = value;
    start = end;
  }
  return result;
}

function mapPopulations(
  own: Float32Array,
  comparison: Float32Array,
  ownTotals: readonly [number, number],
  comparisonTotals: readonly [number, number],
  method: SegregationCounterfactualMethod
): Float32Array {
  const count = own.length / 2;
  const ownSizes = Float64Array.from({length: count}, (_, row) => own[2 * row] + own[2 * row + 1]);
  const comparisonSizes = Float64Array.from(
    {length: count},
    (_, row) => comparison[2 * row] + comparison[2 * row + 1]
  );
  const regionalShares = method === 'share';
  const getMapped = (group: 0 | 1) =>
    mapGroupQuantiles(
      ownSizes.map(
        (size, row) => own[2 * row + group] / (regionalShares ? ownTotals[group] : size || 1)
      ),
      comparisonSizes.map(
        (size, row) =>
          comparison[2 * row + group] / (regionalShares ? comparisonTotals[group] : size || 1)
      )
    );

  const focal = getMapped(0);
  const complement = method === 'composition' ? null : getMapped(1);
  const focalCorrection = regionalShares ? focal.reduce((sum, value) => sum + value, 0) : 1;
  const complementCorrection =
    regionalShares && complement ? complement.reduce((sum, value) => sum + value, 0) : 1;
  const populations = new Float32Array(own.length);
  for (let row = 0; row < count; row++) {
    const size = ownSizes[row];
    const focalCount = regionalShares
      ? focalCorrection > 0
        ? (focal[row] / focalCorrection) * ownTotals[0]
        : NaN
      : focal[row] * size;
    const complementCount =
      complement === null
        ? size - focalCount
        : regionalShares
          ? complementCorrection > 0
            ? (complement[row] / complementCorrection) * ownTotals[1]
            : NaN
          : complement[row] * size;
    populations[2 * row] = focalCount;
    populations[2 * row + 1] = complementCount;
  }
  return populations;
}

/**
 * Builds the two replacement tables in O(n log n) time. Invalid counts or missing rows withhold
 * both tables, as do nonpositive regional group totals in either period.
 * Share mode withholds a column whose mapped shares sum to zero. Composition can lose a minority
 * count if adding it to the majority rounds to the majority alone and the mapped focal share is one.
 *
 * What differs from the GPU contributor:
 * - Sorting and arithmetic use float64. Ties are determined on float64 shares and each output
 *   count is rounded once. Near ties, aggregate overflow and rounded counts can differ.
 * - CPU execution has no 2,048-row GPU limit and can pack multiple input chunks.
 */
export function computeSegregationCounterfactualOnCPU(
  input: CPUSegregationCounterfactualInput
): CPUSegregationCounterfactualResult {
  const id = 'segregation-counterfactual';
  const {baseline, final, method} = input;
  validateCapacity(id, 'baseline.length / 2', baseline.length / 2, 1);
  validateViewLength(id, 'final counts', final, baseline.length);
  validateSegregationCounterfactualMethod(id, method);
  const baselineTotals = getGroupTotals(baseline);
  const finalTotals = getGroupTotals(final);
  if (![...baselineTotals, ...finalTotals].every(total => total > 0)) {
    return {
      compositionOnly: new Float32Array(baseline.length).fill(NaN),
      spatialOnly: new Float32Array(baseline.length).fill(NaN),
      validity: Uint32Array.of(0, 0)
    };
  }
  const compositionOnly = mapPopulations(baseline, final, baselineTotals, finalTotals, method);
  const spatialOnly = mapPopulations(final, baseline, finalTotals, baselineTotals, method);
  const isUsable = (counts: Float32Array) =>
    Number(counts.every(value => Number.isFinite(value) && value >= 0));
  return {
    compositionOnly,
    spatialOnly,
    validity: Uint32Array.of(isUsable(compositionOnly), isUsable(spatialOnly))
  };
}

/** CPU generation on the same logical population and validity ports as the GPU operation. */
export class CPUSegregationCounterfactualOperation extends CPUAnalysisOperation {
  constructor(props: SegregationCounterfactualOperationProps) {
    const {id = 'segregation-counterfactual', baseline, final, unitCount, method, output} = props;
    validateCapacity(id, 'unitCount', unitCount, 1);
    validateSegregationCounterfactualMethod(id, method);
    validateRequirement(
      id,
      output != null,
      'output must contain the population and validity names'
    );
    const inputs = {baseline, final};
    const {compositionOnly, spatialOnly, validity} = output;
    validateOperationGraphNames(id, inputs, {compositionOnly, spatialOnly, validity});
    super({
      id,
      inputs,
      outputs: {
        [compositionOnly]: {type: 'vector', format: 'float32x2', length: unitCount},
        [spatialOnly]: {type: 'vector', format: 'float32x2', length: unitCount},
        [validity]: {type: 'vector', format: 'uint32', length: 2}
      },
      execute({inputs: resolved}) {
        const baselineCounts = getCPUOperationFloat32Rows(id, resolved, 'baseline', 'float32x2');
        const finalCounts = getCPUOperationFloat32Rows(id, resolved, 'final', 'float32x2');
        validateViewLength(id, 'baseline counts', baselineCounts, 2 * unitCount);
        validateViewLength(id, 'final counts', finalCounts, 2 * unitCount);
        const result = computeSegregationCounterfactualOnCPU({
          baseline: baselineCounts,
          final: finalCounts,
          method
        });
        return {
          [compositionOnly]: result.compositionOnly,
          [spatialOnly]: result.spatialOnly,
          [validity]: result.validity
        };
      }
    });
  }
}
