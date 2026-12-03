// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PhiloxStream} from '../../../src/analysis-core/kernels/permutation-random';
import type {
  GPUSensitivityDesign,
  GPUSensitivityMorrisDesign,
  GPUSensitivitySaltelliDesign,
  GPUSensitivitySeed
} from '../../../src/dataframe-analysis/sensitivity-indices/index';
import {
  SENSITIVITY_BOOTSTRAP_COUNTER_OFFSET,
  SENSITIVITY_RANDOM_PURPOSE
} from '../../../src/dataframe-analysis/sensitivity-indices/sensitivity-indices-parameters';

export function evaluateDesign(
  design: GPUSensitivityDesign,
  columnCount: number,
  evaluate: (parameters: Float64Array, column: number) => number
): Float64Array {
  const {sampleCount, parameterCount, values} = design;
  return Float64Array.from({length: sampleCount * columnCount}, (_, index) => {
    const sampleIndex = Math.floor(index / columnCount);
    const offset = sampleIndex * parameterCount;
    return evaluate(values.subarray(offset, offset + parameterCount), index % columnCount);
  });
}

export function evaluateIshigami(parameters: Float64Array): number {
  const [first, second, third] = parameters;
  return Math.sin(first) * (1 + 0.1 * third ** 4) + 7 * Math.sin(second) ** 2;
}

function mean(values: ArrayLike<number>): number {
  let sum = 0;
  for (let index = 0; index < values.length; index++) sum += values[index];
  return sum / values.length;
}

function squaredDeviations(values: number[], center: number): number {
  return values.reduce((sum, value) => sum + (value - center) ** 2, 0);
}

function sampleStandardDeviation(values: number[]): number {
  return Math.sqrt(squaredDeviations(values, mean(values)) / (values.length - 1));
}

export function getReferenceBootstrapRows(
  baseSampleCount: number,
  resampleCount: number,
  seed: GPUSensitivitySeed
): number[][] {
  return Array.from({length: resampleCount}, (_, replicate) =>
    Array.from({length: baseSampleCount}, (_, row) => {
      const random = new PhiloxStream(
        seed,
        row,
        SENSITIVITY_BOOTSTRAP_COUNTER_OFFSET + replicate,
        SENSITIVITY_RANDOM_PURPOSE
      );
      return random.nextBelow(baseSampleCount);
    })
  );
}

type SobolReferenceShape = Pick<
  GPUSensitivitySaltelliDesign,
  'baseSampleCount' | 'parameterCount' | 'sampleCount'
>;

export function referenceSobol(
  design: SobolReferenceShape,
  modelOutputs: Float32Array | Float64Array,
  columnCount: number,
  resampleCount: number,
  seed: GPUSensitivitySeed
) {
  return referenceSobolWithRows(
    design,
    modelOutputs,
    columnCount,
    getReferenceBootstrapRows(design.baseSampleCount, resampleCount, seed)
  );
}

/**
 * Float64, direct two-pass implementation of SALib v1.6.0's Sobol formulas. The reference
 * normalizes the full column and computes pooled variance independently of the GPU's moment tree.
 */
export function referenceSobolWithRows(
  design: SobolReferenceShape,
  modelOutputs: Float32Array | Float64Array,
  columnCount: number,
  resampleRows: readonly (readonly number[])[]
) {
  const {parameterCount, sampleCount, baseSampleCount} = design;
  const baseRows = Array.from({length: baseSampleCount}, (_, row) => row);
  const result = {
    firstOrder: Array<number>(parameterCount * columnCount),
    totalOrder: Array<number>(parameterCount * columnCount),
    firstOrderConfidence: Array<number>(parameterCount * columnCount),
    totalOrderConfidence: Array<number>(parameterCount * columnCount),
    validity: Array<number>(parameterCount * columnCount),
    confidenceValidity: Array<number>(parameterCount * columnCount)
  };
  for (let column = 0; column < columnCount; column++) {
    const output = Array.from(
      {length: sampleCount},
      (_, row) => modelOutputs[row * columnCount + column]
    );
    const center = mean(output);
    const outputDeviation = Math.sqrt(squaredDeviations(output, center) / output.length);
    const normalized = output.map(value => (value - center) / outputDeviation);
    for (let parameter = 0; parameter < parameterCount; parameter++) {
      const rowWidth = parameterCount + 2;
      const estimate = (rows: readonly number[]) => {
        if (!Number.isFinite(outputDeviation) || outputDeviation === 0) {
          return {first: NaN, total: NaN};
        }
        const first = rows.map(row => normalized[row * rowWidth]);
        const second = rows.map(row => normalized[row * rowWidth + rowWidth - 1]);
        const hybrid = rows.map(row => normalized[row * rowWidth + parameter + 1]);
        const pooled = first.concat(second);
        const variance = squaredDeviations(pooled, mean(pooled)) / pooled.length;
        if (variance <= Number.EPSILON) return {first: 0, total: 0};
        return {
          first:
            mean(second.map((value, index) => value * (hybrid[index] - first[index]))) / variance,
          total: mean(first.map((value, index) => (value - hybrid[index]) ** 2 / 2)) / variance
        };
      };
      const {first, total} = estimate(baseRows);
      const index = parameter * columnCount + column;
      const valid = Number.isFinite(first) && Number.isFinite(total);
      result.firstOrder[index] = valid ? first : NaN;
      result.totalOrder[index] = valid ? total : NaN;
      result.validity[index] = Number(valid);

      const resamples = resampleRows.map(estimate);
      const firstHalfWidth =
        1.959963984540054 * sampleStandardDeviation(resamples.map(values => values.first));
      const totalHalfWidth =
        1.959963984540054 * sampleStandardDeviation(resamples.map(values => values.total));
      const confidenceValid =
        valid &&
        resamples.length >= 2 &&
        Number.isFinite(firstHalfWidth) &&
        Number.isFinite(totalHalfWidth);
      result.firstOrderConfidence[index] = confidenceValid ? firstHalfWidth : NaN;
      result.totalOrderConfidence[index] = confidenceValid ? totalHalfWidth : NaN;
      result.confidenceValidity[index] = Number(confidenceValid);
    }
  }
  return result;
}

/** Float64 Morris reference. Finds changed parameters from the design itself, ignoring step codes. */
export function referenceMorris(
  design: GPUSensitivityMorrisDesign,
  modelOutputs: Float32Array | Float64Array,
  columnCount: number
) {
  const {parameterCount, trajectoryCount, values, delta} = design;
  const resultCount = parameterCount * columnCount;
  const effects = Array.from({length: resultCount}, () => [] as number[]);
  for (let trajectory = 0; trajectory < trajectoryCount; trajectory++) {
    for (let step = 1; step <= parameterCount; step++) {
      const after = trajectory * (parameterCount + 1) + step;
      const before = after - 1;
      for (let parameter = 0; parameter < parameterCount; parameter++) {
        const difference =
          values[after * parameterCount + parameter] - values[before * parameterCount + parameter];
        if (difference === 0) continue;
        for (let column = 0; column < columnCount; column++) {
          const change =
            modelOutputs[after * columnCount + column] -
            modelOutputs[before * columnCount + column];
          effects[parameter * columnCount + column].push((Math.sign(difference) * change) / delta);
        }
      }
    }
  }
  return {
    mu: effects.map(mean),
    muStar: effects.map(values => mean(values.map(Math.abs))),
    sigma: effects.map(sampleStandardDeviation),
    validity: effects.map(values =>
      Number(values.length === trajectoryCount && values.every(Number.isFinite))
    )
  };
}
