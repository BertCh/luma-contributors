// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCPUOperation, gpuGraph} from '@luma.gl/graph/gpu-core';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {getWeightsPortKeys} from '../../spatial-weights/weights-construction-snapshot';
import {
  fitCPURegressionWithQR,
  getCPURegressionSingularValueRange
} from '../cpu-regression-linear-algebra';
import {
  getDynamicPanelOperationPorts,
  type DynamicPanelWeightStatus,
  type DynamicSpatialPanelRegressionOperationProps
} from './gpu-dynamic-spatial-panel-regression-operation';
import {
  DYNAMIC_PANEL_ID,
  DYNAMIC_PANEL_MINIMUM_PIVOT_RATIO,
  DYNAMIC_PANEL_STATUS,
  DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS,
  validateDynamicPanelOptions,
  type DynamicPanelOptions
} from './dynamic-panel-parameters';

export type CPUDynamicSpatialPanelRegressionInput = {
  response: Float32Array;
  predictors?: Float32Array;
  instruments: Float32Array;
  weights: {
    offsets: Uint32Array;
    neighbors: Uint32Array;
    weights: Float32Array;
    status?: DynamicPanelWeightStatus<number>;
  };
};

export type CPUDynamicSpatialPanelRegressionResult = {
  coefficients: Float32Array;
  rowCount: Uint32Array;
  code: Uint32Array;
  validity: Uint32Array;
};

function normalizePanelColumns(matrix: number[][]) {
  const norms = matrix[0].map((_, column) =>
    matrix.reduce((norm, row) => Math.hypot(norm, row[column]), 0)
  );
  return {
    norms,
    columns: matrix.map(row => row.map((value, column) => value / (norms[column] || 1)))
  };
}

/**
 * Preferred implementation for packed host arrays. Coefficients round to float32 on publication.
 *
 * What differs from the GPU contributor:
 * - The host uses float64 projection and tests the squared smallest singular value in the
 *   original unit-column scale. Borderline rank decisions may differ from GPU pivoted QR.
 * - Host arrays omit the GPU caps on magnitudes, rows, periods, edge slots and column counts.
 *   Identification and representable array and uint32 bounds still apply.
 */
export function computeDynamicSpatialPanelRegressionOnCPU(
  input: CPUDynamicSpatialPanelRegressionInput,
  options: DynamicPanelOptions,
  id = DYNAMIC_PANEL_ID
): CPUDynamicSpatialPanelRegressionResult {
  validateDynamicPanelOptions(id, options, false);
  const {periodCount, predictorCount, instrumentCount} = options;
  const {response, predictors, instruments, weights} = input;
  const {offsets, neighbors, weights: values, status: weightStatus} = weights;
  if (weightStatus) {
    const producerStatus: Readonly<Record<string, unknown>> = weightStatus;
    for (const field of getWeightsPortKeys(weightStatus)) {
      if (typeof field !== 'string' || field === 'constructor') continue;
      validateRequirement(
        id,
        DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS.some(name => name === field) ||
          producerStatus[field] === undefined,
        `weights.status.${field} must be omitted; supported fields: ${DYNAMIC_PANEL_WEIGHT_STATUS_FIELDS.join(', ')}`
      );
    }
  }
  validateCapacity(id, 'weights.offsets length', offsets.length, 2);
  validateViewLength(id, 'weights.weights', values, neighbors.length);
  const entityCount = offsets.length - 1;
  const levelRowCount = entityCount * periodCount;
  validateCapacity(id, 'entityCount * periodCount', levelRowCount);
  validateViewLength(id, 'response', response, levelRowCount);
  validateRequirement(id, Number.isSafeInteger(levelRowCount * instrumentCount),
    'instruments length must fit a safe integer');
  validateRequirement(id, Number.isSafeInteger(levelRowCount * predictorCount),
    'predictors length must fit a safe integer');
  validateViewLength(id, 'instruments', instruments, levelRowCount * instrumentCount);
  validateRequirement(id, Boolean(predictors) === (predictorCount > 0),
    'predictors must be supplied exactly when predictorCount is positive');
  if (predictors) validateViewLength(id, 'predictors', predictors, levelRowCount * predictorCount);

  const status = DYNAMIC_PANEL_STATUS;
  const coefficientCount = predictorCount + 2;
  const coefficients = new Float32Array(coefficientCount).fill(NaN);
  const result = (code: number, rowCount = 0): CPUDynamicSpatialPanelRegressionResult => ({
    coefficients, rowCount: Uint32Array.of(rowCount), code: Uint32Array.of(code),
    validity: Uint32Array.of(Number(code === status.OK))
  });

  const retained = offsets[entityCount];
  const {count, invalidCount, requiredCount} = weightStatus ?? {};
  if (
    weightStatus?.complete === 0 || weightStatus?.overflow || weightStatus?.candidateOverflow ||
    (count !== undefined && count !== retained) || invalidCount ||
    (requiredCount !== undefined && (requiredCount > retained || requiredCount > neighbors.length))
  ) return result(status.INPUT_INCOMPLETE);
  if (periodCount < 3) return result(status.INSUFFICIENT_PERIODS);
  if (offsets[0] !== 0 || retained > neighbors.length) return result(status.INVALID_INPUT);
  for (let entity = 0; entity < entityCount; entity++) {
    const begin = offsets[entity];
    const end = offsets[entity + 1];
    if (begin > end || end > retained) return result(status.INVALID_INPUT);
    for (let edge = begin; edge < end; edge++) {
      const neighbor = neighbors[edge];
      if (
        neighbor >= entityCount || neighbor === entity ||
        (edge > begin && neighbor <= neighbors[edge - 1]) ||
        !Number.isFinite(values[edge]) || values[edge] < 0
      ) return result(status.INVALID_INPUT);
    }
  }
  const equationCount = entityCount * (periodCount - 2);
  const dependent: number[] = [];
  const design: number[][] = [];
  const instrumentRows: number[][] = [];
  const difference = (row: number) => response[row] - response[row - entityCount];
  for (let row = 2 * entityCount; row < levelRowCount; row++) {
    const entity = row % entityCount;
    let spatialDifference = 0;
    for (let edge = offsets[entity]; edge < offsets[entity + 1]; edge++) {
      spatialDifference += values[edge] * difference(row - entity + neighbors[edge]);
    }
    const equation = [difference(row), difference(row - entityCount), spatialDifference];
    if (predictors) {
      for (let column = 0; column < predictorCount; column++) {
        equation.push(predictors[row * predictorCount + column] -
          predictors[(row - entityCount) * predictorCount + column]);
      }
    }
    const instrumentRow = instruments.subarray(row * instrumentCount, (row + 1) * instrumentCount);
    if (equation.some(value => !Number.isFinite(value)) ||
        instrumentRow.some(value => !Number.isFinite(value))) return result(status.INVALID_INPUT);
    dependent.push(equation[0]);
    design.push(equation.slice(1));
    instrumentRows.push(Array.from(instrumentRow));
  }
  if (equationCount < instrumentCount) return result(status.RANK_DEFICIENT_INSTRUMENTS, equationCount);
  const normalizedInstruments = normalizePanelColumns(instrumentRows).columns;
  const [instrumentMinimum] = getCPURegressionSingularValueRange(normalizedInstruments);
  if (!(instrumentMinimum ** 2 > DYNAMIC_PANEL_MINIMUM_PIVOT_RATIO)) {
    return result(status.RANK_DEFICIENT_INSTRUMENTS, equationCount);
  }
  const {columns: normalizedDesign, norms: designNorms} = normalizePanelColumns(design);
  const projectionWeights: number[][] = [];
  for (let column = 0; column < coefficientCount; column++) {
    const projection = fitCPURegressionWithQR(
      normalizedInstruments,
      normalizedDesign.map(row => row[column])
    );
    if (!projection) return result(status.NUMERICAL_FAILURE, equationCount);
    projectionWeights.push(projection.estimate);
  }
  const projected = normalizedInstruments.map(row =>
    projectionWeights.map(weights => row.reduce((sum, value, index) => sum + value * weights[index], 0))
  );
  const [designMinimum] = getCPURegressionSingularValueRange(projected);
  if (!(designMinimum ** 2 > DYNAMIC_PANEL_MINIMUM_PIVOT_RATIO)) {
    return result(status.UNDERIDENTIFIED, equationCount);
  }
  const fit = fitCPURegressionWithQR(projected, dependent);
  if (!fit) return result(status.NUMERICAL_FAILURE, equationCount);
  const estimate = fit.estimate.map((value, column) => value / designNorms[column]);
  if (estimate.some(value => !Number.isFinite(Math.fround(value)))) {
    return result(status.NUMERICAL_FAILURE, equationCount);
  }
  coefficients.set(estimate);
  return result(status.OK, equationCount);
}

/** Float64 CPU twin with the same graph ports as the GPU operation. */
export class CPUDynamicSpatialPanelRegressionOperation extends GPUCPUOperation {
  constructor(props: DynamicSpatialPanelRegressionOperationProps) {
    const {id, options, inputs, outputs, weightStatusNames} = getDynamicPanelOperationPorts(props, false);
    super({
      id,
      inputs,
      outputs: Object.fromEntries(Object.values(outputs).map(({value, format, length}) =>
        [value, gpuGraph.vector(format, {length})]
      )),
      execute({inputs: values}) {
        const readFloat = (name: string) => getCPUOperationFloat32Rows(id, values, name);
        const readUint = (name: string) => getCPUOperationUint32Rows(id, values, name);
        const result = computeDynamicSpatialPanelRegressionOnCPU({
          response: readFloat('response'),
          predictors: options.predictorCount > 0 ? readFloat('predictors') : undefined,
          instruments: readFloat('instruments'),
          weights: {
            offsets: readUint('offsets'),
            neighbors: readUint('neighbors'),
            weights: readFloat('weights'),
            status: Object.fromEntries(weightStatusNames.map(name => {
              const rows = readUint(name);
              validateViewLength(id, `weights.status.${name}`, rows, 1);
              return [name, rows[0]];
            }))
          }
        }, options, id);
        return {
          [outputs.coefficients.value]: result.coefficients,
          [outputs.rowCount.value]: result.rowCount,
          [outputs.code.value]: result.code,
          [outputs.validity.value]: result.validity
        };
      }
    });
  }
}
