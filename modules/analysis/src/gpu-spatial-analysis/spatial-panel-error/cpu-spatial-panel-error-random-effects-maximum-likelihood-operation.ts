// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCPUOperation, gpuGraph} from '@luma.gl/graph/gpu-core';
import {
  validateCapacity,
  validateRequirement,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  getPanelErrorRandomEffectsOperationPorts,
  PANEL_ERROR_WEIGHT_STATUS_FIELDS,
  type SpatialPanelErrorRandomEffectsMaximumLikelihoodOperationProps
} from './gpu-spatial-panel-error-random-effects-maximum-likelihood-operation';
import {
  GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS as STATUS,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY as SUMMARY,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH,
  PANEL_ERROR_RANDOM_EFFECTS_GRID_SIDE,
  PANEL_ERROR_RANDOM_EFFECTS_ID,
  PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_CENTERED_MAGNITUDE,
  validatePanelErrorRandomEffectsDimensions
} from './spatial-panel-error-random-effects-parameters';

export type CPUSpatialPanelErrorRandomEffectsInput = {
  predictors: Float32Array;
  response: Float32Array;
  parameters: Float32Array;
  offsets: Uint32Array;
  neighbors: Uint32Array;
  weights: Float32Array;
  weightStatus?: Partial<Record<(typeof PANEL_ERROR_WEIGHT_STATUS_FIELDS)[number], Uint32Array>>;
};

export type CPUSpatialPanelErrorRandomEffectsOptions = {
  id?: string;
  entityCount: number;
  periodCount: number;
  predictorCount: number;
  maximumIterations?: number;
  clusterAxis?: 'entity' | 'time';
};

export type CPUSpatialPanelErrorRandomEffectsResult = {
  coefficients: Float32Array;
  summary: Float32Array;
  residuals: Float32Array;
  covariance: Float32Array;
  covarianceValidity: Uint32Array;
  code: Uint32Array;
  converged: Uint32Array;
  approximation: Uint32Array;
  iterationCount: Uint32Array;
  iterationLimitReached: Uint32Array;
};

function factorPanelMatrix(matrix: Float64Array, size: number, minimumPivotRatio = 0) {
  const lower = new Float64Array(size ** 2);
  let logDeterminant = 0;
  for (let row = 0; row < size; row++) {
    for (let column = 0; column <= row; column++) {
      const matrixValue = matrix[row * size + column];
      let value = matrixValue;
      for (let previous = 0; previous < column; previous++) {
        value -= lower[row * size + previous] * lower[column * size + previous];
      }
      if (row === column) {
        if (!(value > 0) || !Number.isFinite(value) || value < minimumPivotRatio * matrixValue) {
          return undefined;
        }
        lower[row * size + row] = Math.sqrt(value);
        logDeterminant += Math.log(value);
      } else {
        lower[row * size + column] = value / lower[column * size + column];
      }
    }
  }
  return {lower, logDeterminant};
}

function solvePanelNormal(lower: Float64Array, rightHandSide: Float64Array): Float64Array {
  const size = rightHandSide.length;
  const solution = rightHandSide.slice();
  for (let row = 0; row < size; row++) {
    for (let previous = 0; previous < row; previous++) {
      solution[row] -= lower[row * size + previous] * solution[previous];
    }
    solution[row] /= lower[row * size + row];
  }
  for (let row = size - 1; row >= 0; row--) {
    for (let previous = row + 1; previous < size; previous++) {
      solution[row] -= lower[previous * size + row] * solution[previous];
    }
    solution[row] /= lower[row * size + row];
  }
  return solution;
}

function preparePanel(
  input: CPUSpatialPanelErrorRandomEffectsInput,
  rowCount: number,
  predictorCount: number
) {
  const columnCount = predictorCount + 2;
  const values = new Float64Array(rowCount * columnCount);
  const origins = new Float64Array(columnCount);
  for (let column = 0; column < columnCount; column++) {
    let minimum = Infinity;
    let maximum = -Infinity;
    for (let row = 0; row < rowCount; row++) {
      const value =
        column === 0
          ? 1
          : column === columnCount - 1
            ? input.response[row]
            : input.predictors[row * predictorCount + column - 1];
      if (!Number.isFinite(value)) return undefined;
      values[row * columnCount + column] = value;
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
    if (column === 0) continue;
    const origin = Math.fround(0.5 * minimum + 0.5 * maximum);
    if (
      Math.max(Math.abs(minimum - origin), Math.abs(maximum - origin)) >
      Math.fround(PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_CENTERED_MAGNITUDE)
    )
      return undefined;
    origins[column] = origin;
    for (let row = 0; row < rowCount; row++) {
      values[row * columnCount + column] -= origin;
    }
  }
  return {values, origins};
}

function preparePanelWeights(input: CPUSpatialPanelErrorRandomEffectsInput, entityCount: number) {
  const {offsets, weights, neighbors} = input;
  const edgeCount = offsets[entityCount];
  if (offsets[0] !== 0 || edgeCount > neighbors.length) return undefined;
  const dense = new Float64Array(entityCount ** 2);
  let weightScale = 0;
  for (let entity = 0; entity < entityCount; entity++) {
    const begin = offsets[entity];
    const end = offsets[entity + 1];
    if (end < begin || end > edgeCount || end - begin >= entityCount) return undefined;
    let rowSum = 0;
    let previous = -1;
    for (let slot = begin; slot < end; slot++) {
      const neighbor = neighbors[slot];
      const weight = weights[slot];
      if (
        neighbor >= entityCount ||
        neighbor === entity ||
        neighbor <= previous ||
        !Number.isFinite(weight) ||
        weight < 0
      )
        return undefined;
      dense[entity * entityCount + neighbor] = weight;
      rowSum += weight;
      previous = neighbor;
    }
    if (!Number.isFinite(Math.fround(rowSum))) return undefined;
    weightScale = Math.max(rowSum, weightScale);
  }
  if (weightScale > 0) {
    for (let slot = 0; slot < dense.length; slot++) dense[slot] /= weightScale;
  }
  return {dense, weightScale};
}

function fitPanelProfile(
  values: Float64Array,
  denseWeights: Float64Array,
  entityCount: number,
  periodCount: number,
  coefficientCount: number,
  scaledLambda: number,
  logRatio: number
) {
  const columnCount = coefficientCount + 1;
  const rowCount = entityCount * periodCount;
  const spatial = denseWeights.map(
    (weight, slot) =>
      Number(Math.floor(slot / entityCount) === slot % entityCount) - scaledLambda * weight
  );
  const spatialProduct = new Float64Array(spatial.length);
  const meanCovariance = new Float64Array(spatial.length);
  const meanScale = Math.expm1(logRatio);
  for (let row = 0; row < entityCount; row++) {
    for (let column = 0; column <= row; column++) {
      let product = 0;
      for (let index = 0; index < entityCount; index++) {
        product += spatial[row * entityCount + index] * spatial[column * entityCount + index];
      }
      spatialProduct[row * entityCount + column] = product;
      meanCovariance[row * entityCount + column] = Number(row === column) + meanScale * product;
    }
  }
  const spatialFactor = factorPanelMatrix(spatialProduct, entityCount);
  const meanFactor = factorPanelMatrix(meanCovariance, entityCount);
  if (!spatialFactor || !meanFactor) return undefined;
  const logDeterminant = meanFactor.logDeterminant - periodCount * spatialFactor.logDeterminant;
  const transformed = new Float64Array(values.length);
  const mean = new Float64Array(entityCount * columnCount);
  for (let period = 0; period < periodCount; period++) {
    for (let entity = 0; entity < entityCount; entity++) {
      const row = period * entityCount + entity;
      for (let column = 0; column < columnCount; column++) {
        let value = 0;
        for (let source = 0; source < entityCount; source++) {
          const sourceRow = period * entityCount + source;
          value +=
            spatial[entity * entityCount + source] * values[sourceRow * columnCount + column];
        }
        transformed[row * columnCount + column] = value;
        mean[entity * columnCount + column] += value / periodCount;
      }
    }
  }
  const whitenedMean = mean.slice();
  for (let entity = 0; entity < entityCount; entity++) {
    for (let column = 0; column < columnCount; column++) {
      const slot = entity * columnCount + column;
      for (let previous = 0; previous < entity; previous++) {
        whitenedMean[slot] -=
          meanFactor.lower[entity * entityCount + previous] *
          whitenedMean[previous * columnCount + column];
      }
      whitenedMean[slot] /= meanFactor.lower[entity * entityCount + entity];
    }
  }
  const normal = new Float64Array(coefficientCount ** 2);
  const rightHandSide = new Float64Array(coefficientCount);
  let responseNorm = 0;
  for (let row = 0; row < rowCount; row++) {
    const start = row * columnCount;
    const meanStart = (row % entityCount) * columnCount;
    for (let column = 0; column < columnCount; column++) {
      transformed[start + column] += whitenedMean[meanStart + column] - mean[meanStart + column];
    }
    const response = transformed[start + coefficientCount];
    responseNorm += response ** 2;
    for (let first = 0; first < coefficientCount; first++) {
      const value = transformed[start + first];
      rightHandSide[first] += value * response;
      for (let second = 0; second <= first; second++) {
        normal[first * coefficientCount + second] += value * transformed[start + second];
      }
    }
  }
  const normalFactor = factorPanelMatrix(normal, coefficientCount, 1e-6);
  if (!normalFactor) return undefined;
  const coefficients = solvePanelNormal(normalFactor.lower, rightHandSide);
  const residuals = new Float64Array(rowCount);
  let residualSum = 0;
  for (let row = 0; row < rowCount; row++) {
    const start = row * columnCount;
    let residual = transformed[start + coefficientCount];
    for (let column = 0; column < coefficientCount; column++) {
      residual -= transformed[start + column] * coefficients[column];
    }
    residuals[row] = residual;
    residualSum += residual ** 2;
  }
  if (!(residualSum > 1e-12 * responseNorm) || !Number.isFinite(residualSum)) return undefined;
  const variance = residualSum / rowCount;
  const likelihood =
    -0.5 * (rowCount * (Math.log(2 * Math.PI) + 1 + Math.log(variance)) + logDeterminant);
  if (
    !Number.isFinite(likelihood) ||
    !(Math.fround(variance) > 0) ||
    !Number.isFinite(Math.fround(variance))
  )
    return undefined;
  return {coefficients, normalFactor, transformed, residuals, variance, likelihood};
}

function getPanelCovariance(
  fit: NonNullable<ReturnType<typeof fitPanelProfile>>,
  origins: Float64Array,
  entityCount: number,
  periodCount: number,
  axis: 'entity' | 'time'
) {
  const coefficientCount = fit.coefficients.length;
  const scores = Array.from(
    {length: axis === 'entity' ? entityCount : periodCount},
    () => new Float64Array(coefficientCount)
  );
  for (let row = 0; row < fit.residuals.length; row++) {
    const score = scores[axis === 'entity' ? row % entityCount : Math.floor(row / entityCount)];
    for (let column = 0; column < coefficientCount; column++) {
      score[column] += fit.transformed[row * (coefficientCount + 1) + column] * fit.residuals[row];
    }
  }
  const covariance = new Float64Array(coefficientCount ** 2);
  for (const score of scores) {
    const influence = solvePanelNormal(fit.normalFactor.lower, score);
    for (let column = 1; column < coefficientCount; column++) {
      influence[0] -= origins[column] * influence[column];
    }
    for (let first = 0; first < coefficientCount; first++) {
      for (let second = 0; second < coefficientCount; second++) {
        covariance[first * coefficientCount + second] += influence[first] * influence[second];
      }
    }
  }
  return Float32Array.from(covariance);
}

/**
 * Float64 fit with the same bounded, period-major search and publication contract.
 *
 * What differs from the GPU contributor:
 * - Float64 profile arithmetic can select a different grid point or resolve finer objective ties.
 * - Conditioning and failures next to numerical or representability limits can differ.
 * - A caller supplies typed arrays. Invalid array lengths throw named errors.
 */
export function computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU(
  input: CPUSpatialPanelErrorRandomEffectsInput,
  options: CPUSpatialPanelErrorRandomEffectsOptions
): CPUSpatialPanelErrorRandomEffectsResult {
  const {entityCount, periodCount, predictorCount, clusterAxis} = options;
  const id = options.id ?? PANEL_ERROR_RANDOM_EFFECTS_ID;
  const maximumIterations = options.maximumIterations ?? 5;
  validatePanelErrorRandomEffectsDimensions(
    id,
    entityCount,
    periodCount,
    predictorCount,
    maximumIterations
  );
  validateRequirement(
    id,
    clusterAxis === undefined || clusterAxis === 'entity' || clusterAxis === 'time',
    "clusterAxis must be 'entity' or 'time'"
  );
  const rowCount = entityCount * periodCount;
  const coefficientCount = predictorCount + 1;
  validateViewLength(id, 'offsets', input.offsets, entityCount + 1);
  validateCapacity(id, 'neighbors length', input.neighbors.length);
  validateViewLength(id, 'weights', input.weights, input.neighbors.length);
  validateViewLength(id, 'predictors', input.predictors, rowCount * predictorCount);
  validateViewLength(id, 'response', input.response, rowCount);
  validateViewLength(
    id,
    'parameters',
    input.parameters,
    GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH
  );
  if (input.weightStatus) {
    validateStatusFields(
      id,
      input.weightStatus,
      PANEL_ERROR_WEIGHT_STATUS_FIELDS,
      name => `weights.status.${String(name)} is not a supported status field`
    );
  }
  for (const [name, view] of Object.entries(input.weightStatus ?? {})) {
    if (view !== undefined) validateViewLength(id, `weights.status.${name}`, view, 1);
  }

  const result: CPUSpatialPanelErrorRandomEffectsResult = {
    coefficients: new Float32Array(coefficientCount).fill(NaN),
    summary: new Float32Array(GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH).fill(NaN),
    residuals: new Float32Array(rowCount).fill(NaN),
    covariance: new Float32Array(coefficientCount ** 2).fill(NaN),
    covarianceValidity: new Uint32Array(1),
    code: Uint32Array.of(STATUS.INVALID_INPUT),
    converged: new Uint32Array(1),
    approximation: new Uint32Array(1),
    iterationCount: new Uint32Array(1),
    iterationLimitReached: new Uint32Array(1)
  };
  const weightStatus = input.weightStatus;
  const required = weightStatus?.requiredCount?.[0] ?? 0;
  if (
    (weightStatus?.complete && weightStatus.complete[0] === 0) ||
    weightStatus?.overflow?.[0] ||
    weightStatus?.candidateOverflow?.[0] ||
    required > input.offsets[entityCount] ||
    required > input.neighbors.length ||
    (weightStatus?.count && required > weightStatus.count[0])
  ) {
    result.code[0] = STATUS.INCOMPLETE_WEIGHTS;
    return result;
  }
  const [requestedLambdaBound, ratioBound, tolerance] = input.parameters;
  if (
    !(requestedLambdaBound >= 0 && requestedLambdaBound <= Math.fround(0.95)) ||
    !(ratioBound >= 0 && ratioBound <= 64) ||
    !(tolerance >= Math.fround(1e-6) && tolerance <= 1)
  )
    return result;
  const weights = preparePanelWeights(input, entityCount);
  if (!weights) return result;
  const {dense, weightScale} = weights;
  const divisor = weightScale || 1;
  const lambdaBound = weightScale ? requestedLambdaBound : 0;
  if (!Number.isFinite(Math.fround(lambdaBound / divisor))) return result;
  result.code[0] = STATUS.NUMERICAL_FAILURE;
  const panel = preparePanel(input, rowCount, predictorCount);
  if (!panel) {
    result.iterationCount[0] = 1;
    return result;
  }

  const logRatioBound = Math.log1p(periodCount * ratioBound);
  let lambdaLow = -lambdaBound;
  let lambdaHigh = lambdaBound;
  let ratioLow = 0;
  let ratioHigh = logRatioBound;
  let bestLambda = 0;
  let bestLogRatio = 0;
  let best: ReturnType<typeof fitPanelProfile>;
  let converged = false;
  const intervals = PANEL_ERROR_RANDOM_EFFECTS_GRID_SIDE - 1;
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    result.iterationCount[0]++;
    const lambdaSpacing = (lambdaHigh - lambdaLow) / intervals;
    const ratioSpacing = (ratioHigh - ratioLow) / intervals;
    for (let ratioSlot = 0; ratioSlot <= intervals; ratioSlot++) {
      const logRatio = ratioSlot === intervals ? ratioHigh : ratioLow + ratioSlot * ratioSpacing;
      for (let lambdaSlot = 0; lambdaSlot <= intervals; lambdaSlot++) {
        const scaledLambda =
          lambdaSlot === intervals ? lambdaHigh : lambdaLow + lambdaSlot * lambdaSpacing;
        const fit = fitPanelProfile(
          panel.values,
          dense,
          entityCount,
          periodCount,
          coefficientCount,
          scaledLambda,
          logRatio
        );
        const betterTie =
          logRatio < bestLogRatio ||
          (logRatio === bestLogRatio && Math.abs(scaledLambda) < Math.abs(bestLambda));
        if (
          fit &&
          (!best ||
            fit.likelihood > best.likelihood ||
            (fit.likelihood === best.likelihood && betterTie))
        ) {
          best = fit;
          bestLambda = scaledLambda;
          bestLogRatio = logRatio;
        }
      }
    }
    if (!best) return result;
    converged = Math.max(lambdaSpacing, ratioSpacing) <= tolerance;
    if (converged) break;
    lambdaLow = Math.max(-lambdaBound, bestLambda - lambdaSpacing);
    lambdaHigh = Math.min(lambdaBound, bestLambda + lambdaSpacing);
    ratioLow = Math.max(0, bestLogRatio - ratioSpacing);
    ratioHigh = Math.min(logRatioBound, bestLogRatio + ratioSpacing);
  }
  if (!best) return result;
  let intercept = best.coefficients[0];
  for (let column = 1; column < coefficientCount; column++) {
    intercept -= panel.origins[column] * best.coefficients[column];
  }
  intercept += panel.origins[coefficientCount];
  const lambda = bestLambda / divisor;
  const ratio = Math.min(ratioBound, Math.expm1(bestLogRatio) / periodCount);
  const randomVariance = ratio * best.variance;
  if (
    ![intercept, lambda, randomVariance, ...best.coefficients].every(value =>
      Number.isFinite(Math.fround(value))
    )
  ) {
    return result;
  }
  result.coefficients.set(best.coefficients);
  result.coefficients[0] = intercept;
  result.summary[SUMMARY.lambda] = lambda;
  result.summary[SUMMARY.varianceRatio] = ratio;
  result.summary[SUMMARY.innovationVariance] = best.variance;
  result.summary[SUMMARY.randomEffectVariance] = randomVariance;
  result.summary[SUMMARY.logLikelihood] = best.likelihood;
  result.summary[SUMMARY.boundary] =
    Number(lambdaBound > 0 && Math.abs(bestLambda) === lambdaBound) |
    (bestLogRatio === 0 ? 2 : 0) |
    (logRatioBound > 0 && bestLogRatio === logRatioBound ? 4 : 0);
  for (let row = 0; row < rowCount; row++) {
    const start = row * (coefficientCount + 1);
    let residual = panel.values[start + coefficientCount] - best.coefficients[0];
    for (let column = 1; column < coefficientCount; column++) {
      residual -= panel.values[start + column] * best.coefficients[column];
    }
    result.residuals[row] = residual;
  }
  if (clusterAxis) {
    const covariance = getPanelCovariance(
      best,
      panel.origins,
      entityCount,
      periodCount,
      clusterAxis
    );
    if (covariance.every(Number.isFinite)) {
      result.covariance.set(covariance);
      result.covarianceValidity[0] = 1;
    }
  }
  result.code[0] = STATUS.OK;
  result.approximation[0] = 1;
  result.converged[0] = Number(converged);
  result.iterationLimitReached[0] = Number(!converged);
  return result;
}

/** Preferred float64 execution for CPU-resident panels, with the GPU operation's named ports. */
export class CPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOperation extends GPUCPUOperation {
  constructor(props: SpatialPanelErrorRandomEffectsMaximumLikelihoodOperationProps) {
    const ports = getPanelErrorRandomEffectsOperationPorts(props);
    const {id} = ports;
    super({
      id,
      inputs: ports.inputs,
      outputs: Object.fromEntries(
        Object.values(ports.outputs).map(descriptor => [
          descriptor.value,
          gpuGraph.vector(descriptor.format, {length: descriptor.length})
        ])
      ),
      execute({inputs}) {
        const result = computeSpatialPanelErrorRandomEffectsMaximumLikelihoodOnCPU(
          {
            predictors: getCPUOperationFloat32Rows(id, inputs, 'predictors'),
            response: getCPUOperationFloat32Rows(id, inputs, 'response'),
            parameters: getCPUOperationFloat32Rows(id, inputs, 'parameters'),
            offsets: getCPUOperationUint32Rows(id, inputs, 'offsets'),
            neighbors: getCPUOperationUint32Rows(id, inputs, 'neighbors'),
            weights: getCPUOperationFloat32Rows(id, inputs, 'weights'),
            weightStatus: Object.fromEntries(
              ports.statusFields.map(field => [field, getCPUOperationUint32Rows(id, inputs, field)])
            )
          },
          ports
        );
        return Object.fromEntries(
          Object.entries(ports.outputs).map(([field, descriptor]) => [
            descriptor.value,
            result[field as keyof CPUSpatialPanelErrorRandomEffectsResult]
          ])
        );
      }
    });
  }
}
