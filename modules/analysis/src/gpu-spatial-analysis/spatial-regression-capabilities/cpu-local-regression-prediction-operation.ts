// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  getGPUSphereRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {getCPUTrajectoryDistance} from '../../analysis-core/operations/cpu-trajectory-distance';
import {fitCPURegressionWithQR} from '../spatial-regression/cpu-regression-linear-algebra';
import {
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_ADAPTIVE_BANDWIDTH_FACTOR,
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_NEIGHBOR_COUNT,
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_PREDICTOR_COUNT,
  GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_PARAMETER_HEADER_LENGTH,
  type GPUGeographicallyWeightedRegressionKernel
} from '../spatial-regression/geographically-weighted-regression-parameters';
import {GPU_LOCAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT} from '../spatial-regression/gpu-generalized-geographically-weighted-regression';
import {GPU_GTWR_MAXIMUM_PREDICTOR_COUNT} from '../spatial-regression/gpu-geographically-temporally-weighted-regression';
import {
  GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT,
  GTWR_ADAPTIVE_BANDWIDTH_FACTOR
} from '../spatial-regression/gtwr-bandwidth-search';
import {validateGWRPositiveShaderFloat} from '../spatial-regression/gwr-scalability-utils';
import {
  captureLocalPredictionOperation,
  GPULocalRegressionPredictionOperation,
  type LocalRegressionPredictionOperationProps
} from './gpu-local-regression-prediction-operation';
import {
  captureGTWRPredictionOptions,
  GTWR_PREDICTION_PARAMETER_LENGTH,
  GTWR_PREDICTION_SPATIAL_SUPPORT,
  type GTWRPredictionOptions
} from './local-regression-prediction-parameters';

export type CPULocalRegressionPredictionInput = {
  positions: Float32Array;
  predictors: Float32Array;
  queryPositions: Float32Array;
  queryPredictors: Float32Array;
  model:
    | {
        kind: 'gwr';
        response: Float32Array;
        mask?: Uint32Array;
        parameters: Float32Array;
        selectedBandwidth: Float32Array;
        maximumNeighborCount?: number;
      }
    | (GTWRPredictionOptions & {
        kind: 'gtwr';
        response: Float32Array;
        mask?: Uint32Array;
        times: Float32Array;
        queryTimes: Float32Array;
        parameters: Float32Array;
      })
    | {
        kind: 'mgwr';
        kernel?: GPUGeographicallyWeightedRegressionKernel;
        selectedBandwidths: Float32Array;
        partialResponses: Float32Array;
        codes: Uint32Array;
      };
};

export type CPULocalRegressionPredictionOptions = Pick<
  LocalRegressionPredictionOperationProps,
  'id' | 'predictorCount' | 'gaussianCutoff' | 'spatialContext'
>;

export type CPULocalRegressionPredictionResult = {
  predictions: Float32Array;
  validity: Uint32Array;
  approximation: Uint32Array;
  iterationLimitReached: Uint32Array;
};

/**
 * What differs from the GPU contributor:
 * - Distances, weights, and accumulators use float64. Relative GTWR weights can stay positive
 *   after float32 underflows, and rounded distances can differ at support boundaries.
 * - GTWR centers its predictors at the first maximum-weight row. Predictor differences below
 *   the working precision of that subtraction can be lost in either form.
 * - The GWR and GTWR solves use weighted QR. A poorly conditioned design refused by the
 *   float32 GPU pivot threshold can remain usable.
 * - Dense dispatch row and pair caps are absent. Model predictor and adaptive-neighbor limits
 *   and the coordinate and cutoff ranges are shared. Status outputs use the same layouts.
 */
export function computeLocalRegressionPredictionOnCPU(
  input: CPULocalRegressionPredictionInput,
  options: CPULocalRegressionPredictionOptions
): CPULocalRegressionPredictionResult {
  const id = options.id ?? 'local-regression-prediction';
  const {model} = input;
  const {predictorCount, gaussianCutoff} = options;
  const isMultiscale = model.kind === 'mgwr';
  const isSpatiotemporal = model.kind === 'gtwr';
  if (isSpatiotemporal) captureGTWRPredictionOptions(id, model);
  const coefficientCount = predictorCount + 1;
  validateCapacity(
    id,
    'predictorCount',
    predictorCount,
    1,
    isMultiscale
      ? GPU_LOCAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT
      : isSpatiotemporal
        ? GPU_GTWR_MAXIMUM_PREDICTOR_COUNT
        : GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_PREDICTOR_COUNT
  );
  const trainingRowCount = input.positions.length / 2;
  const queryRowCount = input.queryPositions.length / 2;
  validateCapacity(id, 'positions.length / 2', trainingRowCount);
  validateCapacity(id, 'queryPositions.length / 2', queryRowCount);
  validateViewLength(id, 'predictors', input.predictors, trainingRowCount * predictorCount);
  validateViewLength(id, 'queryPredictors', input.queryPredictors, queryRowCount * predictorCount);
  const context = resolveGPUSpatialContext(
    id,
    options.spatialContext,
    isSpatiotemporal
      ? GTWR_PREDICTION_SPATIAL_SUPPORT
      : {...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT, measure: 'distance'}
  );
  const radius = context.metric === 'great-circle' ? getGPUSphereRadius(context) : undefined;
  if (radius !== undefined)
    validateGWRPositiveShaderFloat(id, 'spatialContext.sphereRadius', radius);
  if (gaussianCutoff !== undefined)
    validateGWRPositiveShaderFloat(id, 'gaussianCutoff', gaussianCutoff);
  const maximumNeighborCount = isSpatiotemporal
    ? GPU_GTWR_MAXIMUM_NEIGHBOR_COUNT
    : isMultiscale
      ? 0
      : (model.maximumNeighborCount ??
        GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_NEIGHBOR_COUNT);
  if (isMultiscale) {
    validateRequirement(
      id,
      model.kernel === undefined || model.kernel === 'gaussian' || model.kernel === 'bisquare',
      'model.kernel must be gaussian or bisquare'
    );
    validateViewLength(id, 'model.selectedBandwidths', model.selectedBandwidths, coefficientCount);
    validateViewLength(
      id,
      'model.partialResponses',
      model.partialResponses,
      trainingRowCount * coefficientCount
    );
    validateViewLength(id, 'model.codes', model.codes, trainingRowCount);
  } else {
    validateViewLength(id, 'model.response', model.response, trainingRowCount);
    if (model.mask !== undefined)
      validateViewLength(id, 'model.mask', model.mask, trainingRowCount);
    validateCapacity(
      id,
      'model.parameters.length',
      model.parameters.length,
      isSpatiotemporal
        ? GTWR_PREDICTION_PARAMETER_LENGTH
        : GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_PARAMETER_HEADER_LENGTH
    );
    if (isSpatiotemporal) {
      validateViewLength(id, 'model.times', model.times, trainingRowCount);
      validateViewLength(id, 'model.queryTimes', model.queryTimes, queryRowCount);
    } else {
      validateCapacity(id, 'model.selectedBandwidth.length', model.selectedBandwidth.length, 2);
      validateCapacity(
        id,
        'model.maximumNeighborCount',
        maximumNeighborCount,
        1,
        GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_MAXIMUM_NEIGHBOR_COUNT
      );
    }
  }
  const kernel = model.kind === 'gwr' ? model.parameters[0] : Number(model.kernel === 'bisquare');
  const mode =
    model.kind === 'gwr'
      ? model.parameters[1]
      : Number(model.kind === 'gtwr' && model.adaptive === true);
  const timeScale = isSpatiotemporal ? model.parameters[1] : 0;
  const result = {
    predictions: new Float32Array(queryRowCount).fill(NaN),
    validity: new Uint32Array(queryRowCount),
    approximation: Uint32Array.of(Number(gaussianCutoff !== undefined && kernel === 0)),
    iterationLimitReached: Uint32Array.of(Number(isMultiscale && model.codes.includes(3)))
  };
  if ((kernel !== 0 && kernel !== 1) || (mode !== 0 && mode !== 1)) return result;
  if (!Number.isFinite(timeScale) || timeScale < 0) return result;
  const timeMetricScale = Math.sqrt(timeScale);
  const positions = new Float64Array(input.positions.length + input.queryPositions.length);
  positions.set(input.positions);
  positions.set(input.queryPositions, input.positions.length);
  const includedRows: number[] = [];
  for (let row = 0; row < trainingRowCount; row++) {
    if (isMultiscale ? model.codes[row] === 1 : model.mask?.[row] === 0) continue;
    const valid =
      validPosition(positions, row, radius) && finiteRow(input.predictors, row, predictorCount);
    if (isMultiscale) {
      if (
        !valid ||
        (model.codes[row] !== 0 && model.codes[row] !== 3) ||
        !finiteRow(model.partialResponses, row, coefficientCount)
      )
        return result;
    } else if (
      !valid ||
      !Number.isFinite(model.response[row]) ||
      (isSpatiotemporal && !Number.isFinite(model.times[row]))
    ) {
      continue;
    }
    includedRows.push(row);
  }
  if (!includedRows.length) return result;
  const bandwidths = isMultiscale
    ? Array.from(model.selectedBandwidths)
    : [isSpatiotemporal ? model.parameters[0] : model.selectedBandwidth[1]];
  if (bandwidths.some(value => !(value > 0) || !Number.isFinite(value))) return result;
  for (let query = 0; query < queryRowCount; query++) {
    if (
      !validPosition(positions, trainingRowCount + query, radius) ||
      !finiteRow(input.queryPredictors, query, predictorCount) ||
      (isSpatiotemporal && !Number.isFinite(model.queryTimes[query]))
    )
      continue;
    const distances = includedRows.map(row => {
      const spatialDistance = getCPUTrajectoryDistance(
        positions,
        trainingRowCount + query,
        row,
        radius
      );
      return isSpatiotemporal
        ? Math.hypot(
            spatialDistance,
            timeMetricScale * (model.queryTimes[query] - model.times[row])
          )
        : spatialDistance;
    });
    const minimum = distances.reduce((nearest, distance) => Math.min(nearest, distance), Infinity);
    const weight = (distance: number, bandwidth: number, nearestDistance = minimum) => {
      if (kernel === 1) return distance < bandwidth ? (1 - (distance / bandwidth) ** 2) ** 2 : 0;
      if (gaussianCutoff !== undefined && distance > bandwidth * gaussianCutoff) return 0;
      if (distance === nearestDistance) return 1;
      return Math.exp(
        -0.5 *
          ((distance - nearestDistance) / bandwidth) *
          ((distance + nearestDistance) / bandwidth)
      );
    };
    let prediction = 0;
    if (isMultiscale) {
      for (let column = 0; column < coefficientCount; column++) {
        const designValue = (row: number) =>
          column === 0 ? 1 : input.predictors[row * predictorCount + column - 1];
        const nearestDistance = includedRows.reduce(
          (nearest, row, index) =>
            designValue(row) === 0 ? nearest : Math.min(nearest, distances[index]),
          Infinity
        );
        let numerator = 0;
        let denominator = 0;
        includedRows.forEach((row, index) => {
          const value = designValue(row);
          if (value === 0) return;
          const spatialWeight = weight(distances[index], bandwidths[column], nearestDistance);
          numerator +=
            spatialWeight * value * model.partialResponses[row * coefficientCount + column];
          denominator += spatialWeight * value * value;
        });
        const queryValue =
          column === 0 ? 1 : input.queryPredictors[query * predictorCount + column - 1];
        prediction += queryValue * (numerator / denominator);
      }
    } else {
      let bandwidth = bandwidths[0];
      if (mode === 1) {
        if (
          bandwidth > maximumNeighborCount ||
          (isSpatiotemporal ? bandwidth < 1 || !Number.isInteger(bandwidth) : bandwidth < 2)
        )
          continue;
        const sorted = distances.slice().sort((left, right) => left - right);
        bandwidth =
          sorted[Math.floor(bandwidth + 0.5) - 1] *
          (isSpatiotemporal
            ? GTWR_ADAPTIVE_BANDWIDTH_FACTOR
            : GPU_GEOGRAPHICALLY_WEIGHTED_REGRESSION_ADAPTIVE_BANDWIDTH_FACTOR);
        if (!(bandwidth > 0) || !Number.isFinite(bandwidth)) continue;
      }
      const neighborhood = includedRows
        .map((row, index) => ({row, weight: weight(distances[index], bandwidth)}))
        .filter(neighbor => neighbor.weight > 0);
      if (neighborhood.length < coefficientCount) continue;
      // The maximum-weight row is the nearest usable row for either kernel. A remote outlier
      // must not set the predictor origin just because it occurs first in the training data.
      const anchorOffset = isSpatiotemporal
        ? includedRows[distances.indexOf(minimum)] * predictorCount
        : 0;
      const predictorOrigin = (column: number) =>
        isSpatiotemporal ? input.predictors[anchorOffset + column] : 0;
      const trainingPredictor = (row: number, column: number) =>
        input.predictors[row * predictorCount + column] - predictorOrigin(column);
      const weightSum = neighborhood.reduce((sum, neighbor) => sum + neighbor.weight, 0);
      const predictorMeans = Array.from(
        {length: predictorCount},
        (_, column) =>
          neighborhood.reduce(
            (sum, neighbor) => sum + neighbor.weight * trainingPredictor(neighbor.row, column),
            0
          ) / weightSum
      );
      const responseMean =
        neighborhood.reduce(
          (sum, neighbor) => sum + neighbor.weight * model.response[neighbor.row],
          0
        ) / weightSum;
      const design = neighborhood.map(({row, weight: spatialWeight}) =>
        predictorMeans.map(
          (mean, column) => Math.sqrt(spatialWeight) * (trainingPredictor(row, column) - mean)
        )
      );
      const response = neighborhood.map(
        ({row, weight: spatialWeight}) =>
          Math.sqrt(spatialWeight) * (model.response[row] - responseMean)
      );
      const fit = fitCPURegressionWithQR(design, response);
      if (!fit) continue;
      const queryOffset = query * predictorCount;
      prediction = fit.estimate.reduce(
        (value, slope, column) =>
          value +
          slope *
            (input.queryPredictors[queryOffset + column] -
              predictorOrigin(column) -
              predictorMeans[column]),
        responseMean
      );
    }
    const rounded = Math.fround(prediction);
    if (Number.isFinite(rounded)) {
      result.predictions[query] = rounded;
      result.validity[query] = 1;
    }
  }
  return result;
}

function finiteRow(values: Float32Array, row: number, width: number): boolean {
  for (let column = 0; column < width; column++) {
    if (!Number.isFinite(values[row * width + column])) return false;
  }
  return true;
}

function validPosition(positions: Float64Array, row: number, radius: number | undefined): boolean {
  const latitude = positions[2 * row + 1];
  return (
    Number.isFinite(positions[2 * row]) &&
    Number.isFinite(latitude) &&
    (radius === undefined || Math.abs(latitude) <= 90)
  );
}

/** Float64 CPU substitute for the named GPU predictor. */
export class CPULocalRegressionPredictionOperation extends CPUAnalysisOperation {
  constructor(input: LocalRegressionPredictionOperationProps) {
    const props = captureLocalPredictionOperation(input);
    const {id, model} = props;
    const operation = new GPULocalRegressionPredictionOperation(props);
    super({
      id,
      inputs: operation.inputs,
      outputs: getContributorOutputDeclarations(operation.outputs),
      execute({inputs}) {
        const floatRows = (port: string, format: 'float32' | 'float32x2' = 'float32') =>
          getCPUOperationFloat32Rows(id, inputs, port, format);
        const uintRows = (port: string) => getCPUOperationUint32Rows(id, inputs, port);
        const positions = floatRows('positions', 'float32x2');
        const queryPositions = floatRows('queryPositions', 'float32x2');
        validateViewLength(
          id,
          'positions packed components',
          positions,
          2 * props.trainingRowCount
        );
        validateViewLength(
          id,
          'queryPositions packed components',
          queryPositions,
          2 * props.queryRowCount
        );
        const result = computeLocalRegressionPredictionOnCPU(
          {
            positions,
            predictors: floatRows('predictors'),
            queryPositions,
            queryPredictors: floatRows('queryPredictors'),
            model:
              model.kind === 'mgwr'
                ? {
                    kind: model.kind,
                    kernel: model.kernel,
                    selectedBandwidths: floatRows('selectedBandwidths'),
                    partialResponses: floatRows('partialResponses'),
                    codes: uintRows('codes')
                  }
                : {
                    ...(model.kind === 'gtwr'
                      ? {
                          kind: model.kind,
                          times: floatRows('times'),
                          queryTimes: floatRows('queryTimes'),
                          temporalContext: model.temporalContext,
                          adaptive: model.adaptive,
                          kernel: model.kernel
                        }
                      : {
                          kind: model.kind,
                          maximumNeighborCount: model.maximumNeighborCount,
                          selectedBandwidth: floatRows('selectedBandwidth')
                        }),
                    response: floatRows('response'),
                    mask: model.mask !== undefined ? uintRows('mask') : undefined,
                    parameters: floatRows('parameters')
                  }
          },
          props
        );
        return Object.fromEntries(
          Object.entries(operation.outputs).map(([port, output]) => [
            output.value,
            result[port as keyof CPULocalRegressionPredictionResult]
          ])
        );
      }
    });
  }
}
