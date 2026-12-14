// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  evaluateVariogramModel,
  type VariogramModelType
} from '@luma-contributors/analysis/dataframe-analysis';
import {greatCircleDistance, type Coordinate} from '../../../map/projection';
import {fitPointVariogram, validateInterpolationGrid} from '../points-interpolation';
import {yieldPointWork, type Observation} from '../points-grid';
import type {ToolImplementation} from '../types';
import {
  createQueryCenters,
  getInterpolationMetadata,
  getQueryBatchSize,
  prepareInterpolation,
  publishInterpolation
} from './cp-1-interpolation';

const MAXIMUM_KRIGING_CANDIDATE_VISITS = 100_000_000;
const MAXIMUM_KRIGING_NEIGHBORS = 16;

type Neighbor = {sample: number; distance: number};
type Site = {point: Coordinate; distance: number; valueSum: number; count: number};
type Estimate = {value: number; variance: number} | undefined | 'unresolved';

function getNearest(
  observations: Observation[],
  center: Coordinate,
  excludedSample: number,
  radius: number,
  neighborCount: number
) {
  const nearest: Neighbor[] = [];
  for (let sample = 0; sample < observations.length; sample++) {
    if (sample === excludedSample) continue;
    const distance = Math.fround(greatCircleDistance(center, observations[sample].point));
    if (distance > radius) continue;
    // Iteration is in sample order, so an existing row wins a distance tie.
    let slot = nearest.length;
    if (slot === neighborCount && distance >= nearest[slot - 1].distance) continue;
    while (slot > 0 && distance < nearest[slot - 1].distance) slot--;
    nearest.splice(slot, 0, {sample, distance});
    if (nearest.length > neighborCount) nearest.pop();
  }
  const sites: Site[] = [];
  for (const {sample, distance} of nearest) {
    const {point, value} = observations[sample];
    const site = sites.find(
      ({point: position}) => position[0] === point[0] && position[1] === point[1]
    );
    if (site) {
      site.count++;
      site.valueSum += value;
    } else sites.push({point, distance, valueSum: value, count: 1});
  }
  return sites;
}

function solveSystem(
  system: Float64Array[],
  solution: Float64Array,
  pivotTolerance: number,
  pivotRatioTolerance: number
) {
  const size = solution.length;
  let smallestPivot = Infinity;
  let largestPivot = 0;
  for (let column = 0; column < size; column++) {
    let pivotRow = column;
    for (let row = column + 1; row < size; row++)
      if (Math.abs(system[row][column]) > Math.abs(system[pivotRow][column])) pivotRow = row;
    const pivotMagnitude = Math.abs(system[pivotRow][column]);
    if (!(pivotMagnitude > pivotTolerance)) return false;
    smallestPivot = Math.min(smallestPivot, pivotMagnitude);
    largestPivot = Math.max(largestPivot, pivotMagnitude);
    [system[pivotRow], system[column]] = [system[column], system[pivotRow]];
    [solution[pivotRow], solution[column]] = [solution[column], solution[pivotRow]];
    const pivot = system[column];
    for (let row = column + 1; row < size; row++) {
      const entries = system[row];
      const factor = entries[column] / pivot[column];
      for (let other = column + 1; other < size; other++) entries[other] -= factor * pivot[other];
      solution[row] -= factor * solution[column];
    }
  }
  if (smallestPivot < largestPivot * pivotRatioTolerance) return false;
  for (let row = size - 1; row >= 0; row--) {
    for (let column = row + 1; column < size; column++)
      solution[row] -= system[row][column] * solution[column];
    solution[row] /= system[row][row];
  }
  return true;
}

const krigingWithDiagnostics: ToolImplementation = {
  difference:
    'CPU evaluates great-circle distances and solves in float64. Borderline radius matches, closest-site ties, and ill-conditioned solves can round differently.',
  async run(input) {
    const prepared = prepareInterpolation(input);
    const {grid, observations, searchRadius, minimumNeighborCount} = prepared;
    validateInterpolationGrid(grid, true);
    const candidateVisits = observations.length * (grid.size + observations.length);
    if (candidateVisits > MAXIMUM_KRIGING_CANDIDATE_VISITS)
      throw new RangeError(
        `Kriging could visit ${candidateVisits.toLocaleString()} candidates, above the ` +
          `${MAXIMUM_KRIGING_CANDIDATE_VISITS.toLocaleString()} visit limit for the grid and ` +
          'leave-one-out validation. Filter the sample or use a coarser grid.'
      );
    const {values} = input;
    const neighborCount = Number(values['neighbors']);
    if (
      !Number.isInteger(neighborCount) ||
      neighborCount < 1 ||
      neighborCount > MAXIMUM_KRIGING_NEIGHBORS
    )
      throw new RangeError(`Kriging neighbors must be between 1 and ${MAXIMUM_KRIGING_NEIGHBORS}.`);
    const fitted = values['manual']
      ? {
          variogram: {
            model: values['model'] as VariogramModelType,
            range: Number(values['range']) * 1000,
            sill: Number(values['sill']),
            nugget: Number(values['nugget'])
          },
          note: 'Manual model'
        }
      : await fitPointVariogram(observations, input);
    const {
      getGPUKrigingParameterValues,
      KRIGING_NEGATIVE_VARIANCE_TOLERANCE,
      KRIGING_PIVOT_RATIO_TOLERANCE,
      KRIGING_RELATIVE_PIVOT_TOLERANCE
    } = await import('@luma-contributors/analysis/gpu-spatial-analysis');
    const parameters = getGPUKrigingParameterValues(
      {searchRadius, neighborCount, minimumNeighborCount, variogram: fitted.variogram},
      getInterpolationMetadata(grid)
    );
    const radius = parameters[4];
    const minimum = Math.max(1, parameters[10]);
    const model = {
      model: fitted.variogram.model,
      nugget: parameters[7],
      sill: parameters[8],
      range: parameters[9]
    };
    const totalSill = Math.fround(model.sill + model.nugget);
    const semivariance = (distance: number) => evaluateVariogramModel(model, distance) / totalSill;
    // Constrain the weights to sum to one by bordering the semivariance matrix with ones.
    function estimate(center: Coordinate, excludedSample = -1): Estimate {
      const sites = getNearest(observations, center, excludedSample, radius, neighborCount);
      const exact = sites.find(({point}) => point[0] === center[0] && point[1] === center[1]);
      if (exact) return {value: exact.valueSum / exact.count, variance: 0};
      const size = sites.length;
      if (size < minimum) return undefined;
      const system = Array.from({length: size + 1}, () => new Float64Array(size + 1));
      const targetGamma = sites.map(({distance}) => semivariance(distance));
      const solution = Float64Array.from([...targetGamma, 1]);
      for (let row = 0; row < size; row++) {
        for (let column = row + 1; column < size; column++) {
          const distance = greatCircleDistance(sites[row].point, sites[column].point);
          system[row][column] = system[column][row] = semivariance(distance);
        }
        system[row][size] = system[size][row] = 1;
      }
      if (
        !solveSystem(
          system,
          solution,
          KRIGING_RELATIVE_PIVOT_TOLERANCE,
          KRIGING_PIVOT_RATIO_TOLERANCE
        )
      )
        return 'unresolved';
      const baseline = sites[0].valueSum / sites[0].count;
      let adjustment = 0;
      let normalizedVariance = solution[size];
      for (const [index, {valueSum, count}] of sites.entries()) {
        adjustment += solution[index] * (valueSum / count - baseline);
        normalizedVariance += solution[index] * targetGamma[index];
      }
      if (
        !(normalizedVariance >= -KRIGING_NEGATIVE_VARIANCE_TOLERANCE) ||
        !Number.isFinite(adjustment)
      )
        return 'unresolved';
      return {value: baseline + adjustment, variance: Math.max(0, normalizedVariance) * totalSill};
    }

    const queryCenter = createQueryCenters(grid, parameters, false);
    const batchSize = getQueryBatchSize(observations.length);
    const predictions = new Float32Array(grid.size).fill(NaN);
    const variance = new Float32Array(grid.size).fill(NaN);
    let invalidCount = 0;
    let unresolvedCount = 0;
    for (let index = 0; index < grid.size; index++) {
      if (index % batchSize === 0)
        await yieldPointWork(input, 0.2 + (0.4 * index) / grid.size, 'Predicting surface');
      const prediction = estimate(queryCenter(index));
      if (prediction === undefined) invalidCount++;
      else if (prediction === 'unresolved') unresolvedCount++;
      else {
        predictions[index] = prediction.value;
        variance[index] = prediction.variance;
      }
    }
    const heldOut = new Float32Array(observations.length).fill(NaN);
    const heldOutVariance = new Float32Array(observations.length).fill(NaN);
    for (let sample = 0; sample < observations.length; sample++) {
      if (sample % batchSize === 0)
        await yieldPointWork(
          input,
          0.6 + (0.4 * sample) / observations.length,
          'Checking held-out observations'
        );
      const prediction = estimate(observations[sample].point, sample);
      if (prediction && prediction !== 'unresolved') {
        heldOut[sample] = prediction.value;
        heldOutVariance[sample] = prediction.variance;
      }
    }
    const dataset = publishInterpolation(input, prepared, {
      predictions,
      fitted,
      variance,
      heldOut,
      heldOutVariance,
      invalidCount,
      unresolvedCount,
      candidateVisits
    });
    input.progress?.(1, 'Predicted surface and checked held-out observations');
    return dataset;
  }
};

export default krigingWithDiagnostics;
