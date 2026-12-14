// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../../analysis-core/operations/contributor-output-declarations';
import {solveCPUEquilibratedSystem} from '../../../analysis-core/kernels/cpu-equilibrated-solve';
import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {validateOperationGraphNames} from '../../../analysis-core/operations/gpu-contributor-operation';
import {resolveSurveyVarianceSpatialContext} from './gpu-spatial-sample-local-variance';
import {
  getLocalVarianceOperationPorts,
  snapshotLocalVarianceOperation,
  type SpatialSampleLocalVarianceOperationProps
} from './gpu-spatial-sample-local-variance-operation';
import {LOCAL_VARIANCE_NEGATIVE_TOLERANCE} from './survey-variance-nodes';

const MINIMUM_NORMAL_PROBABILITY = 2 ** -126;
const MAXIMUM_WEIGHTED_RESPONSE = (2 - 2 ** -23) * 2 ** 127;

export type CPUSpatialSampleLocalVarianceResult = {
  variance: Float32Array;
  validity: Uint32Array;
  status: {invalidCount: Uint32Array};
};

/**
 * Computes the finite-stratum local estimate for the Horvitz–Thompson total.
 * Validity describes the local calculation on this draw. It gives no guarantee of
 * unbiasedness or agreement with design variance for response-dependent samples.
 *
 * What differs from the GPU contributor:
 * - The dense system, distance ordering, and response contrasts use float64. Nearly tied distances
 *   and estimates at the numerical validity threshold can differ. Output variance rounds once,
 *   and the CPU preserves subnormal estimates that the GPU can round to zero.
 * - The GPU's 32-site bitmask and private-memory cap does not apply. The dense solve still has cubic cost.
 */
export function computeSpatialSampleLocalVarianceOnCPU(
  positions: Float32Array,
  values: Float32Array,
  probabilities: Float32Array,
  id = 'spatial-sample-local-variance',
  populationCount?: number
): CPUSpatialSampleLocalVarianceResult {
  const siteCount = probabilities.length;
  validateCapacity(id, 'inclusionProbabilities rows', siteCount);
  if (populationCount !== undefined) {
    validateCapacity(id, 'populationCount', populationCount, 0);
  }
  validateRequirement(
    id,
    positions.length === siteCount * 2,
    'positions must contain two components per inclusionProbabilities row'
  );
  validateRequirement(
    id,
    values.length === siteCount,
    'values must match inclusionProbabilities rows'
  );
  const result: CPUSpatialSampleLocalVarianceResult = {
    variance: Float32Array.of(NaN),
    validity: Uint32Array.of(0),
    status: {invalidCount: Uint32Array.of(0)}
  };
  const rows = Array.from(probabilities.keys());
  for (const row of rows) {
    const probability = probabilities[row];
    if (
      !Number.isFinite(positions[row * 2]) ||
      !Number.isFinite(positions[row * 2 + 1]) ||
      !(probability >= MINIMUM_NORMAL_PROBABILITY && probability <= 1) ||
      !Number.isFinite(values[row]) ||
      Math.abs(values[row] / probability) > MAXIMUM_WEIGHTED_RESPONSE
    ) {
      result.status.invalidCount[0]++;
    }
  }
  if (result.status.invalidCount[0] > 0) return result;
  if (populationCount !== undefined && populationCount < siteCount) return result;
  if (probabilities.every(probability => probability === 1)) {
    if (populationCount !== undefined && populationCount > siteCount) return result;
    result.variance[0] = 0;
    result.validity[0] = 1;
    return result;
  }
  if (siteCount < 4) return result;

  const ranks = rows.map(center => {
    const distance = rows.map(
      row =>
        (positions[2 * row] - positions[2 * center]) ** 2 +
        (positions[2 * row + 1] - positions[2 * center + 1]) ** 2
    );
    return [...rows].sort((first, second) =>
      first === second
        ? 0
        : first === center
          ? -1
          : second === center
            ? 1
            : distance[first] - distance[second] || first - second
    );
  });
  const nearest = ranks.map(rank => new Set(rank.slice(0, 4)));
  const neighborhoods = ranks.map((rank, center) =>
    rank.filter(row => nearest[center].has(row) || nearest[row].has(center))
  );
  const membership = neighborhoods.map(neighborhood => new Set(neighborhood));
  const priors = neighborhoods.map(neighborhood => {
    const weights = neighborhood.map(
      (row, rank) => (neighborhood.length - rank) / probabilities[row]
    );
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    return weights.map(weight => weight / total);
  });
  const columnSums = new Float64Array(siteCount);
  const anchors = new Set<number>();
  const visited = new Set<number>();
  for (const row of rows) {
    neighborhoods[row].forEach((column, rank) => {
      columnSums[column] += priors[row][rank];
    });
    if (visited.has(row)) continue;
    anchors.add(row);
    visited.add(row);
    const pending = [row];
    while (pending.length > 0) {
      const current = pending.pop()!;
      for (const neighbor of neighborhoods[current]) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          pending.push(neighbor);
        }
      }
    }
  }
  const matrix = new Float64Array(siteCount * siteCount);
  const right = new Float64Array(siteCount);
  for (const row of rows) {
    if (anchors.has(row)) {
      matrix[row * siteCount + row] = 1;
      continue;
    }
    right[row] = 1 - columnSums[row];
    for (const column of rows) {
      if (anchors.has(column)) continue;
      let entry = row === column ? neighborhoods[row].length : 0;
      for (const sharedNeighbor of neighborhoods[row]) {
        if (membership[column].has(sharedNeighbor))
          entry -= 1 / neighborhoods[sharedNeighbor].length;
      }
      matrix[row * siteCount + column] = entry;
    }
  }
  const {solution} = solveCPUEquilibratedSystem(matrix, right, 0);
  if (!solution) return result;
  let estimate = 0;
  let magnitude = 0;
  for (const row of rows) {
    const neighborhood = neighborhoods[row];
    const meanPotential =
      neighborhood.reduce((sum, column) => sum + solution[column], 0) / neighborhood.length;
    const weights = neighborhood.map(
      (column, rank) => priors[row][rank] + solution[column] - meanPotential
    );
    const differences = neighborhood.map(
      column =>
        (values[column] * probabilities[row] - values[row] * probabilities[column]) /
        (probabilities[column] * probabilities[row])
    );
    const mean = differences.reduce((sum, difference, rank) => sum + weights[rank] * difference, 0);
    differences.forEach((difference, rank) => {
      const term = weights[rank] * (difference - mean) ** 2;
      estimate += term;
      magnitude += Math.abs(term);
    });
  }
  if (
    estimate < -LOCAL_VARIANCE_NEGATIVE_TOLERANCE * magnitude ||
    estimate > MAXIMUM_WEIGHTED_RESPONSE ||
    !Number.isFinite(estimate)
  )
    return result;
  result.variance[0] = Math.max(estimate, 0);
  result.validity[0] = 1;
  return result;
}

/** CPU counterpart with identical named outputs and float64 intermediate arithmetic. */
export class CPUSpatialSampleLocalVarianceOperation extends CPUAnalysisOperation {
  constructor(input: SpatialSampleLocalVarianceOperationProps) {
    const props = snapshotLocalVarianceOperation(input);
    const id = props.id ?? 'spatial-sample-local-variance';
    resolveSurveyVarianceSpatialContext(id, props.spatialContext);
    validateCapacity(id, 'rowCount', props.rowCount);
    const ports = getLocalVarianceOperationPorts(props);
    validateOperationGraphNames(
      id,
      ports.inputs,
      Object.fromEntries(
        Object.entries(ports.outputs).map(([port, output]) => [port, output.value])
      )
    );
    super({
      id,
      inputs: ports.inputs,
      outputs: getContributorOutputDeclarations(ports.outputs),
      execute({inputs}) {
        const parameters =
          props.parameters === undefined
            ? undefined
            : getCPUOperationUint32Rows(id, inputs, 'parameters');
        if (parameters !== undefined) {
          validateRequirement(id, parameters.length === 1, 'parameters must have exactly 1 rows');
        }
        const positions = getCPUOperationFloat32Rows(id, inputs, 'positions', 'float32x2');
        validateRequirement(
          id,
          positions.length === 2 * props.rowCount,
          'positions must match rowCount'
        );
        const result = computeSpatialSampleLocalVarianceOnCPU(
          positions,
          getCPUOperationFloat32Rows(id, inputs, 'values'),
          getCPUOperationFloat32Rows(id, inputs, 'inclusionProbabilities'),
          id,
          parameters?.[0]
        );
        return {
          [props.output.variance]: result.variance,
          [props.output.validity]: result.validity,
          [props.output.status.invalidCount]: result.status.invalidCount
        };
      }
    });
  }
}
