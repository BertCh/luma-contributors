// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../../analysis-core/operations/cpu-analysis-operation';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getPhilox4x32, PHILOX_PURPOSES} from '../../../analysis-core/kernels/philox-random';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../analysis-core/operations/cpu-operation-rows';
import {POISSON_STATUS_FIELDS} from '../gpu-poisson-disk-sample';
import {POISSON_MAXIMUM_CELL_COUNT} from '../poisson-disk-sample-parameters';
import {
  captureSampleEliminationOperation,
  type PoissonDiskSampleEliminationOperationProps
} from './gpu-poisson-disk-sample-elimination-operation';
import {
  MAXIMUM_DOMAIN_AREA,
  MINIMUM_DOMAIN_AREA,
  POISSON_DISK_SAMPLE_ELIMINATION_CPU_MAXIMUM_CANDIDATE_COUNT,
  POISSON_DISK_SAMPLE_ELIMINATION_PARAMETER_LENGTH,
  resolveSampleEliminationSettings,
  SAMPLE_ELIMINATION_COUNTER,
  SAMPLE_ELIMINATION_ID,
  type SampleEliminationSettings
} from './sample-elimination-parameters';

export type CPUPoissonDiskSampleEliminationOptions = SampleEliminationSettings & {
  id?: string;
  capacity: number;
};

export type CPUPoissonDiskSampleEliminationResult = {
  ids: Uint32Array;
  positions: Float32Array;
  status: Record<(typeof POISSON_STATUS_FIELDS)[number], number>;
};

/**
 * Weighted planar sample elimination for packed CPU candidates.
 *
 * What differs from the GPU contributor
 * - Supports up to 2048 candidates and 2048 removals with no GPU command or workgroup limit.
 * - Evaluates distances and weights in float64. Each score is an exact sum of the computed
 *   pair weights. Candidate choices near score ties can differ from float32 pair evaluation.
 * - The returned typed arrays are zero-initialized outside the published prefix.
 */
export function computePoissonDiskSampleEliminationOnCPU(
  candidatePositions: Float32Array,
  options: CPUPoissonDiskSampleEliminationOptions,
  parameters?: Uint32Array
): CPUPoissonDiskSampleEliminationResult {
  const id = options.id ?? SAMPLE_ELIMINATION_ID;
  const settings = resolveSampleEliminationSettings(
    id,
    options,
    POISSON_DISK_SAMPLE_ELIMINATION_CPU_MAXIMUM_CANDIDATE_COUNT
  );
  const {capacity} = options;
  validateCapacity(id, 'capacity', capacity, 0, POISSON_MAXIMUM_CELL_COUNT);
  return eliminateCandidates(id, candidatePositions, settings, capacity, parameters);
}

/** Exact units of 2^-1074 for a nonnegative float64 pair weight. */
function getPairWeightUnits(weight: number, scratch: DataView): bigint {
  if (weight === 0) return 0n;
  scratch.setFloat64(0, weight);
  const bits = scratch.getBigUint64(0);
  const exponent = bits >> 52n;
  const fraction = bits & 0xfffffffffffffn;
  return exponent === 0n ? fraction : (fraction | (1n << 52n)) << (exponent - 1n);
}

function eliminateCandidates(
  id: string,
  candidatePositions: Float32Array,
  settings: ReturnType<typeof resolveSampleEliminationSettings>,
  capacity: number,
  parameters?: Uint32Array
): CPUPoissonDiskSampleEliminationResult {
  validateRequirement(
    id,
    candidatePositions.length % 2 === 0,
    'candidatePositions must contain two components per row'
  );
  const rowCount = candidatePositions.length / 2;
  validateCapacity(
    id,
    'candidatePositions rows',
    rowCount,
    0,
    POISSON_DISK_SAMPLE_ELIMINATION_CPU_MAXIMUM_CANDIDATE_COUNT
  );
  if (parameters !== undefined) {
    validateViewLength(
      id,
      'parameters',
      parameters,
      POISSON_DISK_SAMPLE_ELIMINATION_PARAMETER_LENGTH
    );
  }
  const {sampleCount, maximumIterations} = settings;
  const seed = parameters?.[0] ?? settings.seed;
  const area = parameters
    ? new Float32Array(parameters.buffer, parameters.byteOffset, parameters.length)[1]
    : settings.domainArea;
  const valid = Number.isFinite(area) && area >= MINIMUM_DOMAIN_AREA && area <= MAXIMUM_DOMAIN_AREA;
  const rows: number[] = [];
  if (valid && sampleCount > 0) {
    for (let row = 0; row < rowCount; row++) {
      if (
        Number.isFinite(candidatePositions[2 * row]) &&
        Number.isFinite(candidatePositions[2 * row + 1])
      ) {
        rows.push(row);
      }
    }
  }

  const eligibleCount = rows.length;
  const live = new Uint8Array(eligibleCount).fill(1);
  const iterationCount = Math.min(
    Math.max(0, eligibleCount - sampleCount),
    maximumIterations ?? eligibleCount
  );
  if (iterationCount > 0) {
    const cutoff = 2 * Math.sqrt(area / (2 * Math.sqrt(3) * sampleCount));
    const lowerFraction = 0.65 * (1 - (sampleCount / eligibleCount) ** 1.5);
    const weights = new Float64Array(eligibleCount ** 2);
    const scores = Array<bigint>(eligibleCount).fill(0n);
    const weightBits = new DataView(new ArrayBuffer(Float64Array.BYTES_PER_ELEMENT));
    const priorities = Uint32Array.from(
      rows,
      row =>
        getPhilox4x32(
          [row, 0, 0, SAMPLE_ELIMINATION_COUNTER],
          [seed, PHILOX_PURPOSES.poissonDiskSampling.id]
        )[0]
    );
    for (let first = 0; first < eligibleCount; first++) {
      const firstRow = 2 * rows[first];
      for (let second = first + 1; second < eligibleCount; second++) {
        const secondRow = 2 * rows[second];
        const distance = Math.hypot(
          candidatePositions[firstRow] - candidatePositions[secondRow],
          candidatePositions[firstRow + 1] - candidatePositions[secondRow + 1]
        );
        const fraction = Math.max(lowerFraction, Math.min(distance / cutoff, 1));
        const weight = (1 - fraction) ** 8;
        weights[first * eligibleCount + second] = weight;
        weights[second * eligibleCount + first] = weight;
        const weightUnits = getPairWeightUnits(weight, weightBits);
        scores[first] += weightUnits;
        scores[second] += weightUnits;
      }
    }
    for (let iteration = 0; iteration < iterationCount; iteration++) {
      let removed = -1;
      for (let candidate = 0; candidate < eligibleCount; candidate++) {
        if (
          live[candidate] &&
          (removed < 0 ||
            scores[candidate] > scores[removed] ||
            (scores[candidate] === scores[removed] && priorities[candidate] >= priorities[removed]))
        ) {
          // Ascending candidate order resolves a Philox word collision to the largest source row.
          removed = candidate;
        }
      }
      live[removed] = 0;
      for (let candidate = 0; candidate < eligibleCount; candidate++) {
        if (live[candidate]) {
          scores[candidate] -= getPairWeightUnits(
            weights[candidate * eligibleCount + removed],
            weightBits
          );
        }
      }
    }
  }

  const requiredCount = eligibleCount - iterationCount;
  const count = Math.min(requiredCount, capacity);
  const converged = Number(valid && requiredCount === sampleCount);
  const ids = new Uint32Array(capacity);
  const positions = new Float32Array(2 * capacity);
  let destination = 0;
  for (let index = 0; index < eligibleCount && destination < count; index++) {
    if (live[index] === 0) continue;
    const row = rows[index];
    ids[destination] = row;
    positions.set(candidatePositions.subarray(2 * row, 2 * row + 2), 2 * destination);
    destination++;
  }
  return {
    ids,
    positions,
    status: {
      count,
      requiredCount,
      overflow: Number(requiredCount > capacity),
      complete: Number(converged === 1 && requiredCount <= capacity),
      unresolvedCount: Math.abs(requiredCount - sampleCount),
      iterationCount,
      converged,
      iterationLimitReached: Number(valid && requiredCount > sampleCount),
      approximation: 1
    }
  };
}

/** CPU twin for candidate rows already in host memory. */
export class CPUPoissonDiskSampleEliminationOperation extends CPUAnalysisOperation {
  constructor(input: PoissonDiskSampleEliminationOperationProps) {
    const {props, id, spatialContext, output, status, inputs} =
      captureSampleEliminationOperation(input);
    const settings = resolveSampleEliminationSettings(
      id,
      {...props, spatialContext},
      POISSON_DISK_SAMPLE_ELIMINATION_CPU_MAXIMUM_CANDIDATE_COUNT
    );
    super({
      id,
      inputs,
      outputs: {
        [output.ids]: {type: 'vector', format: 'uint32', length: props.capacity},
        [output.positions]: {type: 'vector', format: 'float32x2', length: props.capacity},
        ...Object.fromEntries(
          POISSON_STATUS_FIELDS.map(field => [
            status[field],
            {type: 'vector', format: 'uint32', length: 1}
          ])
        )
      },
      execute({inputs: rows}) {
        const result = eliminateCandidates(
          id,
          getCPUOperationFloat32Rows(id, rows, 'candidatePositions', 'float32x2'),
          settings,
          props.capacity,
          inputs.parameters === undefined
            ? undefined
            : getCPUOperationUint32Rows(id, rows, 'parameters')
        );
        return {
          [output.ids]: result.ids,
          [output.positions]: result.positions,
          ...Object.fromEntries(
            POISSON_STATUS_FIELDS.map(field => [
              status[field],
              Uint32Array.of(result.status[field])
            ])
          )
        };
      }
    });
  }
}
