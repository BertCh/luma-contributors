// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  getParetoRankingOperationPorts,
  type ParetoRankingOperationProps
} from './gpu-pareto-ranking-operation';
import {
  DEFAULT_PARETO_MAXIMUM_ITERATIONS,
  GPU_PARETO_RANKING_MISSING_ROW
} from './pareto-ranking-parameters';

export type CPUParetoRankingInput = {
  /** Packed row-major objectives and packed parameters with the same layout as the GPU contributor. */
  objectives: Float32Array;
  parameters: Float32Array;
  mask?: Uint32Array;
};

export type CPUParetoRankingOptions = Pick<
  ParetoRankingOperationProps,
  'id' | 'objectiveCount' | 'weightVectorCount' | 'maximumIterations'
>;

export type CPUParetoRankingResult = {
  rank: Uint32Array;
  crowdingDistance: Float32Array;
  dominanceCount: Uint32Array;
  validity: Uint32Array;
  bestRows: Uint32Array;
  bestFraction: Float32Array;
  status: {
    iterationCount: Uint32Array;
    converged: Uint32Array;
    iterationLimitReached: Uint32Array;
    unresolvedCount: Uint32Array;
    invalidCount: Uint32Array;
  };
};

/** Convert a finite float32 word to signed integer units of 2^-149. */
function getFloat32Units(word: number): bigint {
  const exponent = (word >>> 23) & 0xff;
  const significand = (word & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return word >>> 31 ? -magnitude : magnitude;
}

function accumulateCrowding(
  front: readonly number[],
  rows: Float64Array,
  objectiveCount: number,
  crowding: Float64Array
): void {
  for (const row of front) crowding[row] = front.length <= 2 ? Infinity : 0;
  if (front.length <= 2) return;
  for (let objective = 0; objective < objectiveCount; objective++) {
    const value = (row: number) => rows[row * objectiveCount + objective];
    const order = front
      .slice()
      .sort((first, second) => value(first) - value(second) || first - second);
    const last = order.length - 1;
    const span = value(order[last]) - value(order[0]);
    if (span === 0) continue;
    crowding[order[0]] = Infinity;
    crowding[order[last]] = Infinity;
    for (let index = 1; index < last; index++) {
      crowding[order[index]] += (value(order[index + 1]) - value(order[index - 1])) / span;
    }
  }
}

/**
 * Pareto ranking for CPU-resident rows. Weighted scores use exact products and sums of the
 * supplied float32 operands, including subnormals.
 *
 * What differs from the GPU contributor
 * - Crowding uses float64 intermediates and rounds once to float32 on publication.
 * - The stand-alone function drops GPU binding and command-graph caps. CPU work and the
 *   dominance edge list grow quadratically. Named operation ports share the GPU shape limits.
 */
export function computeParetoRankingOnCPU(
  input: CPUParetoRankingInput,
  options: CPUParetoRankingOptions
): CPUParetoRankingResult {
  const {objectives, parameters, mask} = input;
  const {id = 'CPUParetoRanking', objectiveCount, weightVectorCount} = options;
  validateCapacity(id, 'objectiveCount', objectiveCount, 1);
  validateCapacity(id, 'weightVectorCount', weightVectorCount, 1);
  validateRequirement(
    id,
    Boolean(objectives) && objectives.length % objectiveCount === 0,
    'objectives length must be a multiple of objectiveCount'
  );
  const rowCount = objectives.length / objectiveCount;
  validateCapacity(id, 'rowCount (objectives rows)', rowCount, 1);
  const maximumIterations =
    options.maximumIterations ?? Math.min(rowCount, DEFAULT_PARETO_MAXIMUM_ITERATIONS);
  validateCapacity(id, 'maximumIterations', maximumIterations, 0);
  validateViewLength(id, 'parameters', parameters, (weightVectorCount + 1) * objectiveCount);
  if (mask !== undefined) validateViewLength(id, 'mask', mask, rowCount);

  const directions = parameters.subarray(0, objectiveCount);
  const directionsValid = directions.every(direction => direction === -1 || direction === 1);
  const objectiveWords = new Uint32Array(
    objectives.buffer,
    objectives.byteOffset,
    objectives.length
  );
  const parameterWords = new Uint32Array(
    parameters.buffer,
    parameters.byteOffset,
    parameters.length
  );
  const directed = new Float64Array(objectives.length);
  const eligibleRows: number[] = [];
  const validity = new Uint32Array(rowCount);
  if (directionsValid) {
    for (let row = 0; row < rowCount; row++) {
      if (mask?.[row] === 0) continue;
      const start = row * objectiveCount;
      const values = objectives.subarray(start, start + objectiveCount);
      if (!values.every(Number.isFinite)) continue;
      validity[row] = 1;
      eligibleRows.push(row);
      for (let objective = 0; objective < objectiveCount; objective++) {
        directed[start + objective] = values[objective] * directions[objective];
      }
    }
  }

  const dominanceCount = new Uint32Array(rowCount);
  const outgoing = Array.from({length: rowCount}, () => [] as number[]);
  for (const [position, first] of eligibleRows.entries()) {
    for (let other = position + 1; other < eligibleRows.length; other++) {
      const second = eligibleRows[other];
      let firstBetter = false;
      let secondBetter = false;
      for (let objective = 0; objective < objectiveCount; objective++) {
        const left = directed[first * objectiveCount + objective];
        const right = directed[second * objectiveCount + objective];
        firstBetter ||= left < right;
        secondBetter ||= right < left;
        if (firstBetter && secondBetter) break;
      }
      if (firstBetter === secondBetter) continue;
      const winner = firstBetter ? first : second;
      const loser = firstBetter ? second : first;
      outgoing[winner].push(loser);
      dominanceCount[loser]++;
    }
  }
  const pending = dominanceCount.slice();
  const rank = new Uint32Array(rowCount).fill(GPU_PARETO_RANKING_MISSING_ROW);
  const crowding = new Float64Array(rowCount).fill(NaN);
  let front = eligibleRows.filter(row => pending[row] === 0);
  let unresolvedCount = eligibleRows.length;
  let iterationCount = 0;
  while (front.length > 0 && iterationCount < maximumIterations) {
    accumulateCrowding(front, directed, objectiveCount, crowding);
    const nextFront: number[] = [];
    for (const row of front) {
      rank[row] = iterationCount;
      for (const dominated of outgoing[row]) {
        pending[dominated]--;
        if (pending[dominated] === 0) nextFront.push(dominated);
      }
    }
    unresolvedCount -= front.length;
    iterationCount++;
    front = nextFront;
  }

  const exactRows = eligibleRows.map(row =>
    Array.from(
      directions,
      (direction, objective) =>
        getFloat32Units(objectiveWords[row * objectiveCount + objective]) * BigInt(-direction)
    )
  );
  const bestRows = new Uint32Array(weightVectorCount).fill(GPU_PARETO_RANKING_MISSING_ROW);
  const winCounts = new Uint32Array(rowCount);
  for (let vector = 0; vector < weightVectorCount; vector++) {
    const start = (vector + 1) * objectiveCount;
    const weights = parameters.subarray(start, start + objectiveCount);
    if (!weights.every(weight => Number.isFinite(weight) && weight >= 0)) continue;
    const exactWeights = Array.from(
      parameterWords.subarray(start, start + objectiveCount),
      getFloat32Units
    );
    let bestScore: bigint | undefined;
    for (const [position, row] of eligibleRows.entries()) {
      const score = exactRows[position].reduce(
        (total, value, column) => total + value * exactWeights[column],
        0n
      );
      if (bestScore === undefined || score > bestScore) {
        bestScore = score;
        bestRows[vector] = row;
      }
    }
    if (bestScore !== undefined) winCounts[bestRows[vector]]++;
  }
  return {
    rank,
    crowdingDistance: Float32Array.from(crowding),
    dominanceCount,
    validity,
    bestRows,
    bestFraction: Float32Array.from(winCounts, count => count / weightVectorCount),
    status: {
      iterationCount: Uint32Array.of(iterationCount),
      converged: Uint32Array.of(Number(unresolvedCount === 0)),
      iterationLimitReached: Uint32Array.of(Number(unresolvedCount !== 0)),
      unresolvedCount: Uint32Array.of(unresolvedCount),
      invalidCount: Uint32Array.of(rowCount - eligibleRows.length)
    }
  };
}

/** CPU twin for named GPUGraph values. Prefer this route when the objectives already live on CPU. */
export class CPUParetoRankingOperation extends CPUAnalysisOperation {
  constructor(props: ParetoRankingOperationProps) {
    const {id, rowCount, objectiveCount, weightVectorCount, maximumIterations, inputs, outputs} =
      getParetoRankingOperationPorts(props);
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs: rows}) {
        const objectives = getCPUOperationFloat32Rows(id, rows, 'objectives');
        validateViewLength(id, 'objectives', objectives, rowCount * objectiveCount);
        const {status, ...result} = computeParetoRankingOnCPU(
          {
            objectives,
            parameters: getCPUOperationFloat32Rows(id, rows, 'parameters'),
            mask:
              inputs['mask'] === undefined ? undefined : getCPUOperationUint32Rows(id, rows, 'mask')
          },
          {id, objectiveCount, weightVectorCount, maximumIterations}
        );
        const fields = {...result, ...status};
        return Object.fromEntries(
          Object.entries(outputs).map(([name, {value}]) => [
            value,
            fields[name as keyof typeof fields]
          ])
        );
      }
    });
  }
}
