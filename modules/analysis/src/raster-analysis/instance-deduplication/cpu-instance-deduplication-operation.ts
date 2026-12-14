// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../analysis-core/operations/cpu-analysis-operation';
import {getContributorOutputDeclarations} from '../../analysis-core/operations/contributor-output-declarations';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../analysis-core/operations/cpu-operation-rows';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateOperationGraphNames} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  snapshotInstanceDeduplicationOperation,
  type GPUInstanceDeduplicationOperationProps
} from './gpu-instance-deduplication-operation';
import {
  DEDUPLICATION_BACKGROUND,
  MAXIMUM_DEDUPLICATION_BOX_COORDINATE
} from './instance-deduplication-layout';
import {
  INSTANCE_DEDUPLICATION_PARAMETER_LENGTH,
  MINIMUM_NORMAL_FLOAT32
} from './instance-deduplication-parameters';

export type CPUInstanceDeduplicationBoxInput = {
  boxes: Float32Array;
  scores: Float32Array;
  classIds: Uint32Array;
  parameters: Float32Array;
};

export type CPUInstanceDeduplicationBoxOptions = {
  capacity?: number;
  classAgnostic?: boolean;
  suppression?: 'hard' | 'linear' | 'gaussian';
};

export type CPUInstanceDeduplicationBoxResult = {
  ids: Uint32Array;
  selectedScores: Float32Array;
  count: Uint32Array;
  requiredCount: Uint32Array;
  overflow: Uint32Array;
  complete: Uint32Array;
  invalidCount: Uint32Array;
};

type Box = {row: number; bounds: Float32Array; area: number; score: number};

function intersectionOverUnion(first: Box, second: Box): number {
  const firstBounds = first.bounds;
  const secondBounds = second.bounds;
  const overlapWidth = Math.max(
    0,
    Math.min(firstBounds[2], secondBounds[2]) - Math.max(firstBounds[0], secondBounds[0])
  );
  const overlapHeight = Math.max(
    0,
    Math.min(firstBounds[3], secondBounds[3]) - Math.max(firstBounds[1], secondBounds[1])
  );
  const intersection = overlapWidth * overlapHeight;
  return intersection / (first.area + second.area - intersection);
}

/**
 * Float64 greedy NMS over packed float32 box input and a caller-declared output capacity.
 *
 * What differs from the GPU contributor:
 * - IoU and score decay use float64 intermediate arithmetic, which can change threshold and
 *   tie decisions near float32 rounding boundaries. Output scores are rounded once.
 * - Both forms use the portable float32 span and area rules during input classification.
 * - The CPU function has no GPU box count cap. Its output tail contains missing IDs and NaN
 *   scores. Only the prefix below count belongs to the result in either form.
 */
export function computeBoxInstanceDeduplicationOnCPU(
  input: CPUInstanceDeduplicationBoxInput,
  options: CPUInstanceDeduplicationBoxOptions = {}
): CPUInstanceDeduplicationBoxResult {
  const id = 'instance-deduplication';
  const {boxes, scores, classIds, parameters} = input;
  const {capacity = scores.length, classAgnostic = false, suppression = 'hard'} = options;
  validateCapacity(id, 'capacity', capacity, 0, 0xffffffff);
  validateRequirement(
    id,
    boxes.length === 4 * scores.length,
    'boxes must contain four coordinates per score'
  );
  validateRequirement(
    id,
    classIds.length === scores.length,
    'classIds must contain one value per score'
  );
  validateRequirement(
    id,
    parameters.length === INSTANCE_DEDUPLICATION_PARAMETER_LENGTH,
    'parameters must contain three float32 words'
  );
  validateRequirement(
    id,
    ['hard', 'linear', 'gaussian'].includes(suppression),
    "suppression must be 'hard', 'linear' or 'gaussian'"
  );
  validateRequirement(id, typeof classAgnostic === 'boolean', 'classAgnostic must be a boolean');
  const [threshold, scoreFloor, sigma] = parameters;
  const hard = suppression === 'hard';
  const usableParameters =
    (hard || (Number.isFinite(scoreFloor) && scoreFloor >= 0)) &&
    (suppression === 'gaussian'
      ? Number.isFinite(sigma) && sigma >= MINIMUM_NORMAL_FLOAT32
      : Number.isFinite(threshold) && threshold >= 0 && threshold <= 1);

  const candidates: Box[] = [];
  for (const [row, score] of scores.entries()) {
    const bounds = boxes.subarray(4 * row, 4 * row + 4);
    if (
      !Number.isFinite(score) ||
      (!hard && score < 0) ||
      (!classAgnostic && classIds[row] === DEDUPLICATION_BACKGROUND) ||
      !bounds.every(
        value =>
          value === 0 ||
          (Math.abs(value) >= MINIMUM_NORMAL_FLOAT32 &&
            Math.abs(value) <= MAXIMUM_DEDUPLICATION_BOX_COORDINATE)
      )
    )
      continue;
    const width = bounds[2] - bounds[0];
    const height = bounds[3] - bounds[1];
    const roundedWidth = Math.fround(width);
    const roundedHeight = Math.fround(height);
    if (
      roundedWidth >= MINIMUM_NORMAL_FLOAT32 &&
      roundedHeight >= MINIMUM_NORMAL_FLOAT32 &&
      Math.fround(roundedWidth * roundedHeight) >= MINIMUM_NORMAL_FLOAT32
    ) {
      candidates.push({row, bounds, area: width * height, score});
    }
  }
  const invalid = scores.length - candidates.length;
  const ids = new Uint32Array(capacity).fill(DEDUPLICATION_BACKGROUND);
  const selectedScores = new Float32Array(capacity).fill(NaN);
  const compare = (first: Box, second: Box) => second.score - first.score || first.row - second.row;
  candidates.sort(compare);

  let required = 0;
  let selectedIndex = 0;
  while (usableParameters && candidates.length > 0) {
    const selected = candidates[selectedIndex];
    if (!hard && selected.score < scoreFloor) break;
    if (required < capacity) {
      ids[required] = selected.row;
      selectedScores[required] = selected.score;
    }
    required++;
    // Compact in place. Hard suppression preserves rank order. Soft suppression only
    // needs the next highest score after decay, with the input row breaking ties.
    let retained = 0;
    let nextIndex = 0;
    for (let index = 0; index < candidates.length; index++) {
      if (index === selectedIndex) continue;
      const other = candidates[index];
      if (classAgnostic || classIds[selected.row] === classIds[other.row]) {
        const overlap = intersectionOverUnion(selected, other);
        if (hard) {
          if (overlap > threshold) continue;
        } else if (suppression === 'gaussian') {
          other.score *= Math.exp(-(overlap ** 2) / sigma);
        } else if (overlap >= threshold) {
          other.score *= 1 - overlap;
        }
      }
      if (!hard && other.score < scoreFloor) continue;
      candidates[retained] = other;
      if (!hard && compare(other, candidates[nextIndex]) < 0) nextIndex = retained;
      retained++;
    }
    candidates.length = retained;
    selectedIndex = nextIndex;
  }
  return {
    ids,
    selectedScores,
    count: Uint32Array.of(Math.min(required, capacity)),
    requiredCount: Uint32Array.of(required),
    overflow: Uint32Array.of(Number(required > capacity)),
    complete: Uint32Array.of(Number(usableParameters && invalid === 0 && required <= capacity)),
    invalidCount: Uint32Array.of(invalid)
  };
}

/** Float64 CPU twin for box suppression through the mixed graph executor. */
export class CPUInstanceDeduplicationOperation extends CPUAnalysisOperation {
  constructor(props: GPUInstanceDeduplicationOperationProps) {
    const {id, inputs, outputs, options} = snapshotInstanceDeduplicationOperation(props, false);
    validateOperationGraphNames(
      id,
      inputs,
      Object.fromEntries(
        Object.entries(outputs).map(([name, descriptor]) => [name, descriptor.value])
      )
    );
    super({
      id,
      inputs,
      outputs: getContributorOutputDeclarations(outputs),
      execute({inputs: values}) {
        const scores = getCPUOperationFloat32Rows(id, values, 'scores');
        validateCapacity(id, 'boxCount', scores.length, options.boxCount, options.boxCount);
        const result = computeBoxInstanceDeduplicationOnCPU(
          {
            boxes: getCPUOperationFloat32Rows(id, values, 'boxes', 'float32x4'),
            scores,
            classIds: getCPUOperationUint32Rows(id, values, 'classIds'),
            parameters: getCPUOperationFloat32Rows(id, values, 'parameters')
          },
          options
        );
        return Object.fromEntries(
          Object.entries(outputs).map(([name, descriptor]) => [
            descriptor.value,
            result[name as keyof typeof result]
          ])
        );
      }
    });
  }
}
