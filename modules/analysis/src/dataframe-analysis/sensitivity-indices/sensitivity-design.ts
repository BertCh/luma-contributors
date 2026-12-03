// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PhiloxStream} from '../../analysis-core/kernels/permutation-random';
import {
  getGPUSensitivitySobolParameterValues,
  GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT,
  GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT,
  GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT,
  SENSITIVITY_INDICES_ID,
  SENSITIVITY_MORRIS_COUNTER_OFFSET,
  SENSITIVITY_RANDOM_PURPOSE,
  SENSITIVITY_SALTELLI_COUNTER_OFFSET,
  type GPUSensitivitySeed
} from './sensitivity-indices-parameters';

/** Bounds the integer lattice used for trajectory generation. */
export const GPU_SENSITIVITY_MAXIMUM_MORRIS_LEVEL_COUNT = 65536;

export type GPUSensitivityParameterBounds = readonly [minimum: number, maximum: number];

type DesignInputs = {
  bounds: readonly GPUSensitivityParameterBounds[];
  seed: GPUSensitivitySeed;
};

type SensitivityDesignMatrix = {
  readonly parameterCount: number;
  readonly sampleCount: number;
  /** Packed sample-major matrix, index sampleIndex * parameterCount + parameterIndex. */
  readonly values: Float64Array;
};

export type GPUSensitivitySaltelliDesign = SensitivityDesignMatrix & {
  readonly method: 'sobol';
  readonly baseSampleCount: number;
};

export type GPUSensitivityMorrisDesign = SensitivityDesignMatrix & {
  readonly method: 'morris';
  readonly trajectoryCount: number;
  readonly levelCount: number;
  readonly delta: number;
  /** Signed one-based step for each parameter, indexed by trajectory then parameter. */
  readonly steps: Int32Array;
};

export type GPUSensitivityDesign = GPUSensitivitySaltelliDesign | GPUSensitivityMorrisDesign;

export type GPUSensitivitySaltelliDesignProps = DesignInputs & {baseSampleCount: number};
export type GPUSensitivityMorrisDesignProps = DesignInputs & {
  trajectoryCount: number;
  levelCount: number;
  /** Normalized lattice step. Defaults to levelCount / (2 * (levelCount - 1)). */
  delta?: number;
};

function validateDesignInputs({bounds, seed}: DesignInputs): void {
  const id = SENSITIVITY_INDICES_ID;
  validateCapacity(id, 'bounds.length', bounds.length, 1, GPU_SENSITIVITY_MAXIMUM_PARAMETER_COUNT);
  getGPUSensitivitySobolParameterValues(seed);
  for (const [parameterIndex, [minimum, maximum]] of bounds.entries()) {
    validateFiniteNumber(id, `bounds[${parameterIndex}].minimum`, minimum);
    validateFiniteNumber(id, `bounds[${parameterIndex}].maximum`, maximum);
    validateRequirement(
      id,
      maximum > minimum && Number.isFinite(maximum - minimum),
      `bounds[${parameterIndex}] must have minimum < maximum and finite width`
    );
  }
}

function scaleSample([minimum, maximum]: GPUSensitivityParameterBounds, unit: number): number {
  return unit === 1 ? maximum : Math.min(maximum, minimum + (maximum - minimum) * unit);
}

/**
 * Generates independent uniform A and B using Philox 4x32-10. Within each base row, output
 * samples are ordered A, AB_0, ..., AB_(parameterCount-1), B. AB_i replaces only column i of A.
 */
export function createGPUSensitivitySaltelliDesign(
  props: GPUSensitivitySaltelliDesignProps
): GPUSensitivitySaltelliDesign {
  const {bounds, seed, baseSampleCount} = props;
  validateDesignInputs(props);
  const id = SENSITIVITY_INDICES_ID;
  validateCapacity(
    id,
    'baseSampleCount',
    baseSampleCount,
    2,
    GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT
  );
  const parameterCount = bounds.length;
  const samplesPerBaseRow = parameterCount + 2;
  const sampleCount = baseSampleCount * samplesPerBaseRow;
  validateMaximumCount(
    id,
    'design matrix element count',
    sampleCount * parameterCount,
    GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT
  );
  const values = new Float64Array(sampleCount * parameterCount);
  for (let baseRow = 0; baseRow < baseSampleCount; baseRow++) {
    const random = new PhiloxStream(
      seed,
      baseRow,
      SENSITIVITY_SALTELLI_COUNTER_OFFSET,
      SENSITIVITY_RANDOM_PURPOSE
    );
    const firstOffset = baseRow * samplesPerBaseRow * parameterCount;
    const secondOffset = firstOffset + (samplesPerBaseRow - 1) * parameterCount;
    for (let parameter = 0; parameter < parameterCount; parameter++) {
      values[firstOffset + parameter] = scaleSample(
        bounds[parameter],
        random.nextUint32() / 0x100000000
      );
      values[secondOffset + parameter] = scaleSample(
        bounds[parameter],
        random.nextUint32() / 0x100000000
      );
    }
    for (let parameter = 0; parameter < parameterCount; parameter++) {
      const hybridOffset = firstOffset + (parameter + 1) * parameterCount;
      values.copyWithin(hybridOffset, firstOffset, firstOffset + parameterCount);
      values[hybridOffset + parameter] = values[secondOffset + parameter];
    }
  }
  return {method: 'sobol', parameterCount, sampleCount, baseSampleCount, values};
}

/** Generates independent one-at-a-time paths on a normalized lattice, scaled to caller bounds. */
export function createGPUSensitivityMorrisDesign(
  props: GPUSensitivityMorrisDesignProps
): GPUSensitivityMorrisDesign {
  const {bounds, seed, trajectoryCount, levelCount} = props;
  validateDesignInputs(props);
  const id = SENSITIVITY_INDICES_ID;
  validateCapacity(
    id,
    'trajectoryCount',
    trajectoryCount,
    2,
    GPU_SENSITIVITY_MAXIMUM_REPLICATE_COUNT
  );
  validateCapacity(id, 'levelCount', levelCount, 2, GPU_SENSITIVITY_MAXIMUM_MORRIS_LEVEL_COUNT);
  validateRequirement(id, levelCount % 2 === 0, 'levelCount must be even');
  const intervalCount = levelCount - 1;
  const requestedDelta = props.delta ?? levelCount / (2 * intervalCount);
  const exactStep = requestedDelta * intervalCount;
  const stepSize = Math.round(exactStep);
  validateRequirement(
    id,
    Math.abs(exactStep - stepSize) <= 2 * Number.EPSILON * intervalCount &&
      stepSize >= 1 &&
      stepSize <= intervalCount &&
      requestedDelta > 0 &&
      requestedDelta <= 1,
    'delta must be in (0, 1] and an integer multiple of 1 / (levelCount - 1)'
  );

  const delta = stepSize / intervalCount;
  for (const [parameterIndex, [minimum, maximum]] of bounds.entries()) {
    const stepWidth = delta * (maximum - minimum);
    validateRequirement(
      id,
      minimum + stepWidth > minimum && maximum - stepWidth < maximum,
      `bounds[${parameterIndex}] must distinguish a normalized delta step in float64`
    );
  }

  const parameterCount = bounds.length;
  const sampleCount = trajectoryCount * (parameterCount + 1);
  validateMaximumCount(
    id,
    'design matrix element count',
    sampleCount * parameterCount,
    GPU_SENSITIVITY_MAXIMUM_MATRIX_ELEMENT_COUNT
  );
  const values = new Float64Array(sampleCount * parameterCount);
  const steps = new Int32Array(trajectoryCount * parameterCount);
  const order = new Uint32Array(parameterCount);
  const start = new Uint32Array(parameterCount);
  const direction = new Int32Array(parameterCount);
  for (let trajectory = 0; trajectory < trajectoryCount; trajectory++) {
    const random = new PhiloxStream(
      seed,
      trajectory,
      SENSITIVITY_MORRIS_COUNTER_OFFSET,
      SENSITIVITY_RANDOM_PURPOSE
    );
    const trajectoryOffset = trajectory * (parameterCount + 1) * parameterCount;
    for (let parameter = 0; parameter < parameterCount; parameter++) {
      const lower = random.nextBelow(levelCount - stepSize);
      direction[parameter] = random.nextUint32() < 0x80000000 ? -1 : 1;
      start[parameter] = lower + (direction[parameter] < 0 ? stepSize : 0);
      order[parameter] = parameter;
      values[trajectoryOffset + parameter] = scaleSample(
        bounds[parameter],
        start[parameter] / intervalCount
      );
    }
    for (let stepIndex = parameterCount - 1; stepIndex > 0; stepIndex--) {
      const swapIndex = random.nextBelow(stepIndex + 1);
      const parameter = order[stepIndex];
      order[stepIndex] = order[swapIndex];
      order[swapIndex] = parameter;
    }
    for (let stepIndex = 0; stepIndex < parameterCount; stepIndex++) {
      const parameter = order[stepIndex];
      const previousOffset = trajectoryOffset + stepIndex * parameterCount;
      const nextOffset = previousOffset + parameterCount;
      values.copyWithin(nextOffset, previousOffset, nextOffset);
      const end = start[parameter] + direction[parameter] * stepSize;
      const nextValue = scaleSample(bounds[parameter], end / intervalCount);
      if (nextValue === values[previousOffset + parameter]) {
        validateRequirement(
          id,
          false,
          `bounds[${parameter}] must distinguish each sampled delta step in float64`
        );
      }
      values[nextOffset + parameter] = nextValue;
      steps[trajectory * parameterCount + parameter] = direction[parameter] * (stepIndex + 1);
    }
  }
  return {
    method: 'morris',
    parameterCount,
    sampleCount,
    trajectoryCount,
    levelCount,
    delta,
    values,
    steps
  };
}
