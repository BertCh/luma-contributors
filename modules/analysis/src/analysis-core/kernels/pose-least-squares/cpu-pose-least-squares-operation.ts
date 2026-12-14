// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {CPUAnalysisOperation} from '../../operations/cpu-analysis-operation';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../operations/cpu-operation-rows';
import {validateViewLength} from '../gpu-contributor-utils';
import {
  getPoseLeastSquaresOperationPorts,
  type PoseLeastSquaresOperationProps
} from './gpu-pose-least-squares-operation';
import {
  FLOAT32_MINIMUM_NORMAL,
  POSE_DAMPING_RESTART,
  POSE_LEAST_SQUARES_FLAGS,
  POSE_LEAST_SQUARES_ID,
  POSE_MAXIMUM_DAMPING,
  POSE_MAXIMUM_OBSERVATION_LOSS,
  POSE_PARAMETER_COUNT,
  POSE_RANK_TOLERANCE,
  POSE_STEP_COMPONENT_COUNT,
  validateCPUPoseLeastSquaresShape,
  type PoseLeastSquaresShape
} from './pose-least-squares-parameters';

export type CPUPoseLeastSquaresInput = {
  cameraPositions: Float32Array;
  observations: Float32Array;
  mask: Uint32Array;
  damping: Float32Array;
  parameters: Float32Array;
};

export type CPUPoseLeastSquaresResult = {
  step: Float32Array;
  diagnostics: Float32Array;
  flags: Uint32Array;
};

/** @internal Analytic pinhole derivative for the CPU twin and its gradient check. */
export function linearizePoseObservation(
  position: ArrayLike<number>,
  observation: ArrayLike<number>
): {residual: [number, number]; jacobian: [number[], number[]]} {
  const x = position[0];
  const y = position[1];
  const depth = position[2];
  const first = x / depth;
  const second = y / depth;
  // The rotational derivative of a scalar projection component is position cross its
  // Cartesian gradient. The translational derivative is the gradient itself.
  const inverseDepth = 1 / depth;
  const firstDepthDerivative = -first / depth;
  const secondDepthDerivative = -second / depth;
  return {
    residual: [first - observation[0], second - observation[1]],
    jacobian: [
      [
        y * firstDepthDerivative,
        depth * inverseDepth - x * firstDepthDerivative,
        -y * inverseDepth,
        inverseDepth,
        0,
        firstDepthDerivative
      ],
      [
        y * secondDepthDerivative - depth * inverseDepth,
        -x * secondDepthDerivative,
        x * inverseDepth,
        0,
        inverseDepth,
        secondDepthDerivative
      ]
    ]
  };
}

function getPoseLoss(radius: number, huberScale: number): number {
  const loss =
    huberScale > 0 && radius > huberScale
      ? huberScale * (radius - huberScale / 2)
      : (radius * radius) / 2;
  return loss <= POSE_MAXIMUM_OBSERVATION_LOSS ? loss : NaN;
}

/** Factor D H D + damping I, where D rescales the undamped diagonal to one. */
function factorPoseNormalMatrix(
  gram: Float64Array,
  scales: Float64Array,
  damping: number
): Float64Array | undefined {
  const size = POSE_STEP_COMPONENT_COUNT;
  const factor = new Float64Array(size * size);
  for (let row = 0; row < size; row++) {
    for (let column = 0; column <= row; column++) {
      let remainder =
        row === column ? 1 + damping : gram[row * size + column] * scales[row] * scales[column];
      for (let previous = 0; previous < column; previous++) {
        remainder -= factor[row * size + previous] * factor[column * size + previous];
      }
      if (row === column) {
        // The undamped original diagonal is one, so this is the relative squared pivot.
        if (!(remainder > 0) || (damping === 0 && remainder < POSE_RANK_TOLERANCE)) {
          return undefined;
        }
        factor[row * size + column] = Math.sqrt(remainder);
      } else {
        factor[row * size + column] = remainder / factor[column * size + column];
      }
    }
  }
  return factor;
}

function solvePoseFactor(
  factor: Float64Array,
  scales: Float64Array,
  right: Float64Array
): Float64Array {
  const size = POSE_STEP_COMPONENT_COUNT;
  const solution = right.map((value, row) => value * scales[row]);
  for (let row = 0; row < size; row++) {
    for (let column = 0; column < row; column++) {
      solution[row] -= factor[row * size + column] * solution[column];
    }
    solution[row] /= factor[row * size + row];
  }
  for (let row = size - 1; row >= 0; row--) {
    for (let column = row + 1; column < size; column++) {
      solution[row] -= factor[column * size + row] * solution[column];
    }
    solution[row] /= factor[row * size + row];
  }
  return solution.map((value, row) => value * scales[row]);
}

function getTrialObjectives(
  input: CPUPoseLeastSquaresInput,
  firstObservation: number,
  observationCount: number,
  step: Float32Array,
  minimumDepth: number,
  huberScale: number,
  currentLosses: Float64Array
): {objective: number; change: number} {
  const angle = Math.hypot(step[0], step[1], step[2]);
  const sineScale = angle > 0 ? Math.sin(angle / 2) / angle : 0.5;
  const quaternionX = step[0] * sineScale;
  const quaternionY = step[1] * sineScale;
  const quaternionZ = step[2] * sineScale;
  const quaternionScalar = Math.cos(angle / 2);
  let objective = 0;
  let change = 0;
  for (let slot = 0; slot < observationCount; slot++) {
    const row = firstObservation + slot;
    if (input.mask[row] === 0) continue;
    const x = input.cameraPositions[3 * row];
    const y = input.cameraPositions[3 * row + 1];
    const depth = input.cameraPositions[3 * row + 2];
    // Quaternion sandwich, evaluated twice by cross product without building a matrix.
    const crossX = 2 * (quaternionY * depth - quaternionZ * y);
    const crossY = 2 * (quaternionZ * x - quaternionX * depth);
    const crossZ = 2 * (quaternionX * y - quaternionY * x);
    const movedX =
      x + quaternionScalar * crossX + quaternionY * crossZ - quaternionZ * crossY + step[3];
    const movedY =
      y + quaternionScalar * crossY + quaternionZ * crossX - quaternionX * crossZ + step[4];
    const movedDepth =
      depth + quaternionScalar * crossZ + quaternionX * crossY - quaternionY * crossX + step[5];
    if (!(movedDepth > minimumDepth)) return {objective: NaN, change: NaN};
    const firstResidual = movedX / movedDepth - input.observations[2 * row];
    const secondResidual = movedY / movedDepth - input.observations[2 * row + 1];
    const loss = getPoseLoss(Math.hypot(firstResidual, secondResidual), huberScale);
    if (!Number.isFinite(loss)) return {objective: NaN, change: NaN};
    objective += loss;
    change += loss - currentLosses[slot];
  }
  return {objective, change};
}

/**
 * One pose attempt per row using float64 arithmetic. The trial evaluates the float32 increment
 * the caller will receive, and diagnostics round to float32 at publication.
 *
 * What differs from the GPU contributor:
 * - Both forms check the same diagonally equilibrated relative Cholesky pivots. The CPU's
 *   float64 arithmetic and quaternion rotation can still differ near rank or acceptance thresholds.
 * - The CPU can preserve intermediate terms outside the float32 range and only caps batch and
 *   slot counts for safe packed lengths. Published objectives and increments must fit in float32.
 */
export function computePoseLeastSquaresOnCPU(
  input: CPUPoseLeastSquaresInput,
  shape: PoseLeastSquaresShape
): CPUPoseLeastSquaresResult {
  const id = POSE_LEAST_SQUARES_ID;
  const {batchCount, observationCount} = shape;
  validateCPUPoseLeastSquaresShape(id, {batchCount, observationCount});
  const rowCount = batchCount * observationCount;
  validateViewLength(id, 'cameraPositions', input.cameraPositions, rowCount * 3);
  validateViewLength(id, 'observations', input.observations, rowCount * 2);
  validateViewLength(id, 'mask', input.mask, rowCount);
  validateViewLength(id, 'damping', input.damping, batchCount);
  validateViewLength(id, 'parameters', input.parameters, POSE_PARAMETER_COUNT);
  const [huberScale, minimumDepth, minimumDamping, maximumDamping] = input.parameters;
  const {
    VALID,
    ACCEPTED_STEP,
    RANK_DEFICIENT,
    DAMPING_LIMIT_REACHED,
    INVALID_INPUT,
    NUMERICAL_FAILURE,
    TRIAL_INVALID,
    STATIONARY
  } = POSE_LEAST_SQUARES_FLAGS;
  const step = new Float32Array(batchCount * POSE_STEP_COMPONENT_COUNT);
  const diagnostics = new Float32Array(batchCount * 4).fill(NaN);
  const flags = new Uint32Array(batchCount).fill(INVALID_INPUT);
  const output = {step, diagnostics, flags};
  if (
    !input.parameters.every(Number.isFinite) ||
    !(huberScale === 0 || huberScale >= FLOAT32_MINIMUM_NORMAL) ||
    minimumDepth < FLOAT32_MINIMUM_NORMAL ||
    minimumDamping < 0 ||
    maximumDamping < minimumDamping ||
    maximumDamping > POSE_MAXIMUM_DAMPING
  )
    return output;

  const size = POSE_STEP_COMPONENT_COUNT;
  const currentLosses = new Float64Array(observationCount);
  for (let batch = 0; batch < batchCount; batch++) {
    const damping = input.damping[batch];
    if (!Number.isFinite(damping) || damping < 0) continue;
    const dampingValue = Math.min(Math.max(damping, minimumDamping), maximumDamping);
    const diagnostic = batch * 4;
    diagnostics[diagnostic + 3] = dampingValue;
    const firstObservation = batch * observationCount;
    const gram = new Float64Array(size * size);
    const right = new Float64Array(size);
    let usableCount = 0;
    let objective = 0;
    let failure = 0;
    for (let slot = 0; slot < observationCount; slot++) {
      const row = firstObservation + slot;
      if (input.mask[row] === 0) continue;
      const position = input.cameraPositions.subarray(3 * row, 3 * row + 3);
      const observation = input.observations.subarray(2 * row, 2 * row + 2);
      if (
        !position.every(Number.isFinite) ||
        !(position[2] > minimumDepth) ||
        !observation.every(Number.isFinite)
      ) {
        failure = INVALID_INPUT;
        break;
      }
      const {residual, jacobian} = linearizePoseObservation(position, observation);
      const radius = Math.hypot(...residual);
      const weight = huberScale > 0 && radius > huberScale ? huberScale / radius : 1;
      const loss = getPoseLoss(radius, huberScale);
      if (!Number.isFinite(loss)) {
        failure = NUMERICAL_FAILURE;
        break;
      }
      currentLosses[slot] = loss;
      objective += loss;
      usableCount++;
      for (const [component, derivatives] of jacobian.entries()) {
        for (let matrixRow = 0; matrixRow < size; matrixRow++) {
          right[matrixRow] -= weight * derivatives[matrixRow] * residual[component];
          for (let column = 0; column <= matrixRow; column++) {
            gram[matrixRow * size + column] +=
              weight * derivatives[matrixRow] * derivatives[column];
          }
        }
      }
    }
    if (failure) {
      flags[batch] = failure;
      continue;
    }
    if (!Number.isFinite(Math.fround(objective))) {
      flags[batch] = NUMERICAL_FAILURE;
      continue;
    }
    diagnostics[diagnostic] = objective;
    diagnostics[diagnostic + 2] = objective;
    if (usableCount < 3) {
      flags[batch] = RANK_DEFICIENT;
      continue;
    }
    if (!gram.every(Number.isFinite) || !right.every(Number.isFinite)) {
      flags[batch] = NUMERICAL_FAILURE;
      continue;
    }
    const scales = Float64Array.from(
      {length: size},
      (_, row) => 1 / Math.sqrt(gram[row * (size + 1)])
    );
    const undamped = scales.every(Number.isFinite) && factorPoseNormalMatrix(gram, scales, 0);
    if (!undamped) {
      flags[batch] = RANK_DEFICIENT;
      continue;
    }
    const stationary = right.every(value => value === 0);
    const factor = dampingValue > 0 ? factorPoseNormalMatrix(gram, scales, dampingValue) : undamped;
    if (!factor) {
      flags[batch] = NUMERICAL_FAILURE;
      continue;
    }
    const candidate = solvePoseFactor(factor, scales, right);
    if (!candidate.every(value => Number.isFinite(Math.fround(value)))) {
      flags[batch] = NUMERICAL_FAILURE;
      continue;
    }
    flags[batch] = VALID;
    if (stationary) {
      flags[batch] |= STATIONARY;
      continue;
    }

    const appliedStep = Float32Array.from(candidate);
    const trial = getTrialObjectives(
      input,
      firstObservation,
      observationCount,
      appliedStep,
      minimumDepth,
      huberScale,
      currentLosses
    );
    if (Number.isFinite(Math.fround(trial.objective))) {
      diagnostics[diagnostic + 1] = trial.objective;
      if (trial.change < 0) {
        step.set(appliedStep, batch * size);
        diagnostics[diagnostic + 2] = trial.objective;
        diagnostics[diagnostic + 3] = Math.max(minimumDamping, dampingValue / 2);
        flags[batch] |= ACCEPTED_STEP;
        continue;
      }
    } else {
      flags[batch] |= TRIAL_INVALID;
    }
    const nextDamping = Math.min(
      maximumDamping,
      dampingValue === 0 ? POSE_DAMPING_RESTART : 4 * dampingValue
    );
    diagnostics[diagnostic + 3] = nextDamping;
    if (nextDamping === maximumDamping) flags[batch] |= DAMPING_LIMIT_REACHED;
  }
  return output;
}

/** Float64 CPU twin for CPU-resident pose batches; same ports as the GPU operation. */
export class CPUPoseLeastSquaresOperation extends CPUAnalysisOperation {
  constructor(props: PoseLeastSquaresOperationProps) {
    const {id, inputs, output, shape} = getPoseLeastSquaresOperationPorts(props);
    validateCPUPoseLeastSquaresShape(id, shape);
    super({
      id,
      inputs,
      outputs: {
        [output.step]: {
          type: 'vector',
          format: 'float32',
          length: shape.batchCount * POSE_STEP_COMPONENT_COUNT
        },
        [output.diagnostics]: {type: 'vector', format: 'float32x4', length: shape.batchCount},
        [output.flags]: {type: 'vector', format: 'uint32', length: shape.batchCount}
      },
      execute: ({inputs: values}) => {
        const result = computePoseLeastSquaresOnCPU(
          {
            cameraPositions: getCPUOperationFloat32Rows(id, values, 'cameraPositions', 'float32x3'),
            observations: getCPUOperationFloat32Rows(id, values, 'observations', 'float32x2'),
            mask: getCPUOperationUint32Rows(id, values, 'mask'),
            damping: getCPUOperationFloat32Rows(id, values, 'damping'),
            parameters: getCPUOperationFloat32Rows(id, values, 'parameters')
          },
          shape
        );
        return {
          [output.step]: result.step,
          [output.diagnostics]: result.diagnostics,
          [output.flags]: result.flags
        };
      }
    });
  }
}
