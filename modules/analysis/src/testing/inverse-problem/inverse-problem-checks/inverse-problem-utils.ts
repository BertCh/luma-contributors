// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../analysis-core/kernels/analysis-validation-error';
import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** A CPU function or asynchronous GPU adapter. Its input is a private copy for this call. */
export type InverseProblemVectorOperator = (
  input: Float64Array
) => ArrayLike<number> | PromiseLike<ArrayLike<number>>;

/** Maximum length of a general-purpose test vector, bounding each host snapshot to 512 KiB. */
export const INVERSE_PROBLEM_MAXIMUM_VECTOR_LENGTH = 65_536;

export function copyTestVector(
  id: string,
  name: string,
  values: ArrayLike<number>,
  expectedLength?: number,
  maximumLength = INVERSE_PROBLEM_MAXIMUM_VECTOR_LENGTH
): Float64Array {
  const length = values?.length;
  if (expectedLength === undefined) {
    validateCapacity(id, `${name}.length`, length, 1, maximumLength);
  } else {
    validateRequirement(
      id,
      length === expectedLength,
      `${name}.length must equal ${expectedLength}`
    );
  }
  const copy = new Float64Array(length);
  for (let index = 0; index < length; index++) {
    const value = values[index];
    validateRequirement(id, Number.isFinite(value), `${name}[${index}] must be a finite number`);
    copy[index] = value;
  }
  return copy;
}

export function validateTestTolerance(id: string, name: string, value: number): void {
  validateRequirement(id, Number.isFinite(value) && value >= 0, `${name} must be finite and >= 0`);
}

export function validatePositiveTestNumber(id: string, name: string, value: number): void {
  validateRequirement(id, Number.isFinite(value) && value > 0, `${name} must be finite and > 0`);
}

export function meetsTestTolerance(
  absoluteError: number,
  scale: number,
  absoluteTolerance: number,
  relativeTolerance: number
): boolean {
  return (
    absoluteError <= absoluteTolerance ||
    (scale > 0 &&
      relativeTolerance > 0 &&
      (absoluteError - absoluteTolerance) / scale <= relativeTolerance)
  );
}
