// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateRequirement
} from '../kernels/gpu-contributor-utils';

export const CERTIFIED_DECISION_ID = 'certified-decision';

/** The GPU withheld a sign, or a CPU fallback still could not decide the row. */
export const CERTIFIED_DECISION_UNCERTAIN = 2;

/** Negative, zero, positive, or unresolved. Zero is written only by the CPU fallback. */
export type CertifiedDecision = -1 | 0 | 1 | typeof CERTIFIED_DECISION_UNCERTAIN;

export type GPUCertifiedDecisionKind = 'orientation' | 'incircle' | 'threshold';

/** The largest input record is eight words. Keep that binding within the core WebGPU limit. */
export const MAXIMUM_CERTIFIED_DECISION_ROW_COUNT = getCoreBindingElementLimit(
  8 * Uint32Array.BYTES_PER_ELEMENT
);

export const CERTIFIED_DECISION_WORD_COUNT = Object.freeze({
  orientation: 6,
  incircle: 8,
  threshold: 4
} satisfies Record<GPUCertifiedDecisionKind, number>);

// The range guard recognizes this word before casting coordinates to f32. Encoding it in
// a narrowed coordinate keeps the packed row stride the same for both source precisions.
const INEXACT_COORDINATE_WORD = 0x7fc00000;

export function getCertifiedDecisionRowCount(
  id: string,
  kind: GPUCertifiedDecisionKind,
  wordCount: number,
  name: string
): number {
  validateRequirement(
    id,
    typeof kind === 'string' && Object.hasOwn(CERTIFIED_DECISION_WORD_COUNT, kind),
    'kind must be orientation, incircle, or threshold'
  );
  const wordsPerRow = CERTIFIED_DECISION_WORD_COUNT[kind];
  const rowCount = wordCount / wordsPerRow;
  validateCapacity(
    id,
    `${name}.length / ${wordsPerRow} (${kind} row count)`,
    rowCount,
    0,
    MAXIMUM_CERTIFIED_DECISION_ROW_COUNT
  );
  return rowCount;
}

/**
 * Packs geometry from original `Float64Array` coordinates. Each inexact conversion marks its
 * entire row for CPU recheck. Supply a `Float32Array` only when its coordinates are the source
 * values. Binary32 inputs return a zero-copy uint32 view.
 *
 * Geometry rows are successive (x, y) pairs. Threshold rows require a `Float32Array` of
 * estimate, threshold, estimate error and threshold error. Encode each error as a nonnegative
 * float32 upper bound that includes any narrowing of its center.
 */
export function getGPUCertifiedDecisionParameterValues(
  kind: GPUCertifiedDecisionKind,
  values: Float32Array | Float64Array
): Uint32Array {
  const arrayType = ArrayBuffer.isView(values) ? Object.prototype.toString.call(values) : '';
  const isFloat32 = arrayType === '[object Float32Array]';
  validateRequirement(
    CERTIFIED_DECISION_ID,
    isFloat32 || (kind !== 'threshold' && arrayType === '[object Float64Array]'),
    kind === 'threshold'
      ? 'values must be a Float32Array for threshold'
      : 'values must be a Float32Array or Float64Array for geometry'
  );
  getCertifiedDecisionRowCount(CERTIFIED_DECISION_ID, kind, values.length, 'values');
  if (isFloat32) return new Uint32Array(values.buffer, values.byteOffset, values.length);

  const coordinates = Float32Array.from(values);
  const words = new Uint32Array(coordinates.buffer);
  for (let index = 0; index < coordinates.length; index++) {
    if (coordinates[index] !== values[index]) words[index] = INEXACT_COORDINATE_WORD;
  }
  return words;
}
