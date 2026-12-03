// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type GeometryDecisionKind = 'orientation' | 'incircle';
type DecisionKind = GeometryDecisionKind | 'threshold';
export type DecisionInput = {
  /** Original coordinates for geometry. Packed binary32 centers and errors for threshold. */
  words: readonly number[];
  operands?: readonly [estimate: number, threshold: number];
};
type DecisionCase = DecisionInput & {
  gpu: number;
  cpu: number;
};

const MINIMUM_COORDINATE = 2 ** -8;
const MINIMUM_COORDINATE_SPACING = 2 ** -31;
const MINIMUM_SUBNORMAL = 2 ** -149;
const BINARY32_SPACING_AT_ONE = 2 ** -23;
const CANCELLATION_SPACING = 2 ** -25;

export const ORIENTATION_ROUNDING_REVERSAL: DecisionCase = {
  words: [0, 1, 1, 1 + (3 * BINARY32_SPACING_AT_ONE) / 8, 2, 1 + (5 * BINARY32_SPACING_AT_ONE) / 8],
  gpu: 2,
  cpu: -1
};
export const ORIENTATION_ENCODED_OVERFLOW: DecisionCase = {
  words: [0, 0, 1, 0, 0, 2 ** 128],
  gpu: 2,
  cpu: 1
};
export const ORIENTATION_BINARY64_CANCELLATION: DecisionCase = {
  words: [
    16,
    16,
    0.25,
    0.25 + CANCELLATION_SPACING,
    0.25 + CANCELLATION_SPACING,
    0.25 + 2 * CANCELLATION_SPACING
  ],
  gpu: 2,
  cpu: -1
};
export const THRESHOLD_ROUNDING_BOUNDARY: DecisionInput = {
  words: [1 + 9 * BINARY32_SPACING_AT_ONE, BINARY32_SPACING_AT_ONE / 2, 1, 0]
};

export const DECISION_CASES: Record<DecisionKind, readonly DecisionCase[]> = {
  orientation: [
    {words: [0, 0, 3, 0, 1, 2], gpu: 1, cpu: 1},
    {words: [0, 0, 1, 2, 3, 0], gpu: -1, cpu: -1},
    {words: [0, 0, 1, 1, 2, 2 + 2 ** -22], gpu: 2, cpu: 1},
    {words: [1, 1, 2, 2, 3, 3], gpu: 2, cpu: 0},
    {words: [0, 0, 1, 0, 0, MINIMUM_SUBNORMAL], gpu: 2, cpu: 1},
    {words: [2 ** 20, 0, 0, 2 ** 20, 0, 0], gpu: 1, cpu: 1},
    {words: [2 ** 21, 0, 0, 2 ** 20, 0, 0], gpu: 2, cpu: 1},
    {words: [0, 0, 1, 0, NaN, 1], gpu: 2, cpu: 2},
    ORIENTATION_ROUNDING_REVERSAL,
    ORIENTATION_ENCODED_OVERFLOW,
    ORIENTATION_BINARY64_CANCELLATION
  ],
  incircle: [
    {words: [0, 0, 2, 0, 0, 2, 1, 1], gpu: 1, cpu: 1},
    {words: [0, 0, 0, 2, 2, 0, 1, 1], gpu: -1, cpu: -1},
    {words: [0, 0, 2, 0, 0, 2, 3, 3], gpu: -1, cpu: -1},
    {words: [0, 0, 2, 0, 0, 2, 2, 2 - 2 ** -23], gpu: 2, cpu: 1},
    {words: [0, 0, 2, 0, 0, 2, 2, 2], gpu: 2, cpu: 0},
    {words: [0, 0, 1, 0, 2, 0, 0, 1], gpu: 1, cpu: 1},
    {words: [0, 0, 2, 0, 0, 2, 1 + 2 ** -25, 1], gpu: 2, cpu: 1},
    {
      words: [
        MINIMUM_COORDINATE,
        MINIMUM_COORDINATE,
        MINIMUM_COORDINATE + 2 * MINIMUM_COORDINATE_SPACING,
        MINIMUM_COORDINATE,
        MINIMUM_COORDINATE,
        MINIMUM_COORDINATE + 2 * MINIMUM_COORDINATE_SPACING,
        MINIMUM_COORDINATE + MINIMUM_COORDINATE_SPACING,
        MINIMUM_COORDINATE + MINIMUM_COORDINATE_SPACING
      ],
      gpu: 1,
      cpu: 1
    }
  ],
  threshold: [
    {words: [0, 2, 0, 0], gpu: -1, cpu: -1},
    {words: [2, 1, 0.25, 0.125], gpu: 1, cpu: 1, operands: [1.875, 1.125]},
    {words: [1.25, 1, 0.25, 0], gpu: 2, cpu: 0, operands: [1, 1]},
    {words: [1.5, 1, 0.375, 0.25], gpu: 2, cpu: -1, operands: [1.125, 1.25]},
    {words: [2, 1, -0.25, 0], gpu: 2, cpu: 1},
    {words: [MINIMUM_SUBNORMAL, 0, 0, 0], gpu: 2, cpu: 1},
    {words: [1, 0, MINIMUM_SUBNORMAL, 0], gpu: 2, cpu: 1},
    {words: [Infinity, 1, 0, 0], gpu: 2, cpu: 2},
    {words: [2 ** 100, -(2 ** 100), 0, 0], gpu: 1, cpu: 1},
    {words: [-0, 0, -0, 0], gpu: 2, cpu: 0},
    {words: [1 + 2 ** -23, 1, 0, 0], gpu: 1, cpu: 1},
    {words: [2 ** -100 + 2 ** -123, 2 ** -100, 0, 0], gpu: 1, cpu: 1},
    {words: [1, 1, 2 ** -52, 0], gpu: 2, cpu: 1, operands: [1 + 2 ** -52, 1]}
  ]
};

/** Convert a finite binary64 coordinate to an integer in units of 2^-1074. */
function getBinary64Integer(coordinate: number): bigint | undefined {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, coordinate);
  const bits = view.getBigUint64(0);
  const exponent = Number((bits >> 52n) & 0x7ffn);
  if (exponent === 0x7ff) return undefined;
  const fraction = bits & 0xfffffffffffffn;
  const magnitude = exponent === 0 ? fraction : (fraction | (1n << 52n)) << BigInt(exponent - 1);
  return bits >> 63n === 0n ? magnitude : -magnitude;
}

/** Laplace expansion of the unshifted homogeneous matrix, in exact integer arithmetic. */
function getDeterminant(matrix: readonly (readonly bigint[])[]): bigint {
  if (matrix.length === 1) return matrix[0][0];
  return matrix[0].reduce((sum, coefficient, column) => {
    const minor = matrix.slice(1).map(row => row.filter((_, index) => index !== column));
    const term = coefficient * getDeterminant(minor);
    return column % 2 === 0 ? sum + term : sum - term;
  }, 0n);
}

function getReferenceGeometryDecision(
  kind: GeometryDecisionKind,
  coordinates: ArrayLike<number>
): -1 | 0 | 1 | 2 {
  const matrix = [];
  for (let index = 0; index < coordinates.length; index += 2) {
    const horizontal = getBinary64Integer(coordinates[index]);
    const vertical = getBinary64Integer(coordinates[index + 1]);
    if (horizontal === undefined || vertical === undefined) return 2;
    matrix.push(
      kind === 'orientation'
        ? [horizontal, vertical, 1n]
        : [horizontal, vertical, horizontal * horizontal + vertical * vertical, 1n]
    );
  }
  const exact = getDeterminant(matrix);
  return exact === 0n ? 0 : exact > 0n ? 1 : -1;
}

/** Compare against the original source operands, independent of the shared CPU predicates. */
export function getReferenceDecision(kind: DecisionKind, fixture: DecisionInput): -1 | 0 | 1 | 2 {
  if (kind !== 'threshold') return getReferenceGeometryDecision(kind, fixture.words);
  const [estimate, threshold] = fixture.operands ?? fixture.words;
  if (!Number.isFinite(estimate) || !Number.isFinite(threshold)) return 2;
  return estimate === threshold ? 0 : estimate < threshold ? -1 : 1;
}

/** Oracle for plain binary32 narrowing. Finiteness is checked after encoding. */
export function getEncodedGeometryReferenceDecision(
  kind: GeometryDecisionKind,
  fixture: DecisionInput
) {
  return getReferenceGeometryDecision(kind, Float32Array.from(fixture.words));
}
