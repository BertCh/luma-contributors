// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  copyTestVector,
  type InverseProblemVectorOperator,
  validateTestTolerance
} from './inverse-problem-utils';

const CONTRIBUTOR_ID = 'inverse-problem-adjoint-check';
const MINIMUM_NORMAL_FLOAT64 = 2 ** -1022;
const FLOAT64_SIGNIFICAND_BITS = 53;
const FLOAT64_UNIT_EXPONENT = -1074;
const DOT_PRODUCT_UNIT_EXPONENT = 2 * FLOAT64_UNIT_EXPONENT;
const FLOAT64_UNIT_SHIFT = BigInt(-FLOAT64_UNIT_EXPONENT);
const FLOAT64_IMPLICIT_BIT = 1n << 52n;
const FLOAT64_FRACTION_MASK = FLOAT64_IMPLICIT_BIT - 1n;

export type AdjointDotProductCheckProps = {
  /** Applies the Jacobian at the caller's chosen point to the parameter probe. */
  applyJacobian: InverseProblemVectorOperator;
  /** Applies the transposed Jacobian at the same point to the observation probe. */
  applyAdjoint: InverseProblemVectorOperator;
  parameterProbe: ArrayLike<number>;
  observationProbe: ArrayLike<number>;
  absoluteTolerance: number;
  relativeTolerance: number;
};

export type AdjointDotProductCheckResult = {
  /** Dot products are rounded to float64. Numeric results are null on term underflow. */
  jacobianDotProduct: number | null;
  adjointDotProduct: number | null;
  /** Absolute difference of the exact dot products, rounded to float64. */
  absoluteError: number | null;
  /** Absolute error divided by the larger dot-product magnitude, or zero if both are zero. */
  relativeError: number | null;
  status: {
    /** Both products were finite and no nonzero term reached the underflow range. */
    complete: boolean;
    /** The exact dot-product discrepancy meets the configured tolerance. */
    passed: boolean;
  };
};

/** Checks the Euclidean identity for one caller-chosen pair using exact float64 product sums. */
export class AdjointDotProductCheck {
  private readonly props: Readonly<
    Omit<AdjointDotProductCheckProps, 'parameterProbe' | 'observationProbe'>
  >;
  private readonly parameterProbe: Float64Array;
  private readonly observationProbe: Float64Array;

  constructor(inputProps: AdjointDotProductCheckProps) {
    const {applyJacobian, applyAdjoint, absoluteTolerance, relativeTolerance} = inputProps;
    validateRequirement(
      CONTRIBUTOR_ID,
      typeof applyJacobian === 'function',
      'applyJacobian must be a function'
    );
    validateRequirement(
      CONTRIBUTOR_ID,
      typeof applyAdjoint === 'function',
      'applyAdjoint must be a function'
    );
    validateTestTolerance(CONTRIBUTOR_ID, 'absoluteTolerance', absoluteTolerance);
    validateTestTolerance(CONTRIBUTOR_ID, 'relativeTolerance', relativeTolerance);
    this.parameterProbe = copyTestVector(
      CONTRIBUTOR_ID,
      'parameterProbe',
      inputProps.parameterProbe
    );
    this.observationProbe = copyTestVector(
      CONTRIBUTOR_ID,
      'observationProbe',
      inputProps.observationProbe
    );
    validateRequirement(
      CONTRIBUTOR_ID,
      this.parameterProbe.some(value => value !== 0),
      'parameterProbe must contain at least one nonzero entry'
    );
    validateRequirement(
      CONTRIBUTOR_ID,
      this.observationProbe.some(value => value !== 0),
      'observationProbe must contain at least one nonzero entry'
    );
    this.props = {applyJacobian, applyAdjoint, absoluteTolerance, relativeTolerance};
  }

  async run(): Promise<AdjointDotProductCheckResult> {
    const {applyJacobian, applyAdjoint, absoluteTolerance, relativeTolerance} = this.props;
    const jacobian = copyTestVector(
      CONTRIBUTOR_ID,
      'applyJacobian result',
      await applyJacobian(this.parameterProbe.slice()),
      this.observationProbe.length
    );
    const adjoint = copyTestVector(
      CONTRIBUTOR_ID,
      'applyAdjoint result',
      await applyAdjoint(this.observationProbe.slice()),
      this.parameterProbe.length
    );
    const floatBits = new DataView(new ArrayBuffer(8));
    const jacobianUnits = dotProductUnits(jacobian, this.observationProbe, floatBits);
    const adjointUnits = dotProductUnits(this.parameterProbe, adjoint, floatBits);
    if (jacobianUnits === null || adjointUnits === null) {
      return {
        jacobianDotProduct: null,
        adjointDotProduct: null,
        absoluteError: null,
        relativeError: null,
        status: {complete: false, passed: false}
      };
    }
    const jacobianDotProduct = roundDotProductUnits(jacobianUnits);
    const adjointDotProduct = roundDotProductUnits(adjointUnits);
    const errorUnits = absoluteInteger(jacobianUnits - adjointUnits);
    const absoluteError = roundDotProductUnits(errorUnits);
    validateRequirement(
      CONTRIBUTOR_ID,
      Number.isFinite(jacobianDotProduct) &&
        Number.isFinite(adjointDotProduct) &&
        Number.isFinite(absoluteError),
      'dot-product absoluteError must be finite'
    );
    const scale = Math.max(Math.abs(jacobianDotProduct), Math.abs(adjointDotProduct));
    const jacobianMagnitude = absoluteInteger(jacobianUnits);
    const adjointMagnitude = absoluteInteger(adjointUnits);
    const scaleUnits = jacobianMagnitude > adjointMagnitude ? jacobianMagnitude : adjointMagnitude;
    const absoluteToleranceUnits = float64Units(absoluteTolerance, floatBits) << FLOAT64_UNIT_SHIFT;
    const relativeToleranceUnits = float64Units(relativeTolerance, floatBits);
    // Give the error and the relative allowance the same fixed-point units before comparing.
    const excessUnits = (errorUnits - absoluteToleranceUnits) << FLOAT64_UNIT_SHIFT;
    return {
      jacobianDotProduct,
      adjointDotProduct,
      absoluteError,
      relativeError: scale === 0 ? 0 : absoluteError / scale,
      status: {
        complete: true,
        passed: excessUnits <= relativeToleranceUnits * scaleUnits
      }
    };
  }
}

/** Every finite float64 is a signed integer multiple of 2^-1074. */
function float64Units(value: number, floatBits: DataView): bigint {
  floatBits.setFloat64(0, value);
  const bits = floatBits.getBigUint64(0);
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & FLOAT64_FRACTION_MASK;
  const magnitude =
    exponent === 0 ? fraction : (fraction | FLOAT64_IMPLICIT_BIT) << BigInt(exponent - 1);
  return bits >> 63n === 0n ? magnitude : -magnitude;
}

/** Sum the signed products in units of 2^-2148 so term roundoff cannot erase a discrepancy. */
function dotProductUnits(
  left: Float64Array,
  right: Float64Array,
  floatBits: DataView
): bigint | null {
  let sum = 0n;
  for (let index = 0; index < left.length; index++) {
    const leftValue = left[index];
    const rightValue = right[index];
    if (leftValue === 0 || rightValue === 0) continue;
    const product = leftValue * rightValue;
    if (Math.abs(product) < MINIMUM_NORMAL_FLOAT64) return null;
    validateRequirement(
      CONTRIBUTOR_ID,
      Number.isFinite(product),
      'dot-product absoluteError must be finite'
    );
    sum += float64Units(leftValue, floatBits) * float64Units(rightValue, floatBits);
  }
  return sum;
}

function absoluteInteger(value: bigint): bigint {
  return value < 0n ? -value : value;
}

function roundDotProductUnits(units: bigint): number {
  if (units === 0n) return 0;
  const magnitude = absoluteInteger(units);
  // Keep at most 53 significant bits with a spacing of at least one subnormal unit.
  const shift = Math.max(
    Number(FLOAT64_UNIT_SHIFT),
    magnitude.toString(2).length - FLOAT64_SIGNIFICAND_BITS
  );
  const significand = magnitude >> BigInt(shift);
  const remainder = magnitude - (significand << BigInt(shift));
  const midpoint = 1n << BigInt(shift - 1);
  const roundUp = remainder > midpoint || (remainder === midpoint && (significand & 1n) === 1n);
  const rounded = Number(significand + BigInt(roundUp)) * 2 ** (shift + DOT_PRODUCT_UNIT_EXPONENT);
  return units < 0n ? -rounded : rounded;
}
