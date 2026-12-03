// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../analysis-core/kernels/analysis-validation-error';
import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  copyTestVector,
  type InverseProblemVectorOperator,
  meetsTestTolerance,
  validatePositiveTestNumber,
  validateTestTolerance
} from './inverse-problem-utils';

const CONTRIBUTOR_ID = 'inverse-problem-gradient-check';

/** Caps a coordinate sweep at 2 * 64 * 32 + 1 objective evaluations. */
export const INVERSE_PROBLEM_MAXIMUM_GRADIENT_PARAMETER_COUNT = 64;
export const INVERSE_PROBLEM_MAXIMUM_GRADIENT_STEP_SIZE_COUNT = 32;

const MINIMUM_ASYMMETRY_ORDER = 0.5;
const NOISE_ERROR_GROWTH_FACTOR = 4;
const FORWARD_READBACK_RESOLVED = 1;
const BACKWARD_READBACK_RESOLVED = 2;

export type FiniteDifferenceGradientCheckProps = {
  objective: (parameters: Float64Array) => number | PromiseLike<number>;
  gradient: InverseProblemVectorOperator;
  parameters: ArrayLike<number>;
  absoluteTolerance: number;
  relativeTolerance: number;
  /** Allow flat stencils on coordinates known to be constant. Defaults to false. */
  assumeConstantObjective?: boolean;
  /** Denominator floor in the relative error and tolerance scale. Defaults to 1e-12. */
  gradientScaleFloor?: number;
  /** A step size multiplies max(1, abs(parameter)). Defaults to 1e-5. */
  minimumStepSize?: number;
  /** Defaults to 0.1. */
  maximumStepSize?: number;
  /** Number of log-spaced steps, including both endpoints. Defaults to 9. */
  stepSizeCount?: number;
};

export type FiniteDifferenceGradientCheckStep = {
  stepSize: number;
  /** Every coordinate stencil yielded a usable estimate and finite diagnostics. */
  validity: boolean;
  /** Maximum over coordinates of abs(central - supplied) / max(abs(supplied), gradientScaleFloor). */
  relativeError: number | null;
  /** Maximum scaled gap between forward and backward slopes, with the same scale as relativeError. */
  relativeSlopeGap: number | null;
  /** Observed order of the central derivative error relative to the previous step. */
  centralDifferenceOrder: number | null;
  /** Maximum over coordinates of abs(f(upper) - f(center) - forwardWidth * supplied). */
  taylorRemainder: number | null;
  /** Observed order of the one-sided Taylor remainder relative to the previous step. */
  taylorOrder: number | null;
  /** Every coordinate meets the configured absolute-plus-relative tolerance at this step. */
  meetsTolerance: boolean;
};

export type FiniteDifferenceGradientCheckResult = {
  gradient: Float64Array;
  steps: readonly FiniteDifferenceGradientCheckStep[];
  bestRelativeError: number | null;
  /** Step of least relative error. Ties select the finest step. Null if no stencil was usable. */
  bestStepSize: number | null;
  status: {
    /** All requested stencils were usable. */
    complete: boolean;
    /** At least one full estimate was usable. */
    validity: boolean;
    /** Material one-sided slope gap persisting across the last consecutive usable pair. */
    asymmetric: boolean;
    /** A readback was unresolved, or finer stencils showed material error growth. */
    noisy: boolean;
    /** The finest usable step and its immediate predecessor both meet tolerance, without asymmetry. */
    passed: boolean;
  };
};

type GradientStepMeasurement = {
  relativeError: number;
  relativeSlopeGap: number;
  taylorRemainder: number;
  meetsTolerance: boolean;
  /** One raw slope gap per coordinate; a zero here is within tolerance. */
  materialSlopeGaps: Float64Array;
};

/**
 * Compares a supplied gradient to a coordinate-wise central difference of a scalar objective.
 * A smooth objective normally has second-order truncation error in the central derivative.
 * Exact stencils, finite precision and incorrect gradients can obscure that order.
 * A stencil is unusable if weighting its one-sided slopes erases both contributions by underflow.
 */
export class FiniteDifferenceGradientCheck {
  private readonly objective: FiniteDifferenceGradientCheckProps['objective'];
  private readonly gradient: InverseProblemVectorOperator;
  private readonly parameters: Float64Array;
  private readonly stepSizes: readonly number[];
  private readonly absoluteTolerance: number;
  private readonly relativeTolerance: number;
  private readonly gradientScaleFloor: number;
  private readonly assumeConstantObjective: boolean;

  constructor(inputProps: FiniteDifferenceGradientCheckProps) {
    const {
      objective,
      gradient,
      absoluteTolerance,
      relativeTolerance,
      assumeConstantObjective = false,
      gradientScaleFloor = 1e-12,
      minimumStepSize = 1e-5,
      maximumStepSize = 0.1,
      stepSizeCount = 9
    } = inputProps;
    validateRequirement(
      CONTRIBUTOR_ID,
      typeof objective === 'function',
      'objective must be a function'
    );
    validateRequirement(
      CONTRIBUTOR_ID,
      typeof gradient === 'function',
      'gradient must be a function'
    );
    validateTestTolerance(CONTRIBUTOR_ID, 'absoluteTolerance', absoluteTolerance);
    validateTestTolerance(CONTRIBUTOR_ID, 'relativeTolerance', relativeTolerance);
    validateRequirement(
      CONTRIBUTOR_ID,
      typeof assumeConstantObjective === 'boolean',
      'assumeConstantObjective must be a boolean'
    );
    validatePositiveTestNumber(CONTRIBUTOR_ID, 'gradientScaleFloor', gradientScaleFloor);
    validatePositiveTestNumber(CONTRIBUTOR_ID, 'minimumStepSize', minimumStepSize);
    validatePositiveTestNumber(CONTRIBUTOR_ID, 'maximumStepSize', maximumStepSize);
    validateRequirement(
      CONTRIBUTOR_ID,
      minimumStepSize < maximumStepSize,
      'minimumStepSize must be less than maximumStepSize'
    );
    validateCapacity(
      CONTRIBUTOR_ID,
      'stepSizeCount',
      stepSizeCount,
      2,
      INVERSE_PROBLEM_MAXIMUM_GRADIENT_STEP_SIZE_COUNT
    );
    const stepSizes = [maximumStepSize];
    const logMaximum = Math.log(maximumStepSize);
    const logMinimum = Math.log(minimumStepSize);
    for (let index = 1; index < stepSizeCount - 1; index++) {
      const fraction = index / (stepSizeCount - 1);
      stepSizes.push(Math.exp(logMaximum * (1 - fraction) + logMinimum * fraction));
    }
    stepSizes.push(minimumStepSize);
    validateRequirement(
      CONTRIBUTOR_ID,
      stepSizes.every((step, index) => index === 0 || step < stepSizes[index - 1]),
      'minimumStepSize and maximumStepSize must admit stepSizeCount distinct log-spaced steps'
    );

    this.parameters = copyTestVector(
      CONTRIBUTOR_ID,
      'parameters',
      inputProps.parameters,
      undefined,
      INVERSE_PROBLEM_MAXIMUM_GRADIENT_PARAMETER_COUNT
    );
    this.objective = objective;
    this.gradient = gradient;
    this.stepSizes = stepSizes;
    this.absoluteTolerance = absoluteTolerance;
    this.relativeTolerance = relativeTolerance;
    this.gradientScaleFloor = gradientScaleFloor;
    this.assumeConstantObjective = assumeConstantObjective;
  }

  async run(): Promise<FiniteDifferenceGradientCheckResult> {
    const {parameters, objective, gradient} = this;
    const centerValue = await objective(parameters.slice());
    validateRequirement(
      CONTRIBUTOR_ID,
      Number.isFinite(centerValue),
      'objective result at parameters must be a finite number'
    );
    const supplied = copyTestVector(
      CONTRIBUTOR_ID,
      'gradient result',
      await gradient(parameters.slice()),
      parameters.length
    );

    const steps: FiniteDifferenceGradientCheckStep[] = [];
    let previousMeasurement: GradientStepMeasurement | null = null;
    const resolvedReadbackSides = new Uint8Array(parameters.length);
    let asymmetric = false;
    let hasUnresolvedReadback = false;
    let lastUsableIndex = -1;
    let bestIndex = -1;
    let bestRelativeError = Infinity;
    let improved = false;
    for (const stepSize of this.stepSizes) {
      const measurement = await this.measureStep(
        stepSize,
        centerValue,
        supplied,
        resolvedReadbackSides
      );
      hasUnresolvedReadback ||= measurement === 'unresolved-readback';
      const measured = measurement === 'unresolved-readback' ? null : measurement;
      const previous = steps.at(-1);
      const relativeError = measured?.relativeError ?? null;
      const taylorRemainder = measured?.taylorRemainder ?? null;
      if (previous && previousMeasurement && measured) {
        const previousGaps = previousMeasurement.materialSlopeGaps;
        asymmetric = measured.materialSlopeGaps.some((gap, index) => {
          const order = getConvergenceOrder(previousGaps[index], gap, previous.stepSize, stepSize);
          return order !== null && order < MINIMUM_ASYMMETRY_ORDER;
        });
      }
      if (measured) {
        lastUsableIndex = steps.length;
      }
      if (relativeError !== null && relativeError <= bestRelativeError) {
        improved ||= bestIndex >= 0 && relativeError < bestRelativeError;
        bestIndex = steps.length;
        bestRelativeError = relativeError;
      }
      steps.push({
        stepSize,
        validity: measured !== null,
        relativeError,
        relativeSlopeGap: measured?.relativeSlopeGap ?? null,
        centralDifferenceOrder: previous
          ? getConvergenceOrder(previous.relativeError, relativeError, previous.stepSize, stepSize)
          : null,
        taylorRemainder,
        taylorOrder: previous
          ? getConvergenceOrder(
              previous.taylorRemainder,
              taylorRemainder,
              previous.stepSize,
              stepSize
            )
          : null,
        meetsTolerance: measured?.meetsTolerance ?? false
      });
      previousMeasurement = measured;
    }

    const validity = bestIndex >= 0;
    const bestStep = steps[bestIndex];
    const corroborated = bestStep?.meetsTolerance && steps[bestIndex - 1]?.meetsTolerance;
    const noisy =
      hasUnresolvedReadback ||
      (validity &&
        steps.slice(bestIndex + 1).some((step, offset) => {
          if (!step.validity) return true;
          if (step.meetsTolerance || step.relativeError === null) return false;
          if (improved || corroborated) {
            return step.relativeError > NOISE_ERROR_GROWTH_FACTOR * bestRelativeError;
          }
          // A lone exact coarse fit can be accidental. Require further growth after the first
          // finer error to distinguish sharp deterioration from an isolated coarse agreement.
          const previousError = steps[bestIndex + offset].relativeError;
          return (
            bestStep.meetsTolerance &&
            bestRelativeError === 0 &&
            previousError !== null &&
            previousError > 0 &&
            step.relativeError > NOISE_ERROR_GROWTH_FACTOR * previousError
          );
        }));

    return {
      gradient: supplied,
      steps,
      bestRelativeError: validity ? bestRelativeError : null,
      bestStepSize: steps[bestIndex]?.stepSize ?? null,
      status: {
        complete: steps.every(step => step.validity),
        validity,
        asymmetric,
        noisy,
        passed:
          !asymmetric &&
          (steps[lastUsableIndex]?.meetsTolerance ?? false) &&
          (steps[lastUsableIndex - 1]?.meetsTolerance ?? false)
      }
    };
  }

  private async measureStep(
    stepSize: number,
    centerValue: number,
    supplied: Float64Array,
    resolvedReadbackSides: Uint8Array
  ): Promise<GradientStepMeasurement | 'unresolved-readback' | null> {
    const {
      parameters,
      objective,
      gradientScaleFloor,
      absoluteTolerance,
      relativeTolerance,
      assumeConstantObjective
    } = this;
    let relativeError = 0;
    let relativeSlopeGap = 0;
    let taylorRemainder = 0;
    let meetsTolerance = true;
    let hasUnresolvedReadback = false;
    const materialSlopeGaps = new Float64Array(parameters.length);

    for (let index = 0; index < parameters.length; index++) {
      const center = parameters[index];
      const halfWidth = stepSize * Math.max(1, Math.abs(center));
      const upper = center + halfWidth;
      const lower = center - halfWidth;
      const forwardWidth = upper - center;
      const backwardWidth = center - lower;
      const totalWidth = forwardWidth + backwardWidth;
      if (!(forwardWidth > 0 && backwardWidth > 0 && Number.isFinite(totalWidth))) return null;

      const upperParameters = parameters.slice();
      const lowerParameters = parameters.slice();
      upperParameters[index] = upper;
      lowerParameters[index] = lower;
      const upperValue = await objective(upperParameters);
      const lowerValue = await objective(lowerParameters);
      if (!Number.isFinite(upperValue) || !Number.isFinite(lowerValue)) return null;
      const currentSides =
        (upperValue === centerValue ? 0 : FORWARD_READBACK_RESOLVED) |
        (lowerValue === centerValue ? 0 : BACKWARD_READBACK_RESOLVED);
      const previousSides = resolvedReadbackSides[index];
      resolvedReadbackSides[index] |= currentSides;
      if (
        (previousSides & ~currentSides) !== 0 ||
        (currentSides === 0 && !assumeConstantObjective)
      ) {
        hasUnresolvedReadback = true;
        continue;
      }

      const forwardChange = upperValue - centerValue;
      const forwardSlope = forwardChange / forwardWidth;
      const backwardSlope = (centerValue - lowerValue) / backwardWidth;
      // Opposite-side weights are the derivative of the quadratic through the three
      // points when binary rounding makes the realized stencil widths unequal.
      const weightedForward = (backwardWidth / totalWidth) * forwardSlope;
      const weightedBackward = (forwardWidth / totalWidth) * backwardSlope;
      if (
        weightedForward === 0 &&
        weightedBackward === 0 &&
        (forwardSlope !== 0 || backwardSlope !== 0)
      ) {
        return null;
      }
      const central = weightedForward + weightedBackward;
      const scale = Math.max(Math.abs(supplied[index]), gradientScaleFloor);
      const difference = Math.abs(central - supplied[index]);
      const slopeGap = Math.abs(forwardSlope - backwardSlope);
      relativeError = Math.max(relativeError, difference / scale);
      relativeSlopeGap = Math.max(relativeSlopeGap, slopeGap / scale);
      taylorRemainder = Math.max(
        taylorRemainder,
        Math.abs(forwardChange - forwardWidth * supplied[index])
      );
      if (
        !Number.isFinite(relativeError) ||
        !Number.isFinite(relativeSlopeGap) ||
        !Number.isFinite(taylorRemainder)
      )
        return null;
      meetsTolerance &&= meetsTestTolerance(
        difference,
        scale,
        absoluteTolerance,
        relativeTolerance
      );
      if (!meetsTestTolerance(slopeGap, scale, absoluteTolerance, relativeTolerance)) {
        materialSlopeGaps[index] = slopeGap;
      }
    }
    if (hasUnresolvedReadback) return 'unresolved-readback';
    return {
      relativeError,
      relativeSlopeGap,
      taylorRemainder,
      meetsTolerance,
      materialSlopeGaps
    };
  }
}

function getConvergenceOrder(
  previousError: number | null,
  error: number | null,
  previousStep: number,
  step: number
): number | null {
  if (!previousError || !error) return null;
  const fractionalStepChange = (previousStep - step) / step;
  const logStepRatio = Number.isFinite(fractionalStepChange)
    ? Math.log1p(fractionalStepChange)
    : Math.log(previousStep) - Math.log(step);
  return (Math.log(previousError) - Math.log(error)) / logStepRatio;
}
