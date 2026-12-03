// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {expect, it, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../../src/testing/gpu-contributor-test-utils';
import {
  AdjointDotProductCheck,
  type AdjointDotProductCheckProps,
  FiniteDifferenceGradientCheck,
  type FiniteDifferenceGradientCheckProps,
  TwinExperiment,
  type TwinExperimentProps
} from '../../../src/testing/inverse-problem/index';
import {
  applyLinearAdjoint,
  exponentialCentralRelativeError,
  exponentialDecay,
  linearObservations,
  quadraticGradient,
  quadraticObjective,
  recoverLinearParameters,
  sampleObservationPerturbation
} from './analytic-models';
import {withGradientSumsAdapter} from './gradient-sums-adapter.test-utils';

const twinProps: TwinExperimentProps = {
  forward: linearObservations,
  invert: recoverLinearParameters,
  trueParameters: [2, -1],
  noise: {seed: 8, sample: sampleObservationPerturbation},
  recoveryTolerance: 1 / 128,
  parameterRelativeTolerance: 1 / 256
};

const gradientProps: FiniteDifferenceGradientCheckProps = {
  objective: quadraticObjective,
  gradient: quadraticGradient,
  parameters: [1.25, -0.5],
  minimumStepSize: 0.03125,
  maximumStepSize: 0.5,
  stepSizeCount: 3,
  absoluteTolerance: 1e-10,
  relativeTolerance: 1e-10
};

const adjointProps: AdjointDotProductCheckProps = {
  applyJacobian: linearObservations,
  applyAdjoint: applyLinearAdjoint,
  parameterProbe: [2, -1],
  observationProbe: [-2, 3, 0.5],
  absoluteTolerance: 0,
  relativeTolerance: 0
};

const twinRefusals: [Partial<TwinExperimentProps>, string][] = [
  [{forward: undefined}, 'forward must be a function'],
  [{invert: undefined}, 'invert must be a function'],
  [{recoveryTolerance: -1}, 'recoveryTolerance must be finite and >= 0'],
  [{parameterRelativeTolerance: NaN}, 'parameterRelativeTolerance must be finite and >= 0'],
  [{parameterScaleFloor: 0}, 'parameterScaleFloor must be finite and > 0'],
  [
    {noise: {seed: 4294967296, sample: sampleObservationPerturbation}},
    'noise.seed must be an integer in [0, 4294967295]'
  ],
  [
    {noise: {seed: 1, sample: undefined as unknown as typeof sampleObservationPerturbation}},
    'noise.sample must be a function'
  ],
  [{trueParameters: []}, 'trueParameters.length must be an integer in [1, 65536]'],
  [{trueParameters: [Number.POSITIVE_INFINITY]}, 'trueParameters[0] must be a finite number']
];

for (const [overrides, message] of twinRefusals) {
  it(`refuses twin construction when ${message}`, () => {
    expect(() => new TwinExperiment({...twinProps, ...overrides})).toThrow(
      `inverse-problem-twin-experiment ${message}`
    );
  });
}

const gradientRefusals: [Partial<FiniteDifferenceGradientCheckProps>, string][] = [
  [{objective: undefined}, 'objective must be a function'],
  [{gradient: undefined}, 'gradient must be a function'],
  [{absoluteTolerance: Infinity}, 'absoluteTolerance must be finite and >= 0'],
  [{relativeTolerance: -1}, 'relativeTolerance must be finite and >= 0'],
  [
    {assumeConstantObjective: null as unknown as boolean},
    'assumeConstantObjective must be a boolean'
  ],
  [{gradientScaleFloor: 0}, 'gradientScaleFloor must be finite and > 0'],
  [{minimumStepSize: 0}, 'minimumStepSize must be finite and > 0'],
  [{maximumStepSize: NaN}, 'maximumStepSize must be finite and > 0'],
  [{minimumStepSize: 0.5}, 'minimumStepSize must be less than maximumStepSize'],
  [{stepSizeCount: 33}, 'stepSizeCount must be an integer in [2, 32]'],
  [
    {minimumStepSize: 1, maximumStepSize: 1 + Number.EPSILON},
    'minimumStepSize and maximumStepSize must admit stepSizeCount distinct log-spaced steps'
  ],
  [{parameters: new Float64Array(65)}, 'parameters.length must be an integer in [1, 64]'],
  [{parameters: [NaN]}, 'parameters[0] must be a finite number']
];

for (const [overrides, message] of gradientRefusals) {
  it(`refuses gradient-check construction when ${message}`, () => {
    expect(() => new FiniteDifferenceGradientCheck({...gradientProps, ...overrides})).toThrow(
      `inverse-problem-gradient-check ${message}`
    );
  });
}

const adjointRefusals: [Partial<AdjointDotProductCheckProps>, string][] = [
  [{applyJacobian: undefined}, 'applyJacobian must be a function'],
  [{applyAdjoint: undefined}, 'applyAdjoint must be a function'],
  [{absoluteTolerance: NaN}, 'absoluteTolerance must be finite and >= 0'],
  [{relativeTolerance: -1}, 'relativeTolerance must be finite and >= 0'],
  [{parameterProbe: []}, 'parameterProbe.length must be an integer in [1, 65536]'],
  [{observationProbe: [NaN]}, 'observationProbe[0] must be a finite number'],
  [{parameterProbe: [0, -0]}, 'parameterProbe must contain at least one nonzero entry'],
  [{observationProbe: [0, 0, 0]}, 'observationProbe must contain at least one nonzero entry']
];

for (const [overrides, message] of adjointRefusals) {
  it(`refuses adjoint-check construction when ${message}`, () => {
    expect(() => new AdjointDotProductCheck({...adjointProps, ...overrides})).toThrow(
      `inverse-problem-adjoint-check ${message}`
    );
  });
}

it('recovers signed parameters from seeded observations and includes the tolerance endpoints', async () => {
  const experiment = new TwinExperiment(twinProps);
  const result = await experiment.run();
  expect(result.cleanObservations).toEqual(new Float64Array([5, -5, -2]));
  expect(result.observations).toEqual(new Float64Array([5 + 2 / 128, -5 - 1 / 128, -2 + 5 / 128]));
  expect(result.recoveredParameters).toEqual(new Float64Array([2 + 1 / 128, -1]));
  expect(result.recoveryError).toBe(1 / 128);
  expect(result.relativeErrorPerParameter).toEqual(new Float64Array([1 / 256, 0]));
  expect(result.status).toEqual({complete: true, passed: true});
  expect(await experiment.run()).toEqual(result);

  const changedSeed = await new TwinExperiment({
    ...twinProps,
    noise: {...twinProps.noise!, seed: 9}
  }).run();
  expect(changedSeed.observations).toEqual(new Float64Array([5 + 3 / 128, -5, -2 + 6 / 128]));
  expect(changedSeed.status.passed).toBe(false);
});

it('fails the recovery norm and the per-parameter tolerance independently', async () => {
  const normFailure = await new TwinExperiment({...twinProps, recoveryTolerance: 1 / 256}).run();
  expect(normFailure.status).toEqual({complete: true, passed: false});

  const nearZero = await new TwinExperiment({
    ...twinProps,
    trueParameters: [-2, 0],
    invert: () => [-2, 0.25],
    noise: undefined,
    recoveryTolerance: 0.25,
    parameterRelativeTolerance: 1,
    parameterScaleFloor: 0.125
  }).run();
  expect(nearZero.recoveryError).toBe(0.25);
  expect(nearZero.relativeErrorPerParameter).toEqual(new Float64Array([0, 2]));
  expect(nearZero.status).toEqual({complete: true, passed: false});
});

it('snapshots construction values and isolates input, reusable callback results and caller-owned output', async () => {
  const trueParameters = new Float64Array([2, -1]);
  const noise = {seed: 8, sample: sampleObservationPerturbation};
  const recovered = new Float64Array(2);
  const experiment = new TwinExperiment({
    ...twinProps,
    trueParameters,
    noise,
    forward: async parameters => {
      const observations = linearObservations(parameters);
      parameters.fill(NaN);
      return observations;
    },
    invert: async observations => {
      recovered.set(recoverLinearParameters(observations));
      observations.fill(NaN);
      return recovered;
    }
  });
  trueParameters.fill(99);
  noise.seed = 9;

  const first = await experiment.run();
  expect(first.status.passed).toBe(true);
  const second = await experiment.run();
  expect(second).toEqual(first);
  first.recoveredParameters.fill(99);
  expect(second.recoveredParameters).toEqual(new Float64Array([2 + 1 / 128, -1]));
  expect(recovered).toEqual(second.recoveredParameters);
});

it('snapshots the seed and preserves the receiver of a class-based sampler', async () => {
  class NoiseSampler {
    seed = 8;
    #multiplier = 1;

    sample(seed: number, observationIndex: number): number {
      return this.#multiplier * sampleObservationPerturbation(seed, observationIndex);
    }
  }
  const noise = new NoiseSampler();
  const experiment = new TwinExperiment({...twinProps, noise});
  noise.seed = 9;
  const first = await experiment.run();
  expect(first.recoveredParameters).toEqual(new Float64Array([2 + 1 / 128, -1]));
  expect(await experiment.run()).toEqual(first);
});

it('includes small recovery errors in the norm regardless of their position', async () => {
  const smallErrors = Array<number>(8).fill(2 ** -27);
  for (const recovered of [
    [1, ...smallErrors],
    [...smallErrors, 1]
  ]) {
    const result = await new TwinExperiment({
      ...twinProps,
      trueParameters: new Float64Array(9),
      invert: () => recovered,
      noise: undefined,
      recoveryTolerance: 1,
      parameterRelativeTolerance: 1,
      parameterScaleFloor: 1
    }).run();
    expect(result.recoveryError).toBe(1 + Number.EPSILON);
    expect(result.status.passed).toBe(false);
  }
});

it('rejects a nonzero parameter error at zero tolerance even if its relative error underflows', async () => {
  const result = await new TwinExperiment({
    ...twinProps,
    trueParameters: [0],
    forward: () => [0],
    invert: () => [2 ** -100],
    noise: undefined,
    recoveryTolerance: 1,
    parameterRelativeTolerance: 0,
    parameterScaleFloor: 2 ** 1000
  }).run();
  expect(result.recoveryError).toBe(2 ** -100);
  expect(result.relativeErrorPerParameter).toEqual(new Float64Array([0]));
  expect(result.status.passed).toBe(false);
});

it('checks every component of a coupled quadratic and rejects a swapped gradient', async () => {
  const correct = await new FiniteDifferenceGradientCheck(gradientProps).run();
  expect(correct.gradient).toEqual(new Float64Array([13.75, -20]));
  expect(correct.status).toEqual({
    complete: true,
    validity: true,
    asymmetric: false,
    noisy: false,
    passed: true
  });
  expect(correct.bestRelativeError).toBeLessThan(1e-12);
  expect(correct.steps.map(step => step.meetsTolerance)).toEqual([true, true, true]);

  const swapped = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    gradient: () => [-20, 13.75]
  }).run();
  expect(swapped.bestRelativeError).toBeCloseTo(33.75 / 13.75, 12);
  expect(swapped.steps[1].centralDifferenceOrder).toBeCloseTo(0, 10);
  expect(swapped.status.passed).toBe(false);
});

it('measures central derivative error and a separate Taylor remainder for exponential decay', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: exponentialDecay,
    gradient: () => [-Math.exp(-1)],
    maximumStepSize: 0.125,
    minimumStepSize: 0.001953125,
    stepSizeCount: 4,
    relativeTolerance: 2e-5
  }).run();

  expect(result.status).toEqual({
    complete: true,
    validity: true,
    asymmetric: false,
    noisy: false,
    passed: true
  });
  expect(result.steps[0].centralDifferenceOrder).toBeNull();
  expect(result.steps[0].taylorOrder).toBeNull();
  for (const [index, step] of result.steps.entries()) {
    const expectedStep = 0.125 / 4 ** index;
    expect(step.stepSize).toBeCloseTo(expectedStep, 15);
    expect(step.relativeError).toBeCloseTo(exponentialCentralRelativeError(expectedStep), 12);
    const expectedRemainder = Math.exp(-1) * (Math.expm1(-expectedStep) + expectedStep);
    expect(step.taylorRemainder).toBeCloseTo(expectedRemainder, 14);
    if (index > 0) {
      const previousStep = 4 * expectedStep;
      const previousRemainder = Math.exp(-1) * (Math.expm1(-previousStep) + previousStep);
      expect(step.taylorOrder).toBeCloseTo(
        Math.log(previousRemainder / expectedRemainder) / Math.log(4),
        8
      );
      expect(step.centralDifferenceOrder).not.toBeNull();
      expect(Math.abs(step.centralDifferenceOrder! - 2)).toBeLessThan(0.001);
    }
  }
  expect(result.bestStepSize).toBe(0.001953125);
  expect(result.bestRelativeError).toBeCloseTo(exponentialCentralRelativeError(0.001953125), 12);
});

it('rejects false central agreement at a cusp and accepts the stationary smooth quadratic', async () => {
  const props: FiniteDifferenceGradientCheckProps = {
    ...gradientProps,
    parameters: [0],
    gradient: () => [0]
  };
  const cusp = await new FiniteDifferenceGradientCheck({
    ...props,
    objective: ([parameter]) => Math.abs(parameter)
  }).run();
  expect(cusp.bestRelativeError).toBe(0);
  expect(cusp.bestStepSize).toBe(props.minimumStepSize);
  expect(cusp.steps.every(step => step.meetsTolerance)).toBe(true);
  expect(cusp.status).toEqual({
    complete: true,
    validity: true,
    asymmetric: true,
    noisy: false,
    passed: false
  });

  const smooth = await new FiniteDifferenceGradientCheck({
    ...props,
    objective: ([parameter]) => parameter ** 2
  }).run();
  expect(smooth.bestRelativeError).toBe(0);
  for (const [index, step] of smooth.steps.entries()) {
    expect(step.taylorRemainder).toBeCloseTo(step.stepSize ** 2, 14);
    expect(step.centralDifferenceOrder).toBeNull();
    if (index > 0) expect(step.taylorOrder).toBeCloseTo(2, 12);
  }
  expect(smooth.status.asymmetric).toBe(false);
  expect(smooth.status.passed).toBe(true);
});

it('rejects isolated coarse agreement for a wrong cubic gradient', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [0],
    objective: ([value]) => value ** 3,
    gradient: () => [0.25],
    maximumStepSize: 0.5,
    minimumStepSize: 0.125,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.steps.map(step => step.meetsTolerance)).toEqual([true, false, false]);
  expect(result.bestStepSize).toBe(0.5);
  expect(result.bestRelativeError).toBe(0);
  expect(result.status).toEqual({
    complete: true,
    validity: true,
    asymmetric: false,
    noisy: false,
    passed: false
  });
});

it('allows refined slope-gap decay to clear an early increase for a smooth quartic', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [0],
    objective: ([value]) => value ** 2 - (15 * value ** 4) / 16,
    gradient: () => [0],
    maximumStepSize: 1,
    minimumStepSize: 1 / 16,
    stepSizeCount: 5
  }).run();
  expect(result.bestRelativeError).toBe(0);
  expect(result.steps.every(step => step.meetsTolerance)).toBe(true);
  expect(result.steps[1].relativeSlopeGap).toBeGreaterThan(result.steps[0].relativeSlopeGap!);
  expect(result.status.asymmetric).toBe(false);
  expect(result.status.passed).toBe(true);
});

it('disqualifies a rounded flat readback that agrees with an incorrect zero gradient', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: ([value]) => Math.fround(value),
    gradient: () => [0],
    maximumStepSize: 0.125,
    minimumStepSize: 2 ** -28,
    stepSizeCount: 2,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.bestStepSize).toBe(0.125);
  expect(result.steps.map(step => step.validity)).toEqual([true, false]);
  expect(result.status).toEqual({
    complete: false,
    validity: true,
    asymmetric: false,
    noisy: true,
    passed: false
  });
});

it('reports an entirely flat float32 sweep as inconclusive', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [0],
    objective: ([value]) => Math.fround(2 ** 24 + value),
    gradient: () => [0],
    maximumStepSize: 0.1,
    minimumStepSize: 0.001,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.bestRelativeError).toBeNull();
  expect(result.steps.every(step => !step.validity)).toBe(true);
  expect(result.status).toEqual({
    complete: false,
    validity: false,
    asymmetric: false,
    noisy: true,
    passed: false
  });
});

it('preserves a cusp detected before float32 readbacks lose resolution', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [0],
    objective: ([value]) => Math.fround(2 ** 23 + Math.abs(value)),
    gradient: () => [0],
    maximumStepSize: 4,
    minimumStepSize: 0.25,
    stepSizeCount: 5,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.steps.map(step => step.validity)).toEqual([true, true, true, false, false]);
  expect(result.status).toEqual({
    complete: false,
    validity: true,
    asymmetric: true,
    noisy: true,
    passed: false
  });
});

it('disqualifies a finer stencil when only one previously resolved side goes flat', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: ([value]) => Math.fround(value),
    gradient: () => [1],
    maximumStepSize: 0.125,
    minimumStepSize: 2 ** -25 + 2 ** -27,
    stepSizeCount: 2,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.steps.map(step => step.validity)).toEqual([true, false]);
  expect(result.status.noisy).toBe(true);
  expect(result.status.passed).toBe(false);
});

it('accepts corroborating flat readbacks when the caller declares the objective constant', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: () => 1,
    gradient: () => [0],
    assumeConstantObjective: true,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.status).toEqual({
    complete: true,
    validity: true,
    asymmetric: false,
    noisy: false,
    passed: true
  });
});

it('flags deteriorating float32 stencils even when the coarsest derivative is exact', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: ([value]) => Math.fround(value),
    gradient: () => [1],
    maximumStepSize: 0.125,
    minimumStepSize: 0.0001,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.bestStepSize).toBe(0.125);
  expect(result.bestRelativeError).toBe(0);
  expect(result.steps.map(step => step.validity)).toEqual([true, true, true]);
  expect(result.status).toEqual({
    complete: true,
    validity: true,
    asymmetric: false,
    noisy: true,
    passed: false
  });
});

it('flags a finer error after two exact stencils corroborate the gradient', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: ([value]) => Math.fround(value),
    gradient: () => [1],
    maximumStepSize: 2 ** -4,
    minimumStepSize: 9 * 2 ** -26,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.steps.map(step => step.meetsTolerance)).toEqual([true, true, false]);
  expect(result.status.complete).toBe(true);
  expect(result.status.noisy).toBe(true);
  expect(result.status.passed).toBe(false);
});

it('flags float32 roundoff in finer stencils while retaining a usable coarse result', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: ([parameter]) => Math.fround(parameter),
    gradient: () => [1],
    maximumStepSize: 0.125,
    minimumStepSize: 2 ** -28,
    stepSizeCount: 6
  }).run();
  expect(result.bestRelativeError).toBe(0);
  expect(result.bestStepSize).toBeGreaterThan(2 ** -28);
  expect(result.steps.at(-1)?.relativeError).toBeNull();
  expect(result.status).toEqual({
    complete: false,
    validity: true,
    asymmetric: false,
    noisy: true,
    passed: true
  });
});

it('detects a cusp even when a different coordinate dominates the slope-gap curve', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [0, 0],
    gradient: () => [0, 0],
    objective: ([first, second]) => Math.abs(first) + 1e9 * second ** 2
  }).run();
  expect(result.bestRelativeError).toBe(0);
  expect(result.steps[0].relativeSlopeGap).toBe(1e21);
  expect(result.status.asymmetric).toBe(true);
  expect(result.status.passed).toBe(false);
});

it('keeps a zero tolerance exact even when the relative error underflows', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [0],
    objective: () => 0,
    gradient: () => [Number.MIN_VALUE],
    assumeConstantObjective: true,
    gradientScaleFloor: Number.MAX_VALUE,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.bestRelativeError).toBe(0);
  expect(result.status.passed).toBe(false);
});

it('refuses to certify a zero gradient when stencil weighting erases subnormal slopes', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [0],
    objective: ([value]) => Number.MIN_VALUE * value,
    gradient: () => [0],
    maximumStepSize: 2,
    minimumStepSize: 1,
    stepSizeCount: 2,
    absoluteTolerance: 0,
    relativeTolerance: 0
  }).run();
  expect(result.steps.map(step => step.validity)).toEqual([false, false]);
  expect(result.bestRelativeError).toBeNull();
  expect(result.status.passed).toBe(false);
});

it('distinguishes an unusable sweep from a failed tolerance check', async () => {
  const result = await new FiniteDifferenceGradientCheck({
    ...gradientProps,
    parameters: [1],
    objective: ([parameter]) => parameter,
    gradient: () => [1],
    maximumStepSize: 2 ** -57,
    minimumStepSize: 2 ** -61
  }).run();
  expect(result.bestStepSize).toBeNull();
  expect(result.bestRelativeError).toBeNull();
  expect(result.steps.every(step => !step.validity && step.taylorOrder === null)).toBe(true);
  expect(result.status).toEqual({
    complete: false,
    validity: false,
    asymmetric: false,
    noisy: false,
    passed: false
  });
});

it('checks both signed dot products for a rectangular operator and detects an incorrect adjoint', async () => {
  const correct = await new AdjointDotProductCheck(adjointProps).run();
  expect(correct).toEqual({
    jacobianDotProduct: -26,
    adjointDotProduct: -26,
    absoluteError: 0,
    relativeError: 0,
    status: {complete: true, passed: true}
  });

  const incorrect = await new AdjointDotProductCheck({
    ...adjointProps,
    applyAdjoint: ([first, second, third]) => [
      2 * first - second + third,
      first + 3 * second + 4 * third
    ]
  }).run();
  expect(incorrect.jacobianDotProduct).toBe(-26);
  expect(incorrect.adjointDotProduct).toBe(-22);
  expect(incorrect.absoluteError).toBe(4);
  expect(incorrect.relativeError).toBeCloseTo(4 / 26, 14);
  expect(incorrect.status).toEqual({complete: true, passed: false});
});

it('retains a small dot-product term through cancellation and handles two zero dots', async () => {
  const cancellation = await new AdjointDotProductCheck({
    ...adjointProps,
    parameterProbe: [1],
    observationProbe: [1, 1, 1],
    applyJacobian: () => [1e20, 1, -1e20],
    applyAdjoint: () => [1]
  }).run();
  expect(cancellation.jacobianDotProduct).toBe(1);
  expect(cancellation.status.passed).toBe(true);

  const zero = await new AdjointDotProductCheck({
    ...adjointProps,
    applyJacobian: () => [0, 0, 0],
    applyAdjoint: () => [0, 0]
  }).run();
  expect(zero.relativeError).toBe(0);
  expect(zero.status.passed).toBe(true);
});

it('reports the factor-of-two adjoint discrepancy below the product range as unusable', async () => {
  const result = await new AdjointDotProductCheck({
    ...adjointProps,
    parameterProbe: [2 ** -600],
    observationProbe: [2 ** -600],
    applyJacobian: ([value]) => [value],
    applyAdjoint: ([value]) => [2 * value]
  }).run();
  expect(result).toEqual({
    jacobianDotProduct: null,
    adjointDotProduct: null,
    absoluteError: null,
    relativeError: null,
    status: {complete: false, passed: false}
  });
});

it.each([
  0, 2
])('detects a rounded product discrepancy with a dot-product offset of %i', async offset => {
  const displacement = 2 ** -27;
  const productError = 2 ** -54;
  const props = {
    ...adjointProps,
    parameterProbe: [1],
    observationProbe: [1 - displacement, -1, 1],
    applyJacobian: () => [1 + displacement, 1, offset],
    applyAdjoint: () => [offset]
  };
  const result = await new AdjointDotProductCheck(props).run();
  expect(result.jacobianDotProduct).toBe(offset - productError);
  expect(result.adjointDotProduct).toBe(offset);
  expect(result.absoluteError).toBe(productError);
  expect(result.status).toEqual({complete: true, passed: false});

  const atTolerance = await new AdjointDotProductCheck({
    ...props,
    absoluteTolerance: productError
  }).run();
  expect(atTolerance.status).toEqual({complete: true, passed: true});

  const atRelativeTolerance = await new AdjointDotProductCheck({
    ...props,
    relativeTolerance: productError / Math.max(productError, offset)
  }).run();
  expect(atRelativeTolerance.status).toEqual({complete: true, passed: true});
});

it.each([
  2, 4
])('releases the headless fixture buffers after allocation %i throws', async failureAt => {
  const device = createNullWebGPUDevice();
  const acquired: Buffer[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const failure = new Error('injected fixture buffer allocation failure');
  let allocationCount = 0;
  const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    allocationCount++;
    if (allocationCount === failureAt) throw failure;
    const buffer = createBuffer(props);
    acquired.push(buffer);
    return buffer;
  });
  try {
    const run = withGradientSumsAdapter(device, 2, 3, () =>
      withGradientSumsAdapter(device, 3, 2, async () => {
        throw new Error('injected allocation failure was not reached');
      })
    );
    await expect(run).rejects.toThrow(failure);
    expect(allocations).toHaveBeenCalledTimes(failureAt);
    expect(acquired).toHaveLength(failureAt - 1);
    for (const buffer of acquired) expect(buffer.destroyed).toBe(true);
  } finally {
    allocations.mockRestore();
    for (const buffer of acquired) {
      if (!buffer.destroyed) buffer.destroy();
    }
    device.destroy();
  }
});

it('refuses invalid outputs from synchronous and asynchronous adapters', async () => {
  await expect(new TwinExperiment({...twinProps, forward: () => []}).run()).rejects.toThrow(
    'inverse-problem-twin-experiment forward result.length must be an integer in [1, 65536]'
  );
  await expect(new TwinExperiment({...twinProps, invert: async () => [2]}).run()).rejects.toThrow(
    'inverse-problem-twin-experiment invert result.length must equal 2'
  );
  await expect(
    new TwinExperiment({...twinProps, noise: {seed: 0, sample: () => NaN}}).run()
  ).rejects.toThrow(
    'inverse-problem-twin-experiment noise.sample result at index 0 must be a finite number'
  );
  await expect(
    new FiniteDifferenceGradientCheck({...gradientProps, objective: () => NaN}).run()
  ).rejects.toThrow(
    'inverse-problem-gradient-check objective result at parameters must be a finite number'
  );
  await expect(
    new FiniteDifferenceGradientCheck({...gradientProps, gradient: async () => [1, NaN]}).run()
  ).rejects.toThrow('inverse-problem-gradient-check gradient result[1] must be a finite number');
  await expect(
    new AdjointDotProductCheck({...adjointProps, applyJacobian: async () => [0, 0]}).run()
  ).rejects.toThrow('inverse-problem-adjoint-check applyJacobian result.length must equal 3');
  await expect(
    new AdjointDotProductCheck({...adjointProps, applyAdjoint: () => [0, Infinity]}).run()
  ).rejects.toThrow('inverse-problem-adjoint-check applyAdjoint result[1] must be a finite number');
});
