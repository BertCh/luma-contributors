// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  AdjointDotProductCheck,
  FiniteDifferenceGradientCheck,
  TwinExperiment
} from '../../../src/testing/inverse-problem/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  applyLinearAdjoint,
  linearObservations,
  quadraticGradient,
  quadraticObjective,
  recoverLinearParameters,
  sampleObservationPerturbation
} from './analytic-models';

import {withGradientSumsAdapter} from './gradient-sums-adapter.test-utils';

it('checks a GPU-reduced signed least-squares gradient and a replayed zero gradient against the CPU oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGradientSumsAdapter(device, 2, 2, async sumTerms => {
    const gpuGradient = ([first, second]: Float64Array) => {
      const firstResidual = 2 * first - second + 1.25;
      const secondResidual = -first + 3 * second - 2.5;
      return sumTerms([2 * firstResidual, -firstResidual, -secondResidual, 3 * secondResidual]);
    };
    for (const parameters of [
      [1.25, -0.5],
      [-0.25, 0.75]
    ]) {
      const props = {
        parameters,
        objective: quadraticObjective,
        absoluteTolerance: 1e-10,
        relativeTolerance: 1e-10,
        minimumStepSize: 0.03125,
        maximumStepSize: 0.5,
        stepSizeCount: 3
      };
      const cpu = await new FiniteDifferenceGradientCheck({
        ...props,
        gradient: quadraticGradient
      }).run();
      const gpu = await new FiniteDifferenceGradientCheck({...props, gradient: gpuGradient}).run();

      // Both GPU gradients are binary-exact, including the zero at the stationary point.
      expect(gpu).toEqual(cpu);
      expect(gpu.status.passed).toBe(true);
      expect(gpu.steps.map(step => step.meetsTolerance)).toEqual([true, true, true]);
    }
  });
});

it('rejects false zero-gradient agreement after a GPU float32 objective readback goes flat', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGradientSumsAdapter(device, 1, 1, async sumTerms => {
    const props = {
      parameters: [1],
      gradient: () => [0],
      minimumStepSize: 2 ** -28,
      maximumStepSize: 0.125,
      stepSizeCount: 2,
      absoluteTolerance: 0,
      relativeTolerance: 0
    };
    const cpu = await new FiniteDifferenceGradientCheck({
      ...props,
      objective: ([value]) => Math.fround(value)
    }).run();
    const gpu = await new FiniteDifferenceGradientCheck({
      ...props,
      objective: async ([value]) => (await sumTerms([value]))[0]
    }).run();
    expect(gpu).toEqual(cpu);
    expect(gpu.steps.map(step => step.validity)).toEqual([true, false]);
    expect(gpu.status).toEqual({
      complete: false,
      validity: true,
      asymmetric: false,
      noisy: true,
      passed: false
    });
  });
});

it('uses GPU graph adapters for synthetic observations and both sides of a rectangular adjoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGradientSumsAdapter(device, 2, 3, async sumObservations => {
    await withGradientSumsAdapter(device, 3, 2, async sumParameters => {
      const gpuForward = ([first, second]: Float64Array) =>
        sumObservations([2 * first, -first, first, -second, 3 * second, 4 * second]);
      const gpuAdjoint = ([first, second, third]: Float64Array) =>
        sumParameters([2 * first, -first, -second, 3 * second, third, 4 * third]);
      const twinProps = {
        trueParameters: [2, -1],
        noise: {seed: 8, sample: sampleObservationPerturbation},
        invert: recoverLinearParameters,
        recoveryTolerance: 1 / 128,
        parameterRelativeTolerance: 1 / 256
      };
      const cpuTwin = await new TwinExperiment({...twinProps, forward: linearObservations}).run();
      const gpuTwin = await new TwinExperiment({...twinProps, forward: gpuForward}).run();
      // Every GPU input, sum and observation perturbation in this case is binary-exact.
      expect(gpuTwin).toEqual(cpuTwin);
      expect(gpuTwin.recoveredParameters).toEqual(new Float64Array([2 + 1 / 128, -1]));
      expect(gpuTwin.status.passed).toBe(true);

      const adjointProps = {
        parameterProbe: [2, -1],
        observationProbe: [-2, 3, 0.5],
        absoluteTolerance: 0,
        relativeTolerance: 0
      };
      const cpuAdjoint = await new AdjointDotProductCheck({
        ...adjointProps,
        applyJacobian: linearObservations,
        applyAdjoint: applyLinearAdjoint
      }).run();
      const gpuAdjointResult = await new AdjointDotProductCheck({
        ...adjointProps,
        applyJacobian: gpuForward,
        applyAdjoint: gpuAdjoint
      }).run();
      expect(gpuAdjointResult).toEqual(cpuAdjoint);
      expect(gpuAdjointResult.jacobianDotProduct).toBe(-26);
      expect(gpuAdjointResult.status.passed).toBe(true);
    });
  });
});
