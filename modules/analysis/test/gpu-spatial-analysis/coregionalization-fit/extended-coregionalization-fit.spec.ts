// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {CoregionalizationFitOptions} from '../../../src/dataframe-analysis/pair-statistics/coregionalization-parameters';
import {
  CPUCoregionalizationFitOperation,
  type CPUCoregionalizationFitInput
} from '../../../src/dataframe-analysis/pair-statistics/cpu-coregionalization-fit-operation';
import {
  GPUCoregionalizationFitOperation,
  type CoregionalizationFitOperationProps
} from '../../../src/dataframe-analysis/pair-statistics/gpu-coregionalization-fit-operation';
import {runOperationGraph, type OperationGraphRows} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  EXTENDED_SWEEP_CASES,
  getExtendedFitMaximumError,
  getExtendedMixedScaleCase,
  getExtendedOverflowCase,
  getExtendedProjectionCase,
  getExtendedSweepCase,
  reconstructExtendedFitMatrices
} from './extended-coregionalization-oracle';

async function runExtendedFit(
  {input, options}: {input: CPUCoregionalizationFitInput; options: CoregionalizationFitOptions},
  Operation:
    | typeof GPUCoregionalizationFitOperation
    | typeof CPUCoregionalizationFitOperation = GPUCoregionalizationFitOperation
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: CoregionalizationFitOperationProps = {
    ...options,
    distances: 'distances',
    semivariances: 'semivariances',
    pairCounts: 'pairCounts',
    parameters: 'parameters',
    output: {
      matrices: 'matrices',
      loadings: 'loadings',
      diagnostics: 'diagnostics',
      status: {
        validity: 'validity',
        iterationCount: 'iterationCount',
        converged: 'converged',
        iterationLimitReached: 'iterationLimitReached',
        invalidCount: 'invalidCount'
      }
    }
  };
  const operation = new Operation(props);
  props.layout = 'standard';
  props.variableCount = 2;
  props.structureCount = 1;
  return runOperationGraph(device, {
    inputs: {
      distances: {format: 'float32', values: input.distances},
      semivariances: {format: 'float32', values: input.semivariances},
      pairCounts: {format: 'uint32', values: input.pairCounts},
      parameters: {format: 'float32', values: input.parameters}
    },
    operations: [operation],
    outputs: ['matrices', 'loadings', 'diagnostics', ...Object.values(props.output.status)]
  });
}

it.each([
  0, 1, 4
])('GPU fits the signed 8×8 fixture with a %i-sweep budget', async maximumIterations => {
  const fixture = getExtendedProjectionCase(maximumIterations);
  const result = await runExtendedFit(fixture);
  // Compare every matrix entry and the Gram matrix of the loadings, whose basis can vary.
  expect(getExtendedFitMaximumError(result['matrices'], fixture.matrices)).toBeLessThan(2e-5);
  expect(
    getExtendedFitMaximumError(
      reconstructExtendedFitMatrices(result['loadings'], 8),
      fixture.matrices
    )
  ).toBeLessThan(2e-5);
  expect(result['diagnostics'][0]).toBeCloseTo(fixture.residual, 4);
  expect(result['diagnostics'][1]).toBeCloseTo(fixture.relativeChange, 5);
  expect(Array.from(result['diagnostics'].subarray(2))).toEqual([2, 4]);
  expect(result['validity']).toEqual(Uint32Array.of(1));
  expect(result['invalidCount']).toEqual(Uint32Array.of(1));
  expect(result['iterationCount']).toEqual(Uint32Array.of(fixture.iterationCount));
  expect(result['converged']).toEqual(Uint32Array.of(fixture.converged));
  expect(result['iterationLimitReached']).toEqual(Uint32Array.of(fixture.iterationLimitReached));
});

function expectExtendedSweepResult(
  result: Record<string, OperationGraphRows>,
  fixture: ReturnType<typeof getExtendedSweepCase>,
  absoluteTolerance: number,
  diagnosticDigits: number
): void {
  expect(getExtendedFitMaximumError(result['matrices'], fixture.matrices)).toBeLessThan(
    absoluteTolerance
  );
  expect(
    getExtendedFitMaximumError(
      reconstructExtendedFitMatrices(result['loadings'], 6),
      fixture.matrices
    )
  ).toBeLessThan(absoluteTolerance);
  expect(result['diagnostics'][0]).toBeCloseTo(fixture.residual, diagnosticDigits);
  expect(result['diagnostics'][1]).toBeCloseTo(fixture.relativeChange, diagnosticDigits);
  expect(Array.from(result['diagnostics'].subarray(2))).toEqual([2, 4]);
  expect(result['validity']).toEqual(Uint32Array.of(1));
  expect(result['invalidCount']).toEqual(Uint32Array.of(0));
  expect(result['iterationCount']).toEqual(Uint32Array.of(fixture.options.maximumIterations));
  expect(result['converged']).toEqual(Uint32Array.of(0));
  expect(result['iterationLimitReached']).toEqual(Uint32Array.of(1));
}

it.each(
  EXTENDED_SWEEP_CASES
)('GPU updates %i sweeps with the spherical block in slot %i', async (maximumIterations, sphericalSlot) => {
  const fixture = getExtendedSweepCase(maximumIterations, sphericalSlot);
  expectExtendedSweepResult(await runExtendedFit(fixture), fixture, 2e-5, 4);
});

it('CPU operation matches every output of the eight-block oracle', async () => {
  const fixture = getExtendedSweepCase(4);
  expectExtendedSweepResult(
    await runExtendedFit(fixture, CPUCoregionalizationFitOperation),
    fixture,
    1e-6,
    6
  );
});

it('GPU preserves the coupled pair beside a 2^24 diagonal with negligible residual', async () => {
  const fixture = getExtendedMixedScaleCase();
  const result = await runExtendedFit(fixture);
  expect(result['matrices'][55]).toBeCloseTo(1, 5);
  expect(result['matrices'][62]).toBeCloseTo(1, 5);
  expect(getExtendedFitMaximumError(result['matrices'], fixture.matrices)).toBeLessThan(2e-5);
  expect(
    getExtendedFitMaximumError(
      reconstructExtendedFitMatrices(result['loadings'], 8),
      fixture.matrices
    )
  ).toBeLessThan(2e-5);
  expect(result['diagnostics'][0]).toBeCloseTo(0, 10);
  expect(result['validity']).toEqual(Uint32Array.of(1));
  expect(result['iterationCount']).toEqual(Uint32Array.of(2));
  expect(result['converged']).toEqual(Uint32Array.of(1));
  expect(result['iterationLimitReached']).toEqual(Uint32Array.of(0));
});

it.each([
  ['GPU', GPUCoregionalizationFitOperation],
  ['CPU', CPUCoregionalizationFitOperation]
] as const)('%s operation publishes every invalid output when the eighth total sill overflows float32', async (_backend, Operation) => {
  const result = await runExtendedFit(getExtendedOverflowCase(), Operation);
  expect(result['matrices']).toHaveLength(288);
  expect(result['loadings']).toHaveLength(288);
  expect(result['matrices'].every(Number.isNaN)).toBe(true);
  expect(result['loadings'].every(Number.isNaN)).toBe(true);
  expect(Array.from(result['diagnostics'])).toEqual([Number.NaN, Number.NaN, 1, 1]);
  expect(result['validity']).toEqual(Uint32Array.of(0));
  expect(result['invalidCount']).toEqual(Uint32Array.of(0));
  expect(result['iterationCount']).toEqual(Uint32Array.of(0));
  expect(result['converged']).toEqual(Uint32Array.of(0));
  expect(result['iterationLimitReached']).toEqual(Uint32Array.of(0));
});
