// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {computeSpatialBalancedSampleOnCPU} from '../../../src/gpu-spatial-analysis/point-process/cpu-spatial-balanced-sample-operation';
import {GPUSpatialBalancedSampleOperation} from '../../../src/gpu-spatial-analysis/point-process/gpu-spatial-balanced-sample-operation';
import {requireTestDevice} from '../../utils/require-test-device';
import {runPoisonedOperation} from './output-oracle-harness';
import {
  BALANCED_PROPS,
  expectBalancedOracle,
  getBalancedInputs,
  FRACTIONAL_BALANCED_PROPS,
  FRACTIONAL_BALANCED_INPUTS,
  expectFractionalBalancedOracle
} from './balanced-sample-output-oracles-fixture';

it('GPU balanced sampling preserves certainty IDs, unit probabilities and frame invalidation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const invalid of [false, true])
    expectBalancedOracle(
      await runPoisonedOperation(
        device,
        new GPUSpatialBalancedSampleOperation(BALANCED_PROPS),
        getBalancedInputs(invalid),
        Object.values(BALANCED_PROPS.output)
      ),
      invalid
    );
});

it('GPU balanced sampling distinguishes probability from inverse design weight', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  expectFractionalBalancedOracle(
    await runPoisonedOperation(
      device,
      new GPUSpatialBalancedSampleOperation(FRACTIONAL_BALANCED_PROPS),
      FRACTIONAL_BALANCED_INPUTS,
      Object.values(FRACTIONAL_BALANCED_PROPS.output)
    )
  );
});

it('unit-ticket selection matches explicit strata bitwise at tied codes and non-divisible N/K', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = {
    ...BALANCED_PROPS,
    rowCount: 5,
    allocations: [{stratumId: 0, sampleCount: 3}],
    strata: undefined
  };
  const inputs = {
    positions: {
      format: 'float32x2' as const,
      values: Float32Array.of(0, 0, 1, 1, 0, 0, 1, 0, 0, 1)
    },
    ids: {
      format: 'uint32' as const,
      values: Uint32Array.of(99, 12, 87, 23, 4)
    }
  };
  const direct = await runPoisonedOperation(
    device,
    new GPUSpatialBalancedSampleOperation(props),
    inputs,
    Object.values(props.output)
  );
  const stratified = await runPoisonedOperation(
    device,
    new GPUSpatialBalancedSampleOperation({...props, strata: 'strata'}),
    {...inputs, strata: {format: 'uint32', values: new Uint32Array(5)}},
    Object.values(props.output)
  );
  expect(direct).toEqual(stratified);
  // The tied rows keep their input order, but row 1 sorts before both. Using the rank as
  // the input row would select ID 12 in place of ID 99 on the last draw.
  expect(Array.from(direct['selected'])).toEqual([23, 4, 99]);
  expect(Array.from(direct['status'])).toEqual([3, 0]);
  expect(Array.from(direct['probabilities'])).toEqual(new Array(3).fill(Math.fround(3 / 5)));
});

it('walks weighted tickets in allocation order across tied codes and multiple sort workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 1032;
  // Two interleaved strata in reverse allocation order. Each has 516 rows and a step of
  // four. The sorted ticket intervals include both single-ticket and multi-ticket sites.
  const positions = Float32Array.from({length: rowCount * 2}, (_, index) => (index % 16) / 16);
  const frameIds = Uint32Array.from({length: rowCount}, (_, row) => row + 1000);
  const strata = Uint32Array.from({length: rowCount}, (_, row) => (row % 2 === 0 ? 3 : 9));
  const inclusionTickets = Uint32Array.from({length: rowCount}, (_, row) => (row % 4 < 2 ? 1 : 3));
  const props = {
    ...BALANCED_PROPS,
    rowCount,
    inclusionTickets: 'tickets',
    allocations: [
      {stratumId: 9, sampleCount: 258},
      {stratumId: 3, sampleCount: 258}
    ]
  };
  const expected = computeSpatialBalancedSampleOnCPU(
    {positions, frameIds, strata, inclusionTickets},
    props
  );
  const actual = await runPoisonedOperation(
    device,
    new GPUSpatialBalancedSampleOperation(props),
    {
      positions: {format: 'float32x2', values: positions},
      ids: {format: 'uint32', values: frameIds},
      strata: {format: 'uint32', values: strata},
      tickets: {format: 'uint32', values: inclusionTickets}
    },
    Object.values(props.output)
  );
  expect(Array.from(actual['status'])).toEqual([258, 0, 258, 0]);
  expect(new Set(actual['selected']).size).toBe(516);
  expect(actual['selected']).toEqual(expected.frameIds);
  expect(actual['probabilities']).toEqual(expected.inclusionProbabilities);
  for (const [index, weight] of expected.designWeights.entries()) {
    expect(Math.abs(actual['weights'][index] - weight)).toBeLessThanOrEqual(2e-6 * weight);
  }
});
