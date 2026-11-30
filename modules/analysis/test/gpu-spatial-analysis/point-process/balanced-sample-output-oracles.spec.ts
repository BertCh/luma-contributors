// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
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

it('direct unit-ticket selection matches stratified ranks bitwise at tied codes and non-divisible N/K', async () => {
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
  const ranked = await runPoisonedOperation(
    device,
    new GPUSpatialBalancedSampleOperation({...props, strata: 'strata'}),
    {...inputs, strata: {format: 'uint32', values: new Uint32Array(5)}},
    Object.values(props.output)
  );
  expect(direct).toEqual(ranked);
  // The tied rows keep their input order, but row 1 sorts before both. Using the rank as
  // the input row would select ID 12 in place of ID 99 on the last draw.
  expect(Array.from(direct['selected'])).toEqual([23, 4, 99]);
  expect(Array.from(direct['status'])).toEqual([3, 0]);
  expect(Array.from(direct['probabilities'])).toEqual(new Array(3).fill(Math.fround(3 / 5)));
});
