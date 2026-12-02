// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPURasterConservativeRemapping} from '../../../src/raster-analysis/remote-sensing/gpu-raster-conservative-remapping';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRemoteSensingHarness} from './remote-sensing-test-utils';

it('preserves half-cell overlap weights and values when both grids move by 2^50', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const results = [];
  for (const translation of [0, 2 ** 50]) {
    const harness = createRemoteSensingHarness(device);
    results.push(
      await harness.run(
        new GPURasterConservativeRemapping({
          source: {width: 2, height: 1, origin: [translation, translation], spacing: [1, 1]},
          destination: {
            width: 1,
            height: 1,
            origin: [translation + 0.5, translation],
            spacing: [1, 1]
          },
          values: harness.input([0, 10]),
          normalization: 'destination-area',
          preparedWeights: {
            indices: harness.output('indices', 'uint32', 4),
            areas: harness.output('areas', 'float32', 4)
          },
          output: {
            values: harness.output('values', 'float32', 1),
            coveredArea: harness.output('coveredArea', 'float32', 1),
            status: harness.output('status', 'uint32', 1)
          }
        })
      )
    );
  }
  expect(results[1]).toEqual(results[0]);
  expect(results[0]).toEqual({
    indices: [0, 1, 0xffffffff, 0xffffffff],
    areas: [0.5, 0.5, 0, 0],
    values: [5],
    coveredArea: [1],
    status: [0]
  });
});

it('normalizes by the destination area captured before the caller changes spacing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRemoteSensingHarness(device);
  const spacing: [number, number] = [1, 1];
  const contributor = new GPURasterConservativeRemapping({
    source: {width: 1, height: 1, origin: [0, 0], spacing: [1, 1]},
    destination: {width: 1, height: 1, origin: [0, 0], spacing},
    values: harness.input([8]),
    normalization: 'destination-area',
    output: {
      values: harness.output('values', 'float32', 1),
      coveredArea: harness.output('coveredArea', 'float32', 1),
      status: harness.output('status', 'uint32', 1)
    }
  });
  spacing[0] = 2;
  expect(await harness.run(contributor)).toEqual({values: [8], coveredArea: [1], status: [0]});
});
