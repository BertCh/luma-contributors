// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUTrajectoryRecursionsOperation} from '../../../src/gpu-spatial-analysis/trajectory-recursion/gpu-trajectory-recursions-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

it.each([
  {
    coordinates: [0, 1024, -1024],
    times: [0, 1024, 3072],
    radius: 1,
    residence: 3,
    passage: 1,
    translation: 2 ** 100
  },
  {
    coordinates: [1, 0, 2 ** -26],
    times: [0, 1, 2],
    radius: 2,
    residence: 2,
    passage: 2,
    translation: 2 ** 126
  }
])('preserves recursion residence time under a common spatial translation of $translation', async ({
  coordinates,
  times,
  radius,
  residence,
  passage,
  translation
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const executeCrossing = async (origin: number) => {
    const result = await runOperationGraph(device, {
      inputs: {
        positions: {
          format: 'float32x2',
          values: Float32Array.from(coordinates.flatMap(coordinate => [coordinate, origin]))
        },
        timestamps: {format: 'float32', values: Float32Array.from(times)},
        trackOffsets: {format: 'uint32', values: Uint32Array.of(0, 3)},
        radii: {format: 'float32', values: Float32Array.of(radius)}
      },
      operations: [
        new GPUTrajectoryRecursionsOperation({
          positions: 'positions',
          timestamps: 'timestamps',
          trackOffsets: 'trackOffsets',
          radii: 'radii',
          rowCount: 3,
          radiusCount: 1,
          timestampFormat: 'float32',
          output: {residenceTimes: 'residence', firstPassageTimes: 'passage'}
        })
      ],
      outputs: ['residence', 'passage']
    });
    return {residence: result['residence'][0], passage: result['passage'][0]};
  };
  const untranslated = await executeCrossing(0);
  expect(untranslated).toEqual({residence, passage});
  expect(await executeCrossing(translation)).toEqual(untranslated);
});
