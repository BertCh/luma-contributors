// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {it} from 'vitest';
import {CPUSpatialLagImpactsOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/cpu-spatial-lag-impacts-operation';
import {GPUSpatialLagImpactsOperation} from '../../../src/gpu-spatial-analysis/spatial-regression/gpu-spatial-lag-impacts-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {expectRegressionRowsClose} from './regression-operation-test-utils';

for (const scene of ['ordinary', 'negative', 'boundary', 'failed', 'zero'] as const) {
  it(`impacts operations agree on ${scene} inputs (relative tolerance 3e-6)`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const outputs = [];
    for (const Operation of [GPUSpatialLagImpactsOperation, CPUSpatialLagImpactsOperation]) {
      outputs.push(
        await runOperationGraph(device, {
          inputs: {
            coefficients: {
              format: 'float32',
              values: Float32Array.of(
                9,
                99,
                2,
                99,
                -3,
                99,
                scene === 'boundary'
                  ? 0.5
                  : scene === 'zero'
                    ? 0
                    : scene === 'negative'
                      ? -0.25
                      : 0.25
              )
            },
            traces: {format: 'float32', values: Float32Array.of(0, 2, 0, 2, 0, 2, 0, 2)},
            sums: {format: 'float32', values: new Float32Array(8).fill(2)},
            norm: {format: 'float32', values: Float32Array.of(2)},
            status: {format: 'uint32', values: Uint32Array.of(scene === 'failed' ? 1 : 0)}
          },
          operations: [
            new Operation({
              coefficientStride: 2,
              rhoIndex: 3,
              predictorCount: 2,
              rowCount: 2,
              maximumPower: 8,
              coefficients: 'coefficients',
              traces: {powerTraces: 'traces', powerSums: 'sums', infinityNorm: 'norm'},
              status: 'status',
              output: {impacts: 'impacts'}
            })
          ],
          outputs: ['impacts']
        })
      );
    }
    expectRegressionRowsClose(outputs[0]['impacts'], outputs[1]['impacts'], 3e-6);
  });
}

it.each([
  {
    name: 'zero dependence with a large coefficient',
    beta: 2 ** 126,
    rho: 0,
    norm: 1,
    maximumPower: 4,
    expected: [2 ** 126, 0, 2 ** 126]
  },
  {
    name: 'only the published total overflows',
    beta: 1.5 * 2 ** 127,
    rho: 0.5,
    norm: 1,
    maximumPower: 4,
    expected: [1.0625 * 1.5 * 2 ** 127, 0.875 * 1.5 * 2 ** 127, Infinity]
  },
  {
    name: 'tiny dependence on a directed ring',
    beta: 1,
    rho: 2 ** -26,
    norm: 1,
    maximumPower: 4,
    expected: [1, 2 ** -26, 1]
  },
  {
    name: 'cancellation on a one-power directed ring',
    beta: 1,
    rho: Math.fround(2e-7),
    norm: 1,
    maximumPower: 1,
    expected: [1, Math.fround(2e-7), Math.fround(1 + Math.fround(2e-7))]
  },
  {
    name: 'underflow in the leading product on a one-power directed ring',
    beta: 2 ** 100,
    rho: 2 ** -100,
    norm: 2 ** -60,
    maximumPower: 1,
    expected: [2 ** 100, 2 ** -60, 2 ** 100]
  }
])('impacts operations agree for $name', async ({beta, rho, norm, maximumPower, expected}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const Operation of [GPUSpatialLagImpactsOperation, CPUSpatialLagImpactsOperation]) {
    const output = await runOperationGraph(device, {
      inputs: {
        coefficients: {format: 'float32', values: Float32Array.of(beta, rho)},
        traces: {format: 'float32', values: Float32Array.of(0, 0, 0, 4)},
        sums: {format: 'float32', values: Float32Array.of(4, 4, 4, 4)},
        norm: {format: 'float32', values: Float32Array.of(norm)}
      },
      operations: [
        new Operation({
          coefficientStride: 1,
          firstPredictorIndex: 0,
          rhoIndex: 1,
          predictorCount: 1,
          rowCount: 4,
          maximumPower,
          coefficients: 'coefficients',
          traces: {powerTraces: 'traces', powerSums: 'sums', infinityNorm: 'norm'},
          output: {impacts: 'impacts'}
        })
      ],
      outputs: ['impacts']
    });
    expectRegressionRowsClose(output['impacts'], expected, 0);
  }
});
