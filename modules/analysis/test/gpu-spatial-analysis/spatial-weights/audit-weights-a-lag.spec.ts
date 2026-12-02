// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUSpatialLag} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-lag';
import {readFloat32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {WeightsRig} from './spatial-weights-harness';
import {
  createLagAuditCase,
  LAG_AUDIT_EXPECTED,
  type LagAuditOptions
} from './audit-weights-a-lag-fixture';

it('whole/chunked cooperative lag matches dense NumPy literals for scalar/vector float/count inputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const scenario of Object.keys(LAG_AUDIT_EXPECTED) as LagAuditOptions['scenario'][])
    for (const chunked of [false, true])
      for (const normalize of [false, true])
        for (const columnCount of [1, 2] as const)
          for (const valueFormat of ['float32', 'uint32'] as const) {
            const rig = new WeightsRig(device);
            const backing = rig.output('float32', 8 * columnCount + 2);
            backing.buffer.write(new Float32Array(8 * columnCount + 2).fill(-999));
            const fixture = createLagAuditCase(
              {
                input: (data, format) => rig.input(data, format, data.length),
                output: length =>
                  rig.graph.createDataView(backing.view.buffer, {
                    format: 'float32',
                    byteOffset: 4,
                    length
                  })
              },
              {scenario, chunked, normalize, columnCount, valueFormat}
            );
            try {
              rig.run(fixture.contributor);
              const actual = await readFloat32(backing.buffer, 8 * columnCount + 2);
              expect(actual[0]).toBe(-999);
              expect(actual[actual.length - 1]).toBe(-999);
              for (const [row, expected] of fixture.expected.entries()) {
                expect(Number.isFinite(actual[row + 1])).toBe(true);
                // Integer sums are exact; one f32 division at magnitude <=41 needs <=2e-6.
                expect(Math.abs(actual[row + 1] - expected)).toBeLessThanOrEqual(2e-6);
              }
            } finally {
              rig.destroy();
            }
          }
});

it('whole/chunked cooperative lag refuses outer or local loss and restores every component on recovery', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const chunked of [false, true])
    for (const lossKind of ['overflow', 'candidateOverflow'] as const)
      for (const lossLocation of chunked ? (['outer', 'chunk'] as const) : (['outer'] as const)) {
        const rig = new WeightsRig(device);
        const output = rig.output('float32', 16);
        const fixture = createLagAuditCase(
          {
            input: (data, format) => rig.input(data, format, data.length),
            output: () => output.view
          },
          {
            scenario: 'masked',
            chunked,
            normalize: true,
            columnCount: 2,
            valueFormat: 'uint32',
            lossKind,
            lossLocation
          }
        );
        rig.graph.add(fixture.contributor);
        const compiled = rig.graph.compile();
        try {
          for (const loss of [1, 0]) {
            rig.bufferOf(fixture.loss!).write(Uint32Array.of(loss));
            submitGraph(device, compiled, undefined);
            const actual = await readFloat32(output.buffer, 16);
            for (const [row, value] of actual.entries()) {
              if (loss) expect(value).toBeNaN();
              else {
                expect(Number.isFinite(value)).toBe(true);
                expect(Math.abs(value - fixture.expected[row])).toBeLessThanOrEqual(2e-6);
              }
            }
          }
        } finally {
          compiled.destroy();
          rig.destroy();
        }
      }
});

it.each([
  false,
  true
])('R04 F5 normalizes extreme products and weight sums on the GPU (chunked: %s)', async chunked => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  const large = 2 ** 80;
  const small = 2 ** -80;
  const overflowWeight = 2 ** 127;
  const offsets = [0, 1, 2, 5, 5, 7, 8];
  const neighbors = [0, 1, 2, 3, 5, 1, 5, 0];
  const weights = [
    large,
    small,
    overflowWeight,
    overflowWeight,
    overflowWeight,
    small,
    overflowWeight,
    1
  ];
  function upload(rowStart: number, rowCount: number) {
    const begin = offsets[rowStart];
    const end = offsets[rowStart + rowCount];
    return rig.uploadWeights({
      offsets: offsets.slice(rowStart, rowStart + rowCount + 1).map(offset => offset - begin),
      neighbors: neighbors.slice(begin, end),
      weights: weights.slice(begin, end),
      distances: []
    });
  }
  try {
    const values = rig.input(
      Float32Array.of(large, -large, small, -small, 0.25, -0.25, 0.5, 0.5, 0, 0, large, large),
      'float32',
      12
    );
    const output = rig.output('float32', 12);
    rig.run(
      new GPUSpatialLag({
        values,
        output: output.view,
        weights: chunked
          ? {
              rowCount: 6,
              chunks: [0, 3].map(rowStart => ({
                rowStart,
                rowCount: 3,
                weights: upload(rowStart, 3)
              }))
            }
          : upload(0, 6),
        mask: rig.input(Uint32Array.of(1, 1, 1, 1, 1, 0), 'uint32', 6),
        columnCount: 2,
        normalize: true
      })
    );
    expect(await readFloat32(output.buffer, 12)).toEqual([
      large,
      -large,
      small,
      -small,
      0.375,
      0.125,
      0,
      0,
      small,
      -small,
      0,
      0
    ]);
  } finally {
    rig.destroy();
  }
});

it.each([
  false,
  true
])('keeps the small term after cancellation on the GPU (chunked: %s)', async chunked => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new WeightsRig(device);
  try {
    const large = 2 ** 127;
    const values = rig.input(Float32Array.of(large, large, large), 'float32', 3);
    const output = rig.output('float32', 2);
    const weights = rig.uploadWeights({
      offsets: chunked ? [0, 3] : [0, 3, 3],
      neighbors: [0, 1, 2],
      weights: [1, 1, 1],
      distances: []
    });
    rig.graph.add(
      new GPUSpatialLag({
        weights: chunked
          ? {
              rowCount: 2,
              chunks: [
                {rowStart: 0, rowCount: 1, weights},
                {
                  rowStart: 1,
                  rowCount: 1,
                  weights: {...weights, offsets: rig.input(Uint32Array.of(0, 0), 'uint32', 2)}
                }
              ]
            }
          : weights,
        values,
        output: output.view,
        normalize: true
      })
    );
    const compiled = rig.graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      expect(await readFloat32(output.buffer, 2)).toEqual([large, 0]);

      rig.bufferOf(values).write(Float32Array.of(2 ** 120, -(2 ** 120), 2 ** -120));
      submitGraph(device, compiled, undefined);
      const expected = Math.fround(2 ** -120 / 3);
      const [cancellation, empty] = await readFloat32(output.buffer, 2);
      expect(cancellation / expected).toBeCloseTo(1, 6);
      expect(empty).toBe(0);
    } finally {
      compiled.destroy();
    }
  } finally {
    rig.destroy();
  }
});
