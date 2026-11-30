// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPURasterRegistration} from '../../../src/raster-analysis/remote-sensing/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRemoteSensingHarness} from './remote-sensing-test-utils';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import oracle from '../../oracles/fixtures/raster-spectral-filter.json';

for (const fixture of oracle.registration) {
  it(`NumPy phase correlation peak ratio and existing refinement: ${fixture.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRemoteSensingHarness(device);
    const result = await harness.run(
      new GPURasterRegistration({
        grid: makeGPURasterMetadata({width: fixture.width, height: fixture.height}),
        reference: harness.input(fixture.reference),
        moving: harness.input(fixture.moving),
        upsampleFactor: 20,
        output: {
          shift: harness.output('shift', 'float32x2', 1),
          peak: harness.output('peak', 'float32', 1),
          status: harness.output('status', 'uint32', 1),
          secondPeakRatio: harness.output('ratio', 'float32', 2)
        }
      })
    );
    expect(result['status']).toEqual([fixture.status]);
    expect(result['ratio'][1]).toBe(0);
    if (fixture.secondPeakRatio === null) expect(result['ratio'][0]).toBeNaN();
    else expect(result['ratio'][0]).toBeCloseTo(fixture.secondPeakRatio, 4);
    if (fixture.status === 0) {
      expect(Math.abs(result['shift'][0] - fixture.shift[0])).toBeLessThanOrEqual(0.051);
      expect(Math.abs(result['shift'][1] - fixture.shift[1])).toBeLessThanOrEqual(0.051);
    } else {
      for (const value of result['shift']) expect(value).toBeNaN();
      expect(result['peak'][0]).toBeNaN();
    }
  });
}

for (const fixture of oracle.masked) {
  it(`independent centered NCC second-peak ratio: ${fixture.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRemoteSensingHarness(device);
    const result = await harness.run(
      new GPURasterRegistration({
        mode: 'masked-linear',
        grid: makeGPURasterMetadata({width: fixture.width, height: fixture.height}),
        reference: harness.input(fixture.reference),
        moving: harness.input(fixture.moving),
        maximumShift: fixture.maximumShift as [number, number],
        minimumOverlapFraction: 0,
        upsampleFactor: 1,
        output: {
          shift: harness.output('shift', 'float32x2', 1),
          peak: harness.output('peak', 'float32', 1),
          status: harness.output('status', 'uint32', 1),
          secondPeakRatio: harness.output('ratio', 'float32', 2)
        }
      })
    );
    expect(result['status']).toEqual([fixture.status]);
    expect(result['ratio'][1]).toBe(0);
    expect(result['ratio'][0]).toBeCloseTo(fixture.secondPeakRatio, 4);
    if (fixture.status === 0) expect(result['shift']).toEqual(fixture.shift);
    else for (const value of result['shift']) expect(value).toBeNaN();
  });
}

it('reports an undefined ratio for masked flat support and nonfinite periodic input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const mode of ['periodic', 'masked-linear'] as const) {
    const harness = createRemoteSensingHarness(device);
    const reference =
      mode === 'periodic' ? [1, 2, 3, NaN, ...new Array(12).fill(1)] : new Array(16).fill(1);
    const result = await harness.run(
      new GPURasterRegistration({
        mode,
        grid: makeGPURasterMetadata({width: 4, height: 4}),
        reference: harness.input(reference),
        moving: harness.input(new Array(16).fill(1)),
        upsampleFactor: 1,
        output: {
          shift: harness.output('shift', 'float32x2', 1),
          peak: harness.output('peak', 'float32', 1),
          status: harness.output('status', 'uint32', 1),
          secondPeakRatio: harness.output('ratio', 'float32', 1)
        }
      })
    );
    expect(result['status']).toEqual([mode === 'periodic' ? 1 : 3]);
    expect(result['ratio'][0]).toBeNaN();
  }
});

it('resets periodic input counts across valid, signed-zero and nonfinite encodes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const valid = Float32Array.of(1, 19, -4, 9, 13, 2, -3, 3, 14, -7, 8, 12, 16, 4, -1, 5);
  // A 4×4 input occupies a partial screening workgroup.
  const reference = createInputBuffer(device, valid);
  const moving = createInputBuffer(device, valid);
  const shift = createOutputBuffer(device, 2);
  const peak = createOutputBuffer(device, 1);
  const status = createOutputBuffer(device, 1);
  const ratio = createOutputBuffer(device, 1);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(
      new GPURasterRegistration({
        grid: makeGPURasterMetadata({width: 4, height: 4}),
        reference: importGraphBuffer(graph, 'reference', reference, 'float32', 16),
        moving: importGraphBuffer(graph, 'moving', moving, 'float32', 16),
        upsampleFactor: 1,
        output: {
          shift: importGraphBuffer(graph, 'shift', shift, 'float32x2', 1),
          peak: importGraphBuffer(graph, 'peak', peak, 'float32', 1),
          status: importGraphBuffer(graph, 'status', status, 'uint32', 1),
          secondPeakRatio: importGraphBuffer(graph, 'ratio', ratio, 'float32', 1)
        }
      })
    );
    compiled = graph.compile();
    const flat = Float32Array.from(valid, (_, index) => (index % 2 === 0 ? 0 : -0));
    const firstNaN = Float32Array.from(valid, (value, index) => (index === 0 ? NaN : value));
    const infinities = Float32Array.from(valid, (value, index) =>
      index === 1 ? Infinity : index === 15 ? -Infinity : value
    );
    const cases = [
      [valid, valid],
      [flat, valid],
      [valid, valid],
      [valid, flat],
      [firstNaN, valid],
      [valid, infinities],
      [valid, valid]
    ] as const;
    let baseline: number[] | undefined;
    for (const [referenceValues, movingValues] of cases) {
      reference.write(referenceValues);
      moving.write(movingValues);
      submitGraph(device, compiled, undefined);
      const hasEvidence = referenceValues === valid && movingValues === valid;
      expect(await readUint32(status, 1)).toEqual([hasEvidence ? 0 : 1]);
      if (hasEvidence) {
        const words = [
          ...(await readUint32(shift, 2)),
          ...(await readUint32(peak, 1)),
          ...(await readUint32(ratio, 1))
        ];
        baseline ??= words;
        expect(words).toEqual(baseline);
      } else {
        expect(await readFloat32(shift, 2)).toEqual([NaN, NaN]);
        expect(await readFloat32(peak, 1)).toEqual([NaN]);
        expect(await readFloat32(ratio, 1)).toEqual([NaN]);
      }
    }
  } finally {
    compiled?.destroy();
    for (const buffer of [reference, moving, shift, peak, status, ratio]) buffer.destroy();
  }
});
