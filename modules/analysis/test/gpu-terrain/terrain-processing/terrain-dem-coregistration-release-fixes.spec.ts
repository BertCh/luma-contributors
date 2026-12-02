// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUTerrainDEMCoregistration} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-dem-coregistration';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';

const LARGE_RESIDUAL = 2 ** 127;
const NMAD_SCALE = Math.fround(1.4826022);

async function fitResiduals(device: Device, residuals: readonly number[]) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const count = residuals.length;
  const input = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return importGraphBuffer(graph, name, buffer, format, values.length);
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  try {
    const fit = output('fit', 'float32', 4);
    const differences = output('differences', 'float32', 2 * count);
    const validity = output('validity', 'uint32', count);
    graph.add(
      new GPUTerrainDEMCoregistration({
        grid: {width: count, height: 1, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
        reference: input('reference', 'float32', new Float32Array(count)),
        moving: input('moving', 'float32', Float32Array.from(residuals)),
        stableMask: input('stable-mask', 'uint32', new Uint32Array(count).fill(1)),
        differenceVariance: input('variance', 'float32', new Float32Array(count).fill(1)),
        output: {
          fit: fit.view,
          differences: differences.view,
          validity: validity.view,
          volume: output('volume', 'float32', 3).view
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      return {
        fit: await readFloat32(fit.buffer, 4),
        differences: await readFloat32(differences.buffer, 2 * count),
        validity: await readUint32(validity.buffer, count)
      };
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

it('fits a constant float32 residual even when the sum of the middle samples overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await fitResiduals(device, [LARGE_RESIDUAL, LARGE_RESIDUAL]);
  expect(result.fit).toEqual([LARGE_RESIDUAL, 0, 2, 0]);
  expect(result.differences).toEqual([0, 1, 0, 1]);
  expect(result.validity).toEqual([1, 1]);
});

it('averages unequal large same-sign endpoints in the bias and deviation fits', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const larger = 1.25 * LARGE_RESIDUAL;
  const midpoint = 1.125 * LARGE_RESIDUAL;
  const positive = await fitResiduals(device, [LARGE_RESIDUAL, larger]);
  const negative = await fitResiduals(device, [-larger, -LARGE_RESIDUAL]);
  expect(positive.fit[0]).toBe(midpoint);
  expect(negative.fit[0]).toBe(-midpoint);
  const symmetric = await fitResiduals(device, [-larger, -LARGE_RESIDUAL, LARGE_RESIDUAL, larger]);
  expect(symmetric.fit[0]).toBe(0);
  expect(symmetric.fit[1]).toBe(Math.fround(midpoint * NMAD_SCALE));
});

it('retains the direct midpoint word for large endpoints whose sum is finite', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const residuals = new Float32Array(Uint32Array.of(0x7e000027, 0x7f000033).buffer);
  const {fit} = await fitResiduals(device, Array.from(residuals));
  expect(new Uint32Array(Float32Array.of(fit[0]).buffer)[0]).toBe(0x7ea0003d);
});

it('preserves the ordinary bias and NMAD words from the original midpoint expression', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rounded = Math.fround;
  const residuals = [0.812345, 2.11111, 3.14159, 6.78901].map(rounded);
  const oldMedian = (values: number[]) => rounded(rounded(values[1] + values[2]) * 0.5);
  const bias = oldMedian(residuals);
  const deviations = residuals
    .map(value => Math.abs(rounded(value - bias)))
    .sort((first, second) => first - second);
  const oldFit = Float32Array.of(bias, rounded(oldMedian(deviations) * NMAD_SCALE));
  const {fit} = await fitResiduals(device, residuals);
  expect(new Uint32Array(Float32Array.from(fit.slice(0, 2)).buffer)).toEqual(
    new Uint32Array(oldFit.buffer)
  );
});
