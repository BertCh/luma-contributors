// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/index';
import {
  getGPURasterLeeSpeckleFilterParameterValues,
  GPUGalileoRadarNormalize,
  GPURasterLeeSpeckleFilter,
  GPURasterBackscatter,
  GPUTesseraRadarPack
} from '../../../src/raster-analysis/radar-backscatter/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {applyLeeFilter, convertBackscatter} from './radar-backscatter-reference';

// Discriminates a missing storage-view offset. The final extra word is an untouched suffix.
const VIEW_PREFIX_LENGTH = 3;
const FLOAT_SENTINEL = -123;
const UINT_SENTINEL = 0xdecafbad;
const ABSOLUTE_TOLERANCE = 1e-7;
const RELATIVE_TOLERANCE = 4e-6;

function makeGraphBuffers(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const parameterBuffers: GPUParameterBuffer<'float32'>[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const bind = <Format extends 'float32' | 'uint32'>(
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    const id = `radar-buffer-${buffers.length}`;
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, usage: buffer.usage, byteLength: buffer.byteLength},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset: 4 * VIEW_PREFIX_LENGTH});
  };
  function uploadFloat(values: Float32Array) {
    const array = new Float32Array(VIEW_PREFIX_LENGTH + values.length);
    array.fill(FLOAT_SENTINEL);
    array.set(values, VIEW_PREFIX_LENGTH);
    const buffer = createInputBuffer(device, array);
    return {view: bind(buffer, 'float32', values.length), buffer};
  }
  function uploadWords(values: Uint32Array) {
    const array = new Uint32Array(VIEW_PREFIX_LENGTH + values.length);
    array.fill(UINT_SENTINEL);
    array.set(values, VIEW_PREFIX_LENGTH);
    const buffer = createInputBuffer(device, array);
    return {view: bind(buffer, 'uint32', values.length), buffer};
  }
  function band(id: string, values: Float32Array, flags?: Uint32Array, noDataValue?: number) {
    const data = uploadFloat(values);
    const flagsBinding = flags === undefined ? undefined : uploadWords(flags);
    const input: GPURasterBufferBand<'float32'> = {
      id,
      format: 'float32',
      storage: {kind: 'buffer', values: data.view},
      validity: flagsBinding?.view,
      noDataValue
    };
    return {input, data, flagsBinding};
  }
  function allocateFloats(length: number) {
    const fullLength = VIEW_PREFIX_LENGTH + length + 1;
    const buffer = createOutputBuffer(device, fullLength);
    const view = bind(buffer, 'float32', length);
    buffer.write(new Float32Array(fullLength).fill(FLOAT_SENTINEL));
    return {
      view,
      read: async () => {
        const result = await readFloat32(buffer);
        expect(result.slice(0, VIEW_PREFIX_LENGTH)).toEqual(
          Array(VIEW_PREFIX_LENGTH).fill(FLOAT_SENTINEL)
        );
        expect(result[fullLength - 1]).toBe(FLOAT_SENTINEL);
        return result.slice(VIEW_PREFIX_LENGTH, -1);
      }
    };
  }
  function allocateWords(length: number) {
    const fullLength = VIEW_PREFIX_LENGTH + length + 1;
    const buffer = createOutputBuffer(device, fullLength);
    const view = bind(buffer, 'uint32', length);
    buffer.write(new Uint32Array(fullLength).fill(UINT_SENTINEL));
    return {
      view,
      read: async () => {
        const result = await readUint32(buffer);
        expect(result.slice(0, VIEW_PREFIX_LENGTH)).toEqual(
          Array(VIEW_PREFIX_LENGTH).fill(UINT_SENTINEL)
        );
        expect(result[fullLength - 1]).toBe(UINT_SENTINEL);
        return result.slice(VIEW_PREFIX_LENGTH, -1);
      }
    };
  }
  function rasterOutput(length: number) {
    const values = allocateFloats(length);
    const validity = allocateWords(length);
    const complete = allocateWords(1);
    return {
      ports: {values: values.view, validity: validity.view, status: {complete: complete.view}},
      values,
      validity,
      complete
    };
  }
  return {
    graph,
    band,
    uploadWords,
    allocateFloats,
    allocateWords,
    rasterOutput,
    createNoise: (id: string, variance: number) => {
      const noise = new GPUParameterBuffer(device, {
        id,
        format: 'float32',
        length: 1,
        values: getGPURasterLeeSpeckleFilterParameterValues(variance)
      });
      parameterBuffers.push(noise);
      return noise;
    },
    submit: () => {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
    },
    destroy: () => {
      try {
        compiled?.destroy();
        expect(buffers.every(buffer => !buffer.destroyed)).toBe(true);
      } finally {
        for (const parameters of parameterBuffers) parameters.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    }
  };
}

async function withRadarGraph(
  run: (context: ReturnType<typeof makeGraphBuffers>) => Promise<void>
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = makeGraphBuffers(device);
  try {
    await run(context);
  } finally {
    context.destroy();
  }
}

function expectValues(actual: readonly number[], expected: readonly number[]): void {
  expect(actual).toHaveLength(expected.length);
  for (const [pixel, power] of expected.entries()) {
    if (Number.isNaN(power)) {
      expect(actual[pixel], `power[${pixel}]`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[pixel]), `power[${pixel}]`).toBe(true);
      expect(Math.abs(actual[pixel] - power), `power[${pixel}]`).toBeLessThanOrEqual(
        ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * Math.abs(power)
      );
    }
  }
}

it('converts dB before Lee and clears stale outputs on invalid parameters or upstream failure', () =>
  withRadarGraph(async context => {
    const {graph} = context;
    const grid = makeGPURasterMetadata({width: 4, height: 3, cellSize: 10, origin: [100, 200]});
    const raw = new Float32Array([0, 0, -10, 400, 0, 10, 0, -20, Infinity, -999, 20, 0]);
    const validity = new Uint32Array([3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1]);
    const input = context.band('vv', raw, validity, -999);
    const upstream = context.uploadWords(new Uint32Array([1]));
    const converted = context.rasterOutput(raw.length);
    const clipped = context.rasterOutput(raw.length);
    const clamped = context.rasterOutput(raw.length);
    const noise = context.createNoise('lee-noise', 0.25);
    const parameters = noise.importToGraph(graph);
    const converter = new GPURasterBackscatter({
      grid,
      input: input.input,
      inputComplete: upstream.view,
      output: converted.ports,
      encoding: 'decibels'
    });
    graph.add(converter);
    for (const [borderMode, output] of [
      ['nodata', clipped],
      ['clamp', clamped]
    ] as const) {
      graph.add(
        new GPURasterLeeSpeckleFilter({
          id: `lee-${borderMode}`,
          grid: converter.grid,
          input: converter.band,
          inputComplete: converted.ports.status.complete,
          parameters,
          radius: 1,
          borderMode,
          output: output.ports
        })
      );
    }
    const check = async (borderMode: 'nodata' | 'clamp', expected: number[], complete: number) => {
      const result = borderMode === 'nodata' ? clipped : clamped;
      expectValues(await result.values.read(), expected);
      expect(await result.validity.read()).toEqual(
        expected.map(value => Number(Number.isFinite(value)))
      );
      expect(await result.complete.read()).toEqual([complete]);
    };
    const powers = convertBackscatter(raw, 'decibels', validity, -999);
    context.submit();
    expectValues(await converted.values.read(), powers);
    expect(await converted.validity.read()).toEqual(
      powers.map(value => Number(Number.isFinite(value)))
    );
    expect(await converted.complete.read()).toEqual([1]);
    await check('nodata', applyLeeFilter(powers, 4, 3, 1, 0.25), 1);
    await check('clamp', applyLeeFilter(powers, 4, 3, 1, 0.25, 'clamp'), 1);

    noise.buffer.write(new Float32Array([-1]));
    context.submit();
    await check(
      'nodata',
      powers.map(() => NaN),
      0
    );
    await check(
      'clamp',
      powers.map(() => NaN),
      0
    );
    expect(await converted.complete.read()).toEqual([1]);

    noise.write(getGPURasterLeeSpeckleFilterParameterValues(0));
    upstream.buffer.write(new Uint32Array([0]), VIEW_PREFIX_LENGTH * 4);
    context.submit();
    expect(await converted.complete.read()).toEqual([0]);
    expect(await converted.values.read()).toEqual(Array(raw.length).fill(NaN));
    expect(await converted.validity.read()).toEqual(Array(raw.length).fill(0));
    await check(
      'nodata',
      powers.map(() => NaN),
      0
    );

    upstream.buffer.write(new Uint32Array([1]), VIEW_PREFIX_LENGTH * 4);
    context.submit();
    await check('nodata', powers, 1);
    await check('clamp', powers, 1);

    const onlyCenter = new Uint32Array(raw.length);
    onlyCenter[5] = 9;
    input.flagsBinding!.buffer.write(onlyCenter, VIEW_PREFIX_LENGTH * 4);
    noise.write(getGPURasterLeeSpeckleFilterParameterValues(0.25));
    context.submit();
    const isolated = powers.map((value, index) => (index === 5 ? value : NaN));
    await check('nodata', isolated, 1);
    await check('clamp', isolated, 1);
  }));

it('preserves a float32-max constant field and filters an impulse at power well above the raw square range', () =>
  withRadarGraph(async context => {
    const {graph} = context;
    const grid = makeGPURasterMetadata({width: 3, height: 3});
    const maximum = Math.fround((2 - 2 ** -23) * 2 ** 127);
    const raw = new Float32Array(9).fill(maximum);
    const source = context.band('vh', raw);
    const output = context.rasterOutput(raw.length);
    const noise = context.createNoise('bright-noise', 0.25);
    graph.add(
      new GPURasterLeeSpeckleFilter({
        grid,
        input: source.input,
        radius: 1,
        parameters: noise.importToGraph(graph),
        output: output.ports
      })
    );
    context.submit();
    expect(await output.values.read()).toEqual(Array(9).fill(maximum));
    expect(await output.validity.read()).toEqual(Array(9).fill(1));
    expect(await output.complete.read()).toEqual([1]);

    raw.fill(2 ** 120);
    raw[4] *= 9;
    source.data.buffer.write(raw, VIEW_PREFIX_LENGTH * 4);
    context.submit();
    expectValues(await output.values.read(), applyLeeFilter(Array.from(raw), 3, 3, 1, 0.25));
    expect(await output.validity.read()).toEqual(Array(9).fill(1));
  }));

it('skips a finite masked center and prevents it from changing adjacent valid Lee windows', () =>
  withRadarGraph(async context => {
    const {graph} = context;
    const grid = makeGPURasterMetadata({width: 3, height: 1});
    const source = context.band(
      'masked',
      new Float32Array([1, 100, 1]),
      new Uint32Array([1, 0, 1])
    );
    const output = context.rasterOutput(3);
    graph.add(
      new GPURasterLeeSpeckleFilter({
        grid,
        input: source.input,
        radius: 1,
        borderMode: 'nodata',
        parameters: context.createNoise('masked-noise', 0.25).importToGraph(graph),
        output: output.ports
      })
    );
    context.submit();
    expect(await output.values.read()).toEqual([1, NaN, 1]);
    expect(await output.validity.read()).toEqual([1, 0, 1]);
  }));

it('enforces the dB ceiling one float32 step before a finite power can round to infinity', () =>
  withRadarGraph(async context => {
    const values = new Float32Array([385.318359375, 385.318389892578125, 385.31842041015625]);
    const {input} = context.band('upper-range', values);
    const output = context.rasterOutput(values.length);
    context.graph.add(
      new GPURasterBackscatter({
        grid: makeGPURasterMetadata({width: values.length, height: 1}),
        input,
        encoding: 'decibels',
        output: output.ports
      })
    );
    context.submit();
    const expected = convertBackscatter(values, 'decibels');
    expect(Number.isFinite(expected[1])).toBe(true);
    expect(expected[2]).toBeNaN();
    expectValues(await output.values.read(), [expected[0], NaN, NaN]);
    expect(await output.validity.read()).toEqual([1, 0, 0]);
    expect(await output.complete.read()).toEqual([1]);
  }));

it('converts filtered power into TESSERA and Galileo checkpoint input values on the GPU', () =>
  withRadarGraph(async context => {
    const {graph} = context;
    const grid = makeGPURasterMetadata({width: 2, height: 2});
    const calendar = context.uploadWords(new Uint32Array([7, 251]));
    const packed = context.allocateFloats(24);
    const packedMask = context.allocateWords(8);
    const packComplete = context.allocateWords(1);
    const parameters = context.createNoise('pack-noise', 1).importToGraph(graph);
    const vv = context.band('vv', new Float32Array([1, 0, -1, 10]));
    const vh = context.band('vh', new Float32Array([0.1, 0, 0.0001, 1e7]));
    const linear = context.rasterOutput(4);
    const converter = new GPURasterBackscatter({
      grid,
      input: vv.input,
      encoding: 'intensity',
      output: linear.ports
    });
    graph.add(converter);
    const filtered = context.rasterOutput(4);
    const verticalFilter = new GPURasterLeeSpeckleFilter({
      grid,
      input: converter.band,
      inputComplete: linear.ports.status.complete,
      radius: 0,
      parameters,
      output: filtered.ports
    });
    graph.add(verticalFilter);
    const crossFiltered = context.rasterOutput(4);
    const crossFilter = new GPURasterLeeSpeckleFilter({
      id: 'lee-cross-polarized',
      grid,
      input: vh.input,
      radius: 0,
      parameters,
      output: crossFiltered.ports
    });
    graph.add(crossFilter);
    const nextVertical = context.band('next-vv', new Float32Array([1, 1, 1, 1]));
    const nextCross = context.band('next-vh', new Float32Array([0.01, 0.01, 0.01, 0.01]));
    const pack = new GPUTesseraRadarPack({
      grid,
      encoding: 'linear-rtc',
      acquisitions: [
        {verticalCopolarized: verticalFilter.band, verticalCrossPolarized: crossFilter.band},
        {verticalCopolarized: nextVertical.input, verticalCrossPolarized: nextCross.input}
      ],
      dayOfYear: calendar.view,
      output: {
        observations: packed.view,
        mask: packedMask.view,
        status: {complete: packComplete.view}
      }
    });
    graph.add(pack);
    expect(pack.stream).toEqual({
      observationCount: 2,
      observations: packed.view,
      mask: packedMask.view
    });

    const galileoVertical = context.rasterOutput(4);
    graph.add(
      new GPUGalileoRadarNormalize({
        grid,
        input: verticalFilter.band,
        inputComplete: filtered.ports.status.complete,
        polarization: 'VV',
        output: galileoVertical.ports
      })
    );
    const galileoCross = context.rasterOutput(4);
    graph.add(
      new GPUGalileoRadarNormalize({
        id: 'galileo-cross-polarized',
        grid,
        input: crossFilter.band,
        inputComplete: crossFiltered.ports.status.complete,
        polarization: 'VH',
        output: galileoCross.ports
      })
    );

    context.submit();
    expect(await linear.values.read()).toEqual([1, 0, NaN, 10]);
    expect(await linear.validity.read()).toEqual([1, 1, 0, 1]);
    expect(await linear.complete.read()).toEqual([1]);
    expectValues(
      await packed.read(),
      [
        10000, 6000, 7, 10000, 2000, 251, 0, 0, 7, 10000, 2000, 251, 0, 0, 0, 10000, 2000, 251,
        14000, 32767, 7, 10000, 2000, 251
      ]
    );
    expect(await packedMask.read()).toEqual([1, 1, 1, 1, 0, 1, 1, 1]);
    expect(await packComplete.read()).toEqual([1]);

    // Independently evaluated Galileo limits are mean ± 2 deviations in power dB.
    const normalize = (decibels: number, lower: number, upper: number) =>
      (decibels - lower) / (upper - lower);
    const normalizeVertical = (decibels: number) =>
      normalize(decibels, -21.503015938865597, -1.954432839504333);
    const normalizeCross = (decibels: number) =>
      normalize(decibels, -30.316122521008756, -7.395041239471584);
    expectValues(await galileoVertical.values.read(), [
      normalizeVertical(0),
      NaN,
      NaN,
      normalizeVertical(10)
    ]);
    expect(await galileoVertical.validity.read()).toEqual([1, 0, 0, 1]);
    expectValues(await galileoCross.values.read(), [
      normalizeCross(-10),
      NaN,
      normalizeCross(-40),
      normalizeCross(70)
    ]);
    expect(await galileoCross.validity.read()).toEqual([1, 0, 1, 1]);
    expect(await galileoVertical.complete.read()).toEqual([1]);
    expect(await galileoCross.complete.read()).toEqual([1]);

    calendar.buffer.write(new Uint32Array([366]), (VIEW_PREFIX_LENGTH + 1) * 4);
    context.submit();
    expectValues(
      await packed.read(),
      [10000, 6000, 7, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14000, 32767, 7, 0, 0, 0]
    );
    expect(await packedMask.read()).toEqual([1, 0, 1, 0, 0, 0, 1, 0]);
    expect(await packComplete.read()).toEqual([1]);
  }));

it('preserves prepared values and honors each polarization mask and finite nodata marker separately', () =>
  withRadarGraph(async context => {
    const grid = makeGPURasterMetadata({width: 3, height: 2});
    const calendar = context.uploadWords(new Uint32Array([31]));
    const vertical = context.band(
      'prepared-vv',
      new Float32Array([1, 12, 0.1, 2, 22, -7]),
      new Uint32Array([1, 0, 1, 1, 1, 1]),
      0.1
    );
    const cross = context.band(
      'prepared-vh',
      new Float32Array([2, 3, 4, 31, 0.2, 0]),
      new Uint32Array([1, 1, 1, 0, 1, 1]),
      0.2
    );
    const observations = context.allocateFloats(18);
    const mask = context.allocateWords(6);
    const complete = context.allocateWords(1);
    context.graph.add(
      new GPUTesseraRadarPack({
        grid,
        encoding: 'prepared',
        acquisitions: [{verticalCopolarized: vertical.input, verticalCrossPolarized: cross.input}],
        dayOfYear: calendar.view,
        output: {
          observations: observations.view,
          mask: mask.view,
          status: {complete: complete.view}
        }
      })
    );
    context.submit();
    expect(await observations.read()).toEqual([1, 2, 31, ...Array(12).fill(0), -7, 0, 31]);
    expect(await mask.read()).toEqual([1, 0, 0, 0, 0, 1]);
    expect(await complete.read()).toEqual([1]);
  }));

it('destroys caller-owned test buffers when graph declaration throws', async () => {
  const acquired: Buffer[] = [];
  await expect(
    withRadarGraph(async context => {
      const input = context.band('cleanup-input', new Float32Array([1]));
      const noise = context.createNoise('cleanup-noise', 1);
      acquired.push(input.data.buffer, noise.buffer);
      context.graph.add({
        id: 'failing-radar-declaration',
        getCommandNodes: () => {
          throw new Error('radar declaration failed');
        }
      });
    })
  ).rejects.toThrow('radar declaration failed');
  expect(acquired).toHaveLength(2);
  expect(acquired.every(buffer => buffer.destroyed)).toBe(true);
});
