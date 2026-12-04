// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterContrastEqualizationParameterValues,
  GPURasterContrastEqualization
} from '../../../src/raster-analysis/raster-contrast-equalization/index';
import {
  GPURasterSpectralClassification,
  type GPURasterSpectralClassificationMethod
} from '../../../src/raster-analysis/spectral-classification/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CANCELLATION_CASES,
  classifySpectraOnCPU,
  DECIMAL_NODATA_SPECTRUM,
  LARGE_SPECTRA,
  MIXED_SPECTRA,
  NEAR_PARALLEL_SPECTRA,
  NO_CLASS,
  OVERFLOW_COMPETITION_SPECTRA,
  type SpectralClassificationFixture
} from './spectral-classification-oracle';

const PADDING_WORD = 0x3f000000;

function expectSpectralFloats(actual: number[], reference: number[]) {
  expect(actual).toHaveLength(reference.length);
  for (const [index, value] of actual.entries()) {
    const expected = Math.fround(reference[index]);
    if (Number.isNaN(expected)) {
      expect(value, `row ${index}`).toBeNaN();
    } else if (expected === Infinity) {
      expect(value, `row ${index}`).toBe(Infinity);
    } else {
      expect(Number.isFinite(value), `row ${index}`).toBe(true);
      // Absolute error at small ordinary scores, relative error at larger spectral units.
      expect(Math.abs(value - expected), `row ${index}`).toBeLessThanOrEqual(
        2e-6 * Math.max(1, Math.abs(expected))
      );
    }
  }
}

function createFixture(
  device: Device,
  scene: SpectralClassificationFixture,
  method: GPURasterSpectralClassificationMethod,
  referenceBand?: Float32Array
) {
  const graph = new GPUCommandGraph(device);
  const {width, height, classCount} = scene;
  const grid: GPURasterMetadata = {
    width,
    height,
    affine: [2, 1, 300, 1, -2, 100],
    pixelInterpretation: 'area'
  };
  const cellCount = width * height;
  const buffers: Buffer[] = [];
  const textures: Texture[] = [];
  let compiled: CompiledGPUCommandGraph | undefined;
  const input = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, values.length)};
  };
  const output = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length + 2);
    buffers.push(buffer);
    buffer.write(new Uint32Array(length + 2).fill(PADDING_WORD));
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length, byteOffset: 4});
    return {
      view,
      async read() {
        const words = await readUint32(buffer, length + 2);
        expect(words[0], `${id} prefix`).toBe(PADDING_WORD);
        expect(words[length + 1], `${id} suffix`).toBe(PADDING_WORD);
        const interior = words.slice(1, -1);
        return format === 'float32'
          ? Array.from(new Float32Array(Uint32Array.from(interior).buffer))
          : interior;
      }
    };
  };
  const destroy = () => {
    compiled?.destroy();
    for (const texture of textures) texture.destroy();
    for (const buffer of buffers) buffer.destroy();
  };
  try {
    const zones = input('training-zones', 'uint32', scene.zones);
    const bands = scene.bands.map<GPURasterBand>(
      ({values, validity, scale, offset, noDataValue}, bandIndex) => {
        const id = `scene-band-${bandIndex}`;
        const metadata = {
          id,
          scale,
          offset,
          noDataValue,
          validity: validity ? input(`${id}-validity`, 'uint32', validity).view : undefined
        };
        if (values instanceof Uint32Array) {
          const usage = Texture.SAMPLE | Texture.COPY_DST;
          const format = 'r32uint';
          const texture = device.createTexture({format, width, height, usage});
          textures.push(texture);
          texture.writeData(values);
          const view = graph.createTextureView(
            graph.importTexture({id, format, width, height, usage}, texture)
          );
          return {...metadata, format: 'uint32', storage: {kind: 'texture', view}};
        }
        return {
          ...metadata,
          format: 'float32',
          storage: {kind: 'buffer', values: input(id, 'float32', values).view}
        };
      }
    );
    if (referenceBand) {
      const values = output('matched-values', 'float32', cellCount);
      const validity = output('matched-validity', 'uint32', cellCount);
      const approximation = output('matching-approximation', 'uint32', 1);
      graph.add(
        new GPURasterContrastEqualization({
          grid,
          mode: 'match-histograms',
          binCount: 2,
          input: bands[0],
          reference: {
            grid,
            input: {
              id: 'reference-band',
              format: 'float32',
              storage: {kind: 'buffer', values: input('reference', 'float32', referenceBand).view}
            }
          },
          parameters: input(
            'matching-parameters',
            'float32',
            getGPURasterContrastEqualizationParameterValues({referenceDomain: [2, 4]})
          ).view,
          output: {
            values: values.view,
            validity: validity.view,
            status: {approximation: approximation.view}
          }
        })
      );
      bands[0] = {
        id: 'matched-band',
        format: 'float32',
        storage: {kind: 'buffer', values: values.view},
        validity: validity.view
      };
    }
    const labels = output('labels', 'uint32', cellCount);
    const distance = output('distance', 'float32', cellCount);
    const validity = output('validity', 'uint32', cellCount);
    const mean = output('mean', 'float32', classCount * bands.length);
    const classCounts = output('class-counts', 'uint32', classCount);
    const invalidCount = output('invalid-count', 'uint32', 1);
    const unresolvedCount = output('unresolved-count', 'uint32', 1);
    graph.add(
      new GPURasterSpectralClassification({
        grid,
        bands,
        zones: zones.view,
        classCount,
        method,
        output: {
          labels: labels.view,
          distance: distance.view,
          validity: validity.view,
          mean: mean.view,
          classCounts: classCounts.view,
          status: {invalidCount: invalidCount.view, unresolvedCount: unresolvedCount.view}
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    return {
      zones: zones.buffer,
      destroy,
      async expectResult(reference: ReturnType<typeof classifySpectraOnCPU>) {
        submitGraph(device, compiledGraph);
        const actualLabels = await labels.read();
        const actualValidity = await validity.read();
        expect(actualLabels).toEqual(reference.labels);
        expect(actualValidity).toEqual(reference.validity);
        expect(await classCounts.read()).toEqual(reference.classCounts);
        expect(await invalidCount.read()).toEqual([reference.invalidCount]);
        expect(await unresolvedCount.read()).toEqual([reference.unresolvedCount]);
        const actualMean = await mean.read();
        const actualDistance = await distance.read();
        expectSpectralFloats(actualMean, reference.mean);
        expectSpectralFloats(actualDistance, reference.distance);
        return {
          labels: actualLabels,
          validity: actualValidity,
          mean: actualMean,
          distance: actualDistance
        };
      }
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

it.each([
  'minimum-distance',
  'spectral-angle'
] as const)('matches binary64 %s using masked, calibrated and mixed-storage spectra and resets on replay', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, MIXED_SPECTRA, method);
  try {
    await fixture.expectResult(classifySpectraOnCPU(MIXED_SPECTRA, method));
    const emptyZones = new Uint32Array(MIXED_SPECTRA.zones.length).fill(NO_CLASS);
    fixture.zones.write(emptyZones);
    await fixture.expectResult(classifySpectraOnCPU({...MIXED_SPECTRA, zones: emptyZones}, method));
    const zeroCentroidZones = emptyZones.slice();
    zeroCentroidZones[3] = 2;
    fixture.zones.write(zeroCentroidZones);
    await fixture.expectResult(
      classifySpectraOnCPU({...MIXED_SPECTRA, zones: zeroCentroidZones}, method)
    );
    fixture.zones.write(MIXED_SPECTRA.zones);
    await fixture.expectResult(classifySpectraOnCPU(MIXED_SPECTRA, method));
  } finally {
    fixture.destroy();
  }
});

it.each([
  'minimum-distance',
  'spectral-angle'
] as const)('protects %s from large finite intermediate sums and distinguishes antiparallel spectra', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, LARGE_SPECTRA, method);
  try {
    await fixture.expectResult(classifySpectraOnCPU(LARGE_SPECTRA, method));
  } finally {
    fixture.destroy();
  }
});

it.each(CANCELLATION_CASES)('keeps the $name in a spectral-angle centroid', async ({
  scene,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, scene, 'spectral-angle');
  try {
    const actual = await fixture.expectResult(expected);
    expect(actual.mean).toEqual(expected.mean.map(Math.fround));
  } finally {
    fixture.destroy();
  }
});

it('rounds a float no-data sentinel to the stored sample format', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, DECIMAL_NODATA_SPECTRUM, 'minimum-distance');
  try {
    await fixture.expectResult({
      labels: [NO_CLASS],
      distance: [NaN],
      validity: [0],
      mean: [NaN],
      classCounts: [0],
      invalidCount: 1,
      unresolvedCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('picks the nearer class before rounding both distances to infinity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = OVERFLOW_COMPETITION_SPECTRA;
  const fixture = createFixture(device, scene, 'minimum-distance');
  try {
    const actual = await fixture.expectResult(classifySpectraOnCPU(scene, 'minimum-distance'));
    expect({
      label: actual.labels[2],
      distance: actual.distance[2],
      validity: actual.validity[2]
    }).toEqual({label: 1, distance: Infinity, validity: 1});
  } finally {
    fixture.destroy();
  }
});

it('distinguishes shallow angles even when their float32 cosines round to one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, NEAR_PARALLEL_SPECTRA, 'spectral-angle');
  try {
    await fixture.expectResult(classifySpectraOnCPU(NEAR_PARALLEL_SPECTRA, 'spectral-angle'));
  } finally {
    fixture.destroy();
  }
});

it('combines training spectra across workgroups and digit partitions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 65;
  const height = 64;
  const zones = new Uint32Array(width * height).fill(NO_CLASS);
  const values = new Float32Array(width * height);
  for (const [index, label, value] of [
    [0, 0, 1],
    [255, 1, 9],
    [4095, 0, 3],
    [4096, 0, 8],
    [4159, 1, 13]
  ]) {
    zones[index] = label;
    values[index] = value;
  }
  const scene = {width, height, zones, classCount: 2, bands: [{values}]};
  const fixture = createFixture(device, scene, 'minimum-distance');
  try {
    const reference = classifySpectraOnCPU(scene, 'minimum-distance');
    expect(reference.mean).toEqual([4, 11]);
    await fixture.expectResult(reference);
  } finally {
    fixture.destroy();
  }
});

it('classifies histogram-matched values on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 4,
    height: 1,
    zones: Uint32Array.of(0, NO_CLASS, 1, NO_CLASS),
    classCount: 2,
    bands: [{values: Float32Array.of(0, 0, 1, 1)}]
  };
  const referenceBand = Float32Array.of(2, 2, 4, 4);
  const fixture = createFixture(device, scene, 'minimum-distance', referenceBand);
  try {
    // The two occupied bins both have CDF knots at 1/2 and 1, so matching gives 2 and 4.
    await fixture.expectResult(
      classifySpectraOnCPU({...scene, bands: [{values: referenceBand}]}, 'minimum-distance')
    );
  } finally {
    fixture.destroy();
  }
});
