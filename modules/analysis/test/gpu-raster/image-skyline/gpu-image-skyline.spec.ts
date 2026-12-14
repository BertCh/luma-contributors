// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core';
import {
  GPUImageSkyline,
  GPU_IMAGE_SKYLINE_PARAMETER_LENGTH,
  getGPUImageSkylineParameterValues,
  type GPUImageSkylineOutput
} from '../../../src/raster-analysis/image-skyline';
import {addImageSkylineColumnNodes} from '../../../src/raster-analysis/image-skyline/image-skyline-confidence';
import {createImageSkylineNodeBuilder} from '../../../src/raster-analysis/image-skyline/image-skyline-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {computeImageSkylineOnCPU} from './image-skyline-cpu';
import {
  createColumnConfidenceFixture,
  createEqualEdgeRewardPhoto,
  createRidgePhoto,
  createSixRowEdgePhoto,
  createSkylineFallbackPhoto,
  createZeroConfidenceFixture,
  packPhotoPixel
} from './image-skyline-fixtures';

function setupSkyline(
  device: Device,
  grid: {width: number; height: number},
  pixels: Uint32Array,
  parameterValues: Float32Array,
  maximumIterations?: number,
  maximumRowStep?: number
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const parameters = new GPUParameterBuffer(device, {
    id: 'skyline-parameters',
    format: 'float32',
    length: GPU_IMAGE_SKYLINE_PARAMETER_LENGTH,
    values: parameterValues
  });
  const destroy = () => {
    try {
      compiled?.destroy();
    } finally {
      parameters.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
  function bind<Format extends 'uint32' | 'float32'>(
    id: string,
    buffer: Buffer,
    format: Format,
    length: number,
    byteOffset = 0
  ): GraphDataView<Format> {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset});
  }
  const outputBuffers = new Map<string, {buffer: Buffer; format: 'uint32' | 'float32'}>();
  const destination = <Format extends 'uint32' | 'float32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    outputBuffers.set(id, {buffer, format});
    return bind(id, buffer, format, length);
  };
  try {
    // Exercise a source offset that is smaller than the storage binding alignment.
    const padded = new Uint32Array(pixels.length + 1).fill(0xffffffff);
    padded.set(pixels, 1);
    const values = bind('rgba', createInputBuffer(device, padded), 'uint32', pixels.length, 4);
    const validity = new Uint32Array(pixels.length).fill(1);
    const validityBuffer = createInputBuffer(device, validity);
    const mask = bind('source-validity', validityBuffer, 'uint32', validity.length);
    const output = {
      skylineRow: destination('rows', 'float32', grid.width),
      confidence: destination('confidence', 'float32', grid.width),
      skyMask: destination('skyMask', 'uint32', pixels.length),
      skyProbability: destination('sky', 'float32', pixels.length),
      validity: destination('validity', 'uint32', grid.width),
      status: {
        complete: destination('complete', 'uint32', 1),
        iterationCount: destination('iterationCount', 'uint32', 1),
        converged: destination('converged', 'uint32', 1),
        iterationLimitReached: destination('iterationLimitReached', 'uint32', 1),
        invalidCount: destination('invalidCount', 'uint32', 1),
        approximation: destination('approximation', 'uint32', 1)
      }
    } satisfies GPUImageSkylineOutput;
    graph.add(
      new GPUImageSkyline({
        device,
        grid,
        image: {id: 'photo', format: 'uint32', storage: {kind: 'buffer', values}, validity: mask},
        parameters: parameters.importToGraph(graph),
        maximumIterations,
        maximumRowStep,
        output
      })
    );
    const execution = graph.compile();
    compiled = execution;
    return {
      parameters,
      validity,
      validityBuffer,
      destroy,
      async submit() {
        submitGraph(device, execution);
        const outputs: Record<string, number[]> = {};
        for (const [name, {buffer, format}] of outputBuffers) {
          outputs[name] = await (format === 'float32' ? readFloat32(buffer) : readUint32(buffer));
        }
        return outputs;
      }
    };
  } catch (error) {
    destroy();
    throw error;
  }
}

function compareOutputs(
  results: Record<string, number[]>,
  reference: ReturnType<typeof computeImageSkylineOnCPU>,
  width: number,
  height: number,
  rowTolerance: number,
  probabilityTolerance: number
) {
  expect(results['complete']).toEqual([1]);
  expect(results['invalidCount']).toEqual([0]);
  expect(results['approximation']).toEqual([1]);
  expect(results['iterationCount']).toEqual([reference.iterationCount]);
  expect(results['converged']).toEqual([reference.converged]);
  expect(results['iterationLimitReached']).toEqual([reference.iterationLimitReached]);
  const rows = results['rows'];
  const confidence = results['confidence'];
  const validity = results['validity'];
  for (let column = 0; column < width; column++) {
    expect(validity[column], `column ${column} validity`).toBe(reference.validity[column]);
    if (reference.validity[column] === 0) {
      expect(rows[column]).toBeNaN();
      expect(confidence[column]).toBe(0);
    } else {
      expect(Number.isFinite(rows[column])).toBe(true);
      expect(
        Math.abs(rows[column] - reference.rows[column]),
        `column ${column} skyline row, GPU ${rows[column]}, CPU ${reference.rows[column]}`
      ).toBeLessThanOrEqual(rowTolerance);
      expect(Number.isFinite(confidence[column])).toBe(true);
      expect(Math.abs(confidence[column] - reference.confidence[column])).toBeLessThanOrEqual(0.08);
    }
  }
  const boundary = new Uint32Array(width);
  results['skyMask'].forEach((value, index) => {
    expect(value === 0 || value === 1).toBe(true);
    const column = index % width;
    if (value === 1) {
      expect(Math.floor(index / width)).toBe(boundary[column]);
      boundary[column]++;
    }
  });
  const integerRowTolerance = Math.floor(rowTolerance);
  boundary.forEach((row, column) => {
    expect(Math.abs(row - reference.boundary[column])).toBeLessThanOrEqual(integerRowTolerance);
  });
  if (integerRowTolerance === 0) {
    expect(results['skyMask']).toEqual([...reference.skyMask]);
  }
  expect(results['sky']).toHaveLength(width * height);
  let maximumError = 0;
  for (const [index, value] of results['sky'].entries()) {
    maximumError = Number.isFinite(value)
      ? Math.max(maximumError, Math.abs(value - reference.sky[index]))
      : Infinity;
  }
  expect(maximumError).toBeLessThanOrEqual(probabilityTolerance);
  return boundary;
}

it('matches the CPU feature, robust-fit and boundary reference and rewrites a compiled result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const photo = createRidgePhoto();
  const parameters = getGPUImageSkylineParameterValues(photo);
  const reference = computeImageSkylineOnCPU(photo.pixels, photo.width, photo.height, parameters);
  const harness = setupSkyline(device, photo, photo.pixels, parameters);
  try {
    const first = await harness.submit();
    const boundary = compareOutputs(first, reference, photo.width, photo.height, 1.05, 0.016);
    let nearRidge = 0;
    boundary.forEach((row, column) => {
      if (Math.abs(row - photo.ridge[column]) < 3) nearRidge++;
    });
    expect(nearRidge).toBeGreaterThan(0.9 * photo.width);
    expect(first['skyMask'][10 * photo.width + 32]).toBe(1);
    expect(first['skyMask'][70 * photo.width + 32]).toBe(0);

    const permissiveFit = getGPUImageSkylineParameterValues(photo, {fitTolerance: 1});
    harness.parameters.write(permissiveFit);
    const reweighted = await harness.submit();
    const secondReference = computeImageSkylineOnCPU(
      photo.pixels,
      photo.width,
      photo.height,
      permissiveFit
    );
    compareOutputs(reweighted, secondReference, photo.width, photo.height, 1.05, 0.016);
    expect(reweighted['converged']).toEqual([1]);
    expect(reweighted['iterationCount']).toEqual([4]);
    expect(reweighted['iterationLimitReached']).toEqual([0]);

    // Replay with two non-adjacent masked pixels. Every visible output and status must be replaced.
    harness.validity[0] = 0;
    harness.validity[harness.validity.length - 1] = 0;
    harness.validityBuffer.write(harness.validity);
    const invalid = await harness.submit();
    expect(invalid['invalidCount']).toEqual([2]);
    for (const name of [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'approximation'
    ]) {
      expect(invalid[name]).toEqual([0]);
    }
    expect(invalid['rows'].every(Number.isNaN)).toBe(true);
    for (const name of ['confidence', 'skyMask', 'sky', 'validity']) {
      expect(invalid[name].every(value => value === 0)).toBe(true);
    }

    // Recovery must rearm the fit gates after the invalid frame.
    harness.validity.fill(1);
    harness.validityBuffer.write(harness.validity);
    harness.parameters.write(parameters);
    expect(await harness.submit()).toEqual(first);
  } finally {
    harness.destroy();
  }
});

it('keeps a zero-step path constant across a split ridge with zero fit budget', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 9, height: 49};
  const pixels = Uint32Array.from({length: grid.width * grid.height}, (_, index) => {
    const boundary = index % grid.width < 6 ? 19 : 32;
    const row = Math.floor(index / grid.width);
    return row < boundary ? packPhotoPixel(90, 152, 220) : packPhotoPixel(23, 43, 18);
  });
  const parameters = getGPUImageSkylineParameterValues(grid);
  const reference = computeImageSkylineOnCPU(pixels, grid.width, grid.height, parameters, 0, 0);
  const harness = setupSkyline(device, grid, pixels, parameters, 0, 0);
  try {
    const results = await harness.submit();
    const boundary = compareOutputs(results, reference, grid.width, grid.height, 0.02, 0.001);
    expect(new Set(boundary).size).toBe(1);
    expect(results['complete']).toEqual([1]);
    expect(results['converged']).toEqual([0]);
    expect(results['iterationCount']).toEqual([0]);
    expect(results['iterationLimitReached']).toEqual([1]);
    expect(results['approximation']).toEqual([1]);
    expect(results['invalidCount']).toEqual([0]);

    harness.validity[0] = 0;
    harness.validityBuffer.write(harness.validity);
    const invalid = await harness.submit();
    for (const name of [
      'complete',
      'converged',
      'iterationCount',
      'iterationLimitReached',
      'approximation'
    ]) {
      expect(invalid[name]).toEqual([0]);
    }
    expect(invalid['invalidCount']).toEqual([1]);
    expect(invalid['skyMask']).toEqual(new Array(pixels.length).fill(0));
    expect(invalid['sky']).toEqual(new Array(pixels.length).fill(0));
    expect(invalid['rows']).toEqual(new Array(grid.width).fill(NaN));

    harness.validity[0] = 1;
    harness.validityBuffer.write(harness.validity);
    expect(await harness.submit()).toEqual(results);
  } finally {
    harness.destroy();
  }
});

it('uses band costs to resolve equal accumulated edge rewards at high edge weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const photo = createEqualEdgeRewardPhoto();
  const parameters = getGPUImageSkylineParameterValues(photo, {edgeWeight: 2 ** 32});
  const harness = setupSkyline(device, photo, photo.pixels, parameters, 0, 0);
  try {
    const result = await harness.submit();
    expect(result['skyMask']).toEqual(
      Array.from(photo.pixels, (_, index) => Number(index < 16 * photo.width))
    );
  } finally {
    harness.destroy();
  }
});

it('uses the last fully supported edge for the mask of a six-row photo', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const photo = createSixRowEdgePhoto();
  const parameters = getGPUImageSkylineParameterValues(photo, {aboveBand: 0, belowBand: 0});
  const harness = setupSkyline(device, photo, photo.pixels, parameters, 0, 0);
  try {
    const result = await harness.submit();
    expect(result['skyMask']).toEqual([1, 1, 1, 0, 0, 0]);
    expect(result['rows']).toEqual([NaN]);
    expect(result['validity']).toEqual([0]);
  } finally {
    harness.destroy();
  }
});

it('keeps the prior and stops both GPU fits after one attempt with insufficient sky support', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = createSkylineFallbackPhoto();
  const {pixels} = grid;
  const parameters = getGPUImageSkylineParameterValues(grid);
  const reference = computeImageSkylineOnCPU(pixels, grid.width, grid.height, parameters);
  const harness = setupSkyline(device, grid, pixels, parameters);
  try {
    const results = await harness.submit();
    compareOutputs(results, reference, grid.width, grid.height, 0.02, 0.001);
    expect(results['rows']).toEqual([20]);
    expect(results['iterationCount']).toEqual([2]);
    expect(results['converged']).toEqual([0]);
    expect(results['iterationLimitReached']).toEqual([0]);

    const highEdgeWeight = getGPUImageSkylineParameterValues(grid, {edgeWeight: 2 ** 32});
    const float64Reference = computeImageSkylineOnCPU(
      pixels,
      grid.width,
      grid.height,
      highEdgeWeight
    );
    expect([...float64Reference.boundary]).toEqual([20]);
    harness.parameters.write(highEdgeWeight);
    const weighted = await harness.submit();
    compareOutputs(weighted, float64Reference, grid.width, grid.height, 0.02, 0.001);
    expect(weighted['skyMask']).toEqual([...new Array(20).fill(1), ...new Array(18).fill(0)]);
  } finally {
    harness.destroy();
  }
});

it.each([
  {minimumConfidence: 0.1, createFixture: createColumnConfidenceFixture},
  {minimumConfidence: 0.1, createFixture: createZeroConfidenceFixture},
  {minimumConfidence: 0, createFixture: createZeroConfidenceFixture}
])('applies run and trend weighting with cutoff $minimumConfidence ($createFixture.name)', async ({
  minimumConfidence,
  createFixture
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture();
  const {width, height, rows, confidence, expectedRows, expectedConfidence} = fixture;
  const harness = createRasterTimeSeriesHarness(device);
  const rawColumns = harness.floats(
    Float32Array.from({length: 2 * width}, (_, index) =>
      index % 2 === 0 ? rows[index / 2] : confidence[(index - 1) / 2]
    )
  );
  const parameters = harness.floats(
    getGPUImageSkylineParameterValues(fixture, {minimumConfidence})
  );
  const state = harness.integers(new Uint32Array(6));
  const output = {
    skylineRow: harness.output('rows', 'float32', width),
    confidence: harness.output('confidence', 'float32', width),
    validity: harness.output('validity', 'uint32', width)
  };
  const published = await harness.run({
    getCommandNodes(graph) {
      const id = 'column-confidence';
      const builder = createImageSkylineNodeBuilder(graph, id);
      addImageSkylineColumnNodes(builder, {
        id,
        width,
        height,
        rawColumns,
        parameters,
        state,
        output
      });
      return builder.nodes;
    }
  });
  expect(published['rows']).toEqual([...expectedRows]);
  expect(published['validity']).toEqual([
    ...Uint32Array.from(expectedRows, row => Number(Number.isFinite(row)))
  ]);
  for (const [column, weight] of expectedConfidence.entries()) {
    expect(published['confidence'][column], `column ${column}`).toBeCloseTo(weight, 5);
  }
});

it('matches exhaustive Viterbi across a jump longer than the direct-window threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 11, height: 120};
  const pixels = Uint32Array.from({length: grid.width * grid.height}, (_, index) => {
    const boundary = index % grid.width < 5 ? 19 : 90;
    return Math.floor(index / grid.width) < boundary
      ? packPhotoPixel(90, 152, 220)
      : packPhotoPixel(23, 43, 18);
  });
  const parameters = getGPUImageSkylineParameterValues(grid, {jumpCost: 2, jumpCap: 3});
  const maximumRowStep = 74;
  const reference = computeImageSkylineOnCPU(
    pixels,
    grid.width,
    grid.height,
    parameters,
    maximumRowStep,
    0
  );
  const harness = setupSkyline(device, grid, pixels, parameters, 0, maximumRowStep);
  try {
    expect(
      Math.max(
        ...reference.boundary
          .slice(1)
          .map((row, index) => Math.abs(row - reference.boundary[index]))
      )
    ).toBeGreaterThan(64);
    compareOutputs(await harness.submit(), reference, grid.width, grid.height, 0.02, 0.001);
  } finally {
    harness.destroy();
  }
});
