// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPURasterPrithviEncoder,
  GPURasterPrithviEncoderOperation,
  getPrithviEncoderWeightLayout,
  packPrithviEncoderWeights
} from '../../../src/raster-analysis/prithvi-encoder/index';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getPrithviMetadataKernel} from '../../../src/raster-analysis/prithvi-encoder/prithvi-encoder-kernels';
import {GPURasterEmbeddingSimilarity} from '../../../src/raster-analysis/raster-embeddings/gpu-raster-embedding-similarity';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {createRasterTimeSeriesHarness} from '../raster-time-series/raster-time-series-test-utils';
import {
  computePrithviReference,
  makeReferenceHls,
  referenceSinCos
} from './prithvi-encoder-reference';
import {
  makePrithviTestCheckpoint,
  testBand,
  testFrame,
  TEST_GRID,
  TEST_LOCATION,
  TEST_LOCATION_CONTEXT,
  TEST_TIME,
  TEST_WEIGHT_SHARD_BYTES
} from './prithvi-encoder-test-data';

function expectFeatures(actual: ArrayLike<number>, expected: Float64Array) {
  expect(actual.length).toBe(expected.length);
  // GPU trigonometry and float32 reduction order differ from the float64 reference.
  let largestRatio = 0;
  for (let index = 0; index < actual.length; index++) {
    const value = actual[index];
    const tolerance = 4e-4 + 1e-4 * Math.abs(expected[index]);
    const ratio = Number.isFinite(value) ? Math.abs(value - expected[index]) / tolerance : Infinity;
    largestRatio = Math.max(largestRatio, ratio);
  }
  expect(largestRatio).toBeLessThanOrEqual(1);
}

it('matches temporal Tiny-TL tokens and republishes tile validity on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'float32' | 'uint32'>(
    buffer: Buffer,
    format: Format,
    length: number
  ) => {
    buffers.push(buffer);
    const handle = graph.importBuffer(
      {
        id: `prithvi-spec-${buffers.length}`,
        byteLength: buffer.byteLength,
        usage: buffer.usage
      },
      buffer
    );
    return graph.createDataView(handle, {format, length});
  };
  const floats = (values: Float32Array) =>
    bind(createInputBuffer(device, values), 'float32', values.length);
  const {width, height} = TEST_GRID;
  const pixelCount = width * height;
  const patchCount = 6;
  const dimensions = 384;
  const hls = makeReferenceHls(width, height, 2);
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const mask = new Uint32Array(pixelCount).fill(1);
    const maskBuffer = createInputBuffer(device, mask);
    const validityMask = bind(maskBuffer, 'uint32', pixelCount);
    const timeBuffer = createInputBuffer(device, TEST_TIME);
    const temporalCoordinates = bind(timeBuffer, 'float32', TEST_TIME.length);
    const locationBuffer = createInputBuffer(device, TEST_LOCATION);
    const locationCoordinates = bind(locationBuffer, 'float32', TEST_LOCATION.length);
    const vectorsBuffer = createOutputBuffer(device, patchCount * dimensions);
    const vectors = bind(vectorsBuffer, 'float32', patchCount * dimensions);
    // Separate publication dispatches can share the same aligned binding prefix.
    const validityBuffer = createOutputBuffer(device, patchCount + 1);
    const validity = bind(validityBuffer, 'uint32', patchCount);
    const complete = graph.createDataView(validity.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: patchCount * 4
    });
    const firstBlueBuffer = createInputBuffer(device, hls[0][0]);
    const frames = hls.map((frame, frameIndex) =>
      testFrame(
        frame.map((band, bandIndex) =>
          testBand(
            frameIndex === 0 && bandIndex === 0
              ? bind(firstBlueBuffer, 'float32', pixelCount)
              : floats(band),
            frameIndex === 1 && bandIndex === 5 ? validityMask : undefined
          )
        )
      )
    );
    const weightArrays = packPrithviEncoderWeights(
      makePrithviTestCheckpoint(),
      TEST_WEIGHT_SHARD_BYTES
    );
    const weightBuffers: Buffer[] = [];
    const weights = weightArrays.map(values => {
      const buffer = createInputBuffer(device, values);
      weightBuffers.push(buffer);
      return bind(buffer, 'float32', values.length);
    });
    const contributor = new GPURasterPrithviEncoder({
      grid: TEST_GRID,
      frames,
      temporalCoordinates,
      locationCoordinates,
      spatialContext: TEST_LOCATION_CONTEXT,
      weights,
      maximumWeightBufferBytes: TEST_WEIGHT_SHARD_BYTES,
      output: {vectors, validity, status: {complete}}
    });
    graph.add(contributor);

    const similarityBuffer = createOutputBuffer(device, patchCount);
    const query = new Float32Array(dimensions);
    query[23] = 1;
    query[192 + 26] = -0.25;
    graph.add(
      new GPURasterEmbeddingSimilarity({
        pixelCount: contributor.pixelCount,
        dimensions: contributor.dimensions,
        vectors,
        mask: validity,
        metric: 'dot',
        queryCount: 1,
        queries: floats(query),
        output: {similarity: bind(similarityBuffer, 'float32', patchCount)}
      })
    );
    const execution = graph.compile();
    compiled = execution;
    const verify = async (expected?: Float64Array) => {
      submitGraph(device, execution, undefined);
      const isValid = Number(expected !== undefined);
      expect(await readUint32(validityBuffer)).toEqual(new Array(patchCount + 1).fill(isValid));
      const actual = await readFloat32(vectorsBuffer);
      expect(actual).toHaveLength(patchCount * dimensions);
      if (!expected) {
        expect(actual.every(Number.isNaN)).toBe(true);
        return;
      }
      expectFeatures(actual, expected);
      const similarities = await readFloat32(similarityBuffer);
      for (const [patch, similarity] of similarities.entries()) {
        const base = patch * dimensions;
        expect(Number.isFinite(similarity)).toBe(true);
        expect(
          Math.abs(similarity - expected[base + 23] + 0.25 * expected[base + 192 + 26])
        ).toBeLessThan(1e-3);
      }
    };
    const expected = computePrithviReference({
      width,
      height,
      frames: hls,
      temporalCoordinates: TEST_TIME,
      locationCoordinates: TEST_LOCATION
    });
    await verify(expected);

    // Mask a sample whose synthetic convolution weight is zero. Validity still covers the tile.
    mask[pixelCount - 1] = 0;
    maskBuffer.write(mask);
    await verify();
    mask[pixelCount - 1] = 1;
    maskBuffer.write(mask);
    // Both passive sources of invalidity must reach publication on the same compiled graph.
    firstBlueBuffer.write(Float32Array.of(NaN), (pixelCount - 1) * 4);
    await verify();
    firstBlueBuffer.write(hls[0][0]);
    const {buffer: normShard, offset: normOffset} =
      getPrithviEncoderWeightLayout(TEST_WEIGHT_SHARD_BYTES).tensors['norm.weight'];
    weightBuffers[normShard].write(Float32Array.of(NaN), normOffset * 4);
    await verify();
    weightBuffers[normShard].write(
      weightArrays[normShard].subarray(normOffset, normOffset + 1),
      normOffset * 4
    );
    timeBuffer.write(Float32Array.of(2020, 35, 2021, 366));
    await verify();

    const replacementTime = Float32Array.of(2022, 85, 2023, 210);
    const replacementLocation = Float32Array.of(-14, 37);
    timeBuffer.write(replacementTime);
    locationBuffer.write(Float32Array.of(-92, 37));
    await verify();
    locationBuffer.write(replacementLocation);
    await verify(
      computePrithviReference({
        width,
        height,
        frames: hls,
        temporalCoordinates: replacementTime,
        locationCoordinates: replacementLocation
      })
    );
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 120_000);

it('lowers named operation inputs to the correct asymmetric HLS bands', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, height} = TEST_GRID;
  const hls = makeReferenceHls(width, height, 2);
  const inputs: Record<string, OperationGraphInput> = {};
  const addFloats = (name: string, values: Float32Array) => {
    inputs[name] = {format: 'float32', values};
    return name;
  };
  const frames = hls.map((frame, frameIndex) => {
    const [blue, green, red, narrowNir, swir1, swir2] = frame.map((values, bandIndex) => ({
      values: addFloats(`frame${frameIndex}-band${bandIndex}`, values)
    }));
    return {blue, green, red, narrowNir, swir1, swir2};
  });
  const weights = packPrithviEncoderWeights(
    makePrithviTestCheckpoint(),
    TEST_WEIGHT_SHARD_BYTES
  ).map((values, index) => addFloats(`weights${index}`, values));
  const operation = new GPURasterPrithviEncoderOperation({
    grid: TEST_GRID,
    frames,
    weights,
    maximumWeightBufferBytes: TEST_WEIGHT_SHARD_BYTES,
    temporalCoordinates: addFloats('time', TEST_TIME),
    locationCoordinates: addFloats('location', TEST_LOCATION),
    spatialContext: TEST_LOCATION_CONTEXT,
    output: {vectors: 'vectors', validity: 'validity', status: {complete: 'complete'}}
  });
  const result = await runOperationGraph(device, {
    inputs,
    operations: [operation],
    outputs: ['vectors', 'validity', 'complete']
  });
  expect(result['validity']).toEqual(new Uint32Array(6).fill(1));
  expect(result['complete']).toEqual(Uint32Array.of(1));
  expectFeatures(
    result['vectors'],
    computePrithviReference({
      width,
      height,
      frames: hls,
      temporalCoordinates: TEST_TIME,
      locationCoordinates: TEST_LOCATION
    })
  );
}, 120_000);

it.each([
  {
    name: 'January 1, common and leap year ends, and year 9999',
    dates: [2021, 1, 2021, 365, 2020, 366, 9999, 365],
    valid: [true, true, true, true]
  },
  {
    name: 'zero day and Gregorian century exceptions',
    dates: [2021, 0, 2021, 366, 1900, 366, 2000, 366],
    valid: [false, false, false, true]
  }
])('checks the metadata vectors and reduced phases for $name', async ({dates, valid}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const {graph} = harness;
    const width = 192;
    const frequencies = 48;
    const coordinateCases = [2020, 2021, 9999, TEST_LOCATION[1]];
    const phases = harness.output('phases', 'float32', coordinateCases.length * frequencies);
    const destination = harness.output('metadata', 'float32', valid.length * width * 2);
    const invalid = harness.output('invalid', 'uint32', 1);
    const temporalCoordinates = harness.floats(dates);
    const locationCoordinates = harness.floats(TEST_LOCATION);
    const scale = harness.floats([1]);
    const coordinates = harness.floats(coordinateCases);
    const kernel = getPrithviMetadataKernel(true, true);
    const readings = await harness.run({
      getCommandNodes: targetGraph => {
        expect(targetGraph).toBe(graph);
        return [
          createFillNode(targetGraph, {
            id: 'clear-metadata-invalid',
            operation: 'TestPrithviMetadata',
            view: invalid,
            type: 'u32',
            value: '0u'
          }),
          createWGSLKernelNode(targetGraph, {
            id: 'prithvi-metadata',
            operation: 'TestPrithviMetadata',
            invocationCount: valid.length * width,
            bindings: [
              getWGSLKernelBinding('temporalCoordinates', temporalCoordinates),
              getWGSLKernelBinding('locationCoordinates', locationCoordinates),
              getWGSLKernelBinding('timeScale', scale),
              getWGSLKernelBinding('locationScale', scale),
              getWGSLKernelBinding('destination', destination, 'read_write'),
              getWGSLKernelBinding('invalid', invalid, 'atomic')
            ],
            ...kernel
          }),
          createWGSLKernelNode(targetGraph, {
            id: 'prithvi-metadata-phases',
            operation: 'TestPrithviMetadata',
            invocationCount: coordinateCases.length * frequencies,
            bindings: [
              getWGSLKernelBinding('coordinates', coordinates),
              getWGSLKernelBinding('phases', phases, 'read_write')
            ],
            declarations: kernel.declarations,
            body: `phases[phasesOffset + index] = getPrithviMetadataPhase(
                coordinates[coordinatesOffset + index / ${frequencies}u], index % ${frequencies}u);`
          })
        ];
      }
    });
    expect(readings['invalid']).toEqual([Number(valid.some(value => !value))]);
    const location = [
      ...referenceSinCos(TEST_LOCATION[0], 96),
      ...referenceSinCos(TEST_LOCATION[1], 96)
    ];
    const expected = valid.flatMap((isValid, frame) => {
      const time = isValid
        ? [...referenceSinCos(dates[2 * frame], 96), ...referenceSinCos(dates[2 * frame + 1], 96)]
        : new Array<number>(width).fill(0);
      return time.flatMap((value, channel) => [value, location[channel]]);
    });
    // WGSL bounds sin and cos absolute error by 2^-11 inside [-pi, pi].
    const metadata = readings['metadata'];
    expect(metadata).toHaveLength(expected.length);
    const differences = metadata.map((value, index) => Math.abs(value - expected[index]));
    expect(differences.every(difference => Number.isFinite(difference) && difference <= 5e-4)).toBe(
      true
    );
    const reduced = readings['phases'];
    expect(reduced).toHaveLength(coordinateCases.length * frequencies);
    expect(reduced.every(value => Number.isFinite(value) && Math.abs(value) <= Math.PI)).toBe(true);
    const phaseErrors = reduced.map((value, index) => {
      const original =
        coordinateCases[Math.floor(index / frequencies)] /
        10 ** ((4 * (index % frequencies)) / frequencies);
      const difference = value - Math.atan2(Math.sin(original), Math.cos(original));
      return Math.abs(Math.atan2(Math.sin(difference), Math.cos(difference)));
    });
    expect(Math.max(...phaseErrors)).toBeLessThan(8e-7);
  } finally {
    harness.destroy();
  }
});

it.each([
  {magnitude: 1.7014117331926443e38, usable: true},
  {magnitude: 2e38, usable: false}
])('enforces the final LayerNorm input bound at magnitude $magnitude', async ({
  magnitude,
  usable
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const checkpoint = makePrithviTestCheckpoint(false);
    checkpoint['encoder.norm.weight'].fill(1);
    checkpoint['encoder.norm.bias'].fill(0);
    const biases = checkpoint['encoder.patch_embed.proj.bias'];
    for (let channel = 0; channel < biases.length; channel++)
      biases[channel] = channel % 2 ? -magnitude : magnitude;
    const weights = packPrithviEncoderWeights(checkpoint, TEST_WEIGHT_SHARD_BYTES).map(
      harness.floats
    );
    const frames = makeReferenceHls(16, 16, 1).map(frame =>
      testFrame(frame.map(band => testBand(harness.floats(band))))
    );
    const readings = await harness.run(
      new GPURasterPrithviEncoder({
        grid: {...TEST_GRID, width: 16, height: 16},
        frames,
        weights,
        maximumWeightBufferBytes: TEST_WEIGHT_SHARD_BYTES,
        output: {
          vectors: harness.output('vectors', 'float32', 192),
          validity: harness.output('validity', 'uint32', 1),
          status: {complete: harness.output('complete', 'uint32', 1)}
        }
      })
    );
    expect(readings['complete']).toEqual([Number(usable)]);
    expect(readings['validity']).toEqual([Number(usable)]);
    expect(readings['vectors']).toHaveLength(192);
    if (usable) {
      // The ideal row has mean zero and standard deviation equal to the bias magnitude.
      expectFeatures(
        readings['vectors'],
        Float64Array.from({length: 192}, (_, channel) => (channel % 2 ? -1 : 1))
      );
    } else {
      expect(readings['vectors'].every(Number.isNaN)).toBe(true);
    }
  } finally {
    harness.destroy();
  }
}, 120_000);
