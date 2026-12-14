// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUAdaptiveBandwidthKernelDensity,
  getGPUAdaptiveBandwidthKernelDensityParameterValues
} from '../../../src/gpu-spatial-analysis/point-density/gpu-adaptive-bandwidth-kernel-density';
import {
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeExtentGrid} from '../spatial-interpolation/extent-grid';
import {
  ADAPTIVE_CHUNK_SCENE,
  computeAdaptiveGaussianReference
} from './adaptive-density-chunks-reference';

const SENTINEL = 0xdeadbeef;

it.each([
  'probability',
  'intensity'
] as const)('chunked adaptive Gaussian %s matches packed and direct evaluation across replays', async normalization => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = ADAPTIVE_CHUNK_SCENE;
  const weighted = normalization === 'probability';
  const graph = new GPUCommandGraph(device);
  const grid = makeExtentGrid(4, 2, scene.bounds);
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const parameterValues = getGPUAdaptiveBandwidthKernelDensityParameterValues(scene, grid);
  const rowCount = scene.positions.length;
  const outputs = {
    values: {first: 1, length: 8, capacity: 9},
    weightSum: {first: 11, length: 1, capacity: 1},
    pilotDensities: {first: 12, length: rowCount, capacity: rowCount + 1},
    pointBandwidths: {first: 22, length: rowCount, capacity: rowCount + 1}
  } as const;
  const outputKeys = ['values', 'weightSum', 'pilotDensities', 'pointBandwidths'] as const;
  const outputWordCount = 34;
  try {
    const parameterBuffer = track(createInputBuffer(device, parameterValues));
    const parameters = importGraphBuffer(graph, 'parameters', parameterBuffer, 'float32');
    // All inputs start at nonzero storage offsets, with the chunks taking different prefixes.
    const positionBuffer = track(
      createInputBuffer(device, Float32Array.of(-99, -99, ...scene.positions.flat()))
    );
    const weightBuffer = track(createInputBuffer(device, Float32Array.of(-99, ...scene.weights)));
    const maskBuffer = track(createInputBuffer(device, Uint32Array.of(0, ...scene.mask)));
    const positionInput = importGraphBuffer(graph, 'positions', positionBuffer, 'float32x2');
    const weightInput = importGraphBuffer(graph, 'weights', weightBuffer, 'float32');
    const maskInput = importGraphBuffer(graph, 'mask', maskBuffer, 'uint32');
    const view = <Format extends 'float32x2' | 'float32' | 'uint32'>(
      name: string,
      input: GraphDataView<Format>,
      chunkLengths?: readonly number[]
    ) => {
      let firstRow = 1;
      const slices = (chunkLengths ?? [rowCount]).map(length => {
        const result = graph.createDataView(input.buffer, {
          format: input.format,
          length,
          byteOffset: firstRow * input.rowByteLength
        });
        firstRow += length;
        return result;
      });
      return chunkLengths ? createVectorView(name, input.format, slices) : slices[0];
    };

    const addDensity = (id: string, chunkLengths?: readonly number[]) => {
      const packedOutput = track(createOutputBuffer(device, outputWordCount));
      packedOutput.write(new Uint32Array(outputWordCount).fill(SENTINEL));
      const handle = importGraphBuffer(graph, `${id}-output`, packedOutput, 'float32').buffer;
      const outputView = (name: (typeof outputKeys)[number]) =>
        graph.createDataView(handle, {
          format: 'float32',
          length: outputs[name].capacity,
          byteOffset: 4 * outputs[name].first
        });
      graph.add(
        new GPUAdaptiveBandwidthKernelDensity({
          id,
          positions: view(`${id}-position-view`, positionInput, chunkLengths),
          weights: weighted ? view(`${id}-weight-view`, weightInput, chunkLengths) : undefined,
          mask: weighted ? view(`${id}-mask-view`, maskInput, chunkLengths) : undefined,
          parameters,
          grid,
          indexGridSize: [4, 2],
          indexBounds: scene.bounds,
          normalization,
          bandwidthFactorLimit: scene.factorLimit,
          output: {
            values: outputView('values'),
            weightSum: outputView('weightSum'),
            pilotDensities: outputView('pilotDensities'),
            pointBandwidths: outputView('pointBandwidths')
          }
        })
      );
      return packedOutput;
    };
    const packed = addDensity('packed');
    const chunked = addDensity('chunked', scene.chunkLengths);
    const singleton = addDensity('singleton', [rowCount]);
    const compiled = graph.compile();
    try {
      const frames = weighted
        ? [
            {mask: scene.mask, bandwidth: 1, sensitivity: 0.5},
            {mask: scene.mask, bandwidth: 1, sensitivity: 2},
            {mask: scene.mask, bandwidth: 1, sensitivity: 0.5},
            {mask: scene.mask.map(() => 0), bandwidth: 1, sensitivity: 0.5},
            {mask: [1, 2, 1, 1, 1, 1, 0, 0, 1], bandwidth: 0.5, sensitivity: 0.25},
            {mask: scene.mask, bandwidth: 0, sensitivity: 0.5}
          ]
        : [{mask: undefined, bandwidth: 1, sensitivity: 0.5}];
      for (const [frameIndex, frame] of frames.entries()) {
        if (frame.mask) maskBuffer.write(Uint32Array.of(0, ...frame.mask));
        // Invalid encoded frames can arrive directly from another graph stage.
        parameterValues[4] = frame.bandwidth;
        parameterValues[9] = frame.sensitivity;
        parameterBuffer.write(parameterValues);
        submitGraph(device, compiled, undefined);

        const [packedWords, chunkedWords, singletonWords] = await Promise.all(
          [packed, chunked, singleton].map(buffer => readUint32(buffer))
        );
        expect(singletonWords, `singleton frame ${frameIndex}`).toEqual(packedWords);
        const reference = computeAdaptiveGaussianReference({
          ...scene,
          ...frame,
          weights: weighted ? scene.weights : undefined,
          probability: weighted
        });
        const expected = {...reference, weightSum: [reference.weightSum]};
        const asFloats = (words: number[]) => new Float32Array(Uint32Array.from(words).buffer);
        const packedValues = asFloats(packedWords);
        const chunkedValues = asFloats(chunkedWords);
        if (frame.sensitivity === 2) {
          for (const raster of [packedValues, chunkedValues]) {
            expect(Array.from(raster.slice(1, 9)).every(Number.isNaN)).toBe(true);
          }
        }
        for (const name of outputKeys) {
          const {first, length} = outputs[name];
          for (let row = 0; row < length; row++) {
            const message = `frame ${frameIndex} ${name}[${row}]`;
            const wanted = expected[name][row];
            const packedValue = packedValues[first + row];
            const chunkedValue = chunkedValues[first + row];
            if (Number.isNaN(wanted)) {
              expect(packedValue, message).toBeNaN();
              expect(chunkedValue, message).toBeNaN();
            } else if (name === 'weightSum' || wanted === 0) {
              expect(packedValue, message).toBe(wanted);
              expect(chunkedValue, message).toBe(wanted);
            } else {
              const tolerance = 2e-6 + 3e-5 * Math.abs(wanted);
              expect(Math.abs(packedValue - wanted), message).toBeLessThanOrEqual(tolerance);
              expect(Math.abs(chunkedValue - wanted), message).toBeLessThanOrEqual(tolerance);
              expect(Math.abs(chunkedValue - packedValue), message).toBeLessThanOrEqual(tolerance);
            }
          }
        }
        for (const [index, word] of chunkedWords.entries()) {
          const written = Object.values(outputs).some(
            ({first, length}) => index >= first && index < first + length
          );
          if (!written) {
            expect(word, `chunked tail at word ${index}`).toBe(SENTINEL);
            expect(packedWords[index], `packed tail at word ${index}`).toBe(SENTINEL);
          }
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
});

/** Each column chunk has its own physical buffer starting at byte zero. */
function createAdaptiveRegressionFixture(
  device: Device,
  options: {
    positions: readonly Float32Array[];
    weights?: readonly Float32Array[];
    mask?: readonly Uint32Array[];
    gridBounds: readonly [number, number, number, number];
    indexBounds: readonly [number, number, number, number];
    indexGridSize: readonly [number, number];
    bandwidth: number;
    factorLimit?: number;
    kernel: 'gaussian' | 'epanechnikov';
    packed?: boolean;
  }
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const destroyBuffers = () => {
    for (const buffer of buffers) buffer.destroy();
  };
  const uploadColumn = <Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    chunks: readonly (Float32Array | Uint32Array)[]
  ) => {
    const columnBuffers = chunks.map(values => track(createInputBuffer(device, values)));
    const views = columnBuffers.map((buffer, chunkIndex) =>
      importGraphBuffer(graph, `${name}-${chunkIndex}`, buffer, format)
    );
    return {
      buffers: columnBuffers,
      view: options.packed ? views[0] : createVectorView(name, format, views)
    };
  };
  try {
    const grid = makeExtentGrid(1, 1, options.gridBounds);
    const positions = uploadColumn('positions', 'float32x2', options.positions);
    const weights = options.weights && uploadColumn('weights', 'float32', options.weights);
    const mask = options.mask && uploadColumn('mask', 'uint32', options.mask);
    const parameterBuffer = track(
      createInputBuffer(
        device,
        getGPUAdaptiveBandwidthKernelDensityParameterValues({bandwidth: options.bandwidth}, grid)
      )
    );
    const rowCount = positions.view.length;
    const valueBuffer = track(createOutputBuffer(device, 1));
    const pilotBuffer = track(createOutputBuffer(device, rowCount));
    const bandwidthBuffer = track(createOutputBuffer(device, rowCount));
    const weightSumBuffer = track(createOutputBuffer(device, 1));
    graph.add(
      new GPUAdaptiveBandwidthKernelDensity({
        positions: positions.view,
        weights: weights?.view,
        mask: mask?.view,
        parameters: importGraphBuffer(graph, 'parameters', parameterBuffer, 'float32'),
        grid,
        indexBounds: options.indexBounds,
        indexGridSize: options.indexGridSize,
        bandwidthFactorLimit: options.factorLimit ?? 1,
        kernel: options.kernel,
        output: {
          values: importGraphBuffer(graph, 'values', valueBuffer, 'float32'),
          pilotDensities: importGraphBuffer(graph, 'pilots', pilotBuffer, 'float32'),
          pointBandwidths: importGraphBuffer(graph, 'bandwidths', bandwidthBuffer, 'float32'),
          weightSum: importGraphBuffer(graph, 'weight-sum', weightSumBuffer, 'float32')
        }
      })
    );
    const compiled = graph.compile();
    return {
      positions: positions.buffers,
      weights: weights?.buffers,
      mask: mask?.buffers,
      async run() {
        submitGraph(device, compiled, undefined);
        const [valueWords, pilotDensities, pointBandwidths, [weightSum]] = await Promise.all([
          readUint32(valueBuffer),
          readFloat32(pilotBuffer),
          readFloat32(bandwidthBuffer),
          readFloat32(weightSumBuffer)
        ]);
        const values = new Float32Array(Uint32Array.from(valueWords).buffer);
        return {values, valueWords, pilotDensities, pointBandwidths, weightSum};
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyBuffers();
        }
      }
    };
  } catch (error) {
    destroyBuffers();
    throw error;
  }
}

function epanechnikov(distance: number, bandwidth: number): number {
  return (2 * (1 - (distance / bandwidth) ** 2)) / (Math.PI * bandwidth ** 2);
}

it('retains a tiny source chunk in both the pilot and final raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const smallRowCount = 4096;
  const smallWeight = 2 ** -26;
  const fixture = createAdaptiveRegressionFixture(device, {
    positions: [
      Float32Array.of(0.25, 0),
      Float32Array.from({length: smallRowCount * 2}, (_, component) =>
        component % 2 === 0 ? -0.25 : 0
      )
    ],
    weights: [Float32Array.of(1), new Float32Array(smallRowCount).fill(smallWeight)],
    gridBounds: [-0.5, -0.5, 0.5, 0.5],
    indexBounds: [-0.5, -0.5, 0.5, 0.5],
    indexGridSize: [2, 1],
    bandwidth: 1,
    kernel: 'epanechnikov'
  });
  try {
    const result = await fixture.run();
    const smallChunkWeight = 2 ** -14;
    const expectedPilot = epanechnikov(0, 1) + smallChunkWeight * epanechnikov(0.5, 1);
    const expectedRaster = (1 + smallChunkWeight) * epanechnikov(0.25, 1);
    expect(Math.abs(result.pilotDensities[0] - expectedPilot)).toBeLessThan(2e-6);
    expect(Math.abs(result.values[0] - expectedRaster)).toBeLessThan(2e-6);
  } finally {
    fixture.destroy();
  }
});

it.each([
  'packed',
  'chunked'
] as const)('pins the projected raster support edge for %s KDE', async layout => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const origin = 2 ** 20;
  const bandwidth = 33 / 128;
  const fixture = createAdaptiveRegressionFixture(device, {
    positions:
      layout === 'packed'
        ? [Float32Array.of(origin - 0.0625, 0)]
        : [Float32Array.of(origin - 0.0625, 0), Float32Array.of(origin + 0.25, 0)],
    mask: layout === 'packed' ? undefined : [Uint32Array.of(1), Uint32Array.of(0)],
    gridBounds: [origin + 0.125, -0.5, origin + 0.25, 0.5],
    indexBounds: [origin - 0.125, -0.5, origin + 0.25, 0.5],
    indexGridSize: [48, 1],
    bandwidth,
    kernel: 'epanechnikov',
    packed: layout === 'packed'
  });
  try {
    const result = await fixture.run();
    if (layout === 'packed') {
      // The legacy search rounds the absolute center before computing the support square.
      expect(result.valueWords).toEqual([0x00000000]);
    } else {
      // The local cell center is origin + 3/16, exactly 1/4 from the eligible row.
      expect(Math.abs(result.values[0] - epanechnikov(0.25, bandwidth))).toBeLessThan(2e-5);
      expect(result.pilotDensities[1]).toBe(0);
    }
    expect(result.weightSum).toBe(1);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'legacy packed bandwidth',
    bandwidth: 2 ** -60,
    kernel: 'epanechnikov',
    factorLimit: 1,
    packed: true,
    valid: true
  },
  {
    name: 'same bandwidth in chunks',
    bandwidth: 2 ** -60,
    kernel: 'epanechnikov',
    factorLimit: 1,
    packed: false,
    valid: true
  },
  {
    name: 'rounded encoded lower edge',
    bandwidth: 2 ** -63 * (1 - 2 ** -26),
    kernel: 'epanechnikov',
    factorLimit: 1,
    packed: false,
    valid: true
  },
  {
    name: 'one float32 step below the lower edge',
    bandwidth: 2 ** -63 * (1 - 2 ** -24),
    kernel: 'epanechnikov',
    factorLimit: 1,
    packed: false,
    valid: false
  },
  {
    name: 'larger factor shrinks the local bandwidth',
    bandwidth: 2 ** -60,
    kernel: 'epanechnikov',
    factorLimit: 16,
    packed: false,
    valid: false
  },
  {
    name: 'compact support at large bandwidth',
    bandwidth: 2 ** 62,
    kernel: 'epanechnikov',
    factorLimit: 1,
    packed: false,
    valid: true
  },
  {
    name: 'Gaussian support at the same bandwidth',
    bandwidth: 2 ** 62,
    kernel: 'gaussian',
    factorLimit: 1,
    packed: false,
    valid: false
  },
  {
    name: 'extreme underflow frame',
    bandwidth: 2 ** -80,
    kernel: 'gaussian',
    factorLimit: 1,
    packed: false,
    valid: false
  }
] as const)('checks adaptive bandwidth for $name', async ({
  bandwidth,
  kernel,
  factorLimit,
  packed,
  valid
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createAdaptiveRegressionFixture(device, {
    positions: packed ? [Float32Array.of(0, 0)] : [Float32Array.of(0, 0), Float32Array.of(0, 0)],
    mask: packed ? undefined : [Uint32Array.of(1), Uint32Array.of(0)],
    gridBounds: [-0.5, -0.5, 0.5, 0.5],
    indexBounds: [-0.5, -0.5, 0.5, 0.5],
    indexGridSize: [2, 2],
    bandwidth,
    factorLimit,
    kernel,
    packed
  });
  try {
    const result = await fixture.run();
    expect(result.weightSum).toBe(1);
    if (valid) {
      const encodedBandwidth = Math.fround(bandwidth);
      const expectedPeak = epanechnikov(0, encodedBandwidth);
      expect(result.pointBandwidths[0]).toBe(encodedBandwidth);
      expect(Math.abs(result.pilotDensities[0] / expectedPeak - 1)).toBeLessThan(2e-5);
      expect(Math.abs(result.values[0] / expectedPeak - 1)).toBeLessThan(2e-5);
    } else {
      expect(result.values[0]).toBeNaN();
      expect(result.pilotDensities).toEqual([0, 0]);
      expect(result.pointBandwidths).toEqual([0, 0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('rebuilds both indexes and reads the second physical position, weight and mask chunks on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const firstPosition = [0.25, 0.5] as const;
  const farPosition = [3.25, 0.5] as const;
  const nearPosition = [0.75, 0.5] as const;
  const bounds = [-4, 0, 4, 1] as const;
  const bandwidth = 0.25;
  const fixture = createAdaptiveRegressionFixture(device, {
    positions: [Float32Array.of(...firstPosition), Float32Array.of(...farPosition)],
    weights: [Float32Array.of(2), Float32Array.of(1)],
    mask: [Uint32Array.of(1), Uint32Array.of(1)],
    gridBounds: [0, 0, 1, 1],
    indexBounds: bounds,
    indexGridSize: [16, 1],
    bandwidth,
    kernel: 'gaussian'
  });
  try {
    const expectFrame = async (
      position: typeof farPosition | typeof nearPosition,
      weight: number,
      mask: number
    ) => {
      const expected = computeAdaptiveGaussianReference({
        positions: [firstPosition, position],
        weights: [2, weight],
        mask: [1, mask],
        centers: [[0.5, 0.5]],
        bounds,
        bandwidth,
        sensitivity: 0.5,
        factorLimit: 1,
        probability: false
      });
      const result = await fixture.run();
      expect(result.weightSum).toBe(expected.weightSum);
      expect(result.pointBandwidths).toEqual(expected.pointBandwidths);
      expect(Math.abs(result.values[0] - expected.values[0])).toBeLessThan(2e-5);
      for (const [row, pilot] of expected.pilotDensities.entries()) {
        expect(Math.abs(result.pilotDensities[row] - pilot)).toBeLessThan(2e-5);
      }
    };
    await expectFrame(farPosition, 1, 1);
    // A stale index still puts the source five cells away and misses the incoming point.
    fixture.positions[1].write(Float32Array.of(...nearPosition));
    fixture.weights![1].write(Float32Array.of(5));
    await expectFrame(nearPosition, 5, 1);
    fixture.mask![1].write(Uint32Array.of(0));
    await expectFrame(nearPosition, 5, 0);
  } finally {
    fixture.destroy();
  }
});
