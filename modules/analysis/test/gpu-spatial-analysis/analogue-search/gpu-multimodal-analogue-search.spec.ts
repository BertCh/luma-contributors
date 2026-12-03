// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUMultimodalAnalogueSearchParameterLength,
  getGPUMultimodalAnalogueSearchParameterValues,
  GPUMultimodalAnalogueSearch
} from '../../../src/gpu-spatial-analysis/analogue-search/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  type AnalogueSearchCase,
  createCosinePrecisionCase,
  createEuclideanCase,
  createEuclideanUnderflowCase,
  createFeatureReplayCase,
  createGeographicCase,
  createGeographicUnitsCase,
  createMultimodalCase,
  createRadixCase,
  createRoundedTieCase,
  searchAnalogueReference
} from './analogue-search-reference';

/** Absolute float32 error at the fixture's distance scale. NaN is checked explicitly. */
const DISTANCE_TOLERANCE = 2e-5;
const UNTOUCHED_DISTANCE = 123;
function expectFloatValues(actual: number[], expected: Float64Array, label: string): void {
  expect(actual, label).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(Number.isNaN(actual[index]), `${label} ${index}`).toBe(true);
    } else {
      expect(Number.isFinite(actual[index]), `${label} ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `${label} ${index}`).toBeLessThanOrEqual(
        DISTANCE_TOLERANCE
      );
    }
  }
}

type AnalogueSearchFrame = {
  parameters: Float32Array;
  queryIds?: Uint32Array;
  valueChange?: {index: number; value: number};
  blockMaskChange?: {index: number; value: number};
  /** Checks the computed scores and ranking on a frame that must report incomplete. */
  checkUncertifiedRanking?: (result: AnalogueSearchReadback) => void;
};

type AnalogueSearchReadback = {
  ids: number[];
  distances: number[];
  contributions: number[];
  complete: number;
};

async function checkCase(
  device: Device,
  input: AnalogueSearchCase,
  frames: readonly (Float32Array | AnalogueSearchFrame)[]
): Promise<AnalogueSearchReadback[]> {
  const graph = new GPUCommandGraph<undefined>(device, {id: 'analogue-search-graph'});
  const buffers: Buffer[] = [];
  const createInput = (values: Float32Array | Uint32Array) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return buffer;
  };
  const createOutput = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  const importMask = (name: string, values?: Uint32Array) =>
    values ? importGraphBuffer(graph, name, createInput(values), 'uint32') : undefined;
  const blockCount = input.blocks.length;
  const columnCount = input.blocks.reduce((sum, block) => sum + block.columnCount, 0);
  const rowCount = input.values.length / columnCount;
  const slots = input.queryIds.length * input.resultCapacity;
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'parameters',
    format: 'float32',
    length: getGPUMultimodalAnalogueSearchParameterLength(blockCount)
  });
  let compiled: CompiledGPUCommandGraph<undefined> | undefined;
  const results: AnalogueSearchReadback[] = [];
  try {
    const prefixedValues = new Float32Array(input.values.length + 1);
    prefixedValues[0] = NaN;
    prefixedValues.set(input.values, 1);
    const valuesBuffer = createInput(prefixedValues);
    const valuesView = importGraphBuffer(graph, 'values', valuesBuffer, 'float32');
    const values = graph.createDataView(valuesView.buffer, {
      format: 'float32',
      length: input.values.length,
      byteOffset: 4
    });
    const topIds = createOutput(slots);
    const distances = createOutput(slots + 2);
    distances.write(new Float32Array(slots + 2).fill(UNTOUCHED_DISTANCE));
    const distanceView = importGraphBuffer(graph, 'distances', distances, 'float32');
    const validity = createOutput(slots);
    const countsAndComplete = createOutput(input.queryIds.length + 1);
    const counts = importGraphBuffer(
      graph,
      'counts-and-complete',
      countsAndComplete,
      'uint32',
      input.queryIds.length
    );
    const contributions = createOutput(slots * blockCount);
    const positions = input.positions
      ? importGraphBuffer(graph, 'positions', createInput(input.positions), 'float32x2')
      : undefined;
    const queryBuffer = createInput(input.queryIds);
    const blockMaskBuffer = input.blockMask ? createInput(input.blockMask) : undefined;
    graph.add(
      new GPUMultimodalAnalogueSearch({
        values,
        blocks: input.blocks,
        queryIds: importGraphBuffer(graph, 'query-ids', queryBuffer, 'uint32'),
        blockMask: blockMaskBuffer
          ? importGraphBuffer(graph, 'block-mask', blockMaskBuffer, 'uint32')
          : undefined,
        mask: importMask('mask', input.mask),
        regionMask: importMask('region-mask', input.regionMask),
        positions,
        spatialContext:
          input.geographicUnits === undefined
            ? undefined
            : {
                coordinateSpace: 'longitude-latitude',
                metric: 'great-circle',
                units: input.geographicUnits,
                ...(input.sphereRadius === undefined ? {} : {sphereRadius: input.sphereRadius})
              },
        parameters: parameterBuffer.importToGraph(graph),
        maximumPairCount: rowCount * input.queryIds.length,
        resultCapacity: input.resultCapacity,
        output: {
          topIds: importGraphBuffer(graph, 'top-ids', topIds, 'uint32'),
          distances: graph.createDataView(distanceView.buffer, {
            format: 'float32',
            length: slots,
            byteOffset: 4
          }),
          validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
          counts,
          contributions: importGraphBuffer(graph, 'contributions', contributions, 'float32'),
          status: {
            complete: graph.createDataView(counts.buffer, {
              format: 'uint32',
              length: 1,
              byteOffset: input.queryIds.length * 4
            })
          }
        }
      })
    );
    const executable = graph.compile();
    compiled = executable;
    const frameValues = input.values.slice();
    const frameBlockMask = input.blockMask?.slice();
    let queryIds = input.queryIds;
    for (const [index, frame] of frames.entries()) {
      const frameInput: AnalogueSearchFrame =
        frame instanceof Float32Array ? {parameters: frame} : frame;
      const {parameters, valueChange, blockMaskChange, checkUncertifiedRanking} = frameInput;
      if (frameInput.queryIds) {
        queryIds = frameInput.queryIds;
        queryBuffer.write(queryIds);
      }
      if (valueChange) {
        const {index: cell, value} = valueChange;
        frameValues[cell] = value;
        valuesBuffer.write(Float32Array.of(value), (cell + 1) * 4);
      }
      if (blockMaskChange) {
        const {index: cell, value} = blockMaskChange;
        if (!frameBlockMask || !blockMaskBuffer) throw new Error('Replay requires a block mask.');
        frameBlockMask[cell] = value;
        blockMaskBuffer.write(Uint32Array.of(value), cell * 4);
      }
      const expected = searchAnalogueReference(
        {...input, values: frameValues, blockMask: frameBlockMask, queryIds},
        parameters
      );
      parameterBuffer.write(parameters);
      submitGraph(device, executable, undefined);
      const [
        actualIds,
        paddedDistances,
        actualValidity,
        actualCountsAndComplete,
        actualContributions
      ] = await Promise.all([
        readUint32(topIds),
        readFloat32(distances),
        readUint32(validity),
        readUint32(countsAndComplete),
        readFloat32(contributions)
      ]);
      const label = `frame ${index}`;
      const actualDistances = paddedDistances.slice(1, -1);
      const actualComplete = actualCountsAndComplete[input.queryIds.length];
      expect(actualValidity, label).toEqual(Array.from(expected.validity));
      expect(actualCountsAndComplete.slice(0, -1), label).toEqual(Array.from(expected.counts));
      expect(paddedDistances[0], label).toBe(UNTOUCHED_DISTANCE);
      expect(paddedDistances[slots + 1], label).toBe(UNTOUCHED_DISTANCE);
      const result = {
        ids: actualIds,
        distances: actualDistances,
        contributions: actualContributions,
        complete: actualComplete
      };
      if (checkUncertifiedRanking) {
        expect(actualComplete, label).toBe(0);
        checkUncertifiedRanking(result);
      } else {
        expect(actualComplete, label).toBe(expected.complete);
        expect(actualIds, label).toEqual(Array.from(expected.ids));
        expectFloatValues(actualDistances, expected.distances, `${label} distances`);
        expectFloatValues(actualContributions, expected.contributions, `${label} contributions`);
      }
      results.push(result);
    }
  } finally {
    compiled?.destroy();
    parameterBuffer.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
  return results;
}

it('matches every result field and clears stale results when a compiled graph is replayed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkCase(device, createMultimodalCase(), [
    getGPUMultimodalAnalogueSearchParameterValues({exclusionRadius: 1, weights: [2, 1, 1]}, 3),
    getGPUMultimodalAnalogueSearchParameterValues({weights: [0, 1, 0]}, 3),
    new Float32Array([1, -1, 1, 1]),
    getGPUMultimodalAnalogueSearchParameterValues({weights: [0, 0, 0]}, 3),
    getGPUMultimodalAnalogueSearchParameterValues({weights: [2e38, 3e38, 1e38]}, 3)
  ]);
});

it('wraps longitude and uses the custom great-circle radius', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkCase(device, createGeographicCase(), [
    getGPUMultimodalAnalogueSearchParameterValues({exclusionRadius: 20}, 1),
    getGPUMultimodalAnalogueSearchParameterValues({}, 1)
  ]);
});

it('uses the default sphere radius in the declared distance units', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUMultimodalAnalogueSearchParameterValues({exclusionRadius: 200}, 1);
  // One degree at the equator is about 111 km, or 111,195 m.
  const [kilometers] = await checkCase(device, createGeographicUnitsCase('kilometers'), [
    parameters
  ]);
  const [meters] = await checkCase(device, createGeographicUnitsCase('meters'), [parameters]);
  expect(kilometers.ids).toEqual([0xffffffff]);
  expect(meters.ids).toEqual([1]);
});

it('regroups a non-power-of-two query batch after radix sorting and retains source-row ties', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkCase(device, createRadixCase(), [
    getGPUMultimodalAnalogueSearchParameterValues({}, 1),
    {
      parameters: getGPUMultimodalAnalogueSearchParameterValues({}, 1),
      queryIds: new Uint32Array([0xffffffff, 256, 0])
    },
    getGPUMultimodalAnalogueSearchParameterValues({exclusionRadius: 1}, 1)
  ]);
});

it('clears completeness for Euclidean underflow risk and ranks by the computed scores', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUMultimodalAnalogueSearchParameterValues({}, 1);
  const input = {
    ...createEuclideanUnderflowCase(),
    // Both queries use row 0 and request top-1. The second exposes row 1's score
    // even when it loses to row 2 in the unrestricted query.
    queryIds: new Uint32Array([0, 0]),
    regionMask: new Uint32Array([1, 1, 1, 1, 0, 1, 0, 0])
  };
  const tinyDistance = (2 ** -80 * 4) / Math.sqrt(3);
  const expectTinyDistance = (distance: number) => {
    expect(Number.isFinite(distance)).toBe(true);
    expect(distance).toBeGreaterThanOrEqual(0);
    if (distance > 0) expect(distance / tinyDistance).toBeCloseTo(1, 6);
  };
  const [, restored] = await checkCase(device, input, [
    {
      parameters,
      checkUncertifiedRanking: result => {
        const isolatedScore = result.distances[1];
        expectTinyDistance(isolatedScore);
        // An exact tie at zero selects row 1. If the device preserves its positive
        // distance, the exact match in row 2 must win.
        expect(result.ids).toEqual(isolatedScore === 0 ? [1, 1] : [2, 1]);
        expect(result.distances[0]).toBe(0);
        expectTinyDistance(result.contributions[1]);
        if (isolatedScore === 0) {
          expectTinyDistance(result.contributions[0]);
        } else {
          expect(result.contributions[0]).toBe(0);
        }
      }
    },
    {parameters, valueChange: {index: 1, value: 2 ** -30}}
  ]);
  expect(restored.ids).toEqual([2, 1]);
  expect(restored.distances[1] / ((2 ** -30 * 4) / Math.sqrt(3))).toBeCloseTo(1, 6);
  expect(restored.complete).toBe(1);
});

it('resolves a float32 score tie in source-row order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUMultimodalAnalogueSearchParameterValues({weights: [1, 2 ** -26]}, 2);
  const [result] = await checkCase(device, createRoundedTieCase(), [parameters]);
  expect(result.ids).toEqual([1]);
  expect(result.distances).toEqual([2]);
});

it('distinguishes a nearly parallel embedding and normalizes an oblique embedding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const [result] = await checkCase(device, createCosinePrecisionCase(), [
    getGPUMultimodalAnalogueSearchParameterValues({}, 1)
  ]);
  expect(result.ids).toEqual([2, 1, 3]);
  expect(result.distances[1] / 2 ** -55).toBeCloseTo(1, 6);
  expect(result.distances[2]).toBeCloseTo(0.4, 6);
});

it('recomputes population statistics and block presence after single-word changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const parameters = getGPUMultimodalAnalogueSearchParameterValues({}, 2);
  const [before, after] = await checkCase(device, createFeatureReplayCase(), [
    parameters,
    {
      parameters,
      valueChange: {index: 7, value: 2},
      blockMaskChange: {index: 2, value: 0}
    }
  ]);
  expect(before.ids).toEqual([1, 2]);
  expectFloatValues(before.contributions, new Float64Array([0, 2 / Math.sqrt(11), 1, 0]), 'before');
  expect(after.ids).toEqual([2, 1]);
  expectFloatValues(after.contributions, new Float64Array([1, 0, NaN, 2]), 'after');
});

it('measures Euclidean distance in more than one standardized column', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkCase(device, createEuclideanCase(), [
    getGPUMultimodalAnalogueSearchParameterValues({}, 1)
  ]);
});

it('normalizes embeddings and population variance when raw differences and squares exceed float32', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await checkCase(
    device,
    {
      values: new Float32Array([3e38, 0, -3e38, 3e38, 0, 3e38, 0, 3e38, 0]),
      blocks: [
        {columnCount: 2, metric: 'cosine'},
        {columnCount: 1, metric: 'euclidean'}
      ],
      queryIds: new Uint32Array([0]),
      resultCapacity: 2
    },
    [getGPUMultimodalAnalogueSearchParameterValues({}, 2)]
  );
});
