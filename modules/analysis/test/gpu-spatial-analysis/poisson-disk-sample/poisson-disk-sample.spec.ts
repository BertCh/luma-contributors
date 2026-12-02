// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {createGPULocalSpatialFrame} from '../../../src/analysis-core/contracts/spatial-frame';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUPoissonDiskSample,
  type GPUPoissonDiskSampleProps
} from '../../../src/gpu-spatial-analysis/poisson-disk-sample/gpu-poisson-disk-sample';
import {
  getGPUPoissonDiskSampleParameterValues,
  getGPUPoissonDiskSampleRasterParameterValues,
  POISSON_RASTER_PARAMETER_LENGTH,
  POISSON_SEED_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/poisson-disk-sample/poisson-disk-sample-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {GPUPoissonDiskSampleOperation} from '../../../src/gpu-spatial-analysis/poisson-disk-sample/gpu-poisson-disk-sample-operation';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  countUnresolvedRectangleCells,
  DOCUMENTED_COVERAGE_FACTOR,
  getEnabledRectangles,
  getSquareLatticeControl,
  measureDirectionalPairMoment,
  throwReferenceDarts,
  measurePoissonDiskSample,
  type Rectangle
} from './poisson-disk-sample-oracle';
import {makePoissonTestOutput} from './poisson-disk-sample-test-utils';

const UNSIGNED_SENTINEL = 0xa5a5a5a5;
const FLOAT_SENTINEL = -37;
const PADDING_WORDS = 2;
type RasterFixture = {
  grid: Extract<GPUPoissonDiskSampleProps['domain'], {kind: 'raster'}>['grid'];
  mask: Uint32Array;
  validity: Uint32Array;
  noDataValue: number;
};

function createFixture(
  device: Device,
  options: {
    domain: Rectangle | RasterFixture;
    capacity: number;
    seed: number;
    maximumIterations?: number;
    attemptsPerRound?: number;
    radius?: number;
    residentRaster?: boolean;
    spatialContext?: GPUPoissonDiskSampleProps['spatialContext'];
  }
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputBuffers = new Map<string, Buffer>();
  const output = makePoissonTestOutput(options.capacity, (name, format, length) => {
    const words = length * (format === 'uint32' ? 1 : 2) + 2 * PADDING_WORDS;
    const buffer = createOutputBuffer(device, words);
    buffer.write(
      format === 'uint32'
        ? new Uint32Array(words).fill(UNSIGNED_SENTINEL)
        : new Float32Array(words).fill(FLOAT_SENTINEL)
    );
    outputBuffers.set(name, buffer);
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, name, buffer, format);
    return graph.createDataView(backing.buffer, {format, byteOffset: 4 * PADDING_WORDS, length});
  });
  const seed = new GPUParameterBuffer(device, {
    id: 'dart-seed',
    format: 'uint32',
    length: POISSON_SEED_PARAMETER_LENGTH,
    values: getGPUPoissonDiskSampleParameterValues(options.seed)
  });
  const radius = options.radius ?? 1;
  let rasterParameters: GPUParameterBuffer<'float32'> | undefined;
  let templateGrid: GPURasterMetadata | undefined;
  let maskBuffer: Buffer | undefined;
  let validityBuffer: Buffer | undefined;
  let domain: GPUPoissonDiskSampleProps['domain'];
  if ('grid' in options.domain) {
    const {grid, mask, validity, noDataValue} = options.domain;
    if (options.residentRaster) {
      templateGrid = grid;
      rasterParameters = new GPUParameterBuffer(device, {
        id: 'raster-parameters',
        format: 'float32',
        length: POISSON_RASTER_PARAMETER_LENGTH,
        values: getGPUPoissonDiskSampleRasterParameterValues(grid, radius)
      });
    }
    maskBuffer = createInputBuffer(device, mask);
    validityBuffer = createInputBuffer(device, validity);
    buffers.push(maskBuffer, validityBuffer);
    domain = {
      kind: 'raster',
      grid,
      mask: {
        id: 'eligibility',
        format: 'uint32',
        storage: {kind: 'buffer', values: importGraphBuffer(graph, 'mask', maskBuffer, 'uint32')},
        validity: importGraphBuffer(graph, 'validity', validityBuffer, 'uint32'),
        noDataValue
      }
    };
  } else {
    domain = {kind: 'rectangle', bounds: options.domain};
  }

  try {
    graph.add(
      new GPUPoissonDiskSample({
        domain,
        spatialContext: options.spatialContext,
        radius,
        seed: 0xffffffff,
        parameters: seed.importToGraph(graph),
        rasterParameters: rasterParameters?.importToGraph(graph),
        maximumIterations: options.maximumIterations,
        attemptsPerRound: options.attemptsPerRound,
        output
      })
    );
    const compiled = graph.compile();
    return {
      writeSeed: (value: number) => seed.write(getGPUPoissonDiskSampleParameterValues(value)),
      writeMask: (values: Uint32Array) => maskBuffer?.write(values),
      writeRasterGrid: (grid: GPURasterMetadata) =>
        rasterParameters?.write(
          getGPUPoissonDiskSampleRasterParameterValues(grid, radius, templateGrid)
        ),
      writeRasterWords: (values: Float32Array) => rasterParameters?.write(values),
      async run() {
        submitGraph(device, compiled);
        const fields = await Promise.all(
          Array.from(outputBuffers, async ([name, buffer]) => {
            const positions = name === 'positions';
            const sentinel = positions ? FLOAT_SENTINEL : UNSIGNED_SENTINEL;
            const words = await (positions ? readFloat32(buffer) : readUint32(buffer));
            expect(words.slice(0, PADDING_WORDS)).toEqual([sentinel, sentinel]);
            expect(words.slice(-PADDING_WORDS)).toEqual([sentinel, sentinel]);
            return [name, words.slice(PADDING_WORDS, -PADDING_WORDS)] as const;
          })
        );
        const raw = Object.fromEntries(fields);
        const count = raw['count'][0];
        return {
          ids: raw['ids'].slice(0, count),
          positions: raw['positions'].slice(0, 2 * count),
          idsTail: raw['ids'].slice(count),
          positionsTail: raw['positions'].slice(2 * count),
          status: {
            count,
            requiredCount: raw['requiredCount'][0],
            overflow: raw['overflow'][0],
            complete: raw['complete'][0],
            unresolvedCount: raw['unresolvedCount'][0],
            iterationCount: raw['iterationCount'][0],
            converged: raw['converged'][0],
            iterationLimitReached: raw['iterationLimitReached'][0],
            approximation: raw['approximation'][0]
          }
        };
      },
      destroy() {
        compiled.destroy();
        seed.destroy();
        rasterParameters?.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    seed.destroy();
    rasterParameters?.destroy();
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function expectCovered(positions: readonly number[], rectangles: readonly Rectangle[], radius = 1) {
  const measured = measurePoissonDiskSample(positions, rectangles);
  expect(measured.allInDomain).toBe(true);
  expect(measured.minimumDistance).toBeGreaterThanOrEqual(radius);
  expect(measured.maximumDistance).toBeLessThanOrEqual(DOCUMENTED_COVERAGE_FACTOR * radius);
}

it('separates and covers a multi-phase rectangle and replays resident seeds deterministically', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bounds: Rectangle = [1, -2, 7, 2];
  const fixture = createFixture(device, {domain: bounds, capacity: 64, seed: 79});
  try {
    const first = await fixture.run();
    expect(first.status).toMatchObject({
      complete: 1,
      overflow: 0,
      converged: 1,
      iterationLimitReached: 0,
      unresolvedCount: 0,
      approximation: 1,
      requiredCount: first.status.count
    });
    expect(first.status.iterationCount).toBeGreaterThanOrEqual(1);
    expect(first.status.iterationCount).toBeLessThanOrEqual(16);
    expect(first.status.count).toBeGreaterThan(5);
    expect(first.status.count).toBeLessThanOrEqual(54);
    expect(
      first.ids.every((id, index) => id < 54 && (index === 0 || id > first.ids[index - 1]))
    ).toBe(true);
    expect(first.idsTail.every(value => value === UNSIGNED_SENTINEL)).toBe(true);
    expect(first.positionsTail.every(value => value === FLOAT_SENTINEL)).toBe(true);
    expectCovered(first.positions, [bounds]);
    expect(await fixture.run()).toEqual(first);
    fixture.writeSeed(80);
    const different = await fixture.run();
    expect(different.status.complete).toBe(1);
    expect(different.positions).not.toEqual(first.positions);
    expectCovered(different.positions, [bounds]);
    fixture.writeSeed(79);
    const restored = await fixture.run();
    expect(restored.status).toEqual(first.status);
    expect(restored.positions).toEqual(first.positions);
    expect(restored.ids).toEqual(first.ids);
  } finally {
    fixture.destroy();
  }
});

it('respects reversed raster axes, mask gaps, no-data and validity, and resets an empty replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: RasterFixture['grid'] = {
    width: 7,
    height: 4,
    affine: [-0.625, 0, 10, 0, -0.625, 4],
    pixelInterpretation: 'area'
  };
  const mask = new Uint32Array(28);
  mask.set([1, 0, 9, 1, 2, 0, 8]);
  mask[22] = 3;
  const validity = new Uint32Array(28).fill(2);
  validity[4] = 0;
  const fixture = createFixture(device, {
    domain: {grid, mask, validity, noDataValue: 9},
    capacity: 8,
    seed: 1
  });
  try {
    const full = await fixture.run();
    expect(full.ids).toEqual([0, 3, 6, 22]);
    expect(full.status).toEqual({
      count: 4,
      requiredCount: 4,
      overflow: 0,
      complete: 1,
      unresolvedCount: 0,
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      approximation: 1
    });
    expectCovered(full.positions, getEnabledRectangles(grid.width, grid.affine, mask, validity, 9));
    fixture.writeMask(new Uint32Array(28));
    expect((await fixture.run()).status).toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      complete: 1,
      unresolvedCount: 0,
      iterationCount: 0,
      converged: 1,
      iterationLimitReached: 0,
      approximation: 1
    });
    fixture.writeMask(mask);
    expect(await fixture.run()).toEqual(full);
  } finally {
    fixture.destroy();
  }
});

it('reports exhausted work and zero-capacity overflow as different outcomes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const skipped = createFixture(device, {
    domain: [0, 0, 1, 1],
    capacity: 4,
    seed: 17,
    maximumIterations: 0
  });
  try {
    expect((await skipped.run()).status).toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      complete: 0,
      unresolvedCount: 4,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      approximation: 1
    });
  } finally {
    skipped.destroy();
  }
  const truncated = createFixture(device, {domain: [0, 0, 0.5, 0.5], capacity: 0, seed: 17});
  try {
    expect((await truncated.run()).status).toEqual({
      count: 0,
      requiredCount: 1,
      overflow: 1,
      complete: 0,
      unresolvedCount: 0,
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      approximation: 1
    });
  } finally {
    truncated.destroy();
  }
});

it('subdivides large raster pixels and publishes the same prefix when capacity is reduced', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: RasterFixture['grid'] = {
    width: 2,
    height: 1,
    affine: [2, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const mask = Uint32Array.of(0, 1);
  const validity = Uint32Array.of(1, 1);
  const domain = {grid, mask, validity, noDataValue: 0};
  const fullFixture = createFixture(device, {domain, capacity: 8, seed: 35});
  const narrowFixture = createFixture(device, {domain, capacity: 1, seed: 35});
  try {
    const full = await fullFixture.run();
    expect(full.status.complete).toBe(1);
    expect(full.status.count).toBeGreaterThan(1);
    expect(full.ids.every(id => id < 12 && id % 6 >= 3)).toBe(true);
    expectCovered(full.positions, [[2, 0, 4, 1]]);
    const truncated = await narrowFixture.run();
    expect(truncated.status).toEqual({...full.status, count: 1, overflow: 1, complete: 0});
    expect(truncated.ids).toEqual(full.ids.slice(0, 1));
    expect(truncated.positions).toEqual(full.positions.slice(0, 2));
  } finally {
    narrowFixture.destroy();
    fullFixture.destroy();
  }
});

it('keeps the seed-98 dart inside its original enabled raster pixel after affine rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 8001,
    height: 1,
    affine: [0.500000029, 0, -4000, 0, 0.5, 0],
    pixelInterpretation: 'area'
  };
  const mask = new Uint32Array(grid.width);
  mask[8000] = 1;
  const domain = {grid, mask, validity: new Uint32Array(grid.width).fill(1), noDataValue: 0};
  for (const residentRaster of [false, true]) {
    // Seed 98 puts the old first x dart near 0.0001103 in the disabled column 7999.
    const fixture = createFixture(device, {
      domain,
      residentRaster,
      maximumIterations: 1,
      capacity: 1,
      seed: 98
    });
    try {
      const result = await fixture.run();
      expect(result.ids).toEqual([8000]);
      expect(result.status.complete).toBe(1);
      const [horizontal, vertical] = result.positions;
      expect(Math.floor((horizontal - grid.affine[2]) / grid.affine[0])).toBe(8000);
      expect(Math.floor((vertical - grid.affine[5]) / grid.affine[4])).toBe(0);
      expectCovered(result.positions, getEnabledRectangles(grid.width, grid.affine, mask));
    } finally {
      fixture.destroy();
    }
  }
});

it('compacts live cells across scan blocks and replays a resident non-unit raster affine', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 300,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area',
    coordinateReferenceSystem: {authority: 'EPSG:3857'}
  };
  const mask = new Uint32Array(grid.width);
  const expected = [2, 10, 255, 259, 299];
  for (const cell of expected) mask[cell] = 1;
  const domain = {grid, mask, validity: new Uint32Array(grid.width).fill(1), noDataValue: 0};
  const fixture = createFixture(device, {
    domain,
    radius: 2,
    residentRaster: true,
    maximumIterations: 2,
    capacity: 8,
    seed: 35
  });
  try {
    const result = await fixture.run();
    expect(result.ids).toEqual(expected);
    expect(result.status).toEqual({
      count: 5,
      requiredCount: 5,
      overflow: 0,
      complete: 1,
      unresolvedCount: 0,
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      approximation: 1
    });
    expectCovered(result.positions, getEnabledRectangles(grid.width, grid.affine, mask), 2);
    const translated: GPURasterMetadata = {...grid, affine: [1.1, 0, 20, 0, -1, -3]};
    fixture.writeRasterGrid(translated);
    const replay = await fixture.run();
    expect(replay.status).toEqual(result.status);
    expect(replay.ids).toEqual(expected);
    expect(replay.positions).not.toEqual(result.positions);
    expectCovered(replay.positions, getEnabledRectangles(grid.width, translated.affine, mask), 2);
    const upperBlock = new Uint32Array(grid.width);
    upperBlock[259] = 1;
    upperBlock[299] = 1;
    fixture.writeMask(upperBlock);
    const upperOnly = await fixture.run();
    expect(upperOnly.ids).toEqual([259, 299]);
    expect(upperOnly.status).toEqual({...result.status, count: 2, requiredCount: 2});
    fixture.writeRasterWords(Float32Array.of(0, 0, 0, 1, 0, 1));
    const invalid = await fixture.run();
    expect(invalid.status).toMatchObject({count: 0, complete: 0, converged: 0, iterationCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('rejects nonfinite words throughout a resident raster packet and recovers on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 1,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const fixture = createFixture(device, {
    domain: {grid, mask: Uint32Array.of(1), validity: Uint32Array.of(1), noDataValue: 0},
    radius: 2,
    residentRaster: true,
    capacity: 1,
    seed: 35
  });
  try {
    const valid = await fixture.run();
    expect(valid.status).toMatchObject({count: 1, complete: 1, converged: 1, iterationCount: 1});
    const invalidWords = [0x7fc00000, 0x7f800000, 0xff800000, 0x7fc00000, 0x7f800000, 0xff800000];
    for (const [wordIndex, invalidWord] of invalidWords.entries()) {
      const packet = getGPUPoissonDiskSampleRasterParameterValues(grid, 2);
      new Uint32Array(packet.buffer)[wordIndex] = invalidWord;
      fixture.writeRasterWords(packet);
      const invalid = await fixture.run();
      expect(invalid.status, `invalid packet word ${wordIndex}`).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        complete: 0,
        unresolvedCount: 0,
        iterationCount: 0,
        converged: 0,
        iterationLimitReached: 0,
        approximation: 1
      });
    }
    fixture.writeRasterGrid(grid);
    expect(await fixture.run()).toEqual(valid);
  } finally {
    fixture.destroy();
  }
});

it('publishes separated points and exact unresolved cells in a local Lambert equal-area plane', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const bounds: Rectangle = [0, 0, 12, 8];
  const fixture = createFixture(device, {
    domain: bounds,
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      units: 'meters',
      frame: createGPULocalSpatialFrame({kind: 'lambert-equal-area', origin: [-122, 37]})
    },
    radius: 2,
    maximumIterations: 1,
    attemptsPerRound: 1,
    capacity: 54,
    seed: 3
  });
  try {
    const result = await fixture.run();
    const uncovered = countUnresolvedRectangleCells(result.positions, bounds, [9, 6], 2);
    expect(uncovered).toBe(5);
    expect(result.status.count).toBeGreaterThan(0);
    expect(result.status).toMatchObject({
      requiredCount: result.status.count,
      complete: 0,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1,
      unresolvedCount: uncovered,
      overflow: 0
    });
    expect(
      measurePoissonDiskSample(result.positions, [bounds]).minimumDistance
    ).toBeGreaterThanOrEqual(2);
  } finally {
    fixture.destroy();
  }
});

it('keeps near-pair angular anisotropy below a regular-grid control across four seeds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const size = 14;
  const seeds = [11, 29, 47, 81];
  const fixture = createFixture(device, {
    domain: [0, 0, size, size],
    capacity: 512,
    seed: seeds[0]
  });
  try {
    for (const angle of [0, Math.PI / 8]) {
      expect(measureDirectionalPairMoment(getSquareLatticeControl(12, angle), 1)).toBeGreaterThan(
        0.99
      );
    }
    for (const seed of seeds) {
      fixture.writeSeed(seed);
      const result = await fixture.run();
      expect(result.status.complete).toBe(1);
      const referenceMoment = measureDirectionalPairMoment(throwReferenceDarts(seed, size, 1), 1);
      expect(referenceMoment, `seed ${seed}`).toBeLessThan(0.25);
      expect(measureDirectionalPairMoment(result.positions, 1), `seed ${seed}`).toBeLessThan(
        referenceMoment + 0.25
      );
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  0, 2
])('resolves named GPUGraph values with an iteration budget of %i', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 4,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const status = {
    count: 'count',
    requiredCount: 'required',
    overflow: 'overflow',
    complete: 'complete',
    unresolvedCount: 'unresolved',
    iterationCount: 'rounds',
    converged: 'converged',
    iterationLimitReached: 'limited',
    approximation: 'approximate'
  };
  const operation = new GPUPoissonDiskSampleOperation({
    domain: {kind: 'raster', grid, mask: {values: 'enabled', validity: 'validity', noDataValue: 9}},
    radius: 2,
    parameters: 'seed',
    rasterParameters: 'affine',
    maximumIterations,
    capacity: 4,
    output: {positions: 'points', ids: 'ids', status}
  });
  const translated: GPURasterMetadata = {...grid, affine: [1, 0, 20, 0, 1, -4]};
  const result = await runOperationGraph(device, {
    operations: [operation],
    inputs: {
      enabled: {format: 'uint32', values: Uint32Array.of(1, 2, 9, 1)},
      validity: {format: 'uint32', values: Uint32Array.of(1, 0, 1, 1)},
      seed: {format: 'uint32', values: Uint32Array.of(98)},
      affine: {
        format: 'float32',
        values: getGPUPoissonDiskSampleRasterParameterValues(translated, 2, grid)
      }
    },
    outputs: ['points', 'ids', ...Object.values(status)]
  });
  const statusWords = Object.values(status).map(name => result[name][0]);
  if (maximumIterations === 0) {
    expect(statusWords).toEqual([0, 0, 0, 0, 2, 0, 0, 1, 1]);
  } else {
    expect(statusWords).toEqual([2, 2, 0, 1, 0, 1, 1, 0, 1]);
    expect(Array.from(result['ids'].slice(0, 2))).toEqual([0, 3]);
    expectCovered(
      Array.from(result['points'].slice(0, 4)),
      [
        [20, -4, 21, -3],
        [23, -4, 24, -3]
      ],
      2
    );
  }
});
