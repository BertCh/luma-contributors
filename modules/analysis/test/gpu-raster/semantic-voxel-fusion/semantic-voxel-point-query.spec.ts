// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUSemanticVoxelFusion} from '../../../src/raster-analysis/voxelization/semantic-voxel-fusion/gpu-semantic-voxel-fusion';
import {getGPUSemanticVoxelFusionParameterValues} from '../../../src/raster-analysis/voxelization/semantic-voxel-fusion/semantic-voxel-fusion-parameters';
import {getGPUVolumeVoxelizationParameterValues} from '../../../src/raster-analysis/voxelization/voxelization-parameters';
import {getGPUSplatCameraParameterValues} from '../../../src/splat-analysis/operations/splat-camera';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createPointQueryDenseLattice,
  POINT_QUERY_INITIAL_CELLS,
  POINT_QUERY_LATTICE,
  POINT_QUERY_POSITIONS,
  POINT_QUERY_SOURCE_IDS,
  samplePointQueryLattice
} from './semantic-voxel-point-query-oracle';

const POINT_COUNT = POINT_QUERY_SOURCE_IDS.length;
const QUERY_GUARD_WORD = 0xdeadbeef;
const POISON_WORD = 0xeeeeeeee;
const {dimensions, featureCount} = POINT_QUERY_LATTICE;
const [gridWidth, gridHeight, gridDepth] = dimensions;
const PIXEL_COUNT = gridWidth * gridHeight;
const CELL_COUNT = gridWidth * gridHeight * gridDepth;

type QueryMode = 'points' | 'empty' | 'none';

type TestFrame = {
  depth: Float32Array;
  values: Float32Array;
  mask: Uint32Array;
  occupancy: Uint32Array;
  occupancyComplete: number;
  reset: boolean;
  positions: Float32Array;
  sourceIds: Uint32Array;
};

function createFixture(
  device: Device,
  queryMode: QueryMode,
  onTestFinished: (cleanup: () => void) => void
) {
  const resources: {destroy(): void}[] = [];
  onTestFinished(() => {
    for (const resource of resources.splice(0).reverse()) resource.destroy();
  });
  const graph = new GPUCommandGraph(device);
  const allocate = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, id, buffer, format, length)};
  };
  const allocateQuery = <Format extends 'float32' | 'float32x3' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const wordsPerRow = format === 'float32x3' ? 3 : 1;
    const words = length === 0 ? wordsPerRow : length * wordsPerRow + 2;
    const buffer = createOutputBuffer(device, words);
    resources.push(buffer);
    buffer.write(new Uint32Array(words).fill(QUERY_GUARD_WORD));
    const handle = graph.importBuffer(
      {id, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      buffer,
      view: graph.createDataView(handle, {
        format,
        length,
        byteOffset: length === 0 ? buffer.byteLength : 4
      })
    };
  };
  const placement = allocate('placement', 'float32', 4);
  placement.buffer.write(getGPUVolumeVoxelizationParameterValues(POINT_QUERY_LATTICE));
  const camera = allocate('camera', 'float32', 24);
  camera.buffer.write(
    getGPUSplatCameraParameterValues({
      kind: 'orthographic',
      // Hit centres are (0.5 * column - 0.75, 0.5 * row - 0.25, depth).
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0.5, 0, 1],
      principalPoint: [0, 0],
      pixelSize: [0.5, 0.5],
      near: 0,
      far: 3
    })
  );
  const settings = allocate('settings', 'float32', 1);
  const depth = allocate('depth', 'float32', PIXEL_COUNT);
  const values = allocate('features', 'float32', PIXEL_COUNT * featureCount);
  const mask = allocate('mask', 'uint32', PIXEL_COUNT);
  const occupancy = allocate('occupancy', 'uint32', 2);
  const occupancyComplete = allocate('occupancy-complete', 'uint32', 1);
  const mean = allocate('mean', 'float32', CELL_COUNT * featureCount);
  const weightSum = allocate('weight-sum', 'float32', CELL_COUNT);
  const validity = allocate('voxel-validity', 'uint32', CELL_COUNT);
  const invalidCount = allocate('invalid-count', 'uint32', 1);
  const inputIncomplete = allocate('input-incomplete', 'uint32', 1);
  const approximation = allocate('approximation', 'uint32', 1);
  const complete = allocate('complete', 'uint32', 1);
  const queryCount = queryMode === 'points' ? POINT_COUNT : 0;
  const positions = allocateQuery('point-positions', 'float32x3', queryCount);
  const sourceIds = allocateQuery('point-source-ids', 'uint32', queryCount);
  const attributes = allocateQuery('point-attributes', 'float32', queryCount * featureCount);
  const resultIds = allocateQuery('result-source-ids', 'uint32', queryCount);
  const pointValidity = allocateQuery('point-validity', 'uint32', queryCount);

  graph.add(
    new GPUSemanticVoxelFusion({
      grid: {dimensions, parameters: placement.view},
      imageGrid: {width: gridWidth, height: gridHeight},
      cameraKind: 'orthographic',
      splatCameraParameters: camera.view,
      depth: {id: 'camera-z', format: 'float32', storage: {kind: 'buffer', values: depth.view}},
      featureCount,
      values: values.view,
      mask: mask.view,
      occupancy: occupancy.view,
      occupancyComplete: occupancyComplete.view,
      parameters: settings.view,
      pointQuery:
        queryMode !== 'none'
          ? {
              positions: positions.view,
              sourceIds: sourceIds.view,
              output: {
                attributes: attributes.view,
                sourceIds: resultIds.view,
                validity: pointValidity.view
              }
            }
          : undefined,
      output: {
        mean: mean.view,
        weightSum: weightSum.view,
        validity: validity.view,
        status: {
          invalidCount: invalidCount.view,
          inputIncomplete: inputIncomplete.view,
          approximation: approximation.view,
          complete: complete.view
        }
      }
    })
  );
  const compiled = graph.compile();
  resources.push(compiled);
  return {
    submit(frame: TestFrame) {
      depth.buffer.write(frame.depth);
      values.buffer.write(frame.values);
      mask.buffer.write(frame.mask);
      occupancy.buffer.write(frame.occupancy);
      occupancyComplete.buffer.write(Uint32Array.of(frame.occupancyComplete));
      settings.buffer.write(getGPUSemanticVoxelFusionParameterValues({reset: frame.reset}));
      if (queryCount > 0) {
        positions.buffer.write(frame.positions, positions.view.byteOffset);
        sourceIds.buffer.write(frame.sourceIds, sourceIds.view.byteOffset);
      }
      submitGraph(device, compiled, undefined);
    },
    poisonQueryOutputs() {
      for (const {buffer, view} of [attributes, resultIds, pointValidity]) {
        buffer.write(new Uint32Array(view.length).fill(POISON_WORD), view.byteOffset);
      }
    },
    async readFusion() {
      const [
        means,
        weights,
        validityWords,
        occupancyWords,
        invalid,
        incomplete,
        approximate,
        completed
      ] = await Promise.all([
        readUint32(mean.buffer),
        readUint32(weightSum.buffer),
        readUint32(validity.buffer),
        readUint32(occupancy.buffer),
        readUint32(invalidCount.buffer),
        readUint32(inputIncomplete.buffer),
        readUint32(approximation.buffer),
        readUint32(complete.buffer)
      ]);
      return {
        meanWords: means,
        weightWords: weights,
        validity: validityWords,
        occupancy: occupancyWords,
        status: [invalid[0], incomplete[0], approximate[0], completed[0]]
      };
    },
    async readQuery() {
      const [attributeWords, idWords, validityWords] = await Promise.all([
        readUint32(attributes.buffer),
        readUint32(resultIds.buffer),
        readUint32(pointValidity.buffer)
      ]);
      return {attributes: attributeWords, sourceIds: idWords, validity: validityWords};
    }
  };
}

function addQueryGuards(words: number[]): number[] {
  return [QUERY_GUARD_WORD, ...words, QUERY_GUARD_WORD];
}

const NEW_HIGH_VOXEL_ATTRIBUTES = [4, -2, 0.75, -5, 16] as const;

function createInitialFrame(): TestFrame {
  const values = new Float32Array(PIXEL_COUNT * featureCount);
  values.set(POINT_QUERY_INITIAL_CELLS[0][1]);
  values.set(POINT_QUERY_INITIAL_CELLS[1][1], featureCount);
  values.set(POINT_QUERY_INITIAL_CELLS[2][1], 3 * featureCount);
  values.set(NEW_HIGH_VOXEL_ATTRIBUTES, 10 * featureCount);
  values.set(POINT_QUERY_INITIAL_CELLS[3][1], 11 * featureCount);
  return {
    depth: Float32Array.of(0.25, 0.25, 0.25, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 1.25, 1.25, 1.25),
    values,
    mask: Uint32Array.of(1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1),
    occupancy: Uint32Array.of(0xffffffff, 0x80000008),
    occupancyComplete: 1,
    reset: true,
    positions: POINT_QUERY_POSITIONS,
    sourceIds: POINT_QUERY_SOURCE_IDS
  };
}

it('samples the post-fusion voxel state in row order and leaves all dense words bit-identical', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = createInitialFrame();
  const reversedPositions = new Float32Array(initial.positions.length);
  for (let row = 0; row < POINT_COUNT; row++) {
    const start = 3 * (POINT_COUNT - 1 - row);
    reversedPositions.set(initial.positions.subarray(start, start + 3), row * 3);
  }
  const partial: TestFrame = {
    ...initial,
    depth: initial.depth.slice(),
    values: initial.values.slice(),
    // Updating voxel 0 and newly admitting voxel 34. Pixel 2 contributes an invalid depth.
    mask: Uint32Array.of(1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0),
    occupancy: Uint32Array.of(0xfffffffd, 0x8000000c),
    reset: false,
    positions: reversedPositions,
    sourceIds: initial.sourceIds.slice().reverse()
  };
  partial.depth[2] = NaN;
  partial.values[2] = 8;
  const updatedCells = [
    [0, [-0, 2 ** -149, 2, 8, -2]],
    ...POINT_QUERY_INITIAL_CELLS.slice(1),
    [34, NEW_HIGH_VOXEL_ATTRIBUTES]
  ] as const;
  const noObservations = {...partial, mask: new Uint32Array(PIXEL_COUNT)};
  const replay = [
    {frame: initial, cells: POINT_QUERY_INITIAL_CELLS, ready: true, status: [0, 0, 0, 1]},
    {frame: partial, cells: updatedCells, ready: true, status: [1, 0, 0, 0]},
    {
      // Bit 3 is still set in word zero. Voxel 35 must read its cleared bit from word one.
      frame: {...noObservations, occupancy: Uint32Array.of(0xfffffffd, 0x80000004)},
      cells: updatedCells,
      ready: true,
      status: [0, 0, 0, 1]
    },
    {frame: noObservations, cells: updatedCells, ready: true, status: [0, 0, 0, 1]},
    {
      frame: {...partial, reset: true, occupancyComplete: 0, sourceIds: initial.sourceIds},
      cells: updatedCells,
      ready: false,
      status: [0, 1, 0, 0]
    },
    {
      frame: {...initial, mask: new Uint32Array(PIXEL_COUNT)},
      cells: [],
      ready: true,
      status: [0, 0, 0, 1],
      poisonQuery: true
    }
  ];

  const queried = createFixture(device, 'points', onTestFinished);
  const baseline = createFixture(device, 'none', onTestFinished);
  for (const {frame, cells, ready, status, poisonQuery} of replay) {
    if (poisonQuery) queried.poisonQueryOutputs();
    queried.submit(frame);
    baseline.submit(frame);
    const lattice = createPointQueryDenseLattice(cells);
    const expected = samplePointQueryLattice(
      frame.positions,
      frame.sourceIds,
      lattice,
      frame.occupancy,
      ready
    );
    const [actual, baselineFusion, queriedFusion] = await Promise.all([
      queried.readQuery(),
      baseline.readFusion(),
      queried.readFusion()
    ]);
    expect(actual.attributes).toEqual(addQueryGuards(expected.attributes));
    expect(actual.sourceIds).toEqual(addQueryGuards(expected.sourceIds));
    expect(actual.validity).toEqual(addQueryGuards(expected.validity));
    expect(queriedFusion).toEqual(baselineFusion);
    expect(queriedFusion.meanWords).toEqual(Array.from(lattice.meanWords));
    expect(queriedFusion.validity).toEqual(Array.from(lattice.validity));
    expect(queriedFusion.occupancy).toEqual(Array.from(frame.occupancy));
    expect(queriedFusion.status).toEqual(status);
  }
});

it('fuses dense state with empty point views at the ends of their buffers', async ({
  onTestFinished
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 'empty', onTestFinished);
  fixture.submit(createInitialFrame());
  const lattice = createPointQueryDenseLattice(POINT_QUERY_INITIAL_CELLS);
  const [dense, query] = await Promise.all([fixture.readFusion(), fixture.readQuery()]);
  expect(dense.meanWords).toEqual(Array.from(lattice.meanWords));
  expect(dense.weightWords).toEqual(
    Array.from(lattice.validity, supported => (supported ? 0x3f800000 : 0))
  );
  expect(dense.validity).toEqual(Array.from(lattice.validity));
  expect(dense.status).toEqual([0, 0, 0, 1]);
  expect(query).toEqual({
    attributes: [QUERY_GUARD_WORD],
    sourceIds: [QUERY_GUARD_WORD],
    validity: [QUERY_GUARD_WORD]
  });
});

it('releases a compiled fixture and the next fixture’s buffers after a compilation failure', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cleanup: (() => void)[] = [];
  const registerCleanup = (dispose: () => void) => {
    cleanup.push(dispose);
  };
  const disposeFixtures = () => {
    for (const dispose of cleanup.splice(0).reverse()) dispose();
  };
  const destroyGraph = vi.spyOn(CompiledGPUCommandGraph.prototype, 'destroy');
  try {
    createFixture(device, 'none', registerCleanup);
    const createBuffer = device.createBuffer.bind(device);
    const destroyCallCounts: (() => number)[] = [];
    const allocations = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
      const buffer = createBuffer(props);
      const destroy = vi.spyOn(buffer, 'destroy');
      destroyCallCounts.push(() => destroy.mock.calls.length);
      return buffer;
    });
    const compilation = vi
      .spyOn(GPUCommandGraph.prototype, 'compile')
      .mockImplementationOnce(() => {
        throw new Error('forced semantic voxel fixture compilation failure');
      });
    try {
      expect(() => createFixture(device, 'empty', registerCleanup)).toThrow(
        'forced semantic voxel fixture compilation failure'
      );
      disposeFixtures();
      expect(destroyGraph).toHaveBeenCalledTimes(1);
      expect(destroyCallCounts.length).toBeGreaterThan(0);
      expect(destroyCallCounts.every(count => count() === 1)).toBe(true);
    } finally {
      compilation.mockRestore();
      allocations.mockRestore();
    }
  } finally {
    disposeFixtures();
    destroyGraph.mockRestore();
  }
});
