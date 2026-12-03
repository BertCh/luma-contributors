// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUPointCloudNeighborhoodsParameterValues,
  GPUPointCloudNeighborhoods
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-neighborhoods';
import {getGPUPointCloudGridParameterValues} from '../../../src/pointcloud-analysis/operations/pointcloud-grid-parameters';
import {
  GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE,
  GPUPointCloudVoxelMerge
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-voxel-merge';
import {GPUPointCloudVoxelCentroids} from '../../../src/pointcloud-analysis/voxel-centroids/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {
  referenceNeighborhoods,
  referenceVoxelCentroids,
  VOXEL_FIXTURE_GRID_SIZE,
  VOXEL_FIXTURE_MASK,
  VOXEL_FIXTURE_PARAMETERS,
  VOXEL_FIXTURE_POSITIONS
} from './pointcloud-capabilities-oracle';

function expectCentroids(actual: number[], expected: number[], absoluteTolerance = 1e-6) {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((value, word) => {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[word])).toBeLessThanOrEqual(absoluteTolerance);
  });
}

it('voxel centroids respect half-open edges, retain minimum rows, and clear invalid or masked replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positionValues = VOXEL_FIXTURE_POSITIONS;
    const parameters = fixture.view('float32', VOXEL_FIXTURE_PARAMETERS, 16);
    const positions = fixture.view('float32x3', positionValues, 16);
    const mask = fixture.view('uint32', VOXEL_FIXTURE_MASK, 16);
    const counts = fixture.view('uint32', new Uint32Array(12).fill(99), 16);
    const centroids = fixture.view('float32x3', new Float32Array(36).fill(-999), 16);
    const representatives = fixture.view('uint32', new Uint32Array(12).fill(99), 16);
    const complete = fixture.view('uint32', Uint32Array.of(99), 16);
    fixture.graph.add(
      new GPUPointCloudVoxelCentroids({
        positions: positions.view,
        parameters: parameters.view,
        mask: mask.view,
        gridSize: VOXEL_FIXTURE_GRID_SIZE,
        output: {
          counts: counts.view,
          centroids: centroids.view,
          representatives: representatives.view,
          status: {complete: complete.view}
        }
      })
    );
    const emptyMask = new Uint32Array(15);
    const translatedParameters = VOXEL_FIXTURE_PARAMETERS.slice();
    translatedParameters[0] += 2 ** 18;
    const translatedPositions = positionValues.map((value, word) =>
      word % 3 === 0 ? value + 2 ** 18 : value
    );
    const frames = [
      {
        points: positionValues,
        grid: VOXEL_FIXTURE_PARAMETERS,
        mask: VOXEL_FIXTURE_MASK,
        tolerance: 1e-6
      },
      {
        points: translatedPositions,
        grid: translatedParameters,
        mask: VOXEL_FIXTURE_MASK,
        tolerance: 0.03125
      },
      {points: positionValues, grid: VOXEL_FIXTURE_PARAMETERS, mask: emptyMask, tolerance: 0},
      {
        points: positionValues,
        grid: VOXEL_FIXTURE_PARAMETERS,
        mask: VOXEL_FIXTURE_MASK,
        tolerance: 1e-6
      },
      {
        points: positionValues,
        grid: Float32Array.of(0, 0, NaN, 2),
        mask: VOXEL_FIXTURE_MASK,
        tolerance: 0
      }
    ];
    for (const frame of frames) {
      positions.buffer.write(frame.points, 16);
      parameters.buffer.write(frame.grid, 16);
      mask.buffer.write(frame.mask, 16);
      await fixture.run();
      const expected = referenceVoxelCentroids(
        frame.points,
        VOXEL_FIXTURE_GRID_SIZE,
        frame.grid,
        frame.mask
      );
      expect(await readIntegers(counts.buffer, 16)).toEqual(expected.counts);
      expect(await readIntegers(representatives.buffer, 16)).toEqual(expected.representatives);
      expect(await readIntegers(complete.buffer, 16)).toEqual([expected.complete]);
      expectCentroids(await readFloats(centroids.buffer, 16), expected.centroids, frame.tolerance);
    }
  } finally {
    fixture.destroy();
  }
});

it('voxel merge propagates one incomplete part on replay and clears the flag when it recovers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const makeOutput = () => ({
      counts: fixture.view('uint32', new Uint32Array(12)),
      centroids: fixture.view('float32x3', new Float32Array(36)),
      representatives: fixture.view('uint32', new Uint32Array(12))
    });
    const outputViews = (output: ReturnType<typeof makeOutput>) => ({
      counts: output.counts.view,
      centroids: output.centroids.view,
      representatives: output.representatives.view
    });
    const parts = [
      [0, 7],
      [7, 15]
    ].map(([begin, end]) => {
      const parameters = fixture.view('float32', VOXEL_FIXTURE_PARAMETERS);
      const positions = fixture.view(
        'float32x3',
        VOXEL_FIXTURE_POSITIONS.slice(begin * 3, end * 3)
      );
      const mask = fixture.view('uint32', VOXEL_FIXTURE_MASK.slice(begin, end));
      const complete = fixture.view('uint32', Uint32Array.of(0));
      const output = {...outputViews(makeOutput()), status: {complete: complete.view}};
      fixture.graph.add(
        new GPUPointCloudVoxelCentroids({
          id: `voxel-part-${begin}`,
          positions: positions.view,
          mask: mask.view,
          parameters: parameters.view,
          gridSize: VOXEL_FIXTURE_GRID_SIZE,
          output
        })
      );
      return {complete, parameters, part: {...output, sourceRowOffset: begin}};
    });
    const merged = makeOutput();
    const status = fixture.view('uint32', new Uint32Array(12).fill(99));
    fixture.graph.add(
      new GPUPointCloudVoxelMerge({
        partitionPolicy: 'disjoint-owned-rows',
        parts: parts.map(({part}) => part),
        output: {...outputViews(merged), status: status.view}
      })
    );
    for (const secondPartComplete of [true, false, true]) {
      parts[1].parameters.buffer.write(
        secondPartComplete ? VOXEL_FIXTURE_PARAMETERS : Float32Array.of(-2, -1, -4, 0)
      );
      await fixture.run();
      expect(await readIntegers(parts[0].complete.buffer)).toEqual([1]);
      expect(await readIntegers(parts[1].complete.buffer)).toEqual([Number(secondPartComplete)]);
      expect(await readIntegers(status.buffer)).toEqual(
        new Array(12).fill(
          secondPartComplete ? 0 : GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE
        )
      );
      const expected = referenceVoxelCentroids(
        secondPartComplete ? VOXEL_FIXTURE_POSITIONS : VOXEL_FIXTURE_POSITIONS.slice(0, 21),
        VOXEL_FIXTURE_GRID_SIZE,
        VOXEL_FIXTURE_PARAMETERS,
        VOXEL_FIXTURE_MASK
      );
      expect(await readIntegers(merged.counts.buffer)).toEqual(expected.counts);
      expect(await readIntegers(merged.representatives.buffer)).toEqual(expected.representatives);
      expectCentroids(await readFloats(merged.centroids.buffer), expected.centroids);
    }
  } finally {
    fixture.destroy();
  }
});

it('voxel means stay finite when sums overflow float32 and empty clouds still publish', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const large = 2 ** 127;
    const parameters = fixture.view('float32', Float32Array.of(large / 2, 0, 0, large));
    const pointValues = Float32Array.of(large, 0, 0, large, 1, 0, large / 2, 2, 0);
    const outputs = [new Float32Array(0), pointValues].map((values, index) => {
      const positions = fixture.view('float32x3', values);
      const counts = fixture.view('uint32', Uint32Array.of(9));
      const centroids = fixture.view('float32x3', Float32Array.of(-9, -9, -9));
      const representatives = fixture.view('uint32', Uint32Array.of(9));
      const complete = fixture.view('uint32', Uint32Array.of(9));
      fixture.graph.add(
        new GPUPointCloudVoxelCentroids({
          id: `range-${index}`,
          positions: positions.view,
          parameters: parameters.view,
          gridSize: [1, 1, 1],
          output: {
            counts: counts.view,
            centroids: centroids.view,
            representatives: representatives.view,
            status: {complete: complete.view}
          }
        })
      );
      return {values, counts, centroids, representatives, complete};
    });
    await fixture.run();
    for (const output of outputs) {
      const expected = referenceVoxelCentroids(
        output.values,
        [1, 1, 1],
        Float32Array.of(large / 2, 0, 0, large)
      );
      expect(await readIntegers(output.complete.buffer)).toEqual([expected.complete]);
      expect(await readIntegers(output.counts.buffer)).toEqual(expected.counts);
      expect(await readIntegers(output.representatives.buffer)).toEqual(expected.representatives);
      const centroid = await readFloats(output.centroids.buffer);
      if (output.values.length === 0) {
        expect(centroid).toEqual([0, 0, 0]);
        continue;
      }
      expect(Number.isFinite(centroid[0])).toBe(true);
      expect(Math.abs(centroid[0] - expected.centroids[0]) / large).toBeLessThan(2e-7);
      expectCentroids(centroid.slice(1), expected.centroids.slice(1));
    }
  } finally {
    fixture.destroy();
  }
});

it('assigns exact voxel faces and marks an unsupported extreme grid incomplete', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const size = Math.fround(0.9);
    const outerFace = 3 * size - 2;
    const large = 2 ** 127;
    const positions = fixture.view('float32x3', Float32Array.of(outerFace, 0, 0));
    const regularGrid = Float32Array.of(-2, 0, 0, size);
    const parameters = fixture.view('float32', regularGrid);
    const counts = fixture.view('uint32', new Uint32Array(3).fill(99));
    const centroids = fixture.view('float32x3', new Float32Array(9).fill(-9));
    const representatives = fixture.view('uint32', new Uint32Array(3));
    const complete = fixture.view('uint32', Uint32Array.of(99));
    fixture.graph.add(
      new GPUPointCloudVoxelCentroids({
        positions: positions.view,
        parameters: parameters.view,
        gridSize: [3, 1, 1],
        output: {
          counts: counts.view,
          centroids: centroids.view,
          representatives: representatives.view,
          status: {complete: complete.view}
        }
      })
    );
    // The third face is excluded. Its immediate predecessor is in voxel 2. The first interior
    // face goes to voxel 1. On the extreme grid, the geometric index would be 2 but the grid
    // exceeds the supported extent, so no certified payload may be published.
    for (const frame of [
      {point: outerFace, grid: regularGrid, counts: [0, 0, 0], complete: 1},
      {point: outerFace - 2 ** -24, grid: regularGrid, counts: [0, 0, 1], complete: 1},
      {point: size - 2, grid: regularGrid, counts: [0, 1, 0], complete: 1},
      {
        point: -large / 2,
        grid: Float32Array.of(-large, 0, 0, large / 4),
        counts: [0, 0, 1],
        complete: 1
      },
      {point: large, grid: Float32Array.of(-large, 0, 0, large), counts: [0, 0, 0], complete: 0}
    ]) {
      positions.buffer.write(Float32Array.of(frame.point, 0, 0));
      parameters.buffer.write(frame.grid);
      await fixture.run();
      expect(await readIntegers(counts.buffer)).toEqual(frame.counts);
      expect(await readIntegers(complete.buffer)).toEqual([frame.complete]);
    }
  } finally {
    fixture.destroy();
  }
});

it('wide neighborhoods distinguish exact radius membership from rounded squared distances', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const values = Float32Array.of(0, 0, 0, 1, 2 ** -28, 0, 1, 2 ** -13, 0, 1, 0, 0, 0, 1, 0);
    const query = Uint32Array.of(0);
    const capacity = 65;
    const positions = fixture.view('float32x3', values);
    const queryRows = fixture.view('uint32', query);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNeighborhoodsParameterValues({radius: 1})
    );
    const indices = fixture.view('uint32', new Uint32Array(capacity));
    const squaredDistances = fixture.view('float32', new Float32Array(capacity));
    const counts = fixture.view('uint32', Uint32Array.of(0));
    const status = fixture.view('uint32', Uint32Array.of(99));
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: positions.view,
        queryRows: queryRows.view,
        parameters: parameters.view,
        radius: 1,
        capacity,
        strategy: 'cooperative-wide',
        output: {
          indices: indices.view,
          squaredDistances: squaredDistances.view,
          counts: counts.view,
          status: status.view
        }
      })
    );
    for (const {radius, rows} of [
      {radius: 1, rows: [3, 4]},
      {radius: 2, rows: [3, 4, 1, 2]}
    ]) {
      parameters.buffer.write(getGPUPointCloudNeighborhoodsParameterValues({radius}));
      await fixture.run();
      const expected = referenceNeighborhoods(values, query, radius, capacity);
      const actualRows = await readIntegers(indices.buffer);
      const actualDistances = await readFloats(squaredDistances.buffer);
      expect(await readIntegers(counts.buffer)).toEqual([rows.length]);
      expect(await readIntegers(status.buffer)).toEqual([0]);
      expect(actualRows.slice(0, rows.length)).toEqual(rows);
      expect(actualDistances.slice(0, rows.length)).toEqual(rows.map(() => 1));
      expect(actualRows).toEqual(expected.indices);
      expect(actualDistances).toEqual(expected.squaredDistances);
    }
  } finally {
    fixture.destroy();
  }
});

it('the wide grid and unindexed search both find coincident FLT_MAX points', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const maximum = 3.4028234663852886e38;
    const positions = fixture.view('float32x3', Float32Array.of(maximum, 0, 0, maximum, 0, 0));
    const capacity = 65;
    const outputs = [false, true].map(indexed => {
      const indices = fixture.view('uint32', new Uint32Array(2 * capacity));
      const squaredDistances = fixture.view('float32', new Float32Array(2 * capacity));
      const counts = fixture.view('uint32', new Uint32Array(2));
      const status = fixture.view('uint32', new Uint32Array(2));
      fixture.graph.add(
        new GPUPointCloudNeighborhoods({
          id: `maximum-${indexed}`,
          positions: positions.view,
          radius: 1,
          capacity,
          strategy: 'cooperative-wide',
          ...(indexed
            ? {grid: {origin: [maximum, 0, 0], cellSize: 1, dimensions: [1, 1, 1]} as const}
            : {}),
          output: {
            indices: indices.view,
            squaredDistances: squaredDistances.view,
            counts: counts.view,
            status: status.view
          }
        })
      );
      return {indices, squaredDistances, counts, status};
    });
    await fixture.run();
    for (const output of outputs) {
      expect(await readIntegers(output.counts.buffer)).toEqual([1, 1]);
      expect(await readIntegers(output.status.buffer)).toEqual([0, 0]);
      const indices = await readIntegers(output.indices.buffer);
      const distances = await readFloats(output.squaredDistances.buffer);
      expect([indices[0], indices[capacity]]).toEqual([1, 0]);
      expect([distances[0], distances[capacity]]).toEqual([0, 0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('radix sort keeps invalid rows beyond a power-of-two voxel domain', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const gridSize = [4, 2, 2] as const;
    const grid = Float32Array.of(0, 0, 0, 1);
    const pointValues = new Float32Array(513 * 3);
    for (let row = 0; row < 513; row++) {
      const point = row % 3 === 0 ? [4, 0, 0] : row % 3 === 1 ? [3.5, 1, 1] : [0.5, 0, 0];
      pointValues.set(point, row * 3);
    }
    const positions = fixture.view('float32x3', pointValues);
    const parameters = fixture.view('float32', grid);
    const counts = fixture.view('uint32', new Uint32Array(16));
    const centroids = fixture.view('float32x3', new Float32Array(48));
    const representatives = fixture.view('uint32', new Uint32Array(16));
    const complete = fixture.view('uint32', Uint32Array.of(0));
    fixture.graph.add(
      new GPUPointCloudVoxelCentroids({
        positions: positions.view,
        parameters: parameters.view,
        gridSize,
        output: {
          counts: counts.view,
          centroids: centroids.view,
          representatives: representatives.view,
          status: {complete: complete.view}
        }
      })
    );
    await fixture.run();
    const expected = referenceVoxelCentroids(pointValues, gridSize, grid);
    expect(expected.counts[0]).toBe(171);
    expect(expected.counts[15]).toBe(171);
    expect(await readIntegers(counts.buffer)).toEqual(expected.counts);
    expect(await readIntegers(representatives.buffer)).toEqual(expected.representatives);
    expect(await readIntegers(complete.buffer)).toEqual([expected.complete]);
    expectCentroids(await readFloats(centroids.buffer), expected.centroids, 0);
  } finally {
    fixture.destroy();
  }
});

it.each([
  65, 256
])('wide neighborhoods retain the exact closest %i across lanes and radius replays', async capacity => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const values = new Float32Array(284 * 3);
    for (let row = 1; row <= 280; row++) {
      const distance = 141 - Math.ceil(row / 2);
      values[row * 3] = row % 2 === 0 ? -distance : distance;
    }
    values[281 * 3] = NaN;
    values[282 * 3] = 160;
    const queryValues = Uint32Array.of(0, 1, 281, 0xffffffff, 282);
    const supportBounds = {minimum: [-160, -160, -160], maximum: [160, 160, 160]} as const;
    const gridBounds = {minimum: [-160, -1, -1], maximum: [160, 15, 15]} as const;
    const grid = {origin: gridBounds.minimum, cellSize: 16, dimensions: [20, 1, 1]} as const;
    const settings = {radius: 140, supportBounds};
    const positions = fixture.view('float32x3', values);
    const queryRows = fixture.view('uint32', queryValues);
    const parameters = fixture.view(
      'float32',
      getGPUPointCloudNeighborhoodsParameterValues(settings)
    );
    const gridParameters = fixture.view('float32', getGPUPointCloudGridParameterValues(grid));
    const counts = fixture.view('uint32', new Uint32Array(queryValues.length));
    const indices = fixture.view('uint32', new Uint32Array(queryValues.length * capacity));
    const squaredDistances = fixture.view(
      'float32',
      new Float32Array(queryValues.length * capacity)
    );
    const status = fixture.view('uint32', new Uint32Array(queryValues.length));
    const indexed = capacity === 256;
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: positions.view,
        queryRows: queryRows.view,
        capacity,
        strategy: 'cooperative-wide',
        ...settings,
        ...(indexed
          ? {grid, parameters: parameters.view, gridParameters: gridParameters.view}
          : {}),
        output: {
          indices: indices.view,
          squaredDistances: squaredDistances.view,
          counts: counts.view,
          status: status.view
        }
      })
    );
    for (const radius of indexed ? [140, 4, 140] : [140]) {
      parameters.buffer.write(
        getGPUPointCloudNeighborhoodsParameterValues({radius, supportBounds})
      );
      await fixture.run();
      const expected = referenceNeighborhoods(
        values,
        queryValues,
        radius,
        capacity,
        supportBounds,
        indexed ? gridBounds : undefined
      );
      expect(await readIntegers(indices.buffer)).toEqual(expected.indices);
      expect(await readFloats(squaredDistances.buffer)).toEqual(expected.squaredDistances);
      expect(await readIntegers(counts.buffer)).toEqual(expected.counts);
      expect(await readIntegers(status.buffer)).toEqual(expected.status);
    }
  } finally {
    fixture.destroy();
  }
});
