// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatCoverage,
  GPUSplatFrame,
  GPUSplatSimplify,
  GPUSplatToPointCloud,
  GPUSplatVoxelMerge,
  GPU_SPLAT_SIMPLIFY_FLAGS,
  GPU_SPLAT_VOXEL_MERGE_FLAGS,
  getGPUSplatCameraParameterValues,
  getGPUSplatVoxelMergeParameterValues,
  getSplatCovarianceValues,
  type GPUSplatScene,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {allocateCoverageFrame, makeCoverageViews} from './gpu-splat-coverage-test-utils';
import {makeSampleStatus} from './gpu-splat-to-point-cloud-test-utils';
import oracle from './gpu-splat-voxel-merge-oracle.json';

type Vector = [number, number, number];
type Quaternion = [number, number, number, number];
type Columns = {
  positions: number[];
  scales: number[];
  rotations: number[];
  opacities: number[];
  colors?: number[];
  packedColors?: number[];
  semanticIds?: number[];
  mask?: number[];
};
const MISSING = 0xffffffff;
const UNIT_ROTATION = [1, 0, 0, 0];

async function runWithWebGPUChecks(device: GPUDevice, submit: () => Promise<void>) {
  const pendingErrors: Promise<GPUError | null>[] = [];
  const popErrorScope = device.popErrorScope.bind(device);
  // Capture luma.gl's nested scopes too, so a pipeline error reaches the assertion.
  const spy = vi.spyOn(device, 'popErrorScope').mockImplementation(() => {
    const pending = popErrorScope();
    pendingErrors.push(pending);
    return pending;
  });
  device.pushErrorScope('internal');
  device.pushErrorScope('validation');
  try {
    await submit();
  } finally {
    void device.popErrorScope();
    void device.popErrorScope();
    spy.mockRestore();
  }
  const errors = (await Promise.all(pendingErrors)).flatMap(error =>
    error ? [error.message.replaceAll('\n', ' ')] : []
  );
  expect(errors, errors[0] ?? 'WebGPU validation and pipeline compilation').toEqual([]);
}

type SpatialFixture = ReturnType<typeof makeSpatialFixture>;

function packedColorView(fixture: SpatialFixture, values: number[]) {
  const {view, buffer} = fixture.view('uint32', new Uint32Array(values), 4);
  return {
    buffer,
    view: fixture.graph.createDataView(view.buffer, {
      format: 'unorm8x4',
      byteOffset: 4,
      length: values.length
    })
  };
}

async function makeFixture(
  columns: Columns,
  grid: GPUSplatVoxelGrid,
  outputCapacity: number,
  maximumRowsPerVoxel?: number,
  prepareScene?: (fixture: SpatialFixture, scene: GPUSplatScene) => GPUSplatScene
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const floats = (values: number[]) => fixture.view('float32', new Float32Array(values));
  const vectors = (values: number[]) => fixture.view('float32x3', new Float32Array(values));
  const integers = (values: number[]) => fixture.view('uint32', new Uint32Array(values));
  const quaternions = (values: number[]) => {
    // An offset exercises packed vec4 addressing even when it does not start on a vec4 boundary.
    // Even a zero-row view needs backing storage for one packed row.
    const storage = new Float32Array(Math.max(4, values.length));
    storage.set(values);
    const {view, buffer} = fixture.view('float32', storage, 4);
    return {
      buffer,
      view: fixture.graph.createDataView(view.buffer, {
        format: 'float32x4',
        byteOffset: 4,
        length: values.length / 4
      })
    };
  };
  const positions = vectors(columns.positions);
  const scales = vectors(columns.scales);
  const rotations = quaternions(columns.rotations);
  const opacities = floats(columns.opacities);
  const colors = columns.colors
    ? quaternions(columns.colors)
    : columns.packedColors
      ? packedColorView(fixture, columns.packedColors)
      : undefined;
  const semanticIds = columns.semanticIds ? integers(columns.semanticIds) : undefined;
  const mask = columns.mask ? integers(columns.mask) : undefined;
  const parameters = fixture.view('float32', getGPUSplatVoxelMergeParameterValues({}, grid));
  const filled = (length: number, fill = NaN) => Array<number>(length).fill(fill);
  const outputPositions = vectors(filled(outputCapacity * 3, 123));
  const outputScales = vectors(filled(outputCapacity * 3));
  const outputRotations = quaternions(filled(outputCapacity * 4));
  const outputOpacities = floats(filled(outputCapacity));
  const outputColors = columns.colors
    ? quaternions(filled(outputCapacity * 4))
    : columns.packedColors
      ? packedColorView(fixture, filled(outputCapacity, MISSING))
      : undefined;
  const outputSemanticIds = semanticIds ? integers(filled(outputCapacity, MISSING)) : undefined;
  const sourceCounts = integers(filled(outputCapacity, MISSING));
  const rowStatus = integers(filled(outputCapacity, MISSING));
  const outputMask = integers(filled(outputCapacity, MISSING));
  const outputRows = integers(filled(columns.opacities.length, 111));
  const maskedCount = integers([MISSING]);
  const status = {
    count: integers([MISSING]),
    requiredCount: integers([MISSING]),
    overflow: integers([MISSING]),
    candidateOverflow: integers([MISSING]),
    invalidCount: integers([MISSING]),
    approximation: integers([MISSING]),
    complete: integers([MISSING])
  };
  const scene = {
    positions: positions.view,
    scales: scales.view,
    rotations: rotations.view,
    opacities: opacities.view,
    colors: colors?.view,
    semanticIds: semanticIds?.view,
    mask: mask?.view
  };
  const output = {
    positions: outputPositions.view,
    scales: outputScales.view,
    rotations: outputRotations.view,
    opacities: outputOpacities.view,
    colors: outputColors?.view,
    semanticIds: outputSemanticIds?.view,
    sourceCounts: sourceCounts.view,
    rowStatus: rowStatus.view,
    mask: outputMask.view,
    outputRows: outputRows.view,
    status: {
      count: status.count.view,
      requiredCount: status.requiredCount.view,
      overflow: status.overflow.view,
      candidateOverflow: status.candidateOverflow.view,
      invalidCount: status.invalidCount.view,
      approximation: status.approximation.view,
      complete: status.complete.view,
      maskedCount: maskedCount.view
    }
  };
  const contributor = new GPUSplatVoxelMerge({
    scene: prepareScene ? prepareScene(fixture, scene) : scene,
    grid,
    outputCapacity,
    maximumRowsPerVoxel,
    parameters: parameters.view,
    output
  });
  fixture.graph.add(contributor);
  return {
    ...fixture,
    run: () => runWithWebGPUChecks(device.handle, fixture.run),
    positions,
    opacities,
    parameters,
    mask,
    scene,
    output,
    async read() {
      const [
        center,
        scale,
        rotation,
        opacity,
        color,
        semantic,
        counts,
        rowFlags,
        mappedRows,
        masked,
        liveMask,
        statusEntries
      ] = await Promise.all([
        readFloats(outputPositions.buffer),
        readFloats(outputScales.buffer),
        readFloats(outputRotations.buffer, 4),
        readFloats(outputOpacities.buffer),
        outputColors
          ? outputColors.view.format === 'unorm8x4'
            ? readIntegers(outputColors.buffer, 4)
            : readFloats(outputColors.buffer, 4)
          : undefined,
        outputSemanticIds ? readIntegers(outputSemanticIds.buffer) : undefined,
        readIntegers(sourceCounts.buffer),
        readIntegers(rowStatus.buffer),
        readIntegers(outputRows.buffer),
        readIntegers(maskedCount.buffer),
        readIntegers(outputMask.buffer),
        Promise.all(
          Object.entries(status).map(
            async ([name, {buffer}]) => [name, (await readIntegers(buffer))[0]] as const
          )
        )
      ]);
      return {
        center,
        scale,
        rotation,
        opacity,
        color,
        semantic,
        counts,
        rowFlags,
        mappedRows,
        masked: masked[0],
        liveMask: liveMask.slice(0, outputCapacity),
        status: Object.fromEntries(statusEntries)
      };
    }
  };
}

type Result = Awaited<ReturnType<Awaited<ReturnType<typeof makeFixture>>['read']>>;

function checkNear(
  actual: number,
  expected: number,
  absolute: number,
  relative: number,
  label: string
) {
  const message = `${label}: actual ${actual}, expected ${expected}, tolerance ${absolute} + ${relative} relative`;
  expect(Number.isFinite(actual), message).toBe(true);
  expect(Math.abs(actual - expected), message).toBeLessThanOrEqual(
    absolute + relative * Math.abs(expected)
  );
}

function checkVector(
  actual: readonly number[],
  expected: readonly number[],
  absolute: number,
  relative: number,
  label: string
) {
  expect(actual.length, label).toBe(expected.length);
  expected.forEach((value, index) =>
    checkNear(actual[index], value, absolute, relative, `${label}[${index}]`)
  );
}

function readCovariance(output: Result, row: number): number[] {
  const scales = output.scale.slice(3 * row, 3 * row + 3) as Vector;
  const quaternion = output.rotation.slice(4 * row, 4 * row + 4) as Quaternion;
  for (const scale of scales) {
    expect(Number.isFinite(scale) && scale > 0, `row ${row} scale: ${scales}`).toBe(true);
  }
  expect(quaternion[0], `row ${row} quaternion: ${quaternion}`).toBeGreaterThanOrEqual(0);
  checkNear(Math.hypot(...quaternion), 1, 2e-6, 0, `row ${row} quaternion norm`);
  return getSplatCovarianceValues(scales, quaternion);
}

function completeStatus(count: number) {
  return {
    count,
    requiredCount: count,
    overflow: 0,
    candidateOverflow: 0,
    invalidCount: 0,
    approximation: 0,
    complete: 1
  };
}

it('matches identical, separated and solitary Gaussians in ascending voxel order', async () => {
  const grid = {origin: [-1, -1, -1], cellSize: 2, dimensions: [4, 1, 1]} as const;
  const singleton = [0.31, -0.24, 0.26, 0.88] as Quaternion;
  const columns = {
    positions: [4, 0, 0, -0.5, 0, 0, 2, 0, 0, 0.5, 0, 0, 2, 0, 0],
    scales: [0.25, 0.5, 0.125, ...Array<number>(12).fill(0.5)],
    rotations: [
      ...singleton,
      ...UNIT_ROTATION,
      ...UNIT_ROTATION,
      ...UNIT_ROTATION,
      ...UNIT_ROTATION
    ],
    opacities: [0.375, 0.25, 0.25, 0.25, 0.25],
    colors: [1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1],
    semanticIds: [99, 41, 17, 8, 3]
  };
  const fixture = await makeFixture(columns, grid, 4);
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(completeStatus(3));
    expect(result.masked).toBe(0);
    expect(result.mappedRows).toEqual([2, 0, 1, 0, 1]);
    expect(result.counts).toEqual([2, 2, 1, MISSING]);
    expect(result.rowFlags).toEqual([0, 0, 0, MISSING]);
    expect(result.semantic).toEqual([41, 17, 99, MISSING]);
    checkVector(result.center.slice(0, 9), [0, 0, 0, 2, 0, 0, 4, 0, 0], 1e-6, 0, 'voxel means');
    // Averaging the source covariances would omit the d² contribution on x.
    checkVector(
      readCovariance(result, 0),
      [0.5, 0, 0, 0, 0.25, 0, 0, 0, 0.25],
      1e-7,
      1e-4,
      'two splats separated by one unit on x'
    );
    checkVector(
      readCovariance(result, 1),
      [0.25, 0, 0, 0, 0.25, 0, 0, 0, 0.25],
      1e-7,
      1e-4,
      'identical splats'
    );
    checkVector(
      readCovariance(result, 2),
      getSplatCovarianceValues([0.25, 0.5, 0.125], singleton),
      2e-7,
      1e-4,
      'rotated singleton'
    );
    checkVector(
      result.opacity.slice(0, 3),
      [0.5 / Math.sqrt(2), 0.5, 0.375],
      2e-6,
      0,
      'mass / volume'
    );
    checkVector(
      result.color!.slice(0, 12),
      [0, 0.5, 0.5, 1, 0.5, 0.5, 0, 1, 1, 1, 1, 1],
      2e-6,
      0,
      'blended color'
    );

    fixture.opacities.buffer.write(new Float32Array([0.375, 0.25, 0.75, 0.25, 0.75]));
    await fixture.run();
    const saturated = await fixture.read();
    expect(saturated.opacity[1]).toBe(1);
    expect(saturated.rowFlags.slice(0, 3)).toEqual([
      0,
      GPU_SPLAT_VOXEL_MERGE_FLAGS.OPACITY_SATURATED,
      0
    ]);
    expect(saturated.status).toEqual({...completeStatus(3), approximation: 1, complete: 0});

    fixture.opacities.buffer.write(new Float32Array(columns.opacities));
    await fixture.run();
    expect(await fixture.read()).toEqual(result);
  } finally {
    fixture.destroy();
  }
});

it('reports both kinds of capacity loss and rewrites all statuses on frame changes', async () => {
  const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [5, 1, 1]} as const;
  const columns = {
    positions: [
      2.25,
      0,
      0,
      0.25,
      0,
      0,
      0.5,
      0,
      0,
      0.75,
      0,
      0,
      1.25,
      0,
      0,
      NaN,
      0,
      0,
      0.3,
      0,
      0,
      5,
      0,
      0
    ],
    scales: Array<number>(24).fill(0.5),
    rotations: Array.from({length: 8}, () => UNIT_ROTATION).flat(),
    opacities: Array<number>(8).fill(0.125),
    mask: [1, 1, 1, 1, 1, 1, 0, 1]
  };
  const fixture = await makeFixture(columns, grid, 2, 2);
  try {
    await fixture.run();
    const truncated = await fixture.read();
    expect(truncated.status).toEqual({
      count: 2,
      requiredCount: 3,
      overflow: 1,
      candidateOverflow: 1,
      invalidCount: 1,
      approximation: 1,
      complete: 0
    });
    expect(truncated.mappedRows).toEqual([MISSING, 0, 0, MISSING, 1, MISSING, MISSING, MISSING]);
    expect(truncated.masked).toBe(1);
    expect(truncated.counts).toEqual([2, 1]);

    const shifted = {...grid, origin: [2, 0, 0] as const, cellSize: 0.5};
    fixture.parameters.buffer.write(getGPUSplatVoxelMergeParameterValues({}, shifted));
    fixture.positions.buffer.write(
      new Float32Array(columns.positions.map(value => (Number.isNaN(value) ? -1 : value)))
    );
    fixture.mask!.buffer.write(new Uint32Array(8).fill(1));
    await fixture.run();
    const shiftedOutput = await fixture.read();
    expect(shiftedOutput.status).toEqual(completeStatus(1));
    expect(shiftedOutput.mappedRows).toEqual([0, ...Array<number>(7).fill(MISSING)]);
    expect(shiftedOutput.masked).toBe(0);
    checkVector(shiftedOutput.center.slice(0, 3), [2.25, 0, 0], 1e-6, 0, 'shifted voxel mean');

    fixture.parameters.buffer.write(
      getGPUSplatVoxelMergeParameterValues({minimumScale: 0.75}, shifted)
    );
    await fixture.run();
    const floored = await fixture.read();
    expect(floored.rowFlags[0]).toBe(GPU_SPLAT_VOXEL_MERGE_FLAGS.SCALE_FLOORED);
    checkVector(floored.scale.slice(0, 3), [0.75, 0.75, 0.75], 1e-6, 0, 'scale floor');
    checkNear(floored.opacity[0], 0.125 * (0.5 / 0.75) ** 3, 2e-6, 0, 'floored mass');
    expect(floored.status).toEqual({...completeStatus(1), approximation: 1, complete: 0});

    fixture.parameters.buffer.write(new Float32Array([2, 0, 0, 0, 0.75]));
    await fixture.run();
    const invalidFrame = await fixture.read();
    expect(invalidFrame.status).toEqual({...completeStatus(0), approximation: 1, complete: 0});
    expect(invalidFrame.mappedRows).toEqual(Array<number>(8).fill(MISSING));
  } finally {
    fixture.destroy();
  }

  const countOnly = await makeFixture(columns, grid, 0, 2);
  try {
    await countOnly.run();
    const result = await countOnly.read();
    // The three occupied voxels remain in the count, but zero slots means every map row is missing.
    expect(result.status).toEqual({
      count: 0,
      requiredCount: 3,
      overflow: 1,
      candidateOverflow: 1,
      invalidCount: 1,
      approximation: 1,
      complete: 0
    });
    expect(result.mappedRows).toEqual(Array<number>(8).fill(MISSING));
  } finally {
    countOnly.destroy();
  }
});

it('matches an independent SciPy/NumPy weighted and anisotropic voxel fit', async () => {
  const grid = {origin: [-1, -1, -1], cellSize: 2, dimensions: [1, 1, 1]} as const;
  const fixture = await makeFixture(oracle, grid, 1);
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(completeStatus(1));
    expect(result.counts[0]).toBe(2);
    expect(result.rowFlags[0]).toBe(0);
    expect(result.semantic?.[0]).toBe(oracle.expected.semanticId);
    checkVector(result.center.slice(0, 3), oracle.expected.mean, 2e-6, 0, 'unequal mass mean');
    checkVector(
      readCovariance(result, 0),
      oracle.expected.covariance,
      2e-7,
      1e-4,
      'rotated mixture covariance'
    );
    checkNear(result.opacity[0], oracle.expected.opacity, 2e-6, 1e-4, 'rotated mixture opacity');
    checkVector(result.color!.slice(0, 4), oracle.expected.color, 2e-6, 0, 'weighted color');
  } finally {
    fixture.destroy();
  }
});

it('defines an occupied all-transparent voxel and an empty scene', async () => {
  const grid = {origin: [-1, -1, -1], cellSize: 2, dimensions: [1, 1, 1]} as const;
  const fixture = await makeFixture(
    {
      positions: [-0.5, 0, 0, 0.5, 0, 0],
      scales: Array<number>(6).fill(0.5),
      rotations: [...UNIT_ROTATION, ...UNIT_ROTATION],
      opacities: [0, 0],
      semanticIds: [5, 2],
      colors: [0, NaN, 0, 1, 1, 0, 1, 1]
    },
    grid,
    1
  );
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual({...completeStatus(1), approximation: 1, complete: 0});
    expect(result.semantic?.[0]).toBe(5);
    expect(result.opacity[0]).toBe(0);
    expect(result.rowFlags[0]).toBe(
      GPU_SPLAT_VOXEL_MERGE_FLAGS.ZERO_MASS | GPU_SPLAT_VOXEL_MERGE_FLAGS.COLOR_APPROXIMATION
    );
    checkVector(result.color!.slice(0, 4), [0.5, 0, 0.5, 1], 1e-6, 0, 'zero-mass colour fallback');
  } finally {
    fixture.destroy();
  }

  const empty = await makeFixture(
    {positions: [], scales: [], rotations: [], opacities: []},
    grid,
    2
  );
  try {
    await empty.run();
    const result = await empty.read();
    expect(result.status).toEqual(completeStatus(0));
    expect(result.masked).toBe(0);
    expect(result.liveMask).toEqual([0, 0]);
    expect(result.center).toEqual(Array<number>(6).fill(NaN));
  } finally {
    empty.destroy();
  }
});

it('preserves mass ratios when a direct float32 volume product would overflow or underflow', async () => {
  const grid = {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [2, 1, 1]} as const;
  const largeScale = 2 ** 50;
  const smallScale = 2 ** -50;
  const fixture = await makeFixture(
    {
      positions: [0, 0, 0, 1, 0, 0],
      scales: [largeScale, largeScale, largeScale, smallScale, smallScale, smallScale],
      rotations: [...UNIT_ROTATION, ...UNIT_ROTATION],
      opacities: [0.5, 0.375]
    },
    grid,
    2
  );
  try {
    fixture.parameters.buffer.write(
      getGPUSplatVoxelMergeParameterValues({minimumScale: 2 ** -60}, grid)
    );
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(completeStatus(2));
    expect(result.rowFlags).toEqual([0, 0]);
    checkVector(
      result.scale,
      [largeScale, largeScale, largeScale, smallScale, smallScale, smallScale],
      0,
      2e-6,
      'volume product scale extremes'
    );
    checkVector(result.opacity, [0.5, 0.375], 2e-6, 0, 'volume product opacity extremes');
  } finally {
    fixture.destroy();
  }
});

function getSeededColumns(grid: GPUSplatVoxelGrid): Columns {
  let state = 827348;
  const next = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const columns: Columns = {positions: [], scales: [], rotations: [], opacities: []};
  for (let row = 0; row < 500; row++) {
    for (let axis = 0; axis < 3; axis++) {
      const cell = Math.floor(next() * grid.dimensions[axis]);
      columns.positions.push(
        Math.fround(grid.origin[axis] + grid.cellSize * (cell + 0.15 + 0.7 * next()))
      );
      columns.scales.push(Math.fround(0.11 + 0.18 * next()));
    }
    columns.rotations.push(
      Math.fround(0.5 + next()),
      Math.fround(2 * next() - 1),
      Math.fround(2 * next() - 1),
      Math.fround(2 * next() - 1)
    );
    columns.opacities.push(Math.fround(0.02 + 0.06 * next()));
  }
  return columns;
}

/** Float64 host fit using explicit dense matrices and direct weighted sums in scene space. */
function fitOnHost(columns: Columns, grid: GPUSplatVoxelGrid) {
  const byKey = new Map<number, number[]>();
  const [width, height] = grid.dimensions;
  for (let row = 0; row < columns.opacities.length; row++) {
    const coordinates = grid.origin.map((origin, axis) =>
      Math.floor((columns.positions[3 * row + axis] - origin) / grid.cellSize)
    );
    const key = coordinates[0] + width * (coordinates[1] + height * coordinates[2]);
    const members = byKey.get(key) ?? [];
    members.push(row);
    byKey.set(key, members);
  }
  return [...byKey.entries()]
    .sort(([first], [second]) => first - second)
    .map(([key, rows]) => {
      const weights = rows.map(
        row =>
          columns.opacities[row] *
          columns.scales[3 * row] *
          columns.scales[3 * row + 1] *
          columns.scales[3 * row + 2]
      );
      const mass = weights.reduce((sum, value) => sum + value, 0);
      const center = [0, 1, 2].map(
        axis =>
          rows.reduce(
            (sum, row, member) => sum + weights[member] * columns.positions[3 * row + axis],
            0
          ) / mass
      );
      const covariance = Array<number>(9).fill(0);
      rows.forEach((row, member) => {
        const shape = getSplatCovarianceValues(
          columns.scales.slice(3 * row, 3 * row + 3) as Vector,
          columns.rotations.slice(4 * row, 4 * row + 4) as Quaternion
        );
        const offset = center.map((mean, axis) => columns.positions[row * 3 + axis] - mean);
        for (let firstAxis = 0; firstAxis < 3; firstAxis++) {
          for (let secondAxis = 0; secondAxis < 3; secondAxis++) {
            const index = firstAxis * 3 + secondAxis;
            covariance[index] +=
              (weights[member] * (shape[index] + offset[firstAxis] * offset[secondAxis])) / mass;
          }
        }
      });
      // No eigenvectors are needed for the volume in this well-conditioned fixture.
      const determinant =
        covariance[0] * (covariance[4] * covariance[8] - covariance[5] * covariance[7]) -
        covariance[1] * (covariance[3] * covariance[8] - covariance[5] * covariance[6]) +
        covariance[2] * (covariance[3] * covariance[7] - covariance[4] * covariance[6]);
      const opacity = mass / Math.sqrt(determinant);
      return {
        key,
        rows,
        center,
        covariance,
        opacity: Math.min(1, opacity),
        flags: opacity > 1 ? GPU_SPLAT_VOXEL_MERGE_FLAGS.OPACITY_SATURATED : 0
      };
    });
}

it('matches a float64 host oracle on 500 seeded rows and replays in the same key order', async () => {
  const grid = {origin: [-5, -3, -2], cellSize: 1.25, dimensions: [8, 5, 4]} as const;
  const columns = getSeededColumns(grid);
  const expected = fitOnHost(columns, grid);
  const fixture = await makeFixture(columns, grid, 160);
  try {
    await fixture.run();
    const result = await fixture.read();
    const approximation = Number(expected.some(voxel => voxel.flags !== 0));
    expect(result.status).toEqual({
      ...completeStatus(expected.length),
      approximation,
      complete: 1 - approximation
    });
    const mappedRows = Array<number>(500).fill(MISSING);
    expected.forEach((voxel, row) => {
      const label = `output row ${row}, key ${voxel.key}`;
      voxel.rows.forEach(source => {
        mappedRows[source] = row;
      });
      expect(result.counts[row], label).toBe(voxel.rows.length);
      expect(result.rowFlags[row], label).toBe(voxel.flags);
      // Absolute margins cover float32 centring and near-zero off-diagonal terms.
      checkVector(
        result.center.slice(row * 3, row * 3 + 3),
        voxel.center,
        2e-6,
        2e-6,
        `${label} centre`
      );
      checkVector(readCovariance(result, row), voxel.covariance, 3e-7, 1e-4, `${label} covariance`);
      checkNear(result.opacity[row], voxel.opacity, 2e-7, 1e-4, `${label} opacity`);
    });
    expect(result.mappedRows).toEqual(mappedRows);
    await fixture.run();
    expect(await fixture.read()).toEqual(result);
  } finally {
    fixture.destroy();
  }
});

const SINGLE_VOXEL = {origin: [-1, -1, -1], cellSize: 2, dimensions: [1, 1, 1]} as const;

function coincidentColumns(rows: number): Columns {
  return {
    positions: Array<number>(3 * rows).fill(0),
    scales: Array<number>(3 * rows).fill(1),
    rotations: Array.from({length: rows}, () => UNIT_ROTATION).flat(),
    opacities: Array<number>(rows).fill(0.25)
  };
}

it('distinguishes exact faces from rounded grid coordinates', async () => {
  const grid = {origin: [-4096, 0, 0], cellSize: 1, dimensions: [4096, 1, 1]} as const;
  const faceGap = 2 ** -14;
  const columns = coincidentColumns(1);
  columns.positions = [-faceGap, 0.5, 0.5];
  const outer = await makeFixture(columns, grid, 1);
  try {
    await outer.run();
    const inside = await outer.read();
    expect(inside.status).toEqual(completeStatus(1));
    expect(inside.mappedRows).toEqual([0]);
    expect(inside.center).toEqual(columns.positions);
    outer.positions.buffer.write(new Float32Array([0, 0.5, 0.5]));
    await outer.run();
    const outside = await outer.read();
    expect(outside.status).toEqual(completeStatus(0));
    expect(outside.mappedRows).toEqual([MISSING]);
  } finally {
    outer.destroy();
  }
  const internalColumns = coincidentColumns(3);
  internalColumns.positions = [-1 - faceGap, 0.5, 0.5, -1, 0.5, 0.5, -1 + faceGap, 0.5, 0.5];
  const internal = await makeFixture(internalColumns, grid, 2);
  try {
    await internal.run();
    const result = await internal.read();
    expect(result.status).toEqual(completeStatus(2));
    expect(result.mappedRows).toEqual([0, 1, 1]);
    expect(result.counts).toEqual([1, 2]);
  } finally {
    internal.destroy();
  }
});

it.each([
  1, -1
])('preserves the short-axis coupling beside a long axis with source quaternion sign %i', async sign => {
  const columns = coincidentColumns(2);
  const scale: Vector = [1 / 512, 1 / 64, 64];
  const quaternion: Quaternion = [Math.cos(Math.PI / 8), 0, 0, Math.sin(Math.PI / 8)];
  columns.scales = [...scale, ...scale];
  columns.rotations = [...quaternion, ...quaternion.map(value => sign * value)];
  const fixture = await makeFixture(columns, SINGLE_VOXEL, 1);
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(completeStatus(1));
    expect(result.rowFlags[0]).toBe(0);
    checkVector(result.scale, scale, 0, 1e-4, 'short-axis scales beside a long axis');
    // Rotation by pi/4 makes the xy entry half the difference of the short variances.
    checkNear(
      readCovariance(result, 0)[1],
      (scale[0] ** 2 - scale[1] ** 2) / 2,
      1e-9,
      1e-4,
      'short-axis xy coupling'
    );
    checkNear(result.opacity[0], 0.5, 2e-6, 0, 'preserved volume of a rotated thin Gaussian');
  } finally {
    fixture.destroy();
  }
});

it('preserves source thickness below the precision of the scene-space covariance entries', async () => {
  const columns = coincidentColumns(2);
  const thinScale = 1 / 512;
  columns.positions = [-32, -32, 0, 32, 32, 0];
  columns.scales.fill(thinScale);
  const grid = {origin: [-64, -64, -64], cellSize: 128, dimensions: [1, 1, 1]} as const;
  const fixture = await makeFixture(columns, grid, 1);
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(completeStatus(1));
    expect(result.rowFlags[0]).toBe(0);
    // The centre spread is rank one with eigenvalue 2048 along (1,1,0).
    const longScale = Math.sqrt(2048 + thinScale ** 2);
    checkVector(
      result.scale,
      [thinScale, thinScale, longScale],
      0,
      1e-4,
      'thin covariance factor scales'
    );
    checkNear(
      result.opacity[0],
      (0.5 * thinScale) / longScale,
      1e-10,
      1e-4,
      'thin covariance mass'
    );
  } finally {
    fixture.destroy();
  }
});

it('preserves repeated thin splats far from the voxel centre', async () => {
  const columns = coincidentColumns(256);
  columns.positions = Array.from({length: 256}, () => [0.1, 512, 512]).flat();
  columns.scales.fill(1 / 1024);
  columns.opacities.fill(1 / 1024);
  const grid = {origin: [0, 0, 0], cellSize: 1024, dimensions: [1, 1, 1]} as const;
  const fixture = await makeFixture(columns, grid, 1);
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(completeStatus(1));
    expect(result.center).toEqual([Math.fround(0.1), 512, 512]);
    checkVector(result.scale, [1 / 1024, 1 / 1024, 1 / 1024], 0, 1e-5, 'coincident source scales');
    checkNear(result.opacity[0], 0.25, 2e-6, 0, '256 coincident source opacities');
  } finally {
    fixture.destroy();
  }
});

it('breaks exact mass ties by row and distinguishes a one-ulp change', async () => {
  const columns = coincidentColumns(2);
  columns.scales = [0.1, 0.1, 0.1, 0.1, 0.1, 0.3];
  columns.opacities = [0.3, 0.1];
  columns.semanticIds = [11, 22];
  const fixture = await makeFixture(columns, SINGLE_VOXEL, 1);
  try {
    await fixture.run();
    const tied = await fixture.read();
    expect(tied.status['count']).toBe(1);
    expect(tied.semantic?.[0]).toBe(11);
    fixture.opacities.buffer.write(new Float32Array([0.3, Math.fround(0.1) + 2 ** -27]));
    await fixture.run();
    expect((await fixture.read()).semantic?.[0]).toBe(22);
  } finally {
    fixture.destroy();
  }
});

it('sets saturation when individually sub-ulp weights exceed the fitted volume', async () => {
  const columns = coincidentColumns(65);
  columns.opacities.fill(2 ** -25);
  columns.opacities[0] = 1;
  const fixture = await makeFixture(columns, SINGLE_VOXEL, 1);
  try {
    await fixture.run();
    const saturated = await fixture.read();
    expect(saturated.opacity[0]).toBe(1);
    expect(saturated.rowFlags[0]).toBe(GPU_SPLAT_VOXEL_MERGE_FLAGS.OPACITY_SATURATED);
    expect(saturated.status).toEqual({...completeStatus(1), approximation: 1, complete: 0});
    fixture.opacities.buffer.write(new Float32Array([1, ...Array<number>(64).fill(0)]));
    await fixture.run();
    const equal = await fixture.read();
    expect(equal.opacity[0]).toBe(1);
    expect(equal.rowFlags[0]).toBe(0);
    expect(equal.status).toEqual(completeStatus(1));
  } finally {
    fixture.destroy();
  }
});

it.each([
  {lastX: 0, candidateCap: 1, requiredCount: 1, overflow: 0, candidateOverflow: 1},
  {lastX: 2, candidateCap: 2, requiredCount: 2, overflow: 1, candidateOverflow: 0}
])('reports output loss $overflow and candidate loss $candidateOverflow independently', async ({
  lastX,
  candidateCap,
  requiredCount,
  overflow,
  candidateOverflow
}) => {
  const columns = coincidentColumns(2);
  columns.positions[3] = lastX;
  const grid = {...SINGLE_VOXEL, dimensions: [2, 1, 1]} as const;
  const fixture = await makeFixture(columns, grid, 1, candidateCap);
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual({
      ...completeStatus(1),
      requiredCount,
      overflow,
      candidateOverflow,
      approximation: candidateOverflow,
      complete: 0
    });
    expect(result.mappedRows).toEqual([0, MISSING]);
  } finally {
    fixture.destroy();
  }
});

it('replays a compact scene through Frame, Coverage, centre sampling and neighbourhood search', async () => {
  const grid = {origin: [0, 0, 0], cellSize: 1, dimensions: [2, 1, 2]} as const;
  const columns = coincidentColumns(2);
  columns.positions = [0.5, 0.5, 1, 1.5, 0.5, 1];
  columns.scales = Array<number>(6).fill(0.125);
  columns.mask = [1, 1];
  const fixture = await makeFixture(columns, grid, 2);
  try {
    const {graph, output: scene} = fixture;
    const camera = {
      kind: 'orthographic',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [0, 0],
      near: 0,
      far: 2
    } as const;
    const frame = new GPUSplatFrame({
      scene,
      width: 2,
      height: 1,
      tileSize: 1,
      cameraKind: camera.kind,
      cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
      lowPassVariance: 0,
      output: allocateCoverageFrame(fixture, 2, 1, 1, 2, 4)
    });
    graph.add(frame);
    const coverage = makeCoverageViews(fixture, 2);
    graph.add(new GPUSplatCoverage({frame: frame.port, output: coverage.output}));

    const integers = (length: number) =>
      fixture.view('uint32', new Uint32Array(length).fill(MISSING));
    const validity = integers(2);
    const sampleCount = integers(1);
    graph.add(
      new GPUSplatToPointCloud({
        scene,
        includeCenters: true,
        samplesPerSplat: 1,
        output: {
          positions: fixture.view('float32x3', new Float32Array(6)).view,
          validity: validity.view,
          sourceRows: integers(2).view,
          status: {...makeSampleStatus(() => integers(1).view), count: sampleCount.view}
        }
      })
    );
    const neighborCounts = integers(2);
    const neighborRows = integers(2);
    graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 1.1,
        capacity: 1,
        output: {
          counts: neighborCounts.view,
          indices: neighborRows.view,
          squaredDistances: fixture.view('float32', new Float32Array(2)).view
        }
      })
    );

    for (const liveMask of [
      [1, 1],
      [1, 0],
      [0, 0]
    ]) {
      fixture.mask!.buffer.write(new Uint32Array(liveMask));
      await fixture.run();
      const merged = await fixture.read();
      const count = liveMask[0] + liveMask[1];
      expect(merged.status).toEqual(completeStatus(count));
      expect(merged.masked).toBe(2 - count);
      expect(merged.liveMask).toEqual(liveMask);
      expect(merged.center).toEqual([
        ...columns.positions.slice(0, count * 3),
        ...Array<number>(3 * (2 - count)).fill(NaN)
      ]);
      expect(await readIntegers(neighborCounts.buffer)).toEqual(count === 2 ? [1, 1] : [0, 0]);
      expect(await readIntegers(neighborRows.buffer)).toEqual(
        count === 2 ? [1, 0] : [MISSING, MISSING]
      );
      expect(await readIntegers(validity.buffer)).toEqual(liveMask);
      expect(await readIntegers(sampleCount.buffer)).toEqual([count]);
      expect(await readIntegers(coverage.validity.buffer)).toEqual(liveMask);
      // Each live row is centred on its own pixel, and the other pixel's alpha is below threshold.
      checkVector(
        await readFloats(coverage.opacity.buffer, 12),
        liveMask.map(value => 0.25 * value),
        2e-6,
        0,
        'opacity after compact scene replay'
      );
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {caseName: 'a singleton', colors: [0xff0000ff], expected: [0xff0000ff]},
  {
    caseName: 'an unequal-mass pair',
    colors: [0xff0000ff, 0xff000000, 0xff0000ff],
    expected: [0xff0000ff, 0xff0000bf]
  }
])('merges real Simplify packed output and matches its RGBA rounding for $caseName', async ({
  colors,
  expected
}) => {
  const grid = {origin: [-1, -1, -1], cellSize: 2, dimensions: [2, 1, 1]} as const;
  const columns = coincidentColumns(colors.length);
  for (let row = 1; row < colors.length; row++) columns.positions[3 * row] = 2;
  columns.opacities = [0.25, 0.125, 0.375].slice(0, colors.length);
  columns.packedColors = colors;
  const simplifyColors: ReturnType<typeof packedColorView>[] = [];
  const fixture = await makeFixture(columns, grid, expected.length, undefined, (fixture, scene) => {
    const addSimplify = (id: string, capacity: number, labels?: number[]) => {
      const {graph} = fixture;
      const statusWord = (name: string) => createTransientView(graph, `${id}-${name}`, 'uint32', 1);
      const rows = (name: string) =>
        createTransientView(graph, `${id}-${name}`, 'uint32', capacity);
      const packed = packedColorView(fixture, Array<number>(capacity).fill(MISSING));
      const output = {
        positions: createTransientView(graph, `${id}-positions`, 'float32x3', capacity),
        scales: createTransientView(graph, `${id}-scales`, 'float32x3', capacity),
        rotations: createTransientView(graph, `${id}-rotations`, 'float32x4', capacity),
        opacities: createTransientView(graph, `${id}-opacities`, 'float32', capacity),
        colors: packed.view,
        sourceCounts: rows('source-counts'),
        rowStatus: rows('row-status'),
        mask: rows('mask'),
        status: {
          count: statusWord('count'),
          requiredCount: statusWord('required-count'),
          overflow: statusWord('overflow'),
          candidateOverflow: statusWord('candidate-overflow'),
          invalidCount: statusWord('invalid-count'),
          approximation: statusWord('approximation')
        }
      };
      graph.add(
        new GPUSplatSimplify({
          id,
          scene,
          ...(labels
            ? {groupIds: fixture.view('uint32', new Uint32Array(labels)).view}
            : {key: {voxel: grid}}),
          outputCapacity: capacity,
          output
        })
      );
      simplifyColors.push(packed);
      return output;
    };
    const singly = addSimplify(
      'simplify-before-merge',
      colors.length,
      colors.length > 1 ? colors.map((_, row) => 5 + row) : undefined
    );
    addSimplify('simplify-color-oracle', expected.length);
    return {
      positions: singly.positions,
      scales: singly.scales,
      rotations: singly.rotations,
      opacities: singly.opacities,
      colors: singly.colors
    };
  });
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(completeStatus(expected.length));
    expect(await readIntegers(simplifyColors[0].buffer, 4)).toEqual(colors);
    // The second voxel's red byte rounds from 255 * 3/4 to 191.
    expect(await readIntegers(simplifyColors[1].buffer, 4)).toEqual(expected);
    expect(result.color).toEqual(expected);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    caseName: 'seven coincident unit splats at the inclusive opacity cut',
    columns: {...coincidentColumns(7), opacities: Array<number>(7).fill(Math.fround(0.1))},
    minimumOpacity: 0.7000000476837158,
    expectedOpacity: Math.fround(7 * Math.fround(0.1)),
    lostMass: false
  },
  {
    caseName: 'positive fitted mass below the float32 opacity range',
    columns: {
      ...coincidentColumns(2),
      positions: [-1, 0, 0, 1, 0, 0],
      scales: [2 ** -85, 1, 1, 2 ** -85, 1, 1],
      opacities: [2 ** -80, 2 ** -80]
    },
    minimumOpacity: 0.5,
    expectedOpacity: 0,
    lostMass: true
  }
])('matches Simplify and its sampled count for $caseName', async ({
  columns,
  minimumOpacity,
  expectedOpacity,
  lostMass
}) => {
  const grid = {origin: [-2, -2, -2], cellSize: 4, dimensions: [1, 1, 1]} as const;
  const fixture = await makeFixture(columns, grid, 1);
  try {
    const {graph} = fixture;
    const scalar = () => fixture.view('uint32', Uint32Array.of(MISSING));
    const position = () => fixture.view('float32x3', Float32Array.of(NaN, NaN, NaN)).view;
    const opacity = fixture.view('float32', Float32Array.of(NaN));
    const rowStatus = scalar();
    const approximation = scalar();
    const complete = scalar();
    const count = scalar();
    const simplifyOutput = {
      positions: position(),
      scales: position(),
      rotations: graph.createDataView(fixture.view('float32', new Float32Array(4)).view.buffer, {
        format: 'float32x4',
        length: 1
      }),
      opacities: opacity.view,
      sourceCounts: scalar().view,
      rowStatus: rowStatus.view,
      mask: scalar().view,
      status: {
        count: count.view,
        requiredCount: scalar().view,
        overflow: scalar().view,
        candidateOverflow: scalar().view,
        invalidCount: scalar().view,
        approximation: approximation.view,
        complete: complete.view
      }
    };
    graph.add(
      new GPUSplatSimplify({
        scene: fixture.scene,
        groupIds: fixture.view('uint32', new Uint32Array(columns.opacities.length)).view,
        outputCapacity: 1,
        output: simplifyOutput
      })
    );
    const sampleCounts = [fixture.output, simplifyOutput].map((scene, index) => {
      const sampleCount = scalar();
      graph.add(
        new GPUSplatToPointCloud({
          id: `fit-centre-sample-${index}`,
          scene,
          includeCenters: true,
          samplesPerSplat: 1,
          minimumOpacity,
          output: {
            positions: position(),
            validity: scalar().view,
            sourceRows: scalar().view,
            status: {...makeSampleStatus(() => scalar().view), count: sampleCount.view}
          }
        })
      );
      return sampleCount;
    });
    await fixture.run();
    const merged = await fixture.read();
    expect(merged.opacity).toEqual([expectedOpacity]);
    expect(await readFloats(opacity.buffer)).toEqual([expectedOpacity]);
    expect(await readIntegers(count.buffer)).toEqual([1]);
    expect(merged.rowFlags).toEqual([
      lostMass ? GPU_SPLAT_VOXEL_MERGE_FLAGS.NUMERICAL_APPROXIMATION : 0
    ]);
    expect(await readIntegers(rowStatus.buffer)).toEqual([
      lostMass ? GPU_SPLAT_SIMPLIFY_FLAGS.NUMERICAL_APPROXIMATION : 0
    ]);
    expect(merged.status).toEqual({
      ...completeStatus(1),
      approximation: Number(lostMass),
      complete: Number(!lostMass)
    });
    expect(await readIntegers(approximation.buffer)).toEqual([Number(lostMass)]);
    expect(await readIntegers(complete.buffer)).toEqual([Number(!lostMass)]);
    for (const sampleCount of sampleCounts)
      expect(await readIntegers(sampleCount.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {rotation: [1, 5, 5, 7], axis: 2},
  {rotation: [1, 7, 5, 5], axis: 0}
])('preserves a thin axis perpendicular to the long axis for rotation $rotation', async ({
  rotation,
  axis
}) => {
  const thin = 2 ** -14;
  const scales = [thin, thin, thin];
  scales[axis] = 2;
  const columns = coincidentColumns(2);
  columns.scales = [...scales, ...scales];
  // The equivalent antipodal quaternion exercises the general factor fit.
  columns.rotations = [...rotation, ...rotation.map(value => -value)];
  const fixture = await makeFixture(columns, SINGLE_VOXEL, 1);
  try {
    await fixture.run();
    const result = await fixture.read();
    const covariance = readCovariance(result, 0);
    // The long axis has an exact zero in this component, leaving only the two thin axes.
    checkNear(covariance[4 * axis], thin ** 2, 0, 2e-4, 'variance perpendicular to the long axis');
    checkVector(result.scale, [thin, thin, 2], 0, 2e-4, 'thin fit scales');
    checkNear(result.opacity[0], 0.5, 2e-6, 0, 'thin fit mass');
  } finally {
    fixture.destroy();
  }
});
